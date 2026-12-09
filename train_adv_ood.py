"""Main adversarial training script for Out-of-Distribution (OOD) detection.

Implements joint training on in-distribution samples and adversarially generated
boundary outliers under `(K+1)` classification (`k_plus_1`) or uniform KL
divergence (`max_entropy`) regularization.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from typing import Any, Dict, Optional, Tuple

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

import data_loader
from adv_generator import DEFAULT_MEAN, DEFAULT_STD, build_attack
from models.ood_wrapper import OODClassifierWrapper, build_ood_model
from utils_modern import get_device, get_num_classes, safe_torch_load, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Adversarial Training for Out-of-Distribution Detection"
    )
    parser.add_argument(
        "--dataset",
        default="cifar10",
        choices=["cifar10", "cifar100", "svhn"],
        help="in-distribution dataset name",
    )
    parser.add_argument(
        "--net_type",
        default="resnet",
        choices=["resnet", "densenet"],
        help="backbone architecture: resnet (ResNet-34) or densenet (DenseNet-100)",
    )
    parser.add_argument(
        "--mode",
        default="k_plus_1",
        choices=["k_plus_1", "max_entropy"],
        help="OOD training objective: (K+1)-way classification or max-entropy KL penalty",
    )
    parser.add_argument(
        "--attack",
        default="pgd",
        choices=["fgsm", "pgd"],
        help="adversarial boundary generator",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=8.0 / 255.0,
        help="L_inf perturbation radius in [0, 1] pixel space",
    )
    parser.add_argument(
        "--step_size",
        type=float,
        default=None,
        help="PGD step size in [0, 1] pixel space (defaults to eps / 4)",
    )
    parser.add_argument(
        "--adv_steps",
        type=int,
        default=7,
        help="number of PGD iterations",
    )
    parser.add_argument(
        "--lambda_ood",
        type=float,
        default=0.5,
        help="weight of the OOD loss term",
    )
    parser.add_argument("--epochs", type=int, default=100, help="training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="mini-batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="SGD weight decay")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help="max gradient norm for clipping (<= 0 disables clipping)",
    )
    parser.add_argument(
        "--freeze_bn",
        action="store_true",
        help="keep BatchNorm running stats frozen throughout fine-tuning",
    )
    parser.add_argument("--data_path", default="./data", help="dataset root directory")
    parser.add_argument(
        "--save_dir",
        default="./pre_trained_adv",
        help="directory to save best model checkpoints",
    )
    parser.add_argument(
        "--pretrained_path",
        default=None,
        help="optional path to pre-trained K-class backbone checkpoint",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="optional checkpoint path to resume training state from",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="CUDA device index (-1 forces CPU)",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="DataLoader worker count (defaults to OS-safe value)",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="run only 2 batches per epoch for rapid local debugging",
    )
    return parser.parse_args(argv)


def _build_synthetic_loaders(
    num_classes: int,
    batch_size: int,
    num_batches: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Create normalized synthetic batches in [0, 1] pixel range for `--fast_dev_run` fallback."""
    mean_t = torch.tensor(DEFAULT_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(DEFAULT_STD).view(1, 3, 1, 1)
    n_samples = batch_size * num_batches

    train_pix = torch.rand(n_samples, 3, 32, 32)
    train_x = (train_pix - mean_t) / std_t
    train_y = torch.arange(n_samples, dtype=torch.long) % num_classes

    val_pix = torch.rand(n_samples, 3, 32, 32)
    val_x = (val_pix - mean_t) / std_t
    val_y = torch.arange(n_samples, dtype=torch.long) % num_classes

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def _prepare_dataloaders(args, num_classes: int) -> Tuple[DataLoader, DataLoader]:
    try:
        return data_loader.getTargetDataSet(
            args.dataset,
            args.batch_size,
            data_path=args.data_path,
            num_workers=args.num_workers,
        )
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        if not args.fast_dev_run:
            raise
        print(
            f"[fast_dev_run] Unable to load real dataset '{args.dataset}' ({exc}). "
            "Falling back to normalized synthetic batches."
        )
        return _build_synthetic_loaders(num_classes=num_classes, batch_size=args.batch_size, num_batches=2)


@contextmanager
def _freeze_bn_stats(model: torch.nn.Module):
    """Freeze BatchNorm running mean/var during adversarial forward passes."""
    bn_states = []
    for module in model.modules():
        if isinstance(module, _BatchNorm):
            bn_states.append((module, module.training))
            module.eval()
    try:
        yield
    finally:
        for module, was_training in bn_states:
            module.train(was_training)


def _run_epoch_step(
    model: OODClassifierWrapper,
    x_in: torch.Tensor,
    y_in: torch.Tensor,
    attacker: Any,
    lambda_ood: float,
    optimizer: Optional[SGD] = None,
    grad_clip: float = 1.0,
    freeze_bn: bool = False,
) -> Tuple[float, float, float, float, float, float, int]:
    """Execute a single training or validation step and return weighted batch stats."""
    x_adv = attacker.generate(x_in, y_in)
    batch_n = x_in.size(0)

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        if freeze_bn:
            with _freeze_bn_stats(model):
                logits_in = model(x_in)
                logits_adv = model(x_adv)
        else:
            x_cat = torch.cat([x_in, x_adv], dim=0)
            logits_cat = model(x_cat)
            logits_in, logits_adv = logits_cat.split([batch_n, batch_n], dim=0)
        loss_id = model.compute_id_loss(logits_in, y_in)
        loss_ood = model.compute_ood_loss(logits_adv)
        loss = loss_id + lambda_ood * loss_ood
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    else:
        with torch.no_grad():
            logits_in = model(x_in)
            loss_id = model.compute_id_loss(logits_in, y_in)
            logits_adv = model(x_adv)
            loss_ood = model.compute_ood_loss(logits_adv)
            loss = loss_id + lambda_ood * loss_ood

    with torch.no_grad():
        id_correct = (logits_in.argmax(dim=1) == y_in).sum().item()
        ood_stats = model.compute_ood_metrics(logits_adv)

    return (
        float(loss.item()) * batch_n,
        float(loss_id.item()) * batch_n,
        float(loss_ood.item()) * batch_n,
        float(id_correct),
        ood_stats["ood_detect_rate"] * batch_n,
        ood_stats["ood_confidence"] * batch_n,
        batch_n,
    )


def train_one_epoch(
    model: OODClassifierWrapper,
    loader: DataLoader,
    optimizer: SGD,
    attacker: Any,
    lambda_ood: float,
    device: torch.device,
    max_batches: Optional[int] = None,
    grad_clip: float = 1.0,
    freeze_bn: bool = False,
) -> Dict[str, float]:
    """Run one epoch of joint ID + adversarial OOD training."""
    model.train()
    tot_loss = tot_id = tot_ood = tot_correct = tot_detect = tot_conf = 0.0
    total_samples = 0

    for batch_idx, (x_in, y_in) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_in = x_in.to(device, non_blocking=(device.type == "cuda"))
        y_in = y_in.to(device, non_blocking=(device.type == "cuda"))

        l_tot, l_id, l_ood, correct, det_n, conf_n, batch_n = _run_epoch_step(
            model=model,
            x_in=x_in,
            y_in=y_in,
            attacker=attacker,
            lambda_ood=lambda_ood,
            optimizer=optimizer,
            grad_clip=grad_clip,
            freeze_bn=freeze_bn,
        )
        tot_loss += l_tot
        tot_id += l_id
        tot_ood += l_ood
        tot_correct += correct
        tot_detect += det_n
        tot_conf += conf_n
        total_samples += batch_n

    denom = max(total_samples, 1)
    return {
        "loss": tot_loss / denom,
        "loss_id": tot_id / denom,
        "loss_ood": tot_ood / denom,
        "id_acc": tot_correct / denom,
        "adv_detect_rate": tot_detect / denom,
        "ood_confidence": tot_conf / denom,
        "samples": float(total_samples),
    }


def evaluate(
    model: OODClassifierWrapper,
    loader: DataLoader,
    attacker: Any,
    lambda_ood: float,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate clean ID accuracy and adversarial OOD detection metrics."""
    model.eval()
    tot_loss = tot_id = tot_ood = tot_correct = tot_detect = tot_conf = 0.0
    total_samples = 0

    for batch_idx, (x_in, y_in) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x_in = x_in.to(device, non_blocking=(device.type == "cuda"))
        y_in = y_in.to(device, non_blocking=(device.type == "cuda"))

        l_tot, l_id, l_ood, correct, det_n, conf_n, batch_n = _run_epoch_step(
            model=model,
            x_in=x_in,
            y_in=y_in,
            attacker=attacker,
            lambda_ood=lambda_ood,
            optimizer=None,
        )
        tot_loss += l_tot
        tot_id += l_id
        tot_ood += l_ood
        tot_correct += correct
        tot_detect += det_n
        tot_conf += conf_n
        total_samples += batch_n

    denom = max(total_samples, 1)
    return {
        "loss": tot_loss / denom,
        "loss_id": tot_id / denom,
        "loss_ood": tot_ood / denom,
        "id_acc": tot_correct / denom,
        "adv_detect_rate": tot_detect / denom,
        "ood_confidence": tot_conf / denom,
        "samples": float(total_samples),
    }


def main(argv=None) -> str:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.gpu)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    num_classes = get_num_classes(args.dataset)

    max_batches = 2 if args.fast_dev_run else None
    total_epochs = 1 if (args.fast_dev_run and args.epochs == 100) else args.epochs

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_name = f"{args.net_type}_{args.dataset}_{args.mode}_{args.attack}_best.pth"
    best_ckpt_path = os.path.join(args.save_dir, ckpt_name)
    last_ckpt_path = os.path.join(
        args.save_dir, f"{args.net_type}_{args.dataset}_{args.mode}_{args.attack}_last.pth"
    )

    print(
        f"Config: dataset={args.dataset} (K={num_classes}) | net={args.net_type} | "
        f"mode={args.mode} | attack={args.attack} (eps={args.eps:.4f}, steps={args.adv_steps}) | "
        f"lambda_ood={args.lambda_ood} | device={device} | epochs={total_epochs}"
    )

    train_loader, val_loader = _prepare_dataloaders(args, num_classes=num_classes)
    model = build_ood_model(
        net_type=args.net_type,
        num_classes=num_classes,
        mode=args.mode,
        pretrained_path=args.pretrained_path,
        map_location=device,
    ).to(device)

    attacker = build_attack(
        attack_type=args.attack,
        model=model,
        eps=args.eps,
        step_size=args.step_size,
        num_steps=args.adv_steps,
    )

    optimizer = SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(total_epochs, 1))

    start_epoch = 1
    best_score = -1.0
    if args.resume is not None:
        resume_obj = safe_torch_load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_obj["model_state_dict"], strict=True)
        if "optimizer_state_dict" in resume_obj:
            optimizer.load_state_dict(resume_obj["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_obj:
            scheduler.load_state_dict(resume_obj["scheduler_state_dict"])
        start_epoch = int(resume_obj.get("epoch", 0)) + 1
        best_score = float(resume_obj.get("best_score", -1.0))
        print(
            f"Resumed from '{args.resume}': next_epoch={start_epoch}/{total_epochs}, "
            f"best_score={best_score:.4f}"
        )

    for epoch in range(start_epoch, total_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            attacker=attacker,
            lambda_ood=args.lambda_ood,
            device=device,
            max_batches=max_batches,
            grad_clip=args.grad_clip,
            freeze_bn=args.freeze_bn,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            attacker=attacker,
            lambda_ood=args.lambda_ood,
            device=device,
            max_batches=max_batches,
        )
        scheduler.step()
        next_lr = optimizer.param_groups[0]["lr"]

        composite_score = 0.5 * (val_metrics["id_acc"] + val_metrics["adv_detect_rate"])
        print(
            f"[Epoch {epoch:03d}/{total_epochs:03d}] "
            f"lr={current_lr:.5f}->{next_lr:.5f} | "
            f"Train Loss={train_metrics['loss']:.4f} "
            f"(ID={train_metrics['loss_id']:.4f}, OOD={train_metrics['loss_ood']:.4f}) "
            f"ID Acc={train_metrics['id_acc'] * 100:.2f}% "
            f"Adv Det={train_metrics['adv_detect_rate'] * 100:.2f}% "
            f"OOD Conf={train_metrics['ood_confidence']:.4f} | "
            f"Val Loss={val_metrics['loss']:.4f} "
            f"ID Acc={val_metrics['id_acc'] * 100:.2f}% "
            f"Adv Det={val_metrics['adv_detect_rate'] * 100:.2f}% "
            f"OOD Conf={val_metrics['ood_confidence']:.4f}"
        )

        is_best = composite_score > best_score
        if is_best:
            best_score = composite_score

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "backbone_state_dict": model.backbone.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": {
                "dataset": args.dataset,
                "num_classes": num_classes,
                "net_type": args.net_type,
                "mode": args.mode,
                "attack": args.attack,
                "eps": args.eps,
                "step_size": getattr(attacker, "step_size", args.eps),
                "adv_steps": args.adv_steps,
                "lambda_ood": args.lambda_ood,
                "lr": args.lr,
                "grad_clip": args.grad_clip,
                "freeze_bn": args.freeze_bn,
                "seed": args.seed,
            },
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_score": best_score,
        }
        tmp_last_path = f"{last_ckpt_path}.tmp"
        torch.save(checkpoint, tmp_last_path)
        os.replace(tmp_last_path, last_ckpt_path)

        if is_best:
            torch.save(checkpoint, best_ckpt_path)
            print(
                f"  -> Saved new best checkpoint (score={best_score:.4f}) to '{best_ckpt_path}'"
            )

    return best_ckpt_path


if __name__ == "__main__":
    main()
