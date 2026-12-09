"""Unified OOD evaluation script for adversarial OOD models and baselines.

Supports `(K+1)` OOD classifiers, `max_entropy` models, and standard `baseline`
K-class classifiers across cross-dataset and synthetic noise OOD benchmarks,
exporting Markdown tables, CSV, and JSON reports using `calculate_log.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import calculate_log
import data_loader
from adv_generator import DEFAULT_MEAN, DEFAULT_STD
from models.ood_wrapper import OODClassifierWrapper, build_ood_model
from utils_modern import get_device, get_num_classes, safe_torch_load, set_seed


OOD_ALIAS_MAP: Dict[str, str] = {
    "svhn": "svhn",
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "tin": "imagenet_resize",
    "tinyimagenet": "imagenet_resize",
    "imagenet_resize": "imagenet_resize",
    "lsun": "lsun_resize",
    "lsun_resize": "lsun_resize",
    "gaussian": "gaussian",
    "uniform": "uniform",
}

SYNTHETIC_OOD_NAMES = ("gaussian", "uniform")
ALL_SCORE_METHODS = ("one_minus_ood", "msp", "msp_temp", "id_msp", "energy", "odin")


def parse_ood_list(raw_values: Sequence[str]) -> List[str]:
    items: List[str] = []
    for entry in raw_values:
        for part in str(entry).split(","):
            name = part.strip()
            if name:
                items.append(name)
    return items


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Unified Evaluation for Adversarial OOD Detection Models"
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="path to model checkpoint (.pth) saved by train_adv_ood.py or standard K-class weights",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        choices=["cifar10", "cifar100", "svhn"],
        help="in-distribution dataset (inferred from checkpoint config if omitted)",
    )
    parser.add_argument(
        "--net_type",
        default=None,
        choices=["resnet", "densenet"],
        help="backbone architecture (inferred from checkpoint config if omitted)",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=["k_plus_1", "max_entropy", "baseline"],
        help="model mode (inferred from checkpoint config if omitted)",
    )
    parser.add_argument(
        "--ood_datasets",
        nargs="+",
        default=["svhn", "tin", "lsun", "gaussian", "uniform"],
        help="OOD test datasets (supports space- or comma-separated names)",
    )
    parser.add_argument(
        "--score_method",
        default="auto",
        choices=["auto", "all", "one_minus_ood", "msp", "msp_temp", "id_msp", "energy", "odin"],
        help="OOD confidence scoring strategy",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="temperature scaling factor for Softmax / Energy / ODIN scores",
    )
    parser.add_argument(
        "--odin_noise",
        type=float,
        default=0.0014,
        help="input perturbation magnitude used when scoring with `odin`",
    )
    parser.add_argument("--batch_size", type=int, default=128, help="evaluation batch size")
    parser.add_argument("--data_path", default="./data", help="dataset root directory")
    parser.add_argument(
        "--output_dir",
        default="./output/eval_adv_ood",
        help="directory for JSON, CSV, and Markdown evaluation reports",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help="display name and output filename prefix",
    )
    parser.add_argument(
        "--compare_json",
        nargs="*",
        default=None,
        help="optional path(s) to baseline JSON report(s) for side-by-side comparison",
    )
    parser.add_argument(
        "--num_synthetic",
        type=int,
        default=1000,
        help="number of samples generated for synthetic `gaussian`/`uniform` OOD sets",
    )
    parser.add_argument(
        "--skip_missing_ood",
        action="store_true",
        help="skip unavailable manual OOD datasets with a warning instead of failing",
    )
    parser.add_argument(
        "--allow_random_init",
        action="store_true",
        help="allow random initialization when `--ckpt` is omitted during `--fast_dev_run`",
    )
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index (-1 forces CPU)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="DataLoader worker count",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="evaluate only 2 batches per dataset for fast smoke testing",
    )
    return parser.parse_args(argv)


def resolve_score_methods(mode: str, requested: str, temperature: float) -> List[str]:
    """Select applicable OOD scoring methods for the evaluated model mode."""
    use_temp = abs(float(temperature) - 1.0) > 1e-6

    if requested == "auto":
        if mode == "k_plus_1":
            return ["one_minus_ood", "msp", "energy"]
        if mode == "max_entropy":
            return ["msp", "msp_temp", "energy"] if use_temp else ["msp", "energy"]
        return ["msp", "msp_temp", "energy"] if use_temp else ["msp", "energy"]

    if requested == "all":
        if mode == "k_plus_1":
            return ["one_minus_ood", "msp", "id_msp", "energy", "odin"]
        methods = ["msp", "energy", "odin"]
        if use_temp:
            methods.insert(1, "msp_temp")
        return methods

    if requested == "one_minus_ood" and mode != "k_plus_1":
        raise ValueError("Score method 'one_minus_ood' requires mode='k_plus_1'.")
    if requested == "id_msp" and mode != "k_plus_1":
        raise ValueError("Score method 'id_msp' is specific to mode='k_plus_1' (use 'msp' otherwise).")
    return [requested]


def load_eval_model(
    ckpt_path: Optional[str],
    dataset: Optional[str],
    net_type: Optional[str],
    mode: Optional[str],
    device: torch.device,
    allow_random_init: bool = False,
) -> Tuple[OODClassifierWrapper, Dict[str, Any]]:
    """Load checkpoint and construct `OODClassifierWrapper` in the matching mode."""
    ckpt_obj: Optional[Dict[str, Any]] = None
    ckpt_cfg: Dict[str, Any] = {}

    if ckpt_path is not None:
        loaded = safe_torch_load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(loaded, dict):
            ckpt_obj = loaded
            if isinstance(loaded.get("config"), dict):
                ckpt_cfg = loaded["config"]
    elif not allow_random_init:
        raise ValueError("`--ckpt` must be specified unless `--fast_dev_run --allow_random_init` is used.")

    resolved_dataset = dataset or ckpt_cfg.get("dataset") or "cifar10"
    resolved_net = net_type or ckpt_cfg.get("net_type") or "resnet"
    resolved_mode = mode or ckpt_cfg.get("mode") or "k_plus_1"
    num_classes = get_num_classes(resolved_dataset)

    wrapper_mode = "max_entropy" if resolved_mode == "baseline" else resolved_mode
    model = build_ood_model(
        net_type=resolved_net,
        num_classes=num_classes,
        mode=wrapper_mode,
    )

    if ckpt_obj is not None:
        if "model_state_dict" in ckpt_obj:
            model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
        else:
            model.load_pretrained_backbone(ckpt_obj, map_location=device, strict=True)

    model.to(device)
    model.eval()
    meta = {
        "dataset": resolved_dataset,
        "net_type": resolved_net,
        "mode": resolved_mode,
        "num_classes": num_classes,
        "ckpt_config": ckpt_cfg,
    }
    return model, meta


def _build_synthetic_tensor_loader(
    kind: str,
    num_samples: int,
    batch_size: int,
    seed: int = 0,
    shift: float = 0.0,
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    mean_t = torch.tensor(DEFAULT_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(DEFAULT_STD).view(1, 3, 1, 1)

    if kind == "gaussian":
        pix = torch.clamp(torch.randn(num_samples, 3, 32, 32, generator=gen) * 0.5 + 0.5, 0.0, 1.0)
    elif kind == "uniform":
        pix = torch.rand(num_samples, 3, 32, 32, generator=gen)
    else:
        pix = torch.clamp(torch.rand(num_samples, 3, 32, 32, generator=gen) * 0.6 + shift, 0.0, 1.0)

    x_norm = (pix - mean_t) / std_t
    y_dummy = torch.zeros(num_samples, dtype=torch.long)
    return DataLoader(TensorDataset(x_norm, y_dummy), batch_size=batch_size, shuffle=False)


def get_id_test_loader(
    dataset: str,
    batch_size: int,
    data_path: str,
    num_workers: Optional[int] = None,
    fast_dev_run: bool = False,
    seed: int = 0,
) -> DataLoader:
    """Load the in-distribution test DataLoader (with synthetic fallback only in `--fast_dev_run`)."""
    try:
        _, test_loader = data_loader.getTargetDataSet(
            dataset, batch_size, data_path=data_path, num_workers=num_workers
        )
        return test_loader
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        if not fast_dev_run:
            raise
        print(
            f"[fast_dev_run] Unable to load ID dataset '{dataset}' ({exc}). "
            "Using normalized synthetic ID test batches."
        )
        num_classes = get_num_classes(dataset)
        gen = torch.Generator().manual_seed(seed + 101)
        mean_t = torch.tensor(DEFAULT_MEAN).view(1, 3, 1, 1)
        std_t = torch.tensor(DEFAULT_STD).view(1, 3, 1, 1)
        n_samples = batch_size * 2
        pix = torch.clamp(torch.rand(n_samples, 3, 32, 32, generator=gen) * 0.5 + 0.25, 0.0, 1.0)
        y = torch.arange(n_samples, dtype=torch.long) % num_classes
        return DataLoader(TensorDataset((pix - mean_t) / std_t, y), batch_size=batch_size, shuffle=False)


def get_ood_loader(
    ood_name: str,
    batch_size: int,
    data_path: str,
    num_synthetic: int = 1000,
    num_workers: Optional[int] = None,
    fast_dev_run: bool = False,
    seed: int = 0,
) -> Tuple[str, DataLoader]:
    """Resolve an OOD dataset alias (`svhn`, `tin`, `lsun`, `gaussian`, `uniform`) to a DataLoader."""
    key = ood_name.lower()
    if key not in OOD_ALIAS_MAP:
        raise ValueError(
            f"Unsupported OOD dataset '{ood_name}'. Supported: {', '.join(sorted(OOD_ALIAS_MAP))}."
        )
    canonical = OOD_ALIAS_MAP[key]

    if canonical == "gaussian":
        n_samples = min(num_synthetic, batch_size * 2) if fast_dev_run else num_synthetic
        return key, _build_synthetic_tensor_loader("gaussian", n_samples, batch_size, seed=seed + 1001)
    if canonical == "uniform":
        n_samples = min(num_synthetic, batch_size * 2) if fast_dev_run else num_synthetic
        return key, _build_synthetic_tensor_loader("uniform", n_samples, batch_size, seed=seed + 2002)

    try:
        loader = data_loader.getNonTargetDataSet(
            canonical, batch_size, data_path=data_path, num_workers=num_workers
        )
        return key, loader
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        if not fast_dev_run:
            raise
        print(
            f"[fast_dev_run] Unable to load OOD dataset '{ood_name}' ({exc}). "
            "Using normalized synthetic OOD test batches."
        )
        offset = (sum(ord(ch) for ch in canonical) % 7) * 0.05
        return key, _build_synthetic_tensor_loader(
            "fallback",
            batch_size * 2,
            batch_size,
            seed=seed + 3000 + sum(ord(ch) for ch in canonical),
            shift=offset,
        )


def _compute_odin_scores(
    model: nn.Module,
    x: torch.Tensor,
    num_classes: int,
    temperature: float,
    odin_noise: float,
) -> torch.Tensor:
    """Compute ODIN temperature-scaled + input-perturbed confidence scores."""
    std_t = torch.tensor(DEFAULT_STD, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)

    was_training = model.training
    saved_req_grad = [(p, p.requires_grad) for p in model.parameters()]
    try:
        model.eval()
        for p, _ in saved_req_grad:
            p.requires_grad_(False)

        with torch.enable_grad():
            x_in = x.detach().clone().requires_grad_(True)
            logits = model(x_in)[:, :num_classes] / temperature
            pseudo_targets = logits.detach().argmax(dim=1)
            loss = F.cross_entropy(logits, pseudo_targets)
            grad = torch.autograd.grad(loss, x_in, only_inputs=True)[0]

        with torch.no_grad():
            gradient = (torch.ge(grad, 0).float() - 0.5) * 2.0
            gradient = gradient / std_t
            x_pert = x_in.detach() - odin_noise * gradient
            pert_logits = model(x_pert)[:, :num_classes] / temperature
            scores = F.softmax(pert_logits, dim=1).max(dim=1).values
    finally:
        for p, req in saved_req_grad:
            p.requires_grad_(req)
        model.train(was_training)

    return scores.detach()


def extract_scores_and_accuracy(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    mode: str,
    score_methods: Sequence[str],
    device: torch.device,
    temperature: float = 1.0,
    odin_noise: float = 0.0014,
    max_batches: Optional[int] = None,
    compute_id_acc: bool = False,
) -> Tuple[Dict[str, np.ndarray], Optional[float]]:
    """Run inference over `loader` and collect OOD confidence arrays for each score method."""
    model.eval()
    collected: Dict[str, List[np.ndarray]] = {m: [] for m in score_methods}
    need_odin = "odin" in score_methods
    non_odin = [m for m in score_methods if m != "odin"]

    correct = 0
    total = 0

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)

        if non_odin or compute_id_acc:
            with torch.no_grad():
                logits = model(x)
                id_logits = logits[:, :num_classes]

                if compute_id_acc:
                    preds = id_logits.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)

                for method in non_odin:
                    if method == "one_minus_ood":
                        if mode != "k_plus_1":
                            raise ValueError("`one_minus_ood` requires mode='k_plus_1'.")
                        probs_full = F.softmax(logits / temperature, dim=1)
                        score_t = 1.0 - probs_full[:, num_classes]
                    elif method == "msp":
                        if mode == "k_plus_1":
                            probs_full = F.softmax(logits, dim=1)
                            score_t = probs_full[:, :num_classes].max(dim=1).values
                        else:
                            score_t = F.softmax(id_logits, dim=1).max(dim=1).values
                    elif method == "msp_temp":
                        if mode == "k_plus_1":
                            probs_full = F.softmax(logits / temperature, dim=1)
                            score_t = probs_full[:, :num_classes].max(dim=1).values
                        else:
                            score_t = F.softmax(id_logits / temperature, dim=1).max(dim=1).values
                    elif method == "id_msp":
                        score_t = F.softmax(id_logits / temperature, dim=1).max(dim=1).values
                    elif method == "energy":
                        score_t = temperature * torch.logsumexp(id_logits / temperature, dim=1)
                    else:
                        raise ValueError(f"Unsupported score method '{method}'.")

                    collected[method].append(score_t.detach().cpu().numpy())

        if need_odin:
            odin_scores = _compute_odin_scores(
                model=model,
                x=x,
                num_classes=num_classes,
                temperature=temperature,
                odin_noise=odin_noise,
            )
            collected["odin"].append(odin_scores.cpu().numpy())

    score_arrays = {
        m: np.concatenate(chunks, axis=0).astype(np.float64)
        for m, chunks in collected.items()
    }
    acc = (float(correct) / float(total)) if (compute_id_acc and total > 0) else None
    return score_arrays, acc


def evaluate_model_across_ood(
    model: nn.Module,
    dataset: str,
    net_type: str,
    mode: str,
    num_classes: int,
    ood_datasets: Sequence[str],
    score_methods: Sequence[str],
    device: torch.device,
    batch_size: int = 128,
    data_path: str = "./data",
    temperature: float = 1.0,
    odin_noise: float = 0.0014,
    num_synthetic: int = 1000,
    num_workers: Optional[int] = None,
    fast_dev_run: bool = False,
    skip_missing_ood: bool = False,
    seed: int = 0,
    run_name: str = "model",
    ckpt_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute ID accuracy and standard OOD metrics across all requested OOD datasets."""
    max_batches = 2 if fast_dev_run else None
    id_loader = get_id_test_loader(
        dataset=dataset,
        batch_size=batch_size,
        data_path=data_path,
        num_workers=num_workers,
        fast_dev_run=fast_dev_run,
        seed=seed,
    )
    id_scores_by_method, id_accuracy = extract_scores_and_accuracy(
        model=model,
        loader=id_loader,
        num_classes=num_classes,
        mode=mode,
        score_methods=score_methods,
        device=device,
        temperature=temperature,
        odin_noise=odin_noise,
        max_batches=max_batches,
        compute_id_acc=True,
    )

    rows: List[Dict[str, Any]] = []
    evaluated_oods: List[str] = []

    for ood_name in ood_datasets:
        try:
            display_ood, ood_loader = get_ood_loader(
                ood_name=ood_name,
                batch_size=batch_size,
                data_path=data_path,
                num_synthetic=num_synthetic,
                num_workers=num_workers,
                fast_dev_run=fast_dev_run,
                seed=seed,
            )
        except FileNotFoundError as exc:
            if skip_missing_ood:
                print(f"[WARNING] Skipping missing OOD dataset '{ood_name}': {exc}")
                continue
            raise

        evaluated_oods.append(display_ood)
        ood_scores_by_method, _ = extract_scores_and_accuracy(
            model=model,
            loader=ood_loader,
            num_classes=num_classes,
            mode=mode,
            score_methods=score_methods,
            device=device,
            temperature=temperature,
            odin_noise=odin_noise,
            max_batches=max_batches,
            compute_id_acc=False,
        )

        for method in score_methods:
            metrics_dict = calculate_log.compute_ood_metrics(
                known_scores=id_scores_by_method[method],
                novel_scores=ood_scores_by_method[method],
            )
            rows.append({
                "run_name": run_name,
                "dataset": dataset,
                "net_type": net_type,
                "mode": mode,
                "ood_dataset": display_ood,
                "score_method": method,
                "id_accuracy": id_accuracy,
                **metrics_dict,
            })

    averages: List[Dict[str, Any]] = []
    for method in score_methods:
        method_rows = [r for r in rows if r["score_method"] == method]
        if not method_rows:
            continue
        avg_metrics = {
            k: float(np.mean([r[k] for r in method_rows]))
            for k in calculate_log.METRIC_KEYS
        }
        averages.append({
            "run_name": run_name,
            "dataset": dataset,
            "net_type": net_type,
            "mode": mode,
            "ood_dataset": "AVERAGE",
            "score_method": method,
            "id_accuracy": id_accuracy,
            **avg_metrics,
        })

    return {
        "run_name": run_name,
        "dataset": dataset,
        "net_type": net_type,
        "mode": mode,
        "ckpt": ckpt_path,
        "id_accuracy": id_accuracy,
        "temperature": float(temperature),
        "odin_noise": float(odin_noise),
        "score_methods": list(score_methods),
        "ood_datasets": evaluated_oods,
        "results": rows,
        "averages": averages,
    }


def _fmt_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def build_report_markdown(report: Dict[str, Any]) -> str:
    headers = [
        "OOD Dataset",
        "Score Method",
        "TNR@TPR95",
        "AUROC",
        "Detection Acc",
        "AUPR-In",
        "AUPR-Out",
    ]
    all_rows = report.get("results", []) + report.get("averages", [])
    table_rows = [
        [
            r["ood_dataset"],
            r["score_method"],
            _fmt_pct(r["TNR"]),
            _fmt_pct(r["AUROC"]),
            _fmt_pct(r["DTACC"]),
            _fmt_pct(r["AUIN"]),
            _fmt_pct(r["AUOUT"]),
        ]
        for r in all_rows
    ]
    title = (
        f"### {report['run_name']} (`{report['net_type']}` on `{report['dataset']}`, "
        f"mode=`{report['mode']}`, ID Acc={_fmt_pct(report.get('id_accuracy'))})\n\n"
    )
    return title + calculate_log.format_markdown_table(table_rows, headers)


def build_comparison_markdown(reports: Sequence[Dict[str, Any]]) -> str:
    """Merge multiple evaluation JSON reports into a side-by-side Markdown comparison table."""
    headers = [
        "Model / Run",
        "OOD Dataset",
        "Score Method",
        "ID Acc",
        "TNR@TPR95",
        "AUROC",
        "Detection Acc",
        "AUPR-In",
        "AUPR-Out",
    ]
    combined: List[Dict[str, Any]] = []
    for rep in reports:
        combined.extend(rep.get("results", []))
        combined.extend(rep.get("averages", []))

    combined.sort(
        key=lambda r: (
            1 if r["ood_dataset"] == "AVERAGE" else 0,
            str(r["ood_dataset"]),
            str(r["run_name"]),
            str(r["score_method"]),
        )
    )

    table_rows = [
        [
            r["run_name"],
            r["ood_dataset"],
            r["score_method"],
            _fmt_pct(r.get("id_accuracy")),
            _fmt_pct(r["TNR"]),
            _fmt_pct(r["AUROC"]),
            _fmt_pct(r["DTACC"]),
            _fmt_pct(r["AUIN"]),
            _fmt_pct(r["AUOUT"]),
        ]
        for r in combined
    ]
    return "### Side-by-Side OOD Detection Comparison\n\n" + calculate_log.format_markdown_table(
        table_rows, headers
    )


def save_evaluation_report(
    report: Dict[str, Any],
    output_dir: str,
    filename_prefix: str,
    compare_reports: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Save JSON, CSV, Markdown (and optional comparison Markdown) reports to `output_dir`."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"{filename_prefix}.json")
    csv_path = os.path.join(output_dir, f"{filename_prefix}.csv")
    md_path = os.path.join(output_dir, f"{filename_prefix}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    all_rows = report.get("results", []) + report.get("averages", [])
    fieldnames = [
        "run_name",
        "dataset",
        "net_type",
        "mode",
        "ood_dataset",
        "score_method",
        "id_accuracy",
        *calculate_log.METRIC_KEYS,
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    md_text = build_report_markdown(report)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text + "\n")

    paths = {"json": json_path, "csv": csv_path, "md": md_path}
    if compare_reports:
        cmp_md = build_comparison_markdown(list(compare_reports) + [report])
        cmp_path = os.path.join(output_dir, f"{filename_prefix}_comparison.md")
        with open(cmp_path, "w", encoding="utf-8") as f:
            f.write(cmp_md + "\n")
        paths["comparison_md"] = cmp_path

    return paths


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.gpu)

    if args.ckpt is None and not (args.fast_dev_run and args.allow_random_init):
        raise ValueError(
            "`--ckpt` is required (pass a checkpoint path, or use `--fast_dev_run --allow_random_init` for smoke checks)."
        )

    model, meta = load_eval_model(
        ckpt_path=args.ckpt,
        dataset=args.dataset,
        net_type=args.net_type,
        mode=args.mode,
        device=device,
        allow_random_init=args.fast_dev_run and args.allow_random_init,
    )

    dataset = meta["dataset"]
    net_type = meta["net_type"]
    mode = meta["mode"]
    num_classes = meta["num_classes"]

    score_methods = resolve_score_methods(mode, args.score_method, args.temperature)
    ood_datasets = parse_ood_list(args.ood_datasets)
    run_name = args.run_name or f"{net_type}_{dataset}_{mode}"

    report = evaluate_model_across_ood(
        model=model,
        dataset=dataset,
        net_type=net_type,
        mode=mode,
        num_classes=num_classes,
        ood_datasets=ood_datasets,
        score_methods=score_methods,
        device=device,
        batch_size=args.batch_size,
        data_path=args.data_path,
        temperature=args.temperature,
        odin_noise=args.odin_noise,
        num_synthetic=args.num_synthetic,
        num_workers=args.num_workers,
        fast_dev_run=args.fast_dev_run,
        skip_missing_ood=args.skip_missing_ood,
        seed=args.seed,
        run_name=run_name,
        ckpt_path=args.ckpt,
    )

    compare_reports: List[Dict[str, Any]] = []
    if args.compare_json:
        for cmp_path in args.compare_json:
            with open(cmp_path, "r", encoding="utf-8") as f:
                compare_reports.append(json.load(f))

    saved_paths = save_evaluation_report(
        report=report,
        output_dir=args.output_dir,
        filename_prefix=run_name,
        compare_reports=compare_reports if compare_reports else None,
    )

    print(build_report_markdown(report))
    if compare_reports:
        print("\n" + build_comparison_markdown(compare_reports + [report]))

    print(f"\nSaved reports: {saved_paths}")
    return {"report": report, "paths": saved_paths}


if __name__ == "__main__":
    main()
