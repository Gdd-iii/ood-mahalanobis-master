"""Modernized Baseline (MSP) and ODIN evaluation script.

Evaluates standard pre-trained K-class ResNet-34 / DenseNet-100 classifiers
using Baseline (Maximum Softmax Probability) and ODIN (Temperature Scaling +
Input Perturbation) under the exact same protocol and `calculate_log.py` metrics
as `eval_adv_ood.py` for fair side-by-side comparison.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict

from eval_adv_ood import (
    build_report_markdown,
    evaluate_model_across_ood,
    load_eval_model,
    parse_ood_list,
    save_evaluation_report,
)
from models.ood_wrapper import build_ood_model
from utils_modern import check_pretrained_path, get_device, get_num_classes, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Baseline (MSP) and ODIN OOD Evaluation (Modern PyTorch 2.x)"
    )
    parser.add_argument(
        "--dataset",
        default="cifar10",
        choices=["cifar10", "cifar100", "svhn"],
        help="in-distribution dataset",
    )
    parser.add_argument(
        "--net_type",
        default="resnet",
        choices=["resnet", "densenet"],
        help="backbone architecture: resnet (ResNet-34) or densenet (DenseNet-100)",
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="path to pre-trained K-class checkpoint (defaults to ./pre_trained/<net_type>_<dataset>.pth)",
    )
    parser.add_argument(
        "--ood_datasets",
        nargs="+",
        default=["svhn", "tin", "lsun", "gaussian", "uniform"],
        help="OOD test datasets (supports space- or comma-separated names)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1000.0,
        help="ODIN temperature scaling parameter",
    )
    parser.add_argument(
        "--magnitude",
        type=float,
        default=0.0014,
        help="ODIN input perturbation magnitude",
    )
    parser.add_argument("--batch_size", type=int, default=128, help="evaluation batch size")
    parser.add_argument("--data_path", default="./data", help="dataset root directory")
    parser.add_argument(
        "--output_dir",
        default="./output/eval_baseline_odin",
        help="directory for JSON, CSV, and Markdown baseline reports",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help="display name and output filename prefix",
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
        help="evaluate only 2 batches per dataset for fast local smoke testing",
    )
    return parser.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.gpu)
    num_classes = get_num_classes(args.dataset)

    ckpt_path = args.ckpt or os.path.join("./pre_trained", f"{args.net_type}_{args.dataset}.pth")
    if args.fast_dev_run and not os.path.isfile(ckpt_path):
        print(
            f"[fast_dev_run] Pre-trained checkpoint '{ckpt_path}' not found. "
            "Initializing deterministic K-class backbone for smoke testing."
        )
        model = build_ood_model(
            net_type=args.net_type,
            num_classes=num_classes,
            mode="max_entropy",
        ).to(device)
        model.eval()
        resolved_ckpt = None
    else:
        check_pretrained_path(ckpt_path, args.net_type, args.dataset)
        model, _ = load_eval_model(
            ckpt_path=ckpt_path,
            dataset=args.dataset,
            net_type=args.net_type,
            mode="baseline",
            device=device,
        )
        resolved_ckpt = ckpt_path

    ood_datasets = parse_ood_list(args.ood_datasets)
    run_name = args.run_name or f"baseline_odin_{args.net_type}_{args.dataset}"

    report = evaluate_model_across_ood(
        model=model,
        dataset=args.dataset,
        net_type=args.net_type,
        mode="baseline",
        num_classes=num_classes,
        ood_datasets=ood_datasets,
        score_methods=["msp", "odin"],
        device=device,
        batch_size=args.batch_size,
        data_path=args.data_path,
        temperature=args.temperature,
        odin_noise=args.magnitude,
        num_synthetic=args.num_synthetic,
        num_workers=args.num_workers,
        fast_dev_run=args.fast_dev_run,
        skip_missing_ood=args.skip_missing_ood,
        seed=args.seed,
        run_name=run_name,
        ckpt_path=resolved_ckpt,
    )

    saved_paths = save_evaluation_report(
        report=report,
        output_dir=args.output_dir,
        filename_prefix=run_name,
    )

    print(build_report_markdown(report))
    print(f"\nSaved baseline/ODIN reports: {saved_paths}")
    return {"report": report, "paths": saved_paths}


if __name__ == "__main__":
    main()
