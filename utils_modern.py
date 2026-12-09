"""Modern PyTorch configuration, reproducibility, device, and dataset path utilities."""

from __future__ import annotations

import inspect
import os
import random
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch


DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "cifar10": {
        "subdir": "cifar10-data",
        "downloadable": True,
        "num_classes": 10,
        "url": "torchvision.datasets.CIFAR10 (auto-downloaded when download=True)",
    },
    "cifar100": {
        "subdir": "cifar100-data",
        "downloadable": True,
        "num_classes": 100,
        "url": "torchvision.datasets.CIFAR100 (auto-downloaded when download=True)",
    },
    "svhn": {
        "subdir": "svhn-data",
        "downloadable": True,
        "num_classes": 10,
        "url": "torchvision.datasets.SVHN (auto-downloaded when download=True)",
    },
    "imagenet_resize": {
        "subdir": "Imagenet_resize",
        "downloadable": False,
        "num_classes": None,
        "url": "https://www.dropbox.com/s/kp3my3412u5k9rl/Imagenet_resize.tar.gz",
    },
    "lsun_resize": {
        "subdir": "LSUN_resize",
        "downloadable": False,
        "num_classes": None,
        "url": "https://www.dropbox.com/s/moqh2wh8696c3yl/LSUN_resize.tar.gz",
    },
    "malaria": {
        "subdir": "malaria",
        "downloadable": False,
        "num_classes": 2,
        "expected_splits": ("train", "val"),
        "url": "Custom ImageFolder dataset with train/val/test class subdirectories",
    },
    "malaria2": {
        "subdir": "malaria2",
        "downloadable": False,
        "num_classes": 2,
        "expected_splits": ("train", "val"),
        "url": "Custom ImageFolder dataset with train/val/test class subdirectories",
    },
}

PRETRAINED_URLS: Dict[str, str] = {
    "cifar10": "https://www.dropbox.com/s/ynidbn7n7ccadog/resnet_cifar10.pth?dl=0",
    "cifar100": "https://www.dropbox.com/s/yzfzf4bwqe4du6w/resnet_cifar100.pth?dl=0",
    "svhn": "https://www.dropbox.com/s/uvgpgy9pu7s9ps2/resnet_svhn.pth?dl=0",
}


def set_seed(seed: int = 0, deterministic: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch backends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    mps_backend = getattr(torch.backends, "mps", None)
    if (
        mps_backend is not None
        and mps_backend.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
    ):
        torch.mps.manual_seed(seed)

    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(gpu: Optional[int] = None, prefer_mps: bool = True) -> torch.device:
    """Select the active compute device with CUDA -> MPS -> CPU priority.

    Passing a negative `gpu` index (e.g. `gpu=-1`) explicitly forces CPU execution.
    """
    if gpu is not None and gpu < 0:
        return torch.device("cpu")

    if torch.cuda.is_available():
        device_idx = 0 if gpu is None else int(gpu)
        device_count = torch.cuda.device_count()
        if device_idx >= device_count:
            raise ValueError(
                f"Requested CUDA device index {device_idx}, but only {device_count} "
                f"CUDA device(s) are available."
            )
        torch.cuda.set_device(device_idx)
        return torch.device(f"cuda:{device_idx}")

    mps_backend = getattr(torch.backends, "mps", None)
    if prefer_mps and mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def get_model_device(model: torch.nn.Module) -> torch.device:
    """Infer the device where `model` parameters or buffers live, defaulting to CPU."""
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def get_num_classes(dataset_name: str) -> int:
    """Return the class count for supported in-distribution datasets."""
    key = dataset_name.lower()
    mapping = {
        "cifar10": 10,
        "svhn": 10,
        "cifar100": 100,
        "malaria": 2,
        "malaria2": 2,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Expected one of: {', '.join(sorted(mapping))}."
        )
    return mapping[key]


def get_default_num_workers(requested: Optional[int] = None) -> int:
    """Choose a safe DataLoader worker count for the host OS."""
    if requested is not None:
        return int(requested)
    return 0 if sys.platform == "darwin" else 2


def safe_torch_load(
    path: str,
    map_location: Any = None,
    weights_only: bool = True,
) -> Any:
    """Load a PyTorch checkpoint or tensor file with path checking and version-safe kwargs."""
    expanded = os.path.expanduser(path)
    if not os.path.isfile(expanded):
        raise FileNotFoundError(
            f"PyTorch artifact not found at '{expanded}'. "
            "Verify the path or generate/download the required file first."
        )

    load_kwargs: Dict[str, Any] = {}
    if map_location is not None:
        load_kwargs["map_location"] = map_location

    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        load_kwargs["weights_only"] = weights_only

    return torch.load(expanded, **load_kwargs)


def _dir_has_entries(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    with os.scandir(path) as entries:
        return any(not entry.name.startswith(".") for entry in entries)


def check_dataset_path(
    data_type: str,
    data_root: str = "./data",
    auto_download: bool = True,
    splits: Optional[Sequence[str]] = None,
) -> str:
    """Validate dataset directory availability and provide clear download/layout guidance."""
    key = data_type.lower()
    if key not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{data_type}'. Supported datasets: "
            f"{', '.join(sorted(DATASET_REGISTRY))}."
        )

    info = DATASET_REGISTRY[key]
    expanded_root = os.path.expanduser(data_root)
    target_dir = os.path.join(expanded_root, info["subdir"])

    if info["downloadable"]:
        if auto_download:
            os.makedirs(target_dir, exist_ok=True)
            return target_dir
        if not _dir_has_entries(target_dir):
            raise FileNotFoundError(
                f"Dataset '{data_type}' was not found or is empty at '{target_dir}'. "
                f"Either pass auto_download=True (download=True) or place the dataset under '{target_dir}'."
            )
        return target_dir

    if not _dir_has_entries(target_dir):
        raise FileNotFoundError(
            f"Manual dataset '{data_type}' is missing or empty at '{target_dir}'.\n"
            f"Please download/prepare it from: {info['url']}\n"
            f"and extract its contents into: '{target_dir}'."
        )

    expected_splits = splits if splits is not None else info.get("expected_splits", ())
    missing_splits = [
        split for split in expected_splits if not _dir_has_entries(os.path.join(target_dir, split))
    ]
    if missing_splits:
        raise FileNotFoundError(
            f"Dataset '{data_type}' at '{target_dir}' is missing required non-empty split "
            f"folder(s): {', '.join(missing_splits)}.\n"
            f"Expected ImageFolder layout under '{target_dir}/<split>/<class_name>/...'."
        )

    return target_dir


def check_pretrained_path(net_path: str, model_name: str, dataset_name: str) -> str:
    """Verify that a pretrained model checkpoint exists and provide download guidance if not."""
    expanded = os.path.expanduser(net_path)
    if os.path.isfile(expanded):
        return expanded

    hint_url = PRETRAINED_URLS.get(dataset_name.lower())
    url_msg = f"\nReference weights URL ({dataset_name}): {hint_url}" if hint_url else ""
    raise FileNotFoundError(
        f"Pre-trained weights for model='{model_name}', dataset='{dataset_name}' not found at '{expanded}'.\n"
        f"Place the checkpoint at '{expanded}' (typically under './pre_trained/{model_name}_{dataset_name}.pth')."
        f"{url_msg}"
    )


def build_logistic_regression_cv(**overrides: Any):
    """Construct `LogisticRegressionCV` with warning-free defaults across scikit-learn versions."""
    from sklearn.linear_model import LogisticRegressionCV

    sig_params = inspect.signature(LogisticRegressionCV.__init__).parameters
    kwargs: Dict[str, Any] = {
        "cv": 5,
        "max_iter": 1000,
        "n_jobs": None,
    }
    if "l1_ratios" in sig_params:
        kwargs["l1_ratios"] = (0.0,)
    if "scoring" in sig_params:
        kwargs["scoring"] = "accuracy"
    if "use_legacy_attributes" in sig_params:
        kwargs["use_legacy_attributes"] = False

    kwargs.update(overrides)
    return LogisticRegressionCV(**kwargs)
