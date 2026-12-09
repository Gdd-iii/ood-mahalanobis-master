"""Wrapper and factory utilities for adversarial OOD training."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_modern import safe_torch_load
from .densenet import DenseNet3
from .resnet import ResNet34


SUPPORTED_OOD_MODES = ("k_plus_1", "max_entropy")


def _infer_feature_dim(backbone: nn.Module) -> int:
    if hasattr(backbone, "feature_dim"):
        return int(backbone.feature_dim)
    if hasattr(backbone, "linear") and isinstance(backbone.linear, nn.Linear):
        return int(backbone.linear.in_features)
    if hasattr(backbone, "fc") and isinstance(backbone.fc, nn.Linear):
        return int(backbone.fc.in_features)
    raise ValueError(
        "Unable to infer penultimate feature dimension from backbone. "
        "Expected attribute `feature_dim`, `linear`, or `fc`."
    )


class OODClassifierWrapper(nn.Module):
    """Wraps a K-class backbone to support `(K+1)` OOD class or `max_entropy` training.

    Keeping the original K-class backbone untouched ensures pre-trained K-class
    checkpoints can be loaded directly with `strict=True`.
    """

    def __init__(self, backbone: nn.Module, num_classes: int, mode: str = "k_plus_1"):
        super().__init__()
        if mode not in SUPPORTED_OOD_MODES:
            raise ValueError(
                f"Unsupported OOD mode '{mode}'. Expected one of: {', '.join(SUPPORTED_OOD_MODES)}."
            )
        self.backbone = backbone
        self.num_classes = int(num_classes)
        self.mode = mode
        self.feature_dim = _infer_feature_dim(backbone)

        if self.mode == "k_plus_1":
            self.ood_head: Optional[nn.Linear] = nn.Linear(self.feature_dim, 1)
        else:
            self.ood_head = None

    @property
    def out_features(self) -> int:
        return self.num_classes + 1 if self.mode == "k_plus_1" else self.num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "max_entropy":
            return self.backbone(x)
        logits, _ = self.penultimate_forward(x)
        return logits

    def penultimate_forward(self, x: torch.Tensor):
        if hasattr(self.backbone, "penultimate_forward"):
            id_logits, penultimate = self.backbone.penultimate_forward(x)
        elif hasattr(self.backbone, "feature_list"):
            id_logits, out_list = self.backbone.feature_list(x)
            penultimate = out_list[-1]
        else:
            raise AttributeError("Backbone must implement `penultimate_forward` or `feature_list`.")

        if self.ood_head is None:
            return id_logits, penultimate

        pooled = F.adaptive_avg_pool2d(penultimate, (1, 1)).flatten(1)
        ood_logit = self.ood_head(pooled)
        return torch.cat([id_logits, ood_logit], dim=1), penultimate

    def feature_list(self, x: torch.Tensor):
        id_logits, out_list = self.backbone.feature_list(x)
        if self.ood_head is None:
            return id_logits, out_list

        pooled = F.adaptive_avg_pool2d(out_list[-1], (1, 1)).flatten(1)
        ood_logit = self.ood_head(pooled)
        return torch.cat([id_logits, ood_logit], dim=1), out_list

    def intermediate_forward(self, x: torch.Tensor, layer_index: int):
        return self.backbone.intermediate_forward(x, layer_index)

    def load_pretrained_backbone(
        self,
        checkpoint_or_path: Any,
        map_location: Any = None,
        strict: bool = True,
    ):
        """Load a pre-trained K-class backbone checkpoint without key conflicts."""
        if isinstance(checkpoint_or_path, (str, os.PathLike)):
            state = safe_torch_load(
                os.fspath(checkpoint_or_path),
                map_location=map_location,
                weights_only=True,
            )
        elif isinstance(checkpoint_or_path, Mapping):
            state = checkpoint_or_path
        else:
            raise TypeError(
                f"Expected checkpoint path or state_dict mapping, got {type(checkpoint_or_path).__name__}."
            )

        if isinstance(state, Mapping):
            if "backbone_state_dict" in state:
                state = state["backbone_state_dict"]
            elif "model_state_dict" in state and "state_dict" not in state:
                # Extract backbone.* weights when loading from an OODClassifierWrapper checkpoint.
                prefix = "backbone."
                extracted = {
                    k[len(prefix):]: v for k, v in state["model_state_dict"].items() if k.startswith(prefix)
                }
                state = extracted if extracted else state["model_state_dict"]
            elif "state_dict" in state:
                state = state["state_dict"]

        backbone_keys = set(self.backbone.state_dict().keys())
        if state and all(k.startswith("module.") for k in state) and not any(
            k.startswith("module.") for k in backbone_keys
        ):
            state = {k[len("module."):]: v for k, v in state.items()}

        return self.backbone.load_state_dict(state, strict=strict)

    def compute_id_loss(self, logits_in: torch.Tensor, targets_in: torch.Tensor) -> torch.Tensor:
        """Standard cross-entropy loss on in-distribution samples."""
        return F.cross_entropy(logits_in, targets_in)

    def compute_ood_loss(self, logits_adv: torch.Tensor) -> torch.Tensor:
        """OOD objective on generated adversarial boundary samples."""
        if self.mode == "k_plus_1":
            ood_targets = torch.full(
                (logits_adv.size(0),),
                self.num_classes,
                dtype=torch.long,
                device=logits_adv.device,
            )
            return F.cross_entropy(logits_adv, ood_targets)

        log_probs = F.log_softmax(logits_adv, dim=1)
        uniform = torch.full_like(log_probs, 1.0 / float(self.num_classes))
        return F.kl_div(log_probs, uniform, reduction="batchmean")

    def compute_ood_metrics(self, logits_adv: torch.Tensor) -> Dict[str, float]:
        """Compute adversarial OOD detection rate, mean OOD confidence, and normalized entropy."""
        with torch.no_grad():
            probs = F.softmax(logits_adv, dim=1)
            log_probs = F.log_softmax(logits_adv, dim=1)
            entropy = -(probs * log_probs).sum(dim=1)
            norm_entropy = (entropy / math.log(max(logits_adv.size(1), 2))).mean().item()

            if self.mode == "k_plus_1":
                ood_confidence = probs[:, self.num_classes].mean().item()
                ood_detect_rate = (logits_adv.argmax(dim=1) == self.num_classes).float().mean().item()
            else:
                max_prob = probs.max(dim=1).values
                ood_confidence = (1.0 - max_prob).mean().item()
                per_sample_norm_ent = entropy / math.log(max(self.num_classes, 2))
                ood_detect_rate = (per_sample_norm_ent > 0.5).float().mean().item()

        return {
            "ood_confidence": ood_confidence,
            "ood_detect_rate": ood_detect_rate,
            "norm_entropy": norm_entropy,
        }


def build_ood_model(
    net_type: str,
    num_classes: int,
    mode: str = "k_plus_1",
    pretrained_path: Optional[str] = None,
    map_location: Any = None,
) -> OODClassifierWrapper:
    """Build ResNet-34 or DenseNet-100 wrapped for adversarial OOD training."""
    key = net_type.lower()
    if key in ("resnet", "resnet34"):
        backbone: nn.Module = ResNet34(num_c=num_classes)
    elif key in ("densenet", "densenet100", "densenet3"):
        backbone = DenseNet3(100, num_classes)
    else:
        raise ValueError(
            f"Unsupported net_type '{net_type}'. Expected 'resnet' (ResNet-34) or 'densenet' (DenseNet-100)."
        )

    wrapper = OODClassifierWrapper(backbone=backbone, num_classes=num_classes, mode=mode)
    if pretrained_path is not None:
        wrapper.load_pretrained_backbone(pretrained_path, map_location=map_location, strict=True)
    return wrapper
