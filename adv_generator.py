"""Training-time adversarial boundary generators for OOD detection."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Default normalization stats matching `data_loader.TRANSFORM`
DEFAULT_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
DEFAULT_STD: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010)


class BaseAdversarialAttack:
    """Base class for L_inf adversarial boundary attacks in normalized image space.

    Perturbations and `[clip_min, clip_max]` bounds are enforced in unnormalized
    pixel space before re-normalizing for model input. During attack generation,
    the model is temporarily switched to `eval()` to freeze BatchNorm statistics
    and its original mode and `requires_grad` flags are restored afterwards.
    """

    def __init__(
        self,
        model: nn.Module,
        eps: float = 8.0 / 255.0,
        mean: Optional[Sequence[float]] = DEFAULT_MEAN,
        std: Optional[Sequence[float]] = DEFAULT_STD,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        attack_loss: str = "ce",
    ) -> None:
        if eps < 0:
            raise ValueError(f"eps must be non-negative, got {eps}.")
        if attack_loss not in ("ce", "id_ce"):
            raise ValueError(f"Unsupported attack_loss '{attack_loss}'. Expected 'ce' or 'id_ce'.")

        self.model = model
        self.eps = float(eps)
        self.mean = tuple(float(m) for m in mean) if mean is not None else None
        self.std = tuple(float(s) for s in std) if std is not None else None
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.attack_loss = attack_loss

    def _get_norm_tensors(
        self, x: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.mean is None or self.std is None:
            return None, None
        mean_t = torch.tensor(self.mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        std_t = torch.tensor(self.std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        return mean_t, std_t

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Convert normalized inputs back to pixel space."""
        mean_t, std_t = self._get_norm_tensors(x)
        if mean_t is None or std_t is None:
            return x
        return x * std_t + mean_t

    def normalize(self, x_pixel: torch.Tensor) -> torch.Tensor:
        """Convert pixel-space inputs `[clip_min, clip_max]` into normalized space."""
        mean_t, std_t = self._get_norm_tensors(x_pixel)
        if mean_t is None or std_t is None:
            return x_pixel
        return (x_pixel - mean_t) / std_t

    def _compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.attack_loss == "id_ce" and hasattr(self.model, "num_classes"):
            num_id = int(self.model.num_classes)
            return F.cross_entropy(logits[:, :num_id], y)
        return F.cross_entropy(logits, y)

    @contextmanager
    def _freeze_model_for_attack(self):
        was_training = self.model.training
        saved_req_grad = [(param, param.requires_grad) for param in self.model.parameters()]
        try:
            self.model.eval()
            for param, _ in saved_req_grad:
                param.requires_grad_(False)
            yield
        finally:
            for param, req_grad in saved_req_grad:
                param.requires_grad_(req_grad)
            self.model.train(was_training)

    def generate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.generate(x, y)


class FGSMAttack(BaseAdversarialAttack):
    """Single-step L_inf Fast Gradient Sign Method boundary generator."""

    def __init__(
        self,
        model: nn.Module,
        eps: float = 8.0 / 255.0,
        mean: Optional[Sequence[float]] = DEFAULT_MEAN,
        std: Optional[Sequence[float]] = DEFAULT_STD,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        attack_loss: str = "ce",
    ) -> None:
        super().__init__(
            model=model,
            eps=eps,
            mean=mean,
            std=std,
            clip_min=clip_min,
            clip_max=clip_max,
            attack_loss=attack_loss,
        )

    def generate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.eps == 0.0:
            return x.detach().clone()

        x_orig_pixel = torch.clamp(self.denormalize(x.detach()), min=self.clip_min, max=self.clip_max)

        with self._freeze_model_for_attack():
            with torch.enable_grad():
                x_adv_pixel = x_orig_pixel.detach().clone().requires_grad_(True)
                logits = self.model(self.normalize(x_adv_pixel))
                loss = self._compute_loss(logits, y)
                grad = torch.autograd.grad(loss, x_adv_pixel, only_inputs=True)[0]

            with torch.no_grad():
                x_adv_pixel = torch.clamp(
                    x_orig_pixel + self.eps * grad.sign(),
                    min=self.clip_min,
                    max=self.clip_max,
                )

        return self.normalize(x_adv_pixel).detach()


class PGDAttack(BaseAdversarialAttack):
    """Multi-step L_inf Projected Gradient Descent boundary generator."""

    def __init__(
        self,
        model: nn.Module,
        eps: float = 8.0 / 255.0,
        step_size: Optional[float] = None,
        num_steps: int = 7,
        random_start: bool = True,
        mean: Optional[Sequence[float]] = DEFAULT_MEAN,
        std: Optional[Sequence[float]] = DEFAULT_STD,
        clip_min: float = 0.0,
        clip_max: float = 1.0,
        attack_loss: str = "ce",
    ) -> None:
        super().__init__(
            model=model,
            eps=eps,
            mean=mean,
            std=std,
            clip_min=clip_min,
            clip_max=clip_max,
            attack_loss=attack_loss,
        )
        if num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {num_steps}.")
        self.num_steps = int(num_steps)
        self.step_size = float(eps / 4.0) if step_size is None else float(step_size)
        self.random_start = bool(random_start)

    def generate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.eps == 0.0 or self.num_steps == 0:
            return x.detach().clone()

        x_orig_pixel = torch.clamp(self.denormalize(x.detach()), min=self.clip_min, max=self.clip_max)

        with self._freeze_model_for_attack():
            if self.random_start:
                noise = torch.empty_like(x_orig_pixel).uniform_(-self.eps, self.eps)
                x_adv_pixel = torch.clamp(x_orig_pixel + noise, min=self.clip_min, max=self.clip_max)
            else:
                x_adv_pixel = x_orig_pixel.clone()

            for _ in range(self.num_steps):
                with torch.enable_grad():
                    x_adv_in = x_adv_pixel.detach().requires_grad_(True)
                    logits = self.model(self.normalize(x_adv_in))
                    loss = self._compute_loss(logits, y)
                    grad = torch.autograd.grad(loss, x_adv_in, only_inputs=True)[0]

                with torch.no_grad():
                    x_adv_pixel = x_adv_in.detach() + self.step_size * grad.sign()
                    x_adv_pixel = torch.max(
                        torch.min(x_adv_pixel, x_orig_pixel + self.eps),
                        x_orig_pixel - self.eps,
                    )
                    x_adv_pixel = torch.clamp(x_adv_pixel, min=self.clip_min, max=self.clip_max)

        return self.normalize(x_adv_pixel).detach()


def build_attack(
    attack_type: str,
    model: nn.Module,
    eps: float = 8.0 / 255.0,
    step_size: Optional[float] = None,
    num_steps: int = 7,
    random_start: bool = True,
    mean: Optional[Sequence[float]] = DEFAULT_MEAN,
    std: Optional[Sequence[float]] = DEFAULT_STD,
    attack_loss: str = "ce",
) -> BaseAdversarialAttack:
    """Instantiate an adversarial boundary generator by name ('fgsm' or 'pgd')."""
    key = attack_type.lower()
    if key == "fgsm":
        return FGSMAttack(
            model=model,
            eps=eps,
            mean=mean,
            std=std,
            attack_loss=attack_loss,
        )
    if key == "pgd":
        return PGDAttack(
            model=model,
            eps=eps,
            step_size=step_size,
            num_steps=num_steps,
            random_start=random_start,
            mean=mean,
            std=std,
            attack_loss=attack_loss,
        )
    raise ValueError(f"Unsupported attack_type '{attack_type}'. Expected 'fgsm' or 'pgd'.")
