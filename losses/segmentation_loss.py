"""Cross-entropy segmentation objective with optional cross-modal distillation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SegmentationLoss(nn.Module):
    """Combine segmentation cross-entropy and optional modality-logit distillation."""

    def __init__(
        self,
        ignore_index: int = 255,
        cross_entropy_weight: float = 1.0,
        distillation_weight: float = 0.0,
        temperature: float = 2.0,
    ) -> None:
        super().__init__()
        if cross_entropy_weight < 0 or distillation_weight < 0:
            raise ValueError("Loss weights must be non-negative.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive; got {temperature}.")
        self.ignore_index = ignore_index
        self.cross_entropy_weight = cross_entropy_weight
        self.distillation_weight = distillation_weight
        self.temperature = temperature

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
        rgb_available: torch.Tensor | None = None,
        depth_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if not torch.any(target != self.ignore_index):
            raise ValueError(
                "Segmentation loss cannot be computed with only ignored target labels."
            )
        segmentation = F.cross_entropy(
            outputs["logits"], target.long(), ignore_index=self.ignore_index
        )
        total = segmentation * self.cross_entropy_weight
        components = {"segmentation": segmentation}
        if self.distillation_weight > 0:
            if rgb_available is None or depth_available is None:
                raise ValueError("Distillation requires RGB and depth availability masks.")
            both_available = rgb_available.bool() & depth_available.bool()
            if torch.any(both_available):
                temperature = self.temperature
                rgb_logits = outputs["rgb_logits"][both_available].detach()
                depth_logits = outputs["depth_logits"][both_available]
                per_pixel_kl = F.kl_div(
                    F.log_softmax(depth_logits / temperature, dim=1),
                    F.softmax(rgb_logits / temperature, dim=1),
                    reduction="none",
                ).sum(dim=1)
                valid_pixels = target[both_available] != self.ignore_index
                if torch.any(valid_pixels):
                    distillation = per_pixel_kl[valid_pixels].mean() * temperature**2
                else:
                    distillation = outputs["logits"].new_zeros(())
            else:
                distillation = outputs["logits"].new_zeros(())
            components["distillation"] = distillation
            total = total + self.distillation_weight * distillation
        components["total"] = total
        return components
