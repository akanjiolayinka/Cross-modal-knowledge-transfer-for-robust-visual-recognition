"""Semantic segmentation loss."""

import torch.nn as nn
from torch import Tensor


class SegmentationLoss(nn.Module):
    """Cross-entropy loss for integer class-index segmentation masks."""

    def __init__(self, ignore_index: int = 255, class_weights: Tensor | None = None) -> None:
        super().__init__()
        self.loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            weight=class_weights,
        )

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("Expected logits (N,C,H,W) and target (N,H,W).")
        if logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
            raise ValueError("Logits and target batch/spatial dimensions must match.")
        target = target.long()
        if not (target != self.loss.ignore_index).any():
            return logits.sum() * 0.0
        return self.loss(logits, target)
