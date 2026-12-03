"""Confusion-matrix-based semantic segmentation metrics."""

from __future__ import annotations

import math

import torch


class SegmentationMetrics:
    """Accumulate a confusion matrix and derive standard segmentation metrics."""

    def __init__(self, num_classes: int, ignore_index: int | None = 255) -> None:
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive; got {num_classes}.")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate valid labels, ignoring configured IDs and rejecting other invalid IDs."""
        if predictions.ndim == targets.ndim + 1:
            predictions = predictions.argmax(dim=1)
        if predictions.shape != targets.shape:
            raise ValueError(
                f"Prediction and target shapes must match; got "
                f"{tuple(predictions.shape)} and {tuple(targets.shape)}."
            )
        prediction = predictions.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        target = targets.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        valid = torch.ones_like(target, dtype=torch.bool)
        if self.ignore_index is not None:
            valid &= target != self.ignore_index
        invalid_targets = valid & ((target < 0) | (target >= self.num_classes))
        if torch.any(invalid_targets):
            raise ValueError("Targets contain class indices outside the configured class range.")
        valid &= (target >= 0) & (target < self.num_classes)
        invalid_predictions = valid & ((prediction < 0) | (prediction >= self.num_classes))
        if torch.any(invalid_predictions):
            raise ValueError(
                "Predictions contain class indices outside the configured class range."
            )
        encoded = target[valid] * self.num_classes + prediction[valid]
        self.confusion_matrix += torch.bincount(
            encoded, minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def per_class_iou(self) -> torch.Tensor:
        """Return IoU per class; classes absent from both target and prediction are NaN."""
        matrix = self.confusion_matrix.to(torch.float64)
        intersection = matrix.diag()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        iou = torch.full((self.num_classes,), torch.nan, dtype=torch.float64)
        present = union > 0
        iou[present] = intersection[present] / union[present]
        return iou

    def mean_iou(self) -> float:
        """Average IoU over classes present in either target or prediction."""
        values = self.per_class_iou()
        present = ~torch.isnan(values)
        if not torch.any(present):
            raise ValueError("Cannot compute mean IoU because no valid labels were accumulated.")
        return float(values[present].mean())

    def pixel_accuracy(self) -> float:
        """Return pixel accuracy over valid, non-ignored target pixels."""
        total = int(self.confusion_matrix.sum())
        if total == 0:
            raise ValueError(
                "Cannot compute pixel accuracy because no valid labels were accumulated."
            )
        return float(self.confusion_matrix.diag().sum() / total)

    def compute(self) -> dict[str, object]:
        """Return mIoU, pixel accuracy, class IoUs, and a copy of the confusion matrix."""
        class_iou = self.per_class_iou().tolist()
        return {
            "mean_iou": self.mean_iou(),
            "pixel_accuracy": self.pixel_accuracy(),
            "per_class_iou": [
                value if not math.isnan(value) else None for value in class_iou
            ],
            "confusion_matrix": self.confusion_matrix.tolist(),
        }

    def reset(self) -> None:
        """Clear accumulated counts."""
        self.confusion_matrix.zero_()
