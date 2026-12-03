"""Confusion-matrix-based semantic segmentation metrics."""

import torch
from torch import Tensor


class SegmentationMetrics:
    """Accumulate a confusion matrix and derive pixel accuracy and IoU metrics."""

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, prediction: Tensor, target: Tensor) -> None:
        if prediction.ndim == 4:
            prediction = prediction.argmax(dim=1)
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target must have matching shapes.")
        prediction = prediction.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        target = target.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        valid = target != self.ignore_index
        valid &= (target >= 0) & (target < self.num_classes)
        valid &= (prediction >= 0) & (prediction < self.num_classes)
        encoded = target[valid] * self.num_classes + prediction[valid]
        counts = torch.bincount(
            encoded, minlength=self.num_classes * self.num_classes
        ).reshape(self.num_classes, self.num_classes)
        self.confusion += counts

    def compute(self) -> dict[str, float | list[float | None] | list[list[int]]]:
        matrix = self.confusion.to(torch.float64)
        true_positive = matrix.diag()
        target_count = matrix.sum(dim=1)
        predicted_count = matrix.sum(dim=0)
        union = target_count + predicted_count - true_positive
        per_class = torch.full((self.num_classes,), float("nan"), dtype=torch.float64)
        present = union > 0
        per_class[present] = true_positive[present] / union[present]
        total = matrix.sum()
        pixel_accuracy = float(true_positive.sum() / total) if total else 0.0
        mean_iou = float(per_class[present].mean()) if present.any() else 0.0
        per_class_values = [
            float(per_class[index]) if present[index] else None
            for index in range(self.num_classes)
        ]
        return {
            "pixel_accuracy": pixel_accuracy,
            "mean_iou": mean_iou,
            "per_class_iou": per_class_values,
            "confusion_matrix": self.confusion.tolist(),
        }

    def reset(self) -> None:
        self.confusion.zero_()
