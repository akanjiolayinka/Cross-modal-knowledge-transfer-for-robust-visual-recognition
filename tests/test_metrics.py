"""Segmentation metric tests (defined for future execution)."""

import pytest
import torch

from evaluation.metrics import SegmentationMetrics


def test_confusion_metrics_ignore_labels_and_absent_classes() -> None:
    metrics = SegmentationMetrics(num_classes=4, ignore_index=255)
    predictions = torch.tensor([[[0, 1, 2, 1]]])
    targets = torch.tensor([[[0, 1, 1, 255]]])
    metrics.update(predictions, targets)

    assert metrics.pixel_accuracy() == pytest.approx(2 / 3)
    assert metrics.per_class_iou()[0].item() == pytest.approx(1.0)
    assert metrics.per_class_iou()[1].item() == pytest.approx(0.5)
    assert metrics.per_class_iou()[2].item() == pytest.approx(0.0)
    assert torch.isnan(metrics.per_class_iou()[3])


def test_empty_metrics_raise_instead_of_dividing_by_zero() -> None:
    metrics = SegmentationMetrics(num_classes=2)

    with pytest.raises(ValueError, match="no valid labels"):
        metrics.mean_iou()
