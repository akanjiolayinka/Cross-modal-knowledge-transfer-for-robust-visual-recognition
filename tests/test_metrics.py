import unittest

import torch

from evaluation.metrics import SegmentationMetrics


class SegmentationMetricsTest(unittest.TestCase):
    def test_confusion_iou_accuracy_and_ignored_labels(self) -> None:
        metrics = SegmentationMetrics(num_classes=2, ignore_index=255)
        prediction = torch.tensor([[[0, 1], [1, 0]]])
        target = torch.tensor([[[0, 1], [0, 255]]])
        metrics.update(prediction, target)
        result = metrics.compute()
        self.assertAlmostEqual(result["pixel_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["mean_iou"], (0.5 + 0.5) / 2)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 1]])

    def test_absent_class_is_excluded_from_mean_iou(self) -> None:
        metrics = SegmentationMetrics(num_classes=3)
        metrics.update(torch.tensor([[0, 0]]), torch.tensor([[0, 0]]))
        result = metrics.compute()
        self.assertEqual(result["mean_iou"], 1.0)
        self.assertIsNone(result["per_class_iou"][1])
