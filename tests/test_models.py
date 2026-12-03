import unittest

import torch

from models.segmentation_model import RGBDSegmentationModel


class SegmentationModelTest(unittest.TestCase):
    def test_logits_match_input_resolution_for_each_modality_mode(self) -> None:
        model = RGBDSegmentationModel(num_classes=5, base_channels=32)
        rgb = torch.randn(2, 3, 64, 80)
        depth = torch.rand(2, 1, 64, 80)
        for rgb_input, depth_input in ((rgb, depth), (rgb, None), (None, depth)):
            logits = model(rgb_input, depth_input)
            self.assertEqual(tuple(logits.shape), (2, 5, 64, 80))

    def test_rejects_batch_rows_with_no_available_modality(self) -> None:
        model = RGBDSegmentationModel(num_classes=2, base_channels=32)
        rgb = torch.randn(2, 3, 32, 32)
        with self.assertRaisesRegex(ValueError, "At least one modality"):
            model(rgb, None, modality_mask=torch.tensor([[True, False], [False, False]]))
