"""Model shape and availability tests (defined for future execution)."""

import pytest
import torch

from models.segmentation_model import SegmentationModel


def test_rgbd_model_outputs_full_resolution_logits() -> None:
    model = SegmentationModel(num_classes=4, width=4)
    outputs = model(torch.randn(2, 3, 64, 80), torch.randn(2, 1, 64, 80))

    assert outputs["logits"].shape == (2, 4, 64, 80)


def test_model_rejects_both_modalities_missing() -> None:
    model = SegmentationModel(num_classes=4, width=4)

    with pytest.raises(ValueError, match="At least one modality tensor"):
        model(None, None)


def test_missing_depth_is_masked_for_each_batch_item() -> None:
    model = SegmentationModel(num_classes=4, width=4)
    rgb = torch.randn(2, 3, 64, 80)
    depth = torch.full((2, 1, 64, 80), float("nan"))

    outputs = model(rgb, depth, depth_available=False)

    assert torch.isfinite(outputs["logits"]).all()
    assert outputs["logits"].shape == (2, 4, 64, 80)
