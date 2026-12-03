"""Aligned spatial augmentations for RGB-D segmentation samples."""

import random

from torch import Tensor


def horizontal_flip(
    rgb: Tensor,
    depth: Tensor,
    label: Tensor,
    probability: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Flip aligned tensors together with the requested probability."""
    if not 0 <= probability <= 1:
        raise ValueError("Horizontal flip probability must be between 0 and 1.")
    if random.random() < probability:
        return rgb.flip(-1), depth.flip(-1), label.flip(-1)
    return rgb, depth, label
