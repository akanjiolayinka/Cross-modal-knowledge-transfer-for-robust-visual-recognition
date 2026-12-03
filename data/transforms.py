"""Spatially aligned transforms for RGB, depth, and segmentation labels."""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image, ImageOps

from data.preprocessing import sanitize_depth


class SegmentationTransform:
    """Resize and normalize an aligned RGB-D segmentation sample."""

    def __init__(
        self,
        image_size: tuple[int, int],
        training: bool = False,
        rgb_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        rgb_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        if len(image_size) != 2 or min(image_size) <= 0:
            raise ValueError(f"image_size must contain two positive dimensions; got {image_size}.")
        self.image_size = image_size
        self.training = training
        self.rgb_mean = torch.tensor(rgb_mean, dtype=torch.float32).view(3, 1, 1)
        self.rgb_std = torch.tensor(rgb_std, dtype=torch.float32).view(3, 1, 1)

    def __call__(
        self, rgb: Image.Image, depth: Image.Image, label: Image.Image
    ) -> dict[str, torch.Tensor]:
        rgb = rgb.convert("RGB")
        depth = depth.convert("F")
        if label.mode not in {"P", "L", "I", "I;16", "I;16B", "I;16L"}:
            raise ValueError(
                "Segmentation labels must be single-channel class-index masks; "
                f"received Pillow mode {label.mode!r}."
            )
        label = label.copy()
        if rgb.size != depth.size or rgb.size != label.size:
            raise ValueError(
                "RGB, depth, and label dimensions must match before aligned resizing; "
                f"received RGB={rgb.size}, depth={depth.size}, label={label.size}."
            )
        if self.training and random.random() < 0.5:
            rgb, depth, label = (ImageOps.mirror(image) for image in (rgb, depth, label))

        height, width = self.image_size
        size = (width, height)
        rgb = rgb.resize(size, Image.Resampling.BILINEAR)
        depth = depth.resize(size, Image.Resampling.BILINEAR)
        label = label.resize(size, Image.Resampling.NEAREST)

        rgb_array = np.asarray(rgb, dtype=np.float32).copy()
        rgb_tensor = torch.from_numpy(rgb_array).permute(2, 0, 1).div_(255.0)
        depth_array = sanitize_depth(np.asarray(depth, dtype=np.float32))
        label_array = np.asarray(label, dtype=np.int64).copy()
        rgb_tensor = (rgb_tensor - self.rgb_mean) / self.rgb_std
        return {
            "rgb": rgb_tensor,
            "depth": torch.from_numpy(depth_array).unsqueeze(0),
            "label": torch.from_numpy(label_array),
        }
