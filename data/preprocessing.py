"""Image and depth preprocessing shared by dataset and prediction code."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor


def load_rgb(path: str | Path, size: tuple[int, int], mean: list[float], std: list[float]) -> Tensor:
    """Load, resize, and normalize an RGB image to a CHW float tensor."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype)[:, None, None]
    std_tensor = torch.tensor(std, dtype=tensor.dtype)[:, None, None]
    return (tensor - mean_tensor) / std_tensor


def load_depth(
    path: str | Path,
    size: tuple[int, int],
    depth_scale: float,
    depth_max_m: float,
) -> Tensor:
    """Load a single-channel depth map, zero invalid values, and scale to [0, 1]."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            array = np.asarray(image).copy()
    if array.ndim == 3:
        if array.shape[-1] != 1:
            raise ValueError(f"Depth map must be single-channel: {path}")
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Depth map must be two-dimensional: {path}")
    depth = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())[None, None]
    depth = F.interpolate(depth, size=size, mode="nearest")[0]
    depth = depth * depth_scale
    valid = torch.isfinite(depth) & (depth > 0) & (depth <= depth_max_m)
    return torch.where(valid, depth / depth_max_m, torch.zeros_like(depth))


def load_label(path: str | Path, size: tuple[int, int]) -> Tensor:
    """Load an integer class-index mask using nearest-neighbour interpolation."""
    with Image.open(path) as image:
        array = np.asarray(image).copy()
    if array.ndim != 2:
        raise ValueError(f"Segmentation label must be a single-channel class-index image: {path}")
    label = torch.from_numpy(array.astype(np.int64, copy=False))[None, None].float()
    label = F.interpolate(label, size=size, mode="nearest")
    return label[0, 0].long()
