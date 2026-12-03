"""Manifest-based NYU Depth V2 and SUN RGB-D dataset adapters."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.preprocessing import sanitize_depth
from data.transforms import SegmentationTransform


class RGBDSegmentationDataset(Dataset[dict[str, torch.Tensor]]):
    """Read paired RGB, depth, and label paths from a CSV manifest."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        transform: Callable[..., dict[str, torch.Tensor]] | None = None,
        depth_scale: float = 1000.0,
    ) -> None:
        self.root = Path(root).expanduser()
        self.manifest = Path(manifest)
        if not self.manifest.is_absolute():
            self.manifest = self.root / self.manifest
        if not self.manifest.is_file():
            raise FileNotFoundError(
                f"Dataset manifest not found: {self.manifest}. Manually prepare the dataset and "
                "set dataset.root and the manifest path in the YAML configuration."
            )
        if depth_scale <= 0:
            raise ValueError(f"depth_scale must be positive; got {depth_scale}.")
        with self.manifest.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"rgb", "depth", "label"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(f"{self.manifest} must have CSV columns: rgb, depth, label.")
            self.samples = list(reader)
        if not self.samples:
            raise ValueError(f"Dataset manifest contains no samples: {self.manifest}.")
        self.transform = transform
        self.depth_scale = depth_scale

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.samples[index]
        paths = {key: self.root / row[key] for key in ("rgb", "depth", "label")}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Manifest sample {index} references missing files: {missing}")
        with Image.open(paths["rgb"]) as image:
            rgb = image.convert("RGB")
        with Image.open(paths["depth"]) as image:
            depth_image = image.copy()
        with Image.open(paths["label"]) as image:
            label = image.copy()

        depth_values = sanitize_depth(np.asarray(depth_image, dtype=np.float32))
        depth_values /= self.depth_scale
        depth = Image.fromarray(depth_values, mode="F")
        if self.transform is not None:
            return self.transform(rgb, depth, label)
        return {
            "rgb": torch.from_numpy(np.asarray(rgb, dtype=np.float32).copy())
            .permute(2, 0, 1)
            .div(255.0),
            "depth": torch.from_numpy(depth_values).unsqueeze(0),
            "label": torch.from_numpy(np.asarray(label, dtype=np.int64).copy()),
        }


class NYUDepthV2Dataset(RGBDSegmentationDataset):
    """NYU Depth V2 adapter using a user-prepared CSV manifest."""


class SUNRGBDDataset(RGBDSegmentationDataset):
    """SUN RGB-D adapter using a user-prepared CSV manifest."""


def build_segmentation_transform(
    image_size: tuple[int, int], training: bool
) -> SegmentationTransform:
    """Create the shared aligned transform used by both supported datasets."""
    return SegmentationTransform(image_size=image_size, training=training)
