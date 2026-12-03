"""Manifest-based paired RGB-D semantic segmentation dataset."""

import csv
import math
from pathlib import Path
from typing import Any

from torch import Tensor
from torch.utils.data import Dataset

from data.preprocessing import load_depth, load_label, load_rgb
from data.transforms import horizontal_flip


class RGBDSegmentationDataset(Dataset[dict[str, Any]]):
    """Read paired samples from a CSV with rgb, depth, and label columns."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        image_size: tuple[int, int],
        depth_scale: float = 0.001,
        depth_max_m: float = 10.0,
        rgb_mean: list[float] | None = None,
        rgb_std: list[float] | None = None,
        horizontal_flip_probability: float = 0.0,
    ) -> None:
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions.")
        if (
            not math.isfinite(depth_scale)
            or not math.isfinite(depth_max_m)
            or depth_scale <= 0
            or depth_max_m <= 0
        ):
            raise ValueError("depth_scale and depth_max_m must be positive.")
        if not 0 <= horizontal_flip_probability <= 1:
            raise ValueError("Horizontal flip probability must be between 0 and 1.")
        self.root = Path(root)
        manifest_path = Path(manifest)
        if not manifest_path.is_absolute():
            manifest_path = self.root / manifest_path
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Dataset manifest not found: {manifest_path}. "
                "Set dataset.root and the split CSV in your YAML config."
            )
        self.image_size = image_size
        self.depth_scale = depth_scale
        self.depth_max_m = depth_max_m
        self.rgb_mean = [0.485, 0.456, 0.406] if rgb_mean is None else rgb_mean
        self.rgb_std = [0.229, 0.224, 0.225] if rgb_std is None else rgb_std
        if (
            len(self.rgb_mean) != 3
            or len(self.rgb_std) != 3
            or not all(math.isfinite(value) for value in self.rgb_mean + self.rgb_std)
            or min(self.rgb_std) <= 0
        ):
            raise ValueError("RGB mean/std must each have three values and std must be positive.")
        self.horizontal_flip_probability = horizontal_flip_probability
        with manifest_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"rgb", "depth", "label"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(
                    f"{manifest_path} must have CSV columns: rgb, depth, label."
                )
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"Dataset manifest contains no samples: {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_path(self, value: str, column: str, row_number: int) -> Path:
        if not value:
            raise ValueError(f"Empty {column!r} path in dataset manifest row {row_number}.")
        path = Path(value)
        path = path if path.is_absolute() else self.root / path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found (row {row_number}): {path}")
        return path

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        row = self.rows[index]
        row_number = index + 2
        rgb_path = self._sample_path(row["rgb"], "rgb", row_number)
        depth_path = self._sample_path(row["depth"], "depth", row_number)
        label_path = self._sample_path(row["label"], "label", row_number)
        rgb = load_rgb(rgb_path, self.image_size, self.rgb_mean, self.rgb_std)
        depth = load_depth(depth_path, self.image_size, self.depth_scale, self.depth_max_m)
        label = load_label(label_path, self.image_size)
        rgb, depth, label = horizontal_flip(
            rgb, depth, label, self.horizontal_flip_probability
        )
        return {"rgb": rgb, "depth": depth, "label": label}
