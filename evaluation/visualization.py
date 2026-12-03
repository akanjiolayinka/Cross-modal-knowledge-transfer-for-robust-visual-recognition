"""Utilities for saving segmentation predictions as indexed PNG images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt


def save_prediction(prediction: torch.Tensor, path: str | Path, num_classes: int) -> None:
    """Save a 2-D class-index prediction as a colorized PNG."""
    values = prediction.detach().to(device="cpu").squeeze().numpy()
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D prediction map; got shape {values.shape}.")
    if num_classes <= 0 or np.any(values < 0) or np.any(values >= num_classes):
        raise ValueError("Prediction contains class indices outside the configured class range.")
    color_map = plt.get_cmap("tab20", num_classes)
    plt.imsave(path, values, cmap=color_map, vmin=0, vmax=max(num_classes - 1, 1), format="png")
