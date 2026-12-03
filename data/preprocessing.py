"""Small preprocessing helpers for RGB-D inputs."""

from __future__ import annotations

import numpy as np


def sanitize_depth(depth: np.ndarray) -> np.ndarray:
    """Replace invalid or negative depth measurements with zero."""
    if depth.ndim != 2:
        raise ValueError(f"Depth maps must be single-channel arrays; got shape {depth.shape}.")
    clean = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(clean, 0.0)
