"""Tensor-native RGB and depth corruption operations for controlled evaluation."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def corrupt_depth(depth: torch.Tensor, kind: str, severity: float) -> torch.Tensor:
    """Apply Gaussian noise, missing pixels, dropout, or partial depth corruption."""
    _validate_severity(severity)
    if severity == 0.0:
        return depth
    if kind == "gaussian_noise":
        valid = torch.isfinite(depth) & (depth > 0)
        noisy = (depth + torch.randn_like(depth) * severity).clamp_min(0)
        return torch.where(valid, noisy, torch.zeros_like(depth))
    if kind == "missing_pixels":
        mask = torch.rand_like(depth) >= severity
        return depth * mask
    if kind == "dropout":
        keep = (torch.rand((depth.shape[0], 1, 1, 1), device=depth.device) >= severity)
        return depth * keep
    if kind == "partial":
        result = depth.clone()
        height = max(1, int(depth.shape[-2] * severity))
        width = max(1, int(depth.shape[-1] * severity))
        result[..., :height, :width] = 0
        return result
    raise ValueError(f"Unsupported depth corruption: {kind!r}.")


def corrupt_rgb(rgb: torch.Tensor, kind: str, severity: float) -> torch.Tensor:
    """Apply additive Gaussian noise or local-average blur to normalized RGB tensors."""
    _validate_severity(severity)
    if severity == 0.0:
        return rgb
    if kind == "gaussian_noise":
        return rgb + torch.randn_like(rgb) * severity
    if kind == "blur":
        kernel = max(3, int(severity * 20) | 1)
        return F.avg_pool2d(rgb, kernel_size=kernel, stride=1, padding=kernel // 2)
    if kind == "motion_blur":
        kernel = max(3, int(severity * 20) | 1)
        weights = rgb.new_zeros((3, 1, kernel, kernel))
        weights[:, :, kernel // 2, :] = 1.0 / kernel
        return F.conv2d(rgb, weights, padding=kernel // 2, groups=3)
    raise ValueError(f"Unsupported RGB corruption: {kind!r}.")


def _validate_severity(severity: float) -> None:
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1]; got {severity}.")
