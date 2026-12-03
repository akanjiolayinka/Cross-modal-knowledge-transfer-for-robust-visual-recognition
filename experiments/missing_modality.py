"""Helpers for explicit RGB/depth missing-modality conditions."""

from __future__ import annotations

import torch


def availability_masks(
    batch_size: int, device: torch.device, condition: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create batch-wide RGB/depth availability masks for a named condition."""
    conditions = {
        "complete": (True, True),
        "missing_rgb": (False, True),
        "missing_depth": (True, False),
    }
    if condition not in conditions:
        raise ValueError(f"Unsupported missing-modality condition: {condition!r}.")
    rgb, depth = conditions[condition]
    return (
        torch.full((batch_size,), rgb, dtype=torch.bool, device=device),
        torch.full((batch_size,), depth, dtype=torch.bool, device=device),
    )


def modality_dropout_masks(
    batch_size: int, device: torch.device, probability: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample per-example masks, ensuring at least one modality remains available."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1]; got {probability}.")
    rgb = torch.rand(batch_size, device=device) >= probability
    depth = torch.rand(batch_size, device=device) >= probability
    both_missing = ~(rgb | depth)
    restore_rgb = torch.rand(batch_size, device=device) < 0.5
    rgb = rgb | (both_missing & restore_rgb)
    depth = depth | (both_missing & ~restore_rgb)
    return rgb, depth
