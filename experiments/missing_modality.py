"""Availability masks for controlled missing-modality evaluation."""

import torch
from torch import Tensor


def availability_for(
    batch_size: int, modalities: list[str], device: torch.device
) -> Tensor:
    """Create a batch of RGB/depth availability flags."""
    unknown = set(modalities) - {"rgb", "depth"}
    if unknown:
        raise ValueError(f"Unknown modalities: {sorted(unknown)}")
    if not modalities:
        raise ValueError("At least one modality must be available.")
    return torch.tensor(
        ["rgb" in modalities, "depth" in modalities],
        device=device,
        dtype=torch.bool,
    ).expand(batch_size, 2)
