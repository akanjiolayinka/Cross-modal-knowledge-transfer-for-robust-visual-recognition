"""Compute device selection."""

from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Resolve auto, cpu, or an available explicit PyTorch device."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(preference)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {preference}")
    return device
