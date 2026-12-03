"""Robustness comparison and lightweight resource measurement helpers."""

from __future__ import annotations

import time

import torch
from torch import nn


def performance_degradation(reference_score: float, condition_score: float) -> dict[str, float]:
    """Return absolute and percentage score drop relative to a complete-input baseline."""
    if reference_score == 0:
        raise ValueError("Percentage degradation is undefined when the reference score is zero.")
    absolute = reference_score - condition_score
    percentage = absolute / reference_score * 100.0
    return {"absolute_drop": absolute, "percentage_drop": percentage}


def parameter_count(model: nn.Module) -> int:
    """Count all model parameters."""
    return sum(parameter.numel() for parameter in model.parameters())


def measure_inference_latency(
    model: nn.Module,
    inputs: tuple[torch.Tensor | None, torch.Tensor | None],
    warmup: int = 5,
    iterations: int = 20,
) -> float:
    """Measure mean forward-pass latency in milliseconds on the inputs' device."""
    if iterations <= 0 or warmup < 0:
        raise ValueError("iterations must be positive and warmup must be non-negative.")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(iterations):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - started) * 1000.0 / iterations


def peak_memory_bytes(device: torch.device) -> int | None:
    """Return CUDA peak allocated memory, or None when using a non-CUDA device."""
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))
