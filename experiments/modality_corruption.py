"""Reproducible tensor-level sensor corruption operators."""

import torch
import torch.nn.functional as F
from torch import Tensor


def corrupt(
    rgb: Tensor,
    depth: Tensor,
    kind: str | None,
    severity: float,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply one configured corruption without mutating its input tensors."""
    if kind is None:
        return rgb, depth
    if severity < 0:
        raise ValueError("Corruption severity must be non-negative.")
    if kind in {"depth_gaussian", "rgb_gaussian"}:
        source = depth if kind == "depth_gaussian" else rgb
        noise = torch.randn(
            source.shape, device=source.device, dtype=source.dtype, generator=generator
        ) * severity
        changed = source + noise
        if kind == "depth_gaussian":
            valid = torch.isfinite(source) & (source > 0)
            changed = torch.where(valid, changed.clamp(0, 1), torch.zeros_like(source))
            return rgb, changed
        return changed, depth
    if kind == "depth_dropout":
        if severity > 1:
            raise ValueError("Depth dropout severity must be in [0, 1].")
        keep = torch.rand(
            depth.shape, device=depth.device, generator=generator
        ) >= severity
        return rgb, depth * keep.to(depth.dtype)
    if kind == "rgb_blur":
        kernel = int(severity)
        if severity != kernel or kernel < 1 or kernel % 2 == 0:
            raise ValueError("RGB blur severity must be a positive odd integer.")
        return F.avg_pool2d(rgb, kernel_size=kernel, stride=1, padding=kernel // 2), depth
    if kind == "rgb_motion_blur":
        kernel = int(severity)
        if severity != kernel or kernel < 1 or kernel % 2 == 0:
            raise ValueError("RGB motion blur severity must be a positive odd integer.")
        padded = F.pad(rgb, (kernel // 2, kernel // 2, 0, 0), mode="replicate")
        return F.avg_pool2d(padded, kernel_size=(1, kernel), stride=1), depth
    if kind == "depth_partial":
        if severity > 1:
            raise ValueError("Partial depth corruption severity must be in [0, 1].")
        width = int(depth.shape[-1] * severity)
        changed = depth.clone()
        if width:
            changed[..., :width] = 0
        return rgb, changed
    raise ValueError(f"Unsupported corruption type: {kind}")
