"""Simple bidirectional global-context transfer between modality features."""

import torch
import torch.nn as nn
from torch import Tensor


class CrossModalTransfer(nn.Module):
    """Condition each available stream on pooled features from the other stream."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depth_to_rgb = nn.Linear(channels, channels)
        self.rgb_to_depth = nn.Linear(channels, channels)
        self.rgb_scale = nn.Parameter(torch.tensor(0.1))
        self.depth_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, rgb: Tensor, depth: Tensor, availability: Tensor
    ) -> tuple[Tensor, Tensor]:
        rgb_available = availability[:, 0:1].to(dtype=rgb.dtype)[:, :, None, None]
        depth_available = availability[:, 1:2].to(dtype=depth.dtype)[:, :, None, None]
        rgb_context = depth.mean(dim=(2, 3))
        depth_context = rgb.mean(dim=(2, 3))
        rgb_message = torch.tanh(self.depth_to_rgb(rgb_context))[:, :, None, None]
        depth_message = torch.tanh(self.rgb_to_depth(depth_context))[:, :, None, None]
        rgb = rgb + self.rgb_scale * rgb_message * depth_available
        depth = depth + self.depth_scale * depth_message * rgb_available
        return rgb, depth
