"""Availability-aware bidirectional feature transfer."""

from __future__ import annotations

import torch
from torch import nn


class CrossModalKnowledgeTransfer(nn.Module):
    """Add gated residual information from each available modality to the other."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rgb_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.depth_projection = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.rgb_gate = nn.Sequential(nn.Conv2d(channels * 2, channels, 1), nn.Sigmoid())
        self.depth_gate = nn.Sequential(nn.Conv2d(channels * 2, channels, 1), nn.Sigmoid())

    def forward(
        self,
        rgb_features: torch.Tensor,
        depth_features: torch.Tensor,
        rgb_available: torch.Tensor,
        depth_available: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_gate = self.rgb_gate(torch.cat((rgb_features, depth_features), dim=1))
        depth_gate = self.depth_gate(torch.cat((depth_features, rgb_features), dim=1))
        rgb_transferred = rgb_features + rgb_gate * self.depth_projection(depth_features)
        depth_transferred = depth_features + depth_gate * self.rgb_projection(rgb_features)
        rgb_source_available = depth_available.view(-1, 1, 1, 1).to(rgb_features.dtype)
        depth_source_available = rgb_available.view(-1, 1, 1, 1).to(depth_features.dtype)
        return (
            rgb_features + rgb_source_available * (rgb_transferred - rgb_features),
            depth_features + depth_source_available * (depth_transferred - depth_features),
        )
