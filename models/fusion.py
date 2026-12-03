"""Modality availability-aware feature fusion."""

from __future__ import annotations

import torch
from torch import nn


class FeatureFusion(nn.Module):
    """Fuse masked RGB and depth features without treating absent inputs as evidence."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2 + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        rgb_features: torch.Tensor,
        depth_features: torch.Tensor,
        rgb_available: torch.Tensor,
        depth_available: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, height, width = rgb_features.shape
        availability = torch.stack((rgb_available, depth_available), dim=1)
        availability = availability.to(rgb_features.dtype)[:, :, None, None]
        availability = availability.expand(batch, 2, height, width)
        return self.fusion(
            torch.cat((rgb_features, depth_features, availability), dim=1)
        )
