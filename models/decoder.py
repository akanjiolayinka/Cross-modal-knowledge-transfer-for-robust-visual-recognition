"""Pixel-wise segmentation decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SegmentationDecoder(nn.Module):
    """Project fused features to class logits at a requested output resolution."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive; got {num_classes}.")
        self.classifier = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, num_classes, kernel_size=1),
        )

    def forward(self, features: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        logits = self.classifier(features)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
