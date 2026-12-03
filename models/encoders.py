"""Lightweight convolutional modality-specific encoders."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Two convolution, normalization, and activation layers."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ModalityEncoder(nn.Module):
    """A compact four-stage encoder for a single sensor modality."""

    def __init__(self, in_channels: int, width: int = 32) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"Encoder input channels must be 1 or 3; got {in_channels}.")
        if width <= 0:
            raise ValueError(f"Encoder width must be positive; got {width}.")
        self.out_channels = width * 8
        self.layers = nn.Sequential(
            ConvBlock(in_channels, width, stride=2),
            ConvBlock(width, width * 2, stride=2),
            ConvBlock(width * 2, width * 4, stride=2),
            ConvBlock(width * 4, self.out_channels, stride=2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"Encoder expects BCHW input; received shape {tuple(inputs.shape)}.")
        return self.layers(inputs)


class RGBEncoder(ModalityEncoder):
    """Extract visual features from three-channel RGB images."""

    def __init__(self, width: int = 32) -> None:
        super().__init__(in_channels=3, width=width)


class DepthEncoder(ModalityEncoder):
    """Extract geometric features from single-channel depth maps."""

    def __init__(self, width: int = 32) -> None:
        super().__init__(in_channels=1, width=width)
