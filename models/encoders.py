"""Lightweight modality-specific feature encoders."""

import torch.nn as nn
from torch import Tensor


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        groups = 8 if out_channels % 8 == 0 else 1
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )


class ModalityEncoder(nn.Module):
    """Two-stage convolutional encoder returning features at 1/4 input size."""

    def __init__(self, in_channels: int, feature_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(in_channels, feature_channels // 2, stride=2),
            ConvBlock(feature_channels // 2, feature_channels, stride=2),
        )

    def forward(self, input_tensor: Tensor) -> Tensor:
        return self.layers(input_tensor)
