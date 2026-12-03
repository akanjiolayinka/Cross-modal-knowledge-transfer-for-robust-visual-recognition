"""Availability-aware feature fusion."""

import torch.nn as nn
from torch import Tensor

from models.encoders import ConvBlock


class ModalityFusion(nn.Module):
    """Fuse aligned RGB and depth features with explicit availability channels."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fuse = ConvBlock(channels * 2 + 2, channels, stride=1)

    def forward(self, rgb: Tensor, depth: Tensor, availability: Tensor) -> Tensor:
        batch, _, height, width = rgb.shape
        flags = availability.to(dtype=rgb.dtype)[:, :, None, None]
        flags = flags.expand(batch, 2, height, width)
        return self.fuse(torch.cat((rgb, depth, flags), dim=1))
