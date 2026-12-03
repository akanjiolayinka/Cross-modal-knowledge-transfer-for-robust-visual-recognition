"""Segmentation head operating on fused features."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.encoders import ConvBlock


class SegmentationDecoder(nn.Module):
    def __init__(self, feature_channels: int, num_classes: int) -> None:
        super().__init__()
        self.refine = ConvBlock(feature_channels, feature_channels, stride=1)
        self.classifier = nn.Conv2d(feature_channels, num_classes, kernel_size=1)

    def forward(self, features: Tensor, output_size: tuple[int, int]) -> Tensor:
        logits = self.classifier(self.refine(features))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
