"""Configurable RGB, depth, and RGB-D segmentation model."""

from __future__ import annotations

import torch
from torch import nn

from models.decoder import SegmentationDecoder
from models.encoders import DepthEncoder, RGBEncoder
from models.fusion import FeatureFusion
from models.knowledge_transfer import CrossModalKnowledgeTransfer


class SegmentationModel(nn.Module):
    """Segment scenes with RGB, depth, or both inputs and explicit availability masks."""

    def __init__(
        self,
        num_classes: int,
        modality: str = "rgbd",
        width: int = 32,
        knowledge_transfer: bool = True,
    ) -> None:
        super().__init__()
        if modality not in {"rgb", "depth", "rgbd"}:
            raise ValueError(f"modality must be 'rgb', 'depth', or 'rgbd'; got {modality!r}.")
        self.modality = modality
        self.rgb_encoder = RGBEncoder(width)
        self.depth_encoder = DepthEncoder(width)
        channels = self.rgb_encoder.out_channels
        self.knowledge_transfer = (
            CrossModalKnowledgeTransfer(channels) if knowledge_transfer else None
        )
        self.fusion = FeatureFusion(channels)
        self.decoder = SegmentationDecoder(channels, num_classes)
        self.rgb_classifier = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.depth_classifier = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(
        self,
        rgb: torch.Tensor | None,
        depth: torch.Tensor | None,
        rgb_available: bool | torch.Tensor | None = None,
        depth_available: bool | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if rgb is None and depth is None:
            raise ValueError(
                "At least one modality tensor is required to determine batch and size."
            )
        reference = rgb if rgb is not None else depth
        if reference is None:
            raise ValueError("At least one modality tensor is required.")
        if reference.ndim != 4:
            raise ValueError(
                f"Model inputs must be BCHW tensors; received shape {tuple(reference.shape)}."
            )
        batch_size, _, height, width = reference.shape
        if height <= 0 or width <= 0:
            raise ValueError("Model inputs must have non-empty spatial dimensions.")
        device = reference.device
        for name, inputs in (("RGB", rgb), ("depth", depth)):
            if inputs is not None:
                if inputs.ndim != 4:
                    raise ValueError(
                        f"{name} input must be BCHW; received shape {tuple(inputs.shape)}."
                    )
                expected_channels = 3 if name == "RGB" else 1
                if inputs.shape[1] != expected_channels:
                    raise ValueError(
                        f"{name} input must have {expected_channels} channel(s); "
                        f"got {inputs.shape[1]}."
                    )
                if inputs.shape[0] != batch_size:
                    raise ValueError("RGB and depth batch dimensions must match.")
                if inputs.shape[-2:] != (height, width):
                    raise ValueError(
                        f"{name} and the reference modality must have matching spatial sizes."
                    )
                if inputs.device != device:
                    raise ValueError("RGB and depth inputs must be on the same device.")

        rgb_mask = self._availability(rgb_available, rgb is not None, batch_size, device)
        depth_mask = self._availability(
            depth_available, depth is not None, batch_size, device
        )
        if self.modality == "rgb":
            depth_mask = torch.zeros_like(depth_mask)
        elif self.modality == "depth":
            rgb_mask = torch.zeros_like(rgb_mask)
        if torch.any(~(rgb_mask | depth_mask)):
            raise ValueError("At least one modality must be available for every batch item.")

        if rgb is None:
            rgb = reference.new_zeros((batch_size, 3, height, width))
        if depth is None:
            depth = reference.new_zeros((batch_size, 1, height, width))
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        rgb = torch.where(rgb_mask.view(-1, 1, 1, 1), rgb, torch.zeros_like(rgb))
        depth = torch.where(
            depth_mask.view(-1, 1, 1, 1), depth, torch.zeros_like(depth)
        )
        rgb_features = self.rgb_encoder(rgb)
        depth_features = self.depth_encoder(depth)
        rgb_features = rgb_features * rgb_mask.view(-1, 1, 1, 1)
        depth_features = depth_features * depth_mask.view(-1, 1, 1, 1)
        if self.knowledge_transfer is not None:
            rgb_features, depth_features = self.knowledge_transfer(
                rgb_features, depth_features, rgb_mask, depth_mask
            )
        fused = self.fusion(rgb_features, depth_features, rgb_mask, depth_mask)
        output_size = (height, width)
        return {
            "logits": self.decoder(fused, output_size),
            "rgb_logits": torch.nn.functional.interpolate(
                self.rgb_classifier(rgb_features),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            ),
            "depth_logits": torch.nn.functional.interpolate(
                self.depth_classifier(depth_features),
                size=output_size,
                mode="bilinear",
                align_corners=False,
            ),
        }

    @staticmethod
    def _availability(
        configured: bool | torch.Tensor | None,
        input_present: bool,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if configured is None:
            return torch.full((batch_size,), input_present, dtype=torch.bool, device=device)
        mask = torch.as_tensor(configured, dtype=torch.bool, device=device)
        if mask.ndim == 0:
            mask = mask.expand(batch_size)
        if mask.shape != (batch_size,):
            raise ValueError(
                f"Availability mask must be scalar or shape ({batch_size},); "
                f"got {tuple(mask.shape)}."
            )
        if torch.any(mask) and not input_present:
            raise ValueError(
                "A modality cannot be marked available when its input tensor is missing."
            )
        return mask
