"""Integrated RGB-D semantic segmentation model."""

import torch
import torch.nn as nn
from torch import Tensor

from models.decoder import SegmentationDecoder
from models.encoders import ModalityEncoder
from models.fusion import ModalityFusion
from models.knowledge_transfer import CrossModalTransfer


class RGBDSegmentationModel(nn.Module):
    """Encode RGB and depth, transfer pooled context, fuse, and predict labels."""

    def __init__(
        self, num_classes: int, base_channels: int = 64, use_transfer: bool = True
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        if base_channels < 16 or base_channels % 2:
            raise ValueError("base_channels must be an even integer of at least 16.")
        self.rgb_encoder = ModalityEncoder(3, base_channels)
        self.depth_encoder = ModalityEncoder(1, base_channels)
        self.transfer = CrossModalTransfer(base_channels) if use_transfer else None
        self.fusion = ModalityFusion(base_channels)
        self.decoder = SegmentationDecoder(base_channels, num_classes)

    @staticmethod
    def _availability(
        rgb: Tensor | None,
        depth: Tensor | None,
        modality_mask: Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        if modality_mask is None:
            inferred = [rgb is not None, depth is not None]
            return torch.tensor(inferred, device=device, dtype=torch.bool).expand(batch_size, 2)
        availability = torch.as_tensor(modality_mask, device=device, dtype=torch.bool)
        if availability.ndim == 1:
            availability = availability.unsqueeze(0).expand(batch_size, -1)
        if availability.shape != (batch_size, 2):
            raise ValueError("modality_mask must have shape (2,) or (batch_size, 2).")
        if rgb is None and availability[:, 0].any():
            raise ValueError("RGB is marked available but no RGB tensor was provided.")
        if depth is None and availability[:, 1].any():
            raise ValueError("Depth is marked available but no depth tensor was provided.")
        if not availability.any(dim=1).all():
            raise ValueError("At least one modality must be available for every sample.")
        return availability

    def encode_modalities(
        self,
        rgb: Tensor | None,
        depth: Tensor | None,
        modality_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return modality features after availability-aware cross-modal transfer."""
        if rgb is None and depth is None:
            raise ValueError("Provide at least one of rgb or depth.")
        reference = rgb if rgb is not None else depth
        assert reference is not None
        if reference.ndim != 4:
            raise ValueError("RGB and depth inputs must have shape (N,C,H,W).")
        batch_size, _, height, width = reference.shape
        if height < 1 or width < 1:
            raise ValueError("RGB and depth inputs must have non-empty spatial dimensions.")
        if rgb is not None and (rgb.ndim != 4 or rgb.shape[1] != 3):
            raise ValueError("RGB input must have shape (N,3,H,W).")
        if depth is not None and (depth.ndim != 4 or depth.shape[1] != 1):
            raise ValueError("Depth input must have shape (N,1,H,W).")
        if rgb is not None and depth is not None and rgb.shape[2:] != depth.shape[2:]:
            raise ValueError("RGB and depth spatial dimensions must match.")
        availability = self._availability(
            rgb, depth, modality_mask, batch_size, reference.device
        )
        if rgb is not None and rgb.shape[0] != batch_size:
            raise ValueError("RGB and depth batch dimensions must match.")
        if depth is not None and depth.shape[0] != batch_size:
            raise ValueError("RGB and depth batch dimensions must match.")
        if rgb is None:
            rgb = reference.new_zeros((batch_size, 3, height, width))
        if depth is None:
            depth = reference.new_zeros((batch_size, 1, height, width))
        rgb_features = self.rgb_encoder(rgb)
        depth_features = self.depth_encoder(depth)
        availability_map = availability.to(dtype=rgb_features.dtype)
        rgb_features = rgb_features * availability_map[:, 0, None, None, None]
        depth_features = depth_features * availability_map[:, 1, None, None, None]
        if self.transfer is not None:
            rgb_features, depth_features = self.transfer(
                rgb_features, depth_features, availability
            )
        return rgb_features, depth_features, availability

    def forward(
        self,
        rgb: Tensor | None = None,
        depth: Tensor | None = None,
        modality_mask: Tensor | None = None,
    ) -> Tensor:
        rgb_features, depth_features, availability = self.encode_modalities(
            rgb, depth, modality_mask
        )
        fused = self.fusion(rgb_features, depth_features, availability)
        input_tensor = rgb if rgb is not None else depth
        assert input_tensor is not None
        return self.decoder(fused, input_tensor.shape[-2:])
