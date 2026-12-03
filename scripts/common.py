"""Shared setup functions for command-line scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data.dataset import (
    NYUDepthV2Dataset,
    RGBDSegmentationDataset,
    SUNRGBDDataset,
    build_segmentation_transform,
)
from experiments.ablation import apply_ablation
from models.segmentation_model import SegmentationModel
from utils.config import load_config


def build_dataset(
    config: dict[str, Any], split: str, training: bool = False
) -> RGBDSegmentationDataset:
    """Create one configured dataset split without performing automatic downloads."""
    if split not in {"train", "validation"}:
        raise ValueError(f"Unsupported dataset split: {split!r}.")
    dataset_config = config["dataset"]
    manifest_key = "train_manifest" if split == "train" else "validation_manifest"
    if manifest_key not in dataset_config:
        raise ValueError(f"dataset.{manifest_key} must be set in the configuration.")
    image_size = tuple(dataset_config["image_size"])
    transform = build_segmentation_transform(image_size, training)
    dataset_types = {
        "nyu_depth_v2": NYUDepthV2Dataset,
        "sun_rgbd": SUNRGBDDataset,
    }
    dataset_name = dataset_config["name"]
    if dataset_name not in dataset_types:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}; choose from {sorted(dataset_types)}."
        )
    return dataset_types[dataset_name](
        root=dataset_config["root"],
        manifest=dataset_config[manifest_key],
        transform=transform,
        depth_scale=dataset_config.get("depth_scale", 1000.0),
    )


def build_model(config: dict[str, Any]) -> SegmentationModel:
    """Construct the configured segmentation model."""
    return SegmentationModel(
        num_classes=config["dataset"]["num_classes"],
        modality=config["model"]["modality"],
        width=config["model"]["width"],
        knowledge_transfer=config["model"]["knowledge_transfer"],
    )


def apply_configured_ablation(config: dict[str, Any]) -> dict[str, Any]:
    """Apply the optional named ablation declared in the YAML configuration."""
    name = config.get("experiment", {}).get("ablation", "none")
    if name == "none":
        return config
    return apply_ablation(config, name)


def load_model_checkpoint(
    config_path: str | Path, checkpoint_path: str | Path, device: torch.device
) -> tuple[dict[str, Any], SegmentationModel, dict[str, Any]]:
    """Load configuration and model weights from a local checkpoint."""
    config = load_config(config_path)
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    config = apply_configured_ablation(config)
    model = build_model(config).to(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    state_dict = saved.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint does not contain model_state_dict: {checkpoint}")
    model.load_state_dict(state_dict)
    model.eval()
    return config, model, saved


def create_dataloader(
    config: dict[str, Any], split: str, training: bool = False
) -> DataLoader:
    """Create a configured data loader."""
    training_config = config["training"]
    return DataLoader(
        build_dataset(config, split, training=training),
        batch_size=training_config["batch_size"],
        shuffle=training,
        num_workers=training_config.get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=training_config.get("num_workers", 0) > 0,
    )


def configured_masks(
    batch_size: int, device: torch.device, modality: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return all-available masks allowed by a model's configured modality."""
    return (
        torch.full((batch_size,), modality != "depth", device=device, dtype=torch.bool),
        torch.full((batch_size,), modality != "rgb", device=device, dtype=torch.bool),
    )


def move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Transfer tensor batch fields to the selected device."""
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}
