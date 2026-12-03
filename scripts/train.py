"""Train a configured RGB, depth, or RGB-D segmentation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from evaluation.metrics import SegmentationMetrics
from experiments.missing_modality import modality_dropout_masks
from losses.segmentation_loss import SegmentationLoss
from models.segmentation_model import SegmentationModel
from scripts.common import (
    apply_configured_ablation,
    build_model,
    configured_masks,
    create_dataloader,
    move_batch,
)
from utils.config import load_config
from utils.device import get_device
from utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML experiment configuration.")
    return parser.parse_args()


def run_epoch(
    model: SegmentationModel,
    loader: Any,
    criterion: SegmentationLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    modality: str,
    dropout_probability: float = 0.0,
) -> dict[str, float]:
    """Run one training or validation epoch and return aggregate loss and metrics."""
    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(
        num_classes=model.decoder.classifier[-1].out_channels,
        ignore_index=criterion.ignore_index,
    )
    total_loss = 0.0
    batches = 0
    for batch in tqdm(loader, desc="train" if training else "validation", leave=False):
        batch = move_batch(batch, device)
        batch_size = batch["label"].shape[0]
        rgb_available, depth_available = configured_masks(batch_size, device, modality)
        if training and modality == "rgbd" and dropout_probability > 0:
            rgb_available, depth_available = modality_dropout_masks(
                batch_size, device, dropout_probability
            )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs = model(
                batch["rgb"],
                batch["depth"],
                rgb_available=rgb_available,
                depth_available=depth_available,
            )
            losses = criterion(
                outputs,
                batch["label"],
                rgb_available=rgb_available,
                depth_available=depth_available,
            )
            if training:
                losses["total"].backward()
                optimizer.step()
        total_loss += float(losses["total"].detach())
        batches += 1
        metrics.update(outputs["logits"], batch["label"])
    if batches == 0:
        raise ValueError("The data loader produced no batches.")
    return {
        "loss": total_loss / batches,
        "mean_iou": metrics.mean_iou(),
        "pixel_accuracy": metrics.pixel_accuracy(),
    }


def main() -> None:
    args = parse_args()
    config = apply_configured_ablation(load_config(args.config))
    set_seed(config["training"]["seed"])
    device = get_device(config["training"].get("device", "auto"))
    model = build_model(config).to(device)
    train_loader = create_dataloader(config, "train", training=True)
    validation_loader = create_dataloader(config, "validation")
    optimizer_name = config["training"].get("optimizer", "adamw").lower()
    optimizer_options = {
        "lr": config["training"]["learning_rate"],
        "weight_decay": config["training"].get("weight_decay", 0.0),
    }
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
    else:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; supported: 'adamw'.")
    criterion = SegmentationLoss(
        ignore_index=config["dataset"].get("ignore_index", 255),
        cross_entropy_weight=config["loss"].get("cross_entropy_weight", 1.0),
        distillation_weight=config["loss"].get("distillation_weight", 0.0),
    )
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    dropout_probability = config["training"].get("modality_dropout", 0.0)

    for epoch in range(config["training"]["epochs"]):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            config["model"]["modality"],
            dropout_probability,
        )
        validation_metrics = run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            None,
            config["model"]["modality"],
        )
        record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "metrics": record,
        }
        torch.save(checkpoint, output_dir / "latest.pt")
        print(json.dumps(record))

    with (output_dir / "history.json").open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)


if __name__ == "__main__":
    main()
