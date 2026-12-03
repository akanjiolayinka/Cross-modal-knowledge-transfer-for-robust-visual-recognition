"""Training entry point. Run as: python -m scripts.train --config configs/rgbd.yaml."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data.dataset import RGBDSegmentationDataset
from evaluation.metrics import SegmentationMetrics
from losses.segmentation_loss import SegmentationLoss
from models.segmentation_model import RGBDSegmentationModel
from utils.config import load_config
from utils.device import get_device
from utils.reproducibility import seed_everything


def make_dataset(config: dict[str, Any], split: str, training: bool) -> RGBDSegmentationDataset:
    dataset = config["dataset"]
    return RGBDSegmentationDataset(
        root=dataset["root"],
        manifest=dataset[f"{split}_csv"],
        image_size=tuple(dataset["image_size"]),
        depth_scale=dataset.get("depth_scale", 0.001),
        depth_max_m=dataset.get("depth_max_m", 10.0),
        rgb_mean=dataset.get("rgb_mean"),
        rgb_std=dataset.get("rgb_std"),
        horizontal_flip_probability=(
            config.get("training", {}).get("horizontal_flip_probability", 0.5)
            if training
            else 0.0
        ),
    )


def modality_inputs(
    batch: dict[str, torch.Tensor], modalities: list[str]
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    return (
        batch["rgb"] if "rgb" in modalities else None,
        batch["depth"] if "depth" in modalities else None,
    )


def run_epoch(
    model: RGBDSegmentationModel,
    loader: DataLoader,
    criterion: SegmentationLoss,
    device: torch.device,
    modalities: list[str],
    optimizer: torch.optim.Optimizer | None,
    num_classes: int,
    ignore_index: int,
    modality_dropout: float = 0.0,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    metrics = SegmentationMetrics(num_classes, ignore_index)
    loss_sum = 0.0
    sample_count = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)
        target = batch["label"].to(device)
        rgb, depth = modality_inputs({"rgb": rgb, "depth": depth}, modalities)
        mask = None
        if training and modality_dropout > 0 and len(modalities) == 2:
            mask = torch.ones((target.shape[0], 2), device=device, dtype=torch.bool)
            dropped = torch.rand(target.shape[0], device=device) < modality_dropout
            if dropped.any():
                drop_rgb = torch.rand(target.shape[0], device=device) < 0.5
                mask[dropped, 0] = ~drop_rgb[dropped]
                mask[dropped, 1] = drop_rgb[dropped]
        with torch.set_grad_enabled(training):
            logits = model(rgb, depth, modality_mask=mask)
            loss = criterion(logits, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        metrics.update(logits, target)
        batch_size = target.shape[0]
        loss_sum += float(loss.detach()) * batch_size
        sample_count += batch_size
    result = metrics.compute()
    result["loss"] = loss_sum / max(sample_count, 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    training = config.get("training", {})
    seed_everything(config.get("seed", 42))
    device = get_device(config.get("device", "auto"))
    num_classes = int(config["dataset"]["num_classes"])
    ignore_index = int(config["dataset"].get("ignore_index", 255))
    modalities = config["model"].get("modalities", ["rgb", "depth"])
    if not modalities or set(modalities) - {"rgb", "depth"} or len(set(modalities)) != len(modalities):
        raise ValueError("model.modalities must contain rgb, depth, or both without duplicates.")
    modality_dropout = float(training.get("modality_dropout", 0.0))
    if not 0 <= modality_dropout <= 1:
        raise ValueError("training.modality_dropout must be between 0 and 1.")
    model = RGBDSegmentationModel(
        num_classes,
        int(config["model"].get("base_channels", 64)),
        bool(config["model"].get("cross_modal_transfer", True)),
    ).to(device)
    criterion = SegmentationLoss(ignore_index=ignore_index)
    optimizer_name = str(training.get("optimizer", "adamw")).lower()
    optimizer_types = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if optimizer_name not in optimizer_types:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}; choose adam or adamw.")
    optimizer = optimizer_types[optimizer_name](
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    train_set = make_dataset(config, "train", training=True)
    val_set = make_dataset(config, "val", training=False)
    loader_options = {
        "batch_size": int(training.get("batch_size", 8)),
        "num_workers": int(training.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)
    output_dir = Path(training.get("output_dir", "checkpoints/default"))
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"
    for epoch in range(1, int(training.get("epochs", 1)) + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, device, modalities, optimizer,
            num_classes, ignore_index, modality_dropout,
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, device, modalities, None,
            num_classes, ignore_index,
        )
        record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
        with history_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        torch.save(
            {"epoch": epoch, "model_state_dict": model.state_dict(), "config": config},
            output_dir / "last.pt",
        )


if __name__ == "__main__":
    main()
