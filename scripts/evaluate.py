"""Evaluate a local segmentation checkpoint on a configured dataset split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from evaluation.metrics import SegmentationMetrics
from experiments.missing_modality import availability_masks
from experiments.modality_corruption import corrupt_depth, corrupt_rgb
from scripts.common import create_dataloader, load_model_checkpoint, move_batch
from utils.config import load_config
from utils.device import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument(
        "--condition", choices=("complete", "missing_rgb", "missing_depth"), default=None
    )
    parser.add_argument(
        "--corruption",
        choices=(
            "none",
            "rgb_noise",
            "rgb_blur",
            "rgb_motion_blur",
            "depth_noise",
            "depth_missing",
            "depth_dropout",
            "depth_partial",
        ),
        default=None,
    )
    parser.add_argument("--severity", type=float, default=None)
    parser.add_argument("--output", default=None, help="Optional JSON result path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = get_device(config["training"].get("device", "auto"))
    config, model, _ = load_model_checkpoint(args.config, args.checkpoint, device)
    experiment = config.get("experiment", {})
    condition = args.condition or experiment.get("condition", "complete")
    corruption = args.corruption or experiment.get("corruption", "none")
    severity = args.severity
    if severity is None:
        severity = experiment.get("severity", 0.1)
    if condition not in {"complete", "missing_rgb", "missing_depth"}:
        raise ValueError(f"Unsupported evaluation condition: {condition!r}.")
    valid_corruptions = {
        "none",
        "rgb_noise",
        "rgb_blur",
        "rgb_motion_blur",
        "depth_noise",
        "depth_missing",
        "depth_dropout",
        "depth_partial",
    }
    if corruption not in valid_corruptions:
        raise ValueError(
            f"Unsupported corruption {corruption!r}; choose from {sorted(valid_corruptions)}."
        )
    if condition == "missing_rgb" and config["model"]["modality"] == "rgb":
        raise ValueError("A RGB-only model cannot be evaluated with RGB marked missing.")
    if condition == "missing_depth" and config["model"]["modality"] == "depth":
        raise ValueError("A depth-only model cannot be evaluated with depth marked missing.")
    loader = create_dataloader(config, args.split)
    metrics = SegmentationMetrics(
        config["dataset"]["num_classes"], config["dataset"].get("ignore_index", 255)
    )
    model_configured_modality = config["model"]["modality"]
    with torch.inference_mode():
        for batch in tqdm(loader, desc="evaluation"):
            batch = move_batch(batch, device)
            rgb_available, depth_available = availability_masks(
                batch["label"].shape[0], device, condition
            )
            if model_configured_modality == "rgb":
                depth_available.zero_()
            elif model_configured_modality == "depth":
                rgb_available.zero_()
            if corruption == "rgb_noise":
                batch["rgb"] = corrupt_rgb(batch["rgb"], "gaussian_noise", severity)
            elif corruption == "rgb_blur":
                batch["rgb"] = corrupt_rgb(batch["rgb"], "blur", severity)
            elif corruption == "rgb_motion_blur":
                batch["rgb"] = corrupt_rgb(batch["rgb"], "motion_blur", severity)
            elif corruption == "depth_noise":
                batch["depth"] = corrupt_depth(batch["depth"], "gaussian_noise", severity)
            elif corruption == "depth_missing":
                batch["depth"] = corrupt_depth(batch["depth"], "missing_pixels", severity)
            elif corruption == "depth_dropout":
                batch["depth"] = corrupt_depth(batch["depth"], "dropout", severity)
            elif corruption == "depth_partial":
                batch["depth"] = corrupt_depth(batch["depth"], "partial", severity)
            outputs = model(
                batch["rgb"],
                batch["depth"],
                rgb_available=rgb_available,
                depth_available=depth_available,
            )
            metrics.update(outputs["logits"], batch["label"])
    result = {
        "condition": condition,
        "corruption": corruption,
        "severity": severity if corruption != "none" else None,
        **metrics.compute(),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
