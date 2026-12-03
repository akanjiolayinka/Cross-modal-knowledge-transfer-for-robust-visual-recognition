"""Evaluation entry point for standard and robustness scenarios."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from data.dataset import RGBDSegmentationDataset
from evaluation.metrics import SegmentationMetrics
from evaluation.robustness import performance_degradation
from experiments.missing_modality import availability_for
from experiments.modality_corruption import corrupt
from models.segmentation_model import RGBDSegmentationModel
from utils.config import load_config
from utils.device import get_device
from utils.reproducibility import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/evaluation.json")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config.get("seed", 42))
    device = get_device(config.get("device", "auto"))
    dataset_config = config["dataset"]
    dataset = RGBDSegmentationDataset(
        root=dataset_config["root"],
        manifest=dataset_config.get("test_csv", dataset_config.get("val_csv", "test.csv")),
        image_size=tuple(dataset_config["image_size"]),
        depth_scale=dataset_config.get("depth_scale", 0.001),
        depth_max_m=dataset_config.get("depth_max_m", 10.0),
        rgb_mean=dataset_config.get("rgb_mean"),
        rgb_std=dataset_config.get("rgb_std"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    num_classes = int(dataset_config["num_classes"])
    ignore_index = int(dataset_config.get("ignore_index", 255))
    model = RGBDSegmentationModel(
        num_classes,
        int(config["model"].get("base_channels", 64)),
        bool(config["model"].get("cross_modal_transfer", True)),
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scenarios = config.get("evaluation", {}).get(
        "scenarios", [{"name": "rgbd", "available": ["rgb", "depth"]}]
    )
    results: dict[str, Any] = {}
    with torch.inference_mode():
        for scenario in scenarios:
            metrics = SegmentationMetrics(num_classes, ignore_index)
            available = scenario.get("available", ["rgb", "depth"])
            for batch in loader:
                rgb = batch["rgb"].to(device)
                depth = batch["depth"].to(device)
                target = batch["label"].to(device)
                rgb, depth = corrupt(
                    rgb, depth, scenario.get("corruption"),
                    float(scenario.get("severity", 0)),
                )
                mask = availability_for(target.shape[0], available, device)
                logits = model(
                    rgb if "rgb" in available else None,
                    depth if "depth" in available else None,
                    modality_mask=mask,
                )
                metrics.update(logits, target)
            results[scenario["name"]] = metrics.compute()
    if "rgbd" in results:
        baseline = float(results["rgbd"]["mean_iou"])
        for name, result in results.items():
            result["miou_degradation_from_rgbd"] = performance_degradation(
                baseline, float(result["mean_iou"])
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
