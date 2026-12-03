"""Prediction entry point for one RGB-D pair or a single available modality."""

import argparse
from pathlib import Path

import torch

from data.preprocessing import load_depth, load_rgb
from evaluation.visualization import save_prediction
from models.segmentation_model import RGBDSegmentationModel
from utils.config import load_config
from utils.device import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rgb")
    parser.add_argument("--depth")
    parser.add_argument("--output", default="results/prediction.png")
    args = parser.parse_args()
    if args.rgb is None and args.depth is None:
        parser.error("Provide at least one of --rgb or --depth.")
    config = load_config(args.config)
    dataset_config = config["dataset"]
    size = tuple(dataset_config["image_size"])
    device = get_device(config.get("device", "auto"))
    rgb = None
    depth = None
    if args.rgb:
        rgb = load_rgb(
            args.rgb, size, dataset_config.get("rgb_mean", [0.485, 0.456, 0.406]),
            dataset_config.get("rgb_std", [0.229, 0.224, 0.225]),
        ).unsqueeze(0).to(device)
    if args.depth:
        depth = load_depth(
            args.depth, size, dataset_config.get("depth_scale", 0.001),
            dataset_config.get("depth_max_m", 10.0),
        ).unsqueeze(0).to(device)
    model = RGBDSegmentationModel(
        int(dataset_config["num_classes"]),
        int(config["model"].get("base_channels", 64)),
        bool(config["model"].get("cross_modal_transfer", True)),
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        prediction = model(rgb, depth).argmax(dim=1)[0]
    save_prediction(prediction, Path(args.output), int(dataset_config["num_classes"]))


if __name__ == "__main__":
    main()
