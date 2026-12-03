"""Predict a segmentation map from available RGB and/or depth input files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.preprocessing import sanitize_depth
from evaluation.visualization import save_prediction
from scripts.common import load_model_checkpoint
from utils.config import load_config
from utils.device import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rgb", default=None, help="Optional RGB image path.")
    parser.add_argument("--depth", default=None, help="Optional single-channel depth image path.")
    parser.add_argument("--output", required=True, help="Output colorized PNG path.")
    return parser.parse_args()


def _read_inputs(args: argparse.Namespace, config: dict, device: torch.device):
    if args.rgb is None and args.depth is None:
        raise ValueError("Provide at least one of --rgb or --depth.")
    image_height, image_width = config["dataset"]["image_size"]
    rgb_tensor = None
    depth_tensor = None
    rgb_source_size = None
    if args.rgb is not None:
        rgb_path = Path(args.rgb)
        if not rgb_path.is_file():
            raise FileNotFoundError(f"RGB image not found: {rgb_path}")
        with Image.open(rgb_path) as image:
            rgb_source_size = image.size
            resized = image.convert("RGB").resize(
                (image_width, image_height), Image.Resampling.BILINEAR
            )
            rgb = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy())
        rgb_tensor = rgb.permute(2, 0, 1).div_(255.0)
        mean = rgb_tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = rgb_tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        rgb_tensor = ((rgb_tensor - mean) / std).unsqueeze(0).to(device)
    if args.depth is not None:
        depth_path = Path(args.depth)
        if not depth_path.is_file():
            raise FileNotFoundError(f"Depth image not found: {depth_path}")
        with Image.open(depth_path) as image:
            if rgb_source_size is not None and image.size != rgb_source_size:
                raise ValueError(
                    "RGB and depth inputs must have matching dimensions; "
                    f"got RGB={rgb_source_size}, depth={image.size}."
                )
            depth_values = sanitize_depth(np.asarray(image, dtype=np.float32))
            depth_values /= config["dataset"].get("depth_scale", 1000.0)
        depth_image = Image.fromarray(depth_values, mode="F").resize(
            (image_width, image_height), Image.Resampling.BILINEAR
        )
        depth_tensor = torch.from_numpy(np.asarray(depth_image, dtype=np.float32).copy())
        depth_tensor = depth_tensor.unsqueeze(0).unsqueeze(0).to(device)
    return rgb_tensor, depth_tensor


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = get_device(config["training"].get("device", "auto"))
    config, model, _ = load_model_checkpoint(args.config, args.checkpoint, device)
    rgb, depth = _read_inputs(args, config, device)
    with torch.inference_mode():
        outputs = model(rgb, depth)
    prediction = outputs["logits"].argmax(dim=1)[0]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_prediction(prediction, output_path, config["dataset"]["num_classes"])


if __name__ == "__main__":
    main()
