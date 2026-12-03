"""YAML configuration loading and lightweight validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and validate required project settings."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    required_sections = {"dataset", "model", "training", "loss"}
    missing = required_sections - config.keys()
    if missing:
        raise ValueError(f"Configuration {config_path} is missing sections: {sorted(missing)}")
    for section, keys in {
        "dataset": ("name", "root", "num_classes", "image_size"),
        "model": ("modality", "width", "knowledge_transfer"),
        "training": ("seed", "batch_size", "epochs", "learning_rate", "device", "output_dir"),
    }.items():
        absent = [key for key in keys if key not in config[section]]
        if absent:
            raise ValueError(f"Configuration section '{section}' is missing keys: {absent}")
    if config["dataset"]["num_classes"] <= 0:
        raise ValueError("dataset.num_classes must be positive.")
    if config["model"]["modality"] not in {"rgb", "depth", "rgbd"}:
        raise ValueError("model.modality must be 'rgb', 'depth', or 'rgbd'.")
    if len(config["dataset"]["image_size"]) != 2 or min(config["dataset"]["image_size"]) <= 0:
        raise ValueError("dataset.image_size must contain two positive dimensions.")
    return config
