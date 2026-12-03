"""Small YAML configuration loader with explicit top-level validation."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    for section in ("dataset", "model"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Configuration requires a {section!r} mapping.")
    if "num_classes" not in config["dataset"]:
        raise ValueError("Configuration dataset.num_classes is required.")
    return config
