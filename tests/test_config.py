"""Configuration loader tests (defined for future execution)."""

from pathlib import Path

import pytest

from utils.config import load_config


def test_loads_rgbd_configuration() -> None:
    config = load_config(Path(__file__).parents[1] / "configs" / "rgbd.yaml")

    assert config["model"]["modality"] == "rgbd"
    assert config["dataset"]["num_classes"] > 0


def test_rejects_missing_configuration(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(tmp_path / "missing.yaml")
