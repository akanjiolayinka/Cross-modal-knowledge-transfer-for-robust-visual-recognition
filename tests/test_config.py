import tempfile
import unittest
from pathlib import Path

from utils.config import load_config


class ConfigTest(unittest.TestCase):
    def test_loads_valid_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("dataset:\n  num_classes: 3\nmodel: {}\n", encoding="utf-8")
            self.assertEqual(load_config(path)["dataset"]["num_classes"], 3)

    def test_missing_required_section_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("model: {}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset"):
                load_config(path)
