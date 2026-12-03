"""Utilities for saving indexed segmentation predictions as colour images."""

from pathlib import Path

import numpy as np
from PIL import Image
from torch import Tensor


def save_prediction(prediction: Tensor, path: str | Path, num_classes: int) -> None:
    """Save one class-index map using a deterministic generated palette."""
    if not 1 <= num_classes <= 256:
        raise ValueError("Palette PNG output requires num_classes between 1 and 256.")
    array = prediction.detach().cpu().numpy().astype(np.uint8)
    palette = np.zeros((256, 3), dtype=np.uint8)
    for class_id in range(min(num_classes, 256)):
        value = class_id
        red = green = blue = 0
        for bit in range(8):
            red |= ((value >> 0) & 1) << (7 - bit)
            green |= ((value >> 1) & 1) << (7 - bit)
            blue |= ((value >> 2) & 1) << (7 - bit)
            value >>= 3
        palette[class_id] = (red, green, blue)
    image = Image.fromarray(array, mode="P")
    image.putpalette(palette.reshape(-1).tolist())
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
