"""Named, minimal configuration overrides for component ablations."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def apply_ablation(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return a copied configuration with one supported component disabled."""
    updated = deepcopy(config)
    if name == "no_knowledge_transfer":
        updated["model"]["knowledge_transfer"] = False
    elif name == "no_distillation":
        updated["loss"]["distillation_weight"] = 0.0
    elif name == "no_modality_dropout":
        updated["training"]["modality_dropout"] = 0.0
    else:
        raise ValueError(f"Unsupported ablation: {name!r}.")
    return updated
