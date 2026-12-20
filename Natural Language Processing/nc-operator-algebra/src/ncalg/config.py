"""Configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        payload = yaml.safe_load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return payload


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Single-run config: task + model + train (+ optional seed/suite)."""
    cfg = load_yaml(path)
    for key in ("task", "model"):
        if key not in cfg:
            raise ValueError(f"experiment config {path} is missing required key {key!r}")
    return cfg
