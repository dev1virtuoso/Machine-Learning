"""Configuration: YAML files merged over in-code defaults.

Every entry point (CLI, HTTP service, tests) builds the same
:class:`mtg.app.GroundingSystem` from a :class:`Config`.  Defaults live here so
that ``mtg demo`` works with no configuration file at all.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

DEFAULTS: Dict[str, Any] = {
    "backend": {
        "kind": "auto",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "device": "auto",
        "dtype": "float32",
        "layers": [12, 24],
        "max_length": 512,
        "cache_dir": ".cache/hf",
        "fallback": {"kind": "hash"},
    },
    "probe": {
        "layers": [-1],
        "epochs": 40,
        "batch_size": 64,
        "lr": 0.003,
        "weight_decay": 0.01,
        "hidden": 256,
        "dropout": 0.1,
        "embed_dim": 64,
        "seed": 0,
        "device": "auto",
        "patience": 8,
        "class_weights": False,
    },
    "data": {
        "n_worlds": 60,
        "items_per_world": 15,
        "seed": 0,
        "n_entities": 3,
        "n_nouns": 2,
        "n_attributes": 2,
        "n_intransitive": 1,
        "n_transitive": 2,
        "closed_world_facts": True,
        "include_places": True,
        "include_ill_typed": True,
        "relation_density": 0.4,
        "attribute_density": 0.5,
    },
    "grounding": {
        "max_parses": 8,
        "use_probes": True,
        "use_type_probe_for_parse_selection": True,
        "type_weight": 1.0,
        "verity_threshold": 0.5,
        "uncertainty_band": 0.0,
    },
    "server": {"host": "127.0.0.1", "port": 8000},
    "paths": {
        "lexicon": "configs/lexicon/core.yaml",
        "data": "data/corpus",
        "features": "data/features",
        "probes": "artifacts/probes",
        "reports": "reports",
    },
}


def deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def project_root() -> Path:
    """Repository root (two levels above the package directory)."""
    return Path(__file__).resolve().parents[2]


class Config:
    """A thin, typed-enough wrapper around the merged configuration dict."""

    def __init__(self, data: Optional[Dict[str, Any]] = None, root: Optional[Path] = None) -> None:
        self.data = deep_merge(DEFAULTS, data or {})
        self.root = Path(root) if root else project_root()

    # -- access ------------------------------------------------------------
    def section(self, name: str) -> Dict[str, Any]:
        value = self.data.get(name, {})
        return dict(value) if isinstance(value, Mapping) else {}

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str = "") -> Path:
        raw = self.get(dotted, default)
        candidate = Path(str(raw))
        return candidate if candidate.is_absolute() else self.root / candidate

    def to_json(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)

    # -- construction ------------------------------------------------------
    @classmethod
    def load(cls, path: Optional[str | Path] = None, overrides: Optional[Mapping[str, Any]] = None) -> "Config":
        data: Dict[str, Any] = {}
        if not path:
            path = os.environ.get("MTG_CONFIG") or None
        if path:
            import yaml

            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"config file not found: {path}")
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config = cls(data)
        # environment overrides (handy for docker / CI)
        env_backend = os.environ.get("MTG_BACKEND")
        if env_backend:
            config.data["backend"]["kind"] = env_backend
        env_model = os.environ.get("MTG_MODEL_ID")
        if env_model:
            config.data["backend"]["model_id"] = env_model
        env_device = os.environ.get("MTG_DEVICE")
        if env_device:
            config.data["backend"]["device"] = env_device
        env_cache = os.environ.get("MTG_CACHE_DIR")
        if env_cache:
            config.data["backend"]["cache_dir"] = env_cache
        if overrides:
            config.data = deep_merge(config.data, dict(overrides))
        return config

    def describe(self) -> Dict[str, Any]:
        backend = self.section("backend")
        return {
            "backend": backend.get("kind"),
            "model_id": backend.get("model_id"),
            "device": backend.get("device"),
            "paths": {k: str(v) for k, v in self.section("paths").items()},
        }
