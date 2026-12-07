"""Typed configuration objects and YAML loading with dot-path overrides."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "SimCfg",
    "DataCfg",
    "ModelCfg",
    "PretrainCfg",
    "AdaptCfg",
    "SweepCfg",
    "Config",
    "load_config",
]


@dataclass
class SimCfg:
    horizon: int = 40
    init_jitter: float = 0.20
    noise: float = 0.0
    dq_max: float = 0.06
    kp: float = 0.6
    kw: float = 0.5


@dataclass
class DataCfg:
    dir: str = "data"
    source_arm: str = "S6"
    target_arm: str = "T7"
    n_goals_train: int = 240
    n_goals_eval: int = 160
    n_source: int = 320
    n_target: int = 120
    eval_episodes: int = 60
    seed_goal_train: int = 0
    seed_goal_eval: int = 1000
    seed_source: int = 1
    seed_target: int = 2
    seed_eval: int = 3


@dataclass
class ModelCfg:
    image_size: int = 64
    patch_size: int = 8
    d_model: int = 64
    depth: int = 2
    n_heads: int = 4
    mlp_ratio: int = 4
    text_dim: int = 32
    max_text_len: int = 8
    vocab_size: int = 13
    proprio_dim: int = 33
    use_target_pose: bool = True
    canonical_dim: int = 6
    joint_dim: int = 6
    dropout: float = 0.0
    lora_scope: str = "head"          # head | head+blocks
    lora_targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")


@dataclass
class PretrainCfg:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    aux_z_weight: float = 0.05
    aux_xy_weight: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 5
    eval_episodes: int = 30
    num_workers: int = 0
    warmup_frac: float = 0.05


@dataclass
class AdaptCfg:
    epochs: int = 20
    batch_size: int = 128
    lr_projection: float = 1e-2
    lr_lora: float = 5e-3
    lr_gripper: float = 3e-3
    weight_decay: float = 1e-4
    aux_z_weight: float = 0.05
    aux_xy_weight: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 5
    eval_episodes: int = 30
    num_workers: int = 0
    warmup_frac: float = 0.05


@dataclass
class SweepCfg:
    rp: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])
    rl: list[int] = field(default_factory=lambda: [0, 1, 2, 4, 8, 16])
    epochs: int = 20
    eval_episodes: int = 60
    scope: str = "head"


@dataclass
class Config:
    seed: int = 0
    device: str = "auto"
    output_dir: str = "runs"
    sim: SimCfg = field(default_factory=SimCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    pretrain: PretrainCfg = field(default_factory=PretrainCfg)
    adapt: AdaptCfg = field(default_factory=AdaptCfg)
    sweep: SweepCfg = field(default_factory=SweepCfg)


def _build(cls, data: dict[str, Any]):
    """Recursively instantiate a dataclass from a dict, rejecting unknown keys."""
    if not dataclasses.is_dataclass(cls):
        return data
    hints = typing.get_type_hints(cls)
    field_types = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(field_types)
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name in field_types:
        if name not in data:
            continue
        value = data[name]
        ftype = hints.get(name)
        if ftype is not None and dataclasses.is_dataclass(ftype):
            value = _build(ftype, value)
        kwargs[name] = value
    return cls(**kwargs)


def _apply_override(d: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config and apply dot-path overrides (e.g. ``{"adapt.epochs": 3}``)."""
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    for k, v in (overrides or {}).items():
        _apply_override(raw, k, v)
    return _build(Config, raw)


def to_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
