"""Typed configuration objects and YAML loading with dot-path overrides.

The configuration is organised around three physical layers:

* ``sim``      -- episode length, rate limits and the task-space expert gains;
* ``openarm``  -- the MuJoCo digital twin (MJCF, arm side, control mode,
                  camera and observation crop);
* ``data`` / ``model`` / ``pretrain`` / ``adapt`` / ``sweep`` / ``deploy`` --
  the transfer experiment and the hardware deployment recipe.

Every field can be overridden from the command line with ``--set a.b=value``.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "SimCfg",
    "OpenArmCfg",
    "DataCfg",
    "ModelCfg",
    "PretrainCfg",
    "AdaptCfg",
    "SweepCfg",
    "DeployCfg",
    "Config",
    "load_config",
    "to_dict",
]


@dataclass
class SimCfg:
    """Episode and expert-controller settings (shared by all embodiments)."""

    horizon: int = 60
    init_jitter: float = 0.20
    noise: float = 0.0
    dq_max: float = 0.10
    kp: float = 2.0
    kw: float = 1.5
    grip_dist: float = 0.05
    success_tol: float = 0.02
    converge_tol: float = 0.005


@dataclass
class OpenArmCfg:
    """OpenArm MuJoCo digital-twin settings.

    ``model`` selects the official MJCF entry point from ``openarm_mujoco``:
    ``cell`` (OpenArm Cell, default), ``bimanual`` or ``pedestal``.  A custom
    MJCF path can be supplied with ``xml``.  The task objects and the tool site
    are injected into the compiled model by :mod:`lowrank_vla.sim.openarm`, so
    the official assets stay untouched and the version is pinned by pip.
    """

    model: str = "cell"                 # cell | bimanual | pedestal
    xml: str | None = None              # explicit MJCF path (overrides model)
    arm_side: str = "right"             # right | left
    control_mode: str = "position"      # position | effort
    control_dt: float = 0.02            # seconds per VLA control step
    timestep: float | None = None       # physics timestep (None -> model value)
    tool_offset: float = -0.09          # grasp point along the EE local z axis
    camera: str = "camera_ceiling"      # official Cell camera name
    render: str = "auto"                # auto | native | numpy
    render_size: int = 320              # pre-crop render resolution (square)
    image_size: int = 128               # observation resolution
    crop: tuple[float, float, float, float] = (0.24, 0.62, -0.34, 0.07)
    add_task_objects: bool = True
    walls: bool = False                 # official launch disables wall collisions
    settle_steps: int = 100             # physics steps after reset
    max_contact_force: float = 400.0    # N, used to flag unintended collisions
    randomize_lighting: bool = False
    randomize_camera: float = 0.0       # metres of camera jitter for domain rand.


@dataclass
class DataCfg:
    dir: str = "data"
    source_arm: str = "S6"
    target_arm: str = "OPENARM"
    n_goals_train: int = 240
    n_goals_eval: int = 160
    n_source: int = 700
    n_target: int = 240
    eval_episodes: int = 60
    seed_goal_train: int = 0
    seed_goal_eval: int = 1000
    seed_source: int = 1
    seed_target: int = 2
    seed_eval: int = 3
    overwrite_cache: bool = False


@dataclass
class ModelCfg:
    image_size: int = 128
    patch_size: int = 8
    d_model: int = 64
    depth: int = 2
    n_heads: int = 4
    mlp_ratio: int = 4
    text_dim: int = 32
    max_text_len: int = 8
    vocab_size: int = 13
    #: Base proprioceptive feature width *before* the optional 3-D target pose.
    proprio_dim: int = 30
    use_target_pose: bool = True
    canonical_dim: int = 6
    joint_dim: int = 7
    dropout: float = 0.0
    lora_scope: str = "head"          # head | head+blocks | full
    lora_targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2")
    image_mean: float = 0.5
    image_std: float = 0.5


@dataclass
class PretrainCfg:
    epochs: int = 14
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    aux_z_weight: float = 0.5
    aux_xy_weight: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 5
    eval_episodes: int = 24
    num_workers: int = 0
    warmup_frac: float = 0.05


@dataclass
class AdaptCfg:
    epochs: int = 16
    batch_size: int = 128
    lr_projection: float = 1e-2
    lr_lora: float = 6e-3
    lr_gripper: float = 3e-3
    weight_decay: float = 1e-4
    aux_z_weight: float = 0.2
    aux_xy_weight: float = 0.0
    grad_clip: float = 1.0
    eval_every: int = 5
    eval_episodes: int = 24
    num_workers: int = 0
    warmup_frac: float = 0.05


@dataclass
class SweepCfg:
    #: Cells chosen from the diagnostic rho rather than a blind full grid.
    cells: list[list[int]] = field(default_factory=lambda: [[0, 0], [2, 8], [4, 8], [6, 4]])
    rp: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 6])
    rl: list[int] = field(default_factory=lambda: [0, 1, 2, 4, 8])
    epochs: int = 16
    eval_episodes: int = 48
    scope: str = "head"
    seeds: list[int] = field(default_factory=lambda: [0])
    diagnostics: str = "results/theory.json"


@dataclass
class DeployCfg:
    control_hz: float = 30.0
    max_delta: float = 0.10             # rad per control tick
    max_velocity: float = 3.5           # rad/s
    max_tracking_error: float = 0.35    # rad before abort
    max_motor_temp_c: int = 70
    watchdog_timeout_s: float = 0.5
    workspace: dict | None = None       # {"x": [..], "y": [..], "z": [..]}
    camera: str = "opencv"              # opencv | realsense | replay | null
    perception: str = "color"           # color | none (target-pose bundles)
    target_color: str = "red"
    distractor_color: str = "blue"
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    camera_crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    replay_dir: str = ""
    max_steps: int = 0
    duration_s: float = 30.0
    gripper_open: float = 0.0
    gripper_closed: float = -0.70
    can_interface: str | None = None
    openarm_config: str = "openarm_cell"
    instruction: str = "reach the red cube"
    log_dir: str = "runs/deploy"
    dry_run: bool = False


@dataclass
class Config:
    seed: int = 0
    device: str = "auto"
    output_dir: str = "runs"
    sim: SimCfg = field(default_factory=SimCfg)
    openarm: OpenArmCfg = field(default_factory=OpenArmCfg)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    pretrain: PretrainCfg = field(default_factory=PretrainCfg)
    adapt: AdaptCfg = field(default_factory=AdaptCfg)
    sweep: SweepCfg = field(default_factory=SweepCfg)
    deploy: DeployCfg = field(default_factory=DeployCfg)


# ``dataclasses.asdict`` / ``_build`` cannot round-trip tuple-typed fields from
# YAML (YAML has no tuples), so normalise them explicitly.


def _coerce(cfg: Config) -> Config:
    """Normalise mutable / tuple fields after construction."""
    if isinstance(cfg.openarm.crop, list):
        cfg.openarm.crop = tuple(float(v) for v in cfg.openarm.crop)  # type: ignore[assignment]
    if isinstance(cfg.deploy.camera_crop, list):
        cfg.deploy.camera_crop = tuple(float(v) for v in cfg.deploy.camera_crop)  # type: ignore[assignment]
    if False:
        cfg.deploy.camera_crop = tuple(float(v) for v in cfg.deploy.camera_crop)  # type: ignore[assignment]
    if isinstance(cfg.model.lora_targets, list):
        cfg.model.lora_targets = tuple(str(v) for v in cfg.model.lora_targets)  # type: ignore[assignment]
    if isinstance(cfg.sweep.cells, tuple):
        cfg.sweep.cells = [list(c) for c in cfg.sweep.cells]
    return cfg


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
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    for k, v in (overrides or {}).items():
        _apply_override(raw, k, v)
    return _coerce(_build(Config, raw))


def to_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
