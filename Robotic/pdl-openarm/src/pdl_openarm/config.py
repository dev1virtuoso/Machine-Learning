"""Configuration objects and YAML loading.

Every configuration object is a frozen dataclass so that a run is fully
described by the values stored next to its artifacts.  ``load_config`` merges
a YAML file over the dataclass defaults.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


def dataclass_from_dict(cls: type, data: dict[str, Any]):
    """Recursively instantiate a (nested) dataclass from a plain dict."""
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = hints[f.name]
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[f.name] = dataclass_from_dict(hint, value)
        elif get_origin(hint) is tuple and isinstance(value, list):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


# --------------------------------------------------------------------------- #
# simulation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ToolSpec:
    """Series-elastic force-sensing tool bolted to the right flange.

    The tool is a compliant pad: a foam tip slides on a prismatic joint against
    a collar, spring ``stiffness`` N/m with ``stroke`` m of travel.  Compression
    is therefore a direct, visible transducer of the axial contact force, which
    is exactly the condition PDL is designed for (force information present in
    the observation, but not organised in the representation).
    """

    mount_z: float = 0.030          # collar centre, distance from the flange
    collar_half_len: float = 0.014
    collar_radius: float = 0.022
    shaft_length: float = 0.070     # rigid shaft from collar bottom to foam top
    shaft_radius: float = 0.010
    foam_length: float = 0.090      # compliant foam, slides on the SEA joint
    tip_radius: float = 0.020
    stroke: float = 0.045
    stiffness: float = 2500.0
    damping: float = 30.0
    tip_mass: float = 0.08

    @property
    def flange_to_tip(self) -> float:
        """Distance from the flange origin to the uncompressed tip face (m).

        0.200 m: the probe reaches 11 cm past the closed gripper jaws, so only
        the foam tip can touch the plate.
        """
        return self.mount_z + self.collar_half_len + self.shaft_length + self.foam_length


@dataclass(frozen=True)
class PadSpec:
    """Vertical force plate: the contact target the tool presses along +x.

    A plate on a post, facing the arm.  Pressing horizontally means the tool
    can stay along the gripper axis (its natural direction) for the whole
    episode, so the wrist never has to leave its comfortable range and the tool
    never approaches the arm's own collision geometry.
    """

    x: float = 0.660            # front face of the plate
    y: float = -0.165
    z: float = 1.118            # plate centre height
    half_w: float = 0.070
    half_h: float = 0.070
    thickness: float = 0.020
    friction: tuple[float, float, float] = (1.0, 0.02, 0.001)

    @property
    def face_center(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class CameraSpec:
    name: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 38.0
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)


def default_cameras() -> tuple[CameraSpec, ...]:
    return (
        # Close third-person view of tool and pad: the compression is legible.
        CameraSpec("cam_side", (0.520, -0.450, 1.300), (0.665, -0.165, 1.115), 32.0),
        # Head-height view from above the plate: a different vantage point of
        # the same physical scene (used for cross-view robustness checks).
        CameraSpec("cam_above", (0.550, -0.520, 1.520), (0.660, -0.165, 1.110), 34.0),
        # Context view of the whole cell workspace.
        CameraSpec("cam_wide", (0.90, -0.72, 1.58), (0.40, -0.16, 1.05), 55.0),
    )


@dataclass(frozen=True)
class SceneConfig:
    pad: PadSpec = field(default_factory=PadSpec)
    tool: ToolSpec = field(default_factory=ToolSpec)
    cameras: tuple[CameraSpec, ...] = field(default_factory=default_cameras)
    table_top: float = 1.005
    offscreen_size: int = 1024
    primary_camera: str = "cam_side"
    occlusion_camera: str = "cam_above"

    @property
    def pad_top(self) -> float:
        return self.table_top


@dataclass(frozen=True)
class EnvConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    control_dt: float = 0.002
    render_size: int = 128
    record_hz: float = 30.0
    settle_time: float = 0.30
    traverse_time: float = 0.55
    descend_time: float = 0.40
    press_time: float = 0.80
    hold_time: float = 0.60
    retract_time: float = 0.40
    hover_gap: float = 0.120
    pregrasp_gap: float = 0.015
    approach_speed: float = 0.020      # m/s, touch phase
    control_mode: str = "pd_torque"      # "pd_torque" (computed torque) | "servo"
    stiffness_scale: float = 20.0        # PD stiffness per N.m of joint torque limit
    damping_ratio: float = 0.08          # kd = damping_ratio * kp
    gravity_compensation: bool = True    # feed-forward qfrc_bias
    admittance_gain: float = 1.2e-2      # m / (N s)
    max_descend_speed: float = 0.12      # m/s
    force_safety_factor: float = 1.6
    max_force: float = 70.0

    @property
    def substeps(self) -> int:
        """Physics steps per control step (physics timestep comes from the cell)."""
        return 2


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DataConfig:
    force_setpoints: tuple[float, ...] = (4.0, 5.6, 8.0, 11.0, 16.0, 22.0, 31.0, 45.0)
    n_templates: int = 24
    n_hold_frames: int = 12
    n_press_frames: int = 12
    n_descend_frames: int = 6
    pad_jitter_xy: float = 0.012
    pad_jitter_yaw: float = 0.20      # rad
    camera_jitter_pos: float = 0.020  # m, per-template camera displacement
    camera_jitter_deg: float = 3.0    # deg, per-template camera rotation
    light_jitter: float = 0.15        # +-15% key light intensity
    distractor_xy: tuple[float, float] = (0.52, 0.05)
    seed: int = 20261129
    out_dir: str = "artifacts/data/tier1"
    validity_tol: float = 0.12        # relative force-tracking tolerance for a valid episode
    render_occluded: bool = False     # also render the occlusion camera into a sibling dir


# --------------------------------------------------------------------------- #
# PDL
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PDLConfig:
    n_dimensions: int = 1             # m: force magnitude only for the benchmark
    beta: float = 0.10                # DEL weight
    lam: float = 1.0                  # purity weight inside DEL
    gamma: float = 0.01               # orthonormality regulariser weight
    rank_margin: float = 0.05         # tau for the rank-based (Tier-3) variant
    beta_null: float = 1.00           # weight of the equal-force cross-context constraint
    null_pair_fraction: float = 0.40  # share of training pairs that are cross-context nulls
    loss_kind: str = "exact"          # "exact" | "rank"
    init_kind: str = "probe"          # "random" | "pca" | "probe"
    reorthonormalize_every: int = 50  # steps, 0 disables


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 64
    image_size: int = 128
    n_frames: int = 2                 # temporal stack fed to the encoder
    width: int = 24                   # base channel width
    task: str = "onset"               # "onset" | "regress" | "none"
    force_input: bool = False         # modality-injection baseline


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 24
    batch_size: int = 48
    lr_encoder: float = 3.0e-4
    lr_direction: float = 1.0e-2
    weight_decay: float = 1.0e-4
    seed: int = 0
    frozen_encoder: bool = False
    grad_clip: float = 1.0
    patience: int = 8
    out_dir: str = "artifacts/runs"


@dataclass(frozen=True)
class EvalConfig:
    ridge_alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    n_permutations: int = 100
    n_bootstrap: int = 500
    in_range_max: float = 22.0        # probe is fit on F <= in_range_max
    n_train_templates: int = 18       # disjoint template splits
    n_val_templates: int = 3
    test_ratio: float = 0.25
    seed: int = 0


@dataclass(frozen=True)
class RunConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    data: DataConfig = field(default_factory=DataConfig)
    pdl: PDLConfig = field(default_factory=PDLConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def load_config(path: str | Path | None = None, **overrides: Any) -> RunConfig:
    """Load a YAML config over the defaults, then apply keyword overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    cfg = dataclass_from_dict(RunConfig, data) if data else RunConfig()
    if overrides:
        cfg = dataclass_from_dict(RunConfig, {**cfg.to_dict(), **overrides})
    return cfg
