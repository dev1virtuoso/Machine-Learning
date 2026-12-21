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
class GripperSpec:
    """Galbot parallel-jaw gripper mounted on the OpenArm right flange.

    Geometry and dynamics come from the vendored official description
    (``vendor/galbot_gripper``): drive hinge ``right_gripper_joint`` in
    ``[0, 1.703]`` rad, TCP at 0.1465 m, actuator kp = 200, kv = 0.35, torque
    limit ±3.825 N·m.  ``0 rad`` is fully open (~0.125 m between the finger
    faces), ``1.703 rad`` is fully closed.

    ``mount_quat`` orients the gripper base on the OpenArm flange so that the
    Galbot approach axis (+x, towards the fingers) is the flange approach
    (-z) and the finger opening axis (+y) is the flange +y.  At the home
    posture that makes the gripper point along world +x with the fingers
    opening along world ±y: it can close around a vertical cylinder standing
    on the cell table.
    """

    mount_quat: tuple[float, float, float, float] = (0.70710678, 0.0, 0.70710678, 0.0)
    open_angle: float = 0.0
    close_angle: float = 1.703
    kp: float = 200.0
    kv: float = 0.35
    torque_limit: float = 12.0         # N·m; the stock Galbot value 3.825 caps grip force at ~21 N
    finger_face_y: float = 0.0055      # |finger-local y| of the inner blade face
    open_width: float = 0.125          # gap between the inner faces, fully open (m)
    close_width: float = 0.0023        # gap, fully closed (m)
    standoff: float = 0.020            # spacer between the flange and the gripper palm (m)
    pad_gap_slope: float = 0.0617      # d(pad-surface gap)/d(hinge angle), measured from the official link geometry (m/rad)


@dataclass(frozen=True)
class SiliconeSpec:
    """Soft silicone pad bonded to the inner face of each finger.

    Two pads (one per finger) are the only compliant element and the only force
    transducer: each pad is a box on a prismatic spring joint along the closing
    axis, so the grip force is ``F = k * (x_left + x_right)`` with ``x`` the visible
    compression.  The numbers match a 12 mm sheet of Shore 00-30 silicone cut to
    26 x 18 mm (see docs/SILICONE.md): equivalent stiffness
    ``k = E*A/t ~ 120 kPa * 26*18 mm^2 / 12 mm ~ 4.7 kN/m`` per pad.

    ``face_y``, ``center_x`` locate the pad in the finger's local frame (the
    finger body frame at the reference grasp angle).
    """

    thickness: float = 0.0120
    width: float = 0.0180          # finger-local z
    length: float = 0.0260         # finger-local x
    stiffness: float = 4700.0      # N/m per pad
    damping: float = 8.0
    stroke: float = 0.0065
    friction: tuple[float, float, float] = (1.2, 0.02, 0.001)
    face_y: float = 0.0055
    center_x: float = 0.0070
    # documented material (not used by the simulation, kept with the data)
    shore: str = "00-30"
    youngs_kpa: float = 120.0


@dataclass(frozen=True)
class ObjectSpec:
    """Rigid block standing on the cell table that the gripper picks up.

    ``half_width`` is along the closing axis (y) and is what the pads squeeze;
    ``half_depth`` is along the approach axis (x) and must stay shorter than the
    pads (26 mm), otherwise the long Galbot fingers reach the block's far face
    and pinch it with bare metal instead of silicone.
    """

    x: float = 0.660
    y: float = -0.165
    half_width: float = 0.030
    half_depth: float = 0.015
    height: float = 0.160
    grasp_height: float = 0.105        # TCP height above the table when grasping
    mass: float = 0.120
    friction: tuple[float, float, float] = (1.0, 0.02, 0.001)
    rgba: tuple[float, float, float, float] = (0.86, 0.28, 0.20, 1.0)
    width_jitter: float = 0.003


@dataclass(frozen=True)
class CameraSpec:
    name: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    fovy: float = 38.0
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)


def default_cameras() -> tuple[CameraSpec, ...]:
    return (
        # Elevated side view of the grasp: both silicone pads and their
        # compression are legible.
        CameraSpec("cam_grasp", (0.470, -0.430, 1.430), (0.655, -0.165, 1.075), 30.0),
        # Lower side view (second vantage point).
        CameraSpec("cam_side", (0.560, -0.520, 1.220), (0.655, -0.165, 1.075), 34.0),
        # Context view of the whole cell workspace.
        CameraSpec("cam_wide", (0.90, -0.72, 1.58), (0.40, -0.16, 1.05), 55.0),
    )


@dataclass(frozen=True)
class SceneConfig:
    gripper: GripperSpec = field(default_factory=GripperSpec)
    silicone: SiliconeSpec = field(default_factory=SiliconeSpec)
    object: ObjectSpec = field(default_factory=ObjectSpec)
    cameras: tuple[CameraSpec, ...] = field(default_factory=default_cameras)
    table_top: float = 1.005
    offscreen_size: int = 1024
    primary_camera: str = "cam_grasp"
    occlusion_camera: str = "cam_side"


@dataclass(frozen=True)
class EnvConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    control_dt: float = 0.002
    render_size: int = 128
    record_hz: float = 30.0
    settle_time: float = 0.30
    traverse_time: float = 0.55
    approach_time: float = 0.45
    close_time: float = 0.90
    hold_time: float = 0.60
    lift_time: float = 0.50
    lower_time: float = 0.40
    release_time: float = 0.35
    retract_time: float = 0.45
    pregrasp_gap: float = 0.110      # TCP distance in front of the grasp pose
    grasp_offset: float = 0.004      # TCP sits this far ahead of the pad centre (pads centred on the object)
    lift_height: float = 0.040       # TCP rise during the carry phase
    grip_ramp_fraction: float = 0.45  # share of close_time spent ramping to the setpoint
    grip_servo_gain: float = 0.050   # rad / (N s): integral gain of the grip-force servo
    grip_servo_max_rate: float = 1.0  # rad/s cap on the gripper command rate
    free_close_rate: float = 0.15    # rad/s while the fingers travel without contact
    preclose_rate: float = 2.5       # rad/s: open-loop pre-close during the approach
    preclose_margin: float = 0.002   # pad-surface clearance to the object after pre-close (m)
    open_rate: float = 3.0           # rad/s while releasing
    control_mode: str = "pd_torque"      # "pd_torque" (computed torque) | "servo"
    stiffness_scale: float = 20.0        # PD stiffness per N.m of joint torque limit
    damping_ratio: float = 0.08          # kd = damping_ratio * kp
    gravity_compensation: bool = True    # feed-forward qfrc_bias
    max_grip_force: float = 90.0
    object_lift_tolerance: float = 0.015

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
    n_close_frames: int = 12
    n_approach_frames: int = 6
    object_xy_jitter: float = 0.008
    object_width_jitter: float = 0.003
    camera_jitter_pos: float = 0.020  # m, per-template camera displacement
    camera_jitter_deg: float = 3.0    # deg, per-template camera rotation
    light_jitter: float = 0.15        # +-15% key light intensity
    distractor_xy: tuple[float, float] = (0.52, 0.05)
    seed: int = 20261129
    out_dir: str = "artifacts/data/tier1"
    validity_tol: float = 0.12        # relative grip-force tolerance for a valid episode
    render_occluded: bool = False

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
