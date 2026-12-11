"""YAML deployment configuration: dataclasses, defaults, and strict validation.

A deployment is described by one YAML file with six sections::

    robot:      which OpenArm variant (version/side, or an explicit spec key)
    controller: PD gains, gravity compensation, soft start, torque authority
    runtime:    control rate, duration, settle time, pacing, log directory
    safety:     every field of :class:`icl_lora.hardware.safety.SafetyConfig`
    backend:    mock | mujoco | ros2 plus backend-specific options
    reference:  a held pose or a recorded trajectory
    checkpoint: path to the adapter checkpoint (relative to the YAML file)

Everything has a sensible default, so the minimal configuration that can run
on the mock backend is::

    robot: {version: v2, side: left}
    backend: {type: mock}
    checkpoint: /path/to/checkpoint.npz

Unknown sections and unknown keys are hard errors: a silently ignored safety
knob is worse than a startup failure on a robot.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..hardware.base import RobotBackend
from ..hardware.mock import MockBackend
from ..hardware.mujoco_backend import MuJoCoBackend
from ..hardware.ros2_backend import Ros2Backend
from ..hardware.safety import SafetyConfig
from ..hardware.types import CommandMode
from ..openarm.controller import ControllerConfig
from ..openarm.spec import ARM_SPECS, ArmSpec, available_arms, load_arm
from .checkpoint import AdapterCheckpoint
from .policy import HoldReference, LinearAdapterPolicy, ReferenceProvider, TrajectoryReference


class ConfigError(ValueError):
    """A deployment configuration is invalid or inconsistent."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_keys(data: dict, allowed: set[str] | tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {unknown}; allowed keys are {sorted(allowed)}"
        )


def _as_mapping(raw: Any, where: str) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
    return raw


def _build_from_fields(data: dict, cls: type, where: str) -> Any:
    """Instantiate a dataclass from a mapping, rejecting unknown keys."""
    provided = {f.name: f for f in fields(cls)}
    _check_keys(data, set(provided), where)
    return cls(**data)


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file, used to record exactly which checkpoint ran."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_finite(value: Any, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: expected a number, got {value!r}") from exc
    if not np.isfinite(number) or number <= 0.0:
        raise ConfigError(f"{where}: expected a positive finite number, got {number!r}")
    return number


# ---------------------------------------------------------------------------
# robot
# ---------------------------------------------------------------------------


@dataclass
class RobotConfig:
    """Which arm the runtime drives.

    Attributes:
        version: hardware revision, ``"v1"`` or ``"v2"``.
        side: ``"left"`` or ``"right"``.
        spec: explicit specification key (e.g. ``"v2_left"``) that overrides
            ``version``/``side``.
    """

    version: str = "v2"
    side: str = "left"
    spec: str | None = None

    def __post_init__(self) -> None:
        if self.spec is not None:
            if self.spec not in ARM_SPECS:
                raise ConfigError(
                    f"robot: unknown spec {self.spec!r}; available: {available_arms()}"
                )
            return
        if self.version not in ("v1", "v2"):
            raise ConfigError(f"robot: version must be 'v1' or 'v2', got {self.version!r}")
        if self.side not in ("left", "right"):
            raise ConfigError(f"robot: side must be 'left' or 'right', got {self.side!r}")

    def build_spec(self) -> ArmSpec:
        if self.spec is not None:
            return ARM_SPECS[self.spec]
        return load_arm(self.version, self.side)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------


@dataclass
class ControllerSection:
    """Joint-space PD controller configuration (torque-mode path).

    Attributes:
        kp: proportional gains, N m / rad.  ``None`` uses
            :meth:`ArmSpec.suggested_gains` (8 x torque limit).
        kd: derivative gains, N m s / rad.  ``None`` uses 0.03 x ``kp``.
        gravity_compensation: feed-forward the exact gravity torque.
        inertia_compensation: feed-forward ``M(q) qdd_des``.
        coriolis_compensation: feed-forward ``C(q, qd) qd``.
        friction_compensation: feed-forward the identified friction.
        torque_scale: fraction of the torque limit the controller may use.
        soft_start_time: seconds over which the torque authority ramps from 0.
    """

    kp: list[float] | None = None
    kd: list[float] | None = None
    gravity_compensation: bool = True
    inertia_compensation: bool = False
    coriolis_compensation: bool = False
    friction_compensation: bool = False
    torque_scale: float = 0.95
    soft_start_time: float = 2.0

    def __post_init__(self) -> None:
        if self.kp is not None:
            self.kp = [float(v) for v in np.asarray(self.kp, dtype=float).reshape(-1)]
        if self.kd is not None:
            self.kd = [float(v) for v in np.asarray(self.kd, dtype=float).reshape(-1)]
        if self.kp is not None and self.kd is not None and len(self.kp) != len(self.kd):
            raise ConfigError("controller: kp and kd must have the same length")
        if not 0.0 < float(self.torque_scale) <= 1.0:
            raise ConfigError("controller: torque_scale must be in (0, 1]")
        _positive_finite(self.soft_start_time, "controller.soft_start_time")
        if float(self.soft_start_time) < 0:
            raise ConfigError("controller: soft_start_time must be non-negative")

    def build(self, spec: ArmSpec) -> ControllerConfig:
        """Resolve defaults against the arm and return the controller config."""
        default_kp, default_kd = spec.suggested_gains()
        kp = default_kp if self.kp is None else np.asarray(self.kp, dtype=float)
        kd = default_kd if self.kd is None else np.asarray(self.kd, dtype=float)
        if kp.shape != (spec.n_joints,) or kd.shape != (spec.n_joints,):
            raise ConfigError(
                f"controller: gains must have {spec.n_joints} entries, "
                f"got kp{list(np.shape(kp))} kd{list(np.shape(kd))}"
            )
        if not np.all(np.isfinite(kp)) or not np.all(np.isfinite(kd)):
            raise ConfigError("controller: gains must be finite")
        if np.any(kp < 0) or np.any(kd < 0):
            raise ConfigError("controller: gains must be non-negative")
        if not np.any(kp > 0):
            raise ConfigError("controller: at least one proportional gain must be positive")
        return ControllerConfig(
            kp=kp,
            kd=kd,
            gravity_compensation=bool(self.gravity_compensation),
            inertia_compensation=bool(self.inertia_compensation),
            coriolis_compensation=bool(self.coriolis_compensation),
            friction_compensation=bool(self.friction_compensation),
            torque_scale=float(self.torque_scale),
            soft_start_time=float(self.soft_start_time),
        )

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------


@dataclass
class RuntimeSection:
    """The fixed-rate control loop configuration.

    Attributes:
        rate_hz: control rate in Hz.  The period is ``1 / rate_hz``.
        duration_s: total run length in seconds, including the settle phase.
        settle_s: initial move-to-reference phase during which the policy is
            not engaged; the runtime drives the arm to ``reference.at(0)``.
        real_time: pace the loop against the monotonic clock.  ``False`` runs
            as fast as the CPU allows (CI, MuJoCo dry runs).
        log_dir: directory under which one timestamped run directory is made.
        command_mode: ``"position"``, ``"velocity"``, or ``"torque"``.
    """

    rate_hz: float = 100.0
    duration_s: float = 10.0
    settle_s: float = 0.5
    real_time: bool = True
    log_dir: str = "results/deploy"
    command_mode: str = "position"

    def __post_init__(self) -> None:
        _positive_finite(self.rate_hz, "runtime.rate_hz")
        _positive_finite(self.duration_s, "runtime.duration_s")
        try:
            settle = float(self.settle_s)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"runtime.settle_s: expected a number, got {self.settle_s!r}") from exc
        if settle < 0:
            raise ConfigError("runtime.settle_s must be non-negative")
        if settle >= float(self.duration_s):
            raise ConfigError("runtime.settle_s must be smaller than runtime.duration_s")
        self.command_mode_enum()

    @property
    def control_dt(self) -> float:
        return 1.0 / float(self.rate_hz)

    def command_mode_enum(self) -> CommandMode:
        try:
            return CommandMode(str(self.command_mode).lower())
        except ValueError as exc:
            raise ConfigError(
                f"runtime.command_mode must be one of "
                f"{[mode.value for mode in CommandMode]}, got {self.command_mode!r}"
            ) from exc

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------

#: Keyword options each backend constructor accepts from YAML.  The command
#: mode is injected from ``runtime.command_mode``, not configured here.
BACKEND_OPTIONS: dict[str, set[str]] = {
    "mock": {
        "control_dt",
        "tracking_time_constant",
        "gravity",
        "seed",
        "initial_q",
        "state_noise",
        "velocity_noise",
        "freeze_states",
        "invalid_state",
        "duplicate_last_state",
        "overcurrent_scale",
        "position_torque_gain",
        "plant_inertia",
        "torque_substeps",
    },
    "mujoco": {
        "control_dt",
        "physics_dt",
        "scene",
        "self_collision",
        "base_height",
        "initial_q",
        "variant",
        "render_every",
        "render_width",
        "render_height",
        "render_camera",
        "max_frames",
    },
    "ros2": {
        "node_name",
        "joint_names",
        "state_topic",
        "command_topic",
        "controller_name",
        "qos_depth",
        "state_timeout",
        "namespace",
        "enable_controller_switch",
        "controller_manager_service",
        "connect_timeout",
    },
}


@dataclass
class BackendSection:
    """Which backend to drive and its backend-specific options.

    Attributes:
        type: ``"mock"``, ``"mujoco"`` or ``"ros2"``.
        options: backend-specific keyword arguments; validated per backend.
    """

    type: str = "mock"
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.type = str(self.type).lower()
        if self.type not in BACKEND_OPTIONS:
            raise ConfigError(
                f"backend.type must be one of {sorted(BACKEND_OPTIONS)}, got {self.type!r}"
            )
        _check_keys(
            dict(self.options),
            BACKEND_OPTIONS[self.type],
            f"backend ({self.type})",
        )

    def build(self, spec: ArmSpec, command_mode: CommandMode) -> RobotBackend:
        options = dict(self.options)
        mode = command_mode
        if self.type == "mock":
            return MockBackend(spec, mode=mode, **options)
        if self.type == "mujoco":
            if mode is CommandMode.VELOCITY:
                raise ConfigError(
                    "backend mujoco: velocity mode is not emulated; use position or torque"
                )
            return MuJoCoBackend(spec, mode=mode, **options)
        if mode is CommandMode.TORQUE:
            raise ConfigError(
                "backend ros2: the forward_command_controller deployment does not expose a "
                "torque interface; use position (or velocity with a velocity controller)"
            )
        return Ros2Backend(spec, mode=mode, **options)

    def to_dict(self) -> dict:
        return {"type": self.type, "options": dict(self.options)}


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------


@dataclass
class ReferenceSection:
    """What the policy is asked to track.

    Attributes:
        type: ``"hold"`` (a static joint pose) or ``"trajectory"`` (a recorded
            ``.npz`` with a ``q`` array, optionally ``qd`` and ``dt``).
        q: explicit hold pose (7 rad values).  ``None`` holds the arm's home
            configuration.
        home: alias for "hold the home configuration" (the default).
        file: trajectory file path, resolved relative to the YAML file.
        dt: trajectory sampling period if the file does not carry one.
    """

    type: str = "hold"
    q: list[float] | None = None
    home: bool = False
    file: str | None = None
    dt: float = 0.01

    def __post_init__(self) -> None:
        self.type = str(self.type).lower()
        if self.type not in ("hold", "trajectory"):
            raise ConfigError(
                f"reference.type must be 'hold' or 'trajectory', got {self.type!r}"
            )
        if self.q is not None:
            self.q = [float(v) for v in np.asarray(self.q, dtype=float).reshape(-1)]
            if self.type != "hold":
                raise ConfigError("reference.q is only valid for reference.type: hold")
        if self.type == "trajectory":
            if not self.file:
                raise ConfigError("reference.file is required for reference.type: trajectory")
            if self.q is not None:
                raise ConfigError("reference.q cannot be combined with a trajectory")
        _positive_finite(self.dt, "reference.dt")

    def build(self, spec: ArmSpec, base_dir: str | Path) -> ReferenceProvider:
        if self.type == "hold":
            if self.q is None:
                q = np.asarray(spec.home_q, dtype=float)
            else:
                q = np.asarray(self.q, dtype=float)
                if q.shape != (spec.n_joints,):
                    raise ConfigError(
                        f"reference.q must have {spec.n_joints} entries, got {q.size}"
                    )
                if not spec.within_limits(q, margin=0.0).all():
                    raise ConfigError(
                        "reference.q is outside the joint limits; "
                        f"limits are lower={spec.lower_limits.tolist()} upper={spec.upper_limits.tolist()}"
                    )
            return HoldReference(spec, q)
        path = Path(self.file)  # type: ignore[arg-type]
        if not path.is_absolute():
            path = Path(base_dir) / path
        if not path.exists():
            raise ConfigError(f"reference.file does not exist: {path}")
        return TrajectoryReference.from_file(spec, path)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# safety
# ---------------------------------------------------------------------------


def _parse_safety(raw: dict) -> SafetyConfig:
    allowed = {f.name for f in fields(SafetyConfig)}
    _check_keys(raw, allowed, "safety")
    return SafetyConfig(**raw)


# ---------------------------------------------------------------------------
# top-level configuration
# ---------------------------------------------------------------------------

TOP_LEVEL_KEYS = {
    "robot",
    "controller",
    "runtime",
    "safety",
    "backend",
    "reference",
    "checkpoint",
}


@dataclass
class DeployConfig:
    """A complete, validated deployment configuration."""

    robot: RobotConfig = field(default_factory=RobotConfig)
    controller: ControllerSection = field(default_factory=ControllerSection)
    runtime: RuntimeSection = field(default_factory=RuntimeSection)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    backend: BackendSection = field(default_factory=BackendSection)
    reference: ReferenceSection = field(default_factory=ReferenceSection)
    checkpoint: str | None = None
    source_path: Path | None = None

    # ------------------------------------------------------------------
    # Derived objects
    # ------------------------------------------------------------------

    @property
    def source_dir(self) -> Path:
        if self.source_path is None:
            return Path.cwd()
        return Path(self.source_path).parent

    def build_spec(self) -> ArmSpec:
        return self.robot.build_spec()

    def checkpoint_path(self) -> Path | None:
        if not self.checkpoint:
            return None
        path = Path(self.checkpoint)
        if not path.is_absolute():
            path = self.source_dir / path
        return path

    def build_backend(self, spec: ArmSpec) -> RobotBackend:
        mode = self.runtime.command_mode_enum()
        backend = self.backend.build(spec, mode)
        if mode not in backend.supported_modes:
            raise ConfigError(
                f"backend {self.backend.type!r} does not support command mode {mode.value!r}; "
                f"supported: {[m.value for m in backend.supported_modes]}"
            )
        return backend

    def build_policy(self, spec: ArmSpec) -> LinearAdapterPolicy:
        path = self.checkpoint_path()
        if path is None:
            raise ConfigError(
                "checkpoint: no checkpoint configured; set 'checkpoint:' in the YAML file "
                "or pass --checkpoint"
            )
        if not path.exists():
            raise ConfigError(f"checkpoint does not exist: {path}")
        checkpoint = AdapterCheckpoint.load(path)
        policy = LinearAdapterPolicy(checkpoint, spec)
        return policy

    def build_reference(self, spec: ArmSpec) -> ReferenceProvider:
        return self.reference.build(spec, self.source_dir)

    def checkpoint_info(self) -> dict:
        """Metadata block for logs (also used by ``deploy info`` / ``doctor``)."""
        path = self.checkpoint_path()
        info: dict[str, Any] = {"path": None if path is None else str(path)}
        if path is None or not path.exists():
            info["exists"] = False
            return info
        info["exists"] = True
        info["sha256"] = file_digest(path)
        try:
            checkpoint = AdapterCheckpoint.load(path)
        except (ValueError, OSError) as exc:
            info["error"] = str(exc)
            return info
        info.update(
            {
                "n_actions": checkpoint.n_actions,
                "n_features": checkpoint.n_features,
                "rank": checkpoint.rank,
                "delta_fro": checkpoint.delta_fro,
                "feature": checkpoint.feature.to_dict(),
                "robot": checkpoint.meta.get("robot", {}),
            }
        )
        return info

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def check(self, spec: ArmSpec) -> list[str]:
        """Return cross-field validation problems (empty means valid)."""
        problems: list[str] = []
        n = spec.n_joints
        margin = float(self.safety.limit_margin)
        if np.any(spec.lower_limits + margin >= spec.upper_limits - margin):
            problems.append(
                f"safety.limit_margin={margin} leaves no room inside the joint limits for joints "
                f"{[i + 1 for i in np.where(spec.lower_limits + margin >= spec.upper_limits - margin)[0]]}"
            )
        if not (
            np.all(np.isfinite(spec.lower_limits))
            and np.all(np.isfinite(spec.upper_limits))
            and np.all(spec.lower_limits < spec.upper_limits)
        ):
            problems.append("robot joint limits are not finite/ordered")
        if np.any(spec.torque_limits <= 0):
            problems.append("robot torque limits must be positive")
        if np.any(spec.velocity_limits <= 0) or np.any(spec.accel_limits <= 0):
            problems.append("robot velocity/acceleration limits must be positive")
        home = np.asarray(spec.home_q, dtype=float)
        if home.shape != (n,) or not np.all(spec.within_limits(home)):
            problems.append("robot home configuration is outside the joint limits")
        try:
            self.controller.build(spec)
        except ConfigError as exc:
            problems.append(str(exc))
        try:
            mode = self.runtime.command_mode_enum()
            if mode not in (CommandMode.POSITION, CommandMode.VELOCITY, CommandMode.TORQUE):
                problems.append(f"unsupported command mode {mode!r}")
            if self.backend.type == "ros2" and mode is CommandMode.TORQUE:
                problems.append("backend ros2 cannot command torque through the position controller")
            if self.backend.type == "mujoco" and mode is CommandMode.VELOCITY:
                problems.append("backend mujoco does not emulate a velocity interface")
        except ConfigError as exc:
            problems.append(str(exc))
        if float(self.safety.overcurrent_ratio) <= 1.0:
            problems.append("safety.overcurrent_ratio must exceed 1.0 to be a meaningful trip")
        if float(self.safety.max_command_delta) >= float(np.min(spec.upper_limits - spec.lower_limits)):
            problems.append("safety.max_command_delta is larger than the smallest joint range")
        return problems

    def validate(self, spec: ArmSpec) -> None:
        problems = self.check(spec)
        if problems:
            raise ConfigError("invalid deployment configuration:\n  - " + "\n  - ".join(problems))

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "robot": self.robot.to_dict(),
            "controller": self.controller.to_dict(),
            "runtime": self.runtime.to_dict(),
            "safety": dataclasses.asdict(self.safety),
            "backend": self.backend.to_dict(),
            "reference": self.reference.to_dict(),
            "checkpoint": str(self.checkpoint_path()) if self.checkpoint else None,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> DeployConfig:
    """Parse and validate one deployment YAML file."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"configuration file does not exist: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        raw = {}
    raw = _as_mapping(raw, str(path))
    _check_keys(raw, TOP_LEVEL_KEYS, str(path))

    robot = _build_from_fields(_as_mapping(raw.get("robot"), "robot"), RobotConfig, "robot")
    controller = _build_from_fields(
        _as_mapping(raw.get("controller"), "controller"), ControllerSection, "controller"
    )
    runtime = _build_from_fields(
        _as_mapping(raw.get("runtime"), "runtime"), RuntimeSection, "runtime"
    )
    safety = _parse_safety(_as_mapping(raw.get("safety"), "safety"))
    backend_raw = dict(_as_mapping(raw.get("backend"), "backend"))
    backend_type = backend_raw.pop("type", "mock")
    backend = BackendSection(type=str(backend_type), options=backend_raw)
    reference = _build_from_fields(
        _as_mapping(raw.get("reference"), "reference"), ReferenceSection, "reference"
    )
    checkpoint = raw.get("checkpoint")
    if checkpoint is not None and not isinstance(checkpoint, str):
        raise ConfigError(f"checkpoint: expected a path string, got {type(checkpoint).__name__}")
    config = DeployConfig(
        robot=robot,
        controller=controller,
        runtime=runtime,
        safety=safety,
        backend=backend,
        reference=reference,
        checkpoint=checkpoint,
        source_path=path,
    )
    return config


__all__ = [
    "BACKEND_OPTIONS",
    "BackendSection",
    "ConfigError",
    "ControllerSection",
    "DeployConfig",
    "ReferenceSection",
    "RobotConfig",
    "RuntimeSection",
    "file_digest",
    "load_config",
]
