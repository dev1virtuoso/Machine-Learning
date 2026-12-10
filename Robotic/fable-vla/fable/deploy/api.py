"""Runtime contracts for on-robot continual adaptation.

This module is deliberately dependency-free (numpy only).  It is the seam between
four subsystems that are developed and tested independently:

    robot backend  ──read()──▶  Observation  ──▶  policy.act()  ──▶  ActionChunk
          ▲                                                              │
          └──────────────────── RobotCommand ◀── safety supervisor ◀─────┘
                                                          ▲
                                        adaptation worker ─┘  (never blocks control)

Two execution paths, one rule
-----------------------------
FABLE's admission gate is a *training-time* decision.  On a real robot it must
never sit between the control period and the actuator, because the gate cost
depends on the number of tasks, the sketch rank and the chosen rank ladder, while
a servo tick costs a fixed handful of microseconds.  The runtime therefore splits:

* **control path** (hard real-time, every tick): read state → serve the cached
  action chunk → interpolate → clamp → command.  It never allocates, never takes
  a lock that a training thread can hold for long, and never calls the gate.
* **adaptation path** (soft real-time, background): accumulate labelled samples →
  fit task moments → propose a delta → gate it → publish a new immutable adapter
  version.  The control path picks the new version up at a chunk boundary.

The two paths meet only in :class:`AdapterVersion` objects, which are immutable
and swapped atomically (see :mod:`fable.deploy.runtime.swap`).

All angles are radians, all lengths are metres, all timestamps are monotonic
nanoseconds unless the field name says otherwise.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..certify.certificate import Certificate

__all__ = [
    "FableError",
    "BackendError",
    "SafetyViolation",
    "DeadlineMissed",
    "CertificateInvalid",
    "AdapterConflict",
    "Health",
    "ControlMode",
    "RobotState",
    "RobotCapabilities",
    "RobotCommand",
    "Observation",
    "ActionChunk",
    "AdapterVersion",
    "TickReport",
    "RobotBackend",
    "VLAPolicy",
    "ActionSpace",
    "deterministic_id",
]


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
class FableError(RuntimeError):
    """Base class for every error this package raises on purpose."""


class BackendError(FableError):
    """The robot backend could not read, command or connect."""


class SafetyViolation(FableError):
    """A command or state left the declared safe envelope; the command was dropped."""


class DeadlineMissed(FableError):
    """A control tick missed its deadline (recorded, usually not raised)."""


class CertificateInvalid(FableError):
    """The forgetting certificate cannot be trusted for the proposed update."""


class AdapterConflict(FableError):
    """Two incompatible adapter versions were about to be mixed."""


# --------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------
class Health(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    SAFE_HOLD = "safe_hold"
    FAULT = "fault"
    ESTOP = "estop"


class ControlMode(str, Enum):
    """How a :class:`RobotCommand` should be interpreted by the backend."""

    JOINT_POSITION = "joint_position"
    EEF_POSE = "eef_pose"
    EEF_DELTA = "eef_delta"
    VELOCITY = "velocity"


# --------------------------------------------------------------------------------------
# Robot I/O
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RobotState:
    """One coherent snapshot of the robot.  Never mutated after construction."""

    timestamp_ns: int
    joints: np.ndarray               # (dof,) rad
    joint_velocity: np.ndarray       # (dof,) rad/s
    joint_effort: np.ndarray         # (dof,) Nm  (zeros when unsupported)
    eef_position: np.ndarray         # (3,) m, world frame
    eef_rotation: np.ndarray         # (3, 3) world-from-eef rotation matrix
    gripper: float = 0.0             # normalised [0, 1]; 0 = closed, 1 = open
    healthy: bool = True
    extra: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("joints", "joint_velocity", "joint_effort", "eef_position", "eef_rotation"):
            arr = getattr(self, name)
            if not isinstance(arr, np.ndarray):
                object.__setattr__(self, name, np.asarray(arr, dtype=np.float64))
        object.__setattr__(self, "joints", np.asarray(self.joints, dtype=np.float64).reshape(-1))
        object.__setattr__(self, "joint_velocity", np.asarray(self.joint_velocity, dtype=np.float64).reshape(-1))
        object.__setattr__(self, "joint_effort", np.asarray(self.joint_effort, dtype=np.float64).reshape(-1))
        object.__setattr__(self, "eef_position", np.asarray(self.eef_position, dtype=np.float64).reshape(3))
        rot = np.asarray(self.eef_rotation, dtype=np.float64)
        if rot.shape == (4,):  # quaternion xyzw -> rotation matrix
            rot = quaternion_to_matrix(rot)
        if rot.shape != (3, 3):
            raise ValueError(f"eef_rotation must be (3,3) or (4,), got {rot.shape}")
        object.__setattr__(self, "eef_rotation", rot)
        object.__setattr__(self, "gripper", float(np.clip(self.gripper, 0.0, 1.0)))

    @property
    def dof(self) -> int:
        return int(self.joints.shape[0])


@dataclass(frozen=True)
class RobotCapabilities:
    """Static description of what the backend can accept and report."""

    name: str
    dof: int
    joint_names: Sequence[str]
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    joint_velocity_limit: np.ndarray
    joint_effort_limit: np.ndarray
    control_modes: Sequence[ControlMode]
    has_gripper: bool = True
    gripper_joint: str = ""
    gripper_open_m: float = 0.044
    eef_frame: str = "arm_end_link"
    base_frame: str = "base_link"
    max_payload_kg: float = 4.1
    update_rate_hz: float = 100.0
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joint_names", tuple(self.joint_names))
        object.__setattr__(self, "control_modes", tuple(self.control_modes))
        for name in ("joint_lower", "joint_upper", "joint_velocity_limit", "joint_effort_limit"):
            arr = np.asarray(getattr(self, name), dtype=np.float64).reshape(-1)
            if arr.size != self.dof:
                raise ValueError(f"{name} must have {self.dof} entries, got {arr.size}")
            object.__setattr__(self, name, arr)
        if np.any(self.joint_upper <= self.joint_lower):
            raise ValueError("joint_upper must exceed joint_lower for every joint")


@dataclass(frozen=True)
class RobotCommand:
    """A single actuator command, already validated by the safety supervisor.

    Exactly one field group is used, selected by ``mode``:

    * ``JOINT_POSITION`` / ``VELOCITY``: ``joints`` (and ``velocities`` for velocity mode)
    * ``EEF_POSE``: ``eef_position`` + ``eef_rotation``
    * ``EEF_DELTA``: ``eef_delta`` (metres, world frame) + optional ``eef_rotation``
    """

    timestamp_ns: int
    mode: ControlMode = ControlMode.JOINT_POSITION
    joints: np.ndarray | None = None
    velocities: np.ndarray | None = None
    eef_position: np.ndarray | None = None
    eef_rotation: np.ndarray | None = None
    eef_delta: np.ndarray | None = None
    gripper: float | None = None
    velocity_scale: float = 1.0     # 0 = hold, 1 = full commanded speed
    source: str = "policy"
    adapter_version: int = -1


@dataclass(frozen=True)
class Observation:
    """Everything the policy sees at one control step."""

    images: Mapping[str, np.ndarray]     # camera name -> (H, W, 3) uint8
    state: RobotState
    instruction: str = ""
    episode_step: int = 0
    wall_ns: int = 0
    task_index: int = -1

    @property
    def image_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.images))

    def primary_image(self, preferred: str = "wrist") -> np.ndarray:
        if preferred in self.images:
            return self.images[preferred]
        if not self.images:
            raise KeyError("observation carries no images")
        return self.images[self.image_names[0]]


# --------------------------------------------------------------------------------------
# Policy I/O
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ActionChunk:
    """A horizon of actions in the *policy* action space, plus provenance."""

    actions: np.ndarray                 # (horizon, action_dim) float32, normalised
    task_index: int = -1
    adapter_version: int = -1
    created_ns: int = 0
    policy_latency_ms: float = 0.0
    certificate_id: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.actions, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"actions must be (horizon, action_dim), got {arr.shape}")
        object.__setattr__(self, "actions", np.ascontiguousarray(arr))

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def slice(self, start: int, stop: int) -> np.ndarray:
        return self.actions[start:stop]


@dataclass(frozen=True)
class AdapterVersion:
    """An immutable snapshot of the adapted weights.

    The control path may hold one of these for as long as it likes; nothing in it
    is ever mutated.  A new version is created by the adaptation worker, gated by
    the certificate, and published atomically.  ``state`` maps adapted-layer name
    to a dense delta matrix ``D`` such that ``W_eff = W_base + D``.

    ``fingerprint`` is a content hash: two versions with the same fingerprint are
    bit-identical adapters, which is what rollback and audit rely on.
    """

    version: int
    task_index: int
    created_ns: int
    state: Mapping[str, np.ndarray]
    certificate_id: str = ""
    parent_version: int = -1
    fingerprint: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        frozen = {k: np.array(v, dtype=np.float32, copy=True) for k, v in self.state.items()}
        object.__setattr__(self, "state", frozen)
        if not self.fingerprint:
            object.__setattr__(self, "fingerprint", adapter_fingerprint(frozen))

    def __hash__(self) -> int:
        return hash((self.version, self.fingerprint))

    @property
    def n_parameters(self) -> int:
        return int(sum(v.size for v in self.state.values()))

    def nbytes(self) -> int:
        return int(sum(v.nbytes for v in self.state.values()))

    def to_metadata(self) -> dict[str, Any]:
        """JSON-safe view without the weight matrices."""
        return {
            "version": int(self.version),
            "task_index": int(self.task_index),
            "created_ns": int(self.created_ns),
            "fingerprint": self.fingerprint,
            "certificate_id": self.certificate_id,
            "parent_version": int(self.parent_version),
            "n_parameters": self.n_parameters,
            "nbytes": self.nbytes(),
            "layers": sorted(self.state),
            "meta": dict(self.meta),
        }


def adapter_fingerprint(state: Mapping[str, np.ndarray]) -> str:
    """Stable content hash of an adapter (layer order independent)."""
    h = hashlib.sha256()
    for name in sorted(state):
        mat = np.ascontiguousarray(np.asarray(state[name], dtype=np.float32))
        h.update(name.encode("utf-8"))
        h.update(str(mat.shape).encode("ascii"))
        h.update(mat.tobytes())
    return h.hexdigest()[:32]


@dataclass(frozen=True)
class TickReport:
    """One control tick, as written to telemetry."""

    tick: int
    timestamp_ns: int
    period_ns: int
    jitter_ns: int
    horizon_index: int
    adapter_version: int
    policy_ms: float
    gate_ms: float
    command_clamped: bool
    deadline_missed: bool
    health: Health
    note: str = ""


# --------------------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------------------
@runtime_checkable
class RobotBackend(Protocol):
    """A robot (or a simulator standing in for one).

    Implementations must be *fail-closed*: any internal error makes
    :attr:`healthy` false and the last command sticks, it does not raise inside a
    control tick more than once.
    """

    name: str

    @property
    def capabilities(self) -> RobotCapabilities: ...

    @property
    def healthy(self) -> bool: ...

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def read(self) -> RobotState:
        """Return the latest coherent state.  Must not block longer than one tick."""
        ...

    def send(self, command: RobotCommand) -> None: ...

    def estop(self, reason: str = "") -> None:
        """Latched emergency stop.  Must take effect within one tick."""
        ...


@runtime_checkable
class VLAPolicy(Protocol):
    """A frozen VLA backbone plus a rank-controlled adapter on its action head.

    The adapter must be *dense and explicit* (``W_eff = W_base + D``) rather than
    factorised, because the certificate is an identity on ``D``: it needs the exact
    applied weight change before the update is committed.
    """

    name: str

    @property
    def action_dim(self) -> int: ...

    @property
    def chunk_size(self) -> int: ...

    @property
    def feature_dim(self) -> int:
        """``d``: the width of the action head's input (4096 on a 3B VLA)."""
        ...

    def warmup(self, observation: Observation) -> None:
        """Run one dummy inference so the first real tick is not the slow one."""
        ...

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk: ...

    def capture_features(self, observation: Observation) -> np.ndarray:
        """Return ``h``, the input of the adapted layer, for the drift monitor.

        Must return the *same* tensor the action head consumed, so that
        ``L_t = E||W_eff h - y||^2`` is the loss the gate reasons about.
        """
        ...

    def export_adapter(self) -> AdapterVersion: ...

    def load_adapter(self, adapter: AdapterVersion) -> None: ...

    def adapter_state(self) -> Mapping[str, np.ndarray]: ...

    def close(self) -> None: ...


@runtime_checkable
class ActionSpace(Protocol):
    """Maps normalised policy actions onto robot commands (and back)."""

    dim: int
    mode: ControlMode

    def to_robot(self, action: np.ndarray, state: RobotState) -> RobotCommand: ...

    def normalise(self, command: RobotCommand, state: RobotState) -> np.ndarray: ...

    def clamp(self, action: np.ndarray) -> np.ndarray: ...


# --------------------------------------------------------------------------------------
# Small geometry helpers (kept here so backends share one implementation)
# --------------------------------------------------------------------------------------
def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """``xyzw`` quaternion to rotation matrix (normalising in place of an assert)."""
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm([x, y, z, w])
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quaternion(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix to ``xyzw`` quaternion (Shepperd's method)."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(m))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / max(np.linalg.norm(q), 1e-12)


def pose_error(target_pos: np.ndarray, target_rot: np.ndarray,
               current_pos: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """6-vector pose error ``[dp, dtheta]`` in the world frame."""
    dp = np.asarray(target_pos, dtype=np.float64) - np.asarray(current_pos, dtype=np.float64)
    r_err = np.asarray(target_rot, dtype=np.float64) @ np.asarray(current_rot, dtype=np.float64).T
    dtheta = 0.5 * np.array(
        [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
        dtype=np.float64,
    )
    return np.concatenate([dp, dtheta])


def deterministic_id(*parts: Any, length: int = 16) -> str:
    """Short deterministic id from arbitrary parts (certificate / run ids)."""
    h = hashlib.sha256()
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:length]


def with_velocity_scale(command: RobotCommand, scale: float, reason: str = "") -> RobotCommand:
    """Return a copy of ``command`` with a reduced speed scale (safe-hold path)."""
    return replace(command, velocity_scale=float(max(0.0, min(1.0, scale))), source=reason or command.source)
