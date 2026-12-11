"""Data types shared by every robot backend.

The deployment runtime and the robot backends exchange exactly these objects.
Keeping them free of Torch and of any hardware SDK is what lets the same runtime
drive a MuJoCo scene in CI, a kinematic mock in unit tests, and a real OpenArm
through ros2_control on hardware.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np

from ..openarm.spec import ArmSpec


class CommandMode(str, enum.Enum):
    """Which interface the runtime is driving."""

    POSITION = "position"  # ros2_control position interface (vendor loop)
    VELOCITY = "velocity"  # ros2_control velocity interface
    TORQUE = "torque"  # direct torque (MuJoCo effort scene, test bench)


@dataclass(frozen=True)
class JointLimits:
    """Joint-space limits, all arrays in the arm's joint order."""

    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    torque: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.names)
        for name in ("lower", "upper", "velocity", "acceleration", "torque"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {value.shape}")
            object.__setattr__(self, name, value)
        if np.any(self.lower >= self.upper):
            raise ValueError("lower limits must be strictly below upper limits")
        if np.any(self.velocity <= 0) or np.any(self.acceleration <= 0) or np.any(self.torque <= 0):
            raise ValueError("velocity, acceleration, and torque limits must be positive")

    @property
    def n_joints(self) -> int:
        return len(self.names)

    @classmethod
    def from_spec(cls, spec: ArmSpec) -> "JointLimits":
        return cls(
            names=tuple(spec.joint_names),
            lower=spec.lower_limits,
            upper=spec.upper_limits,
            velocity=spec.velocity_limits,
            acceleration=spec.accel_limits,
            torque=spec.torque_limits,
        )

    def contains(self, q: np.ndarray, margin: float = 0.0) -> bool:
        q = np.asarray(q, dtype=float)
        return bool(np.all(q >= self.lower + margin) and np.all(q <= self.upper - margin))

    def clip(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.lower, self.upper)


@dataclass
class RobotState:
    """One measurement of the robot.

    ``timestamp`` is the backend's own clock (monotonic seconds).  The runtime
    uses it for watchdog checks, never the wall clock, so a stalled driver is
    detected even if the host clock jumps.
    """

    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray | None = None
    timestamp: float = 0.0
    valid: bool = True
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.q = np.asarray(self.q, dtype=float).reshape(-1)
        self.qd = np.asarray(self.qd, dtype=float).reshape(-1)
        if self.tau is not None:
            self.tau = np.asarray(self.tau, dtype=float).reshape(-1)
        if self.q.shape != self.qd.shape:
            raise ValueError("q and qd must have the same shape")

    @property
    def n_joints(self) -> int:
        return int(self.q.size)

    def age(self, now: float) -> float:
        return float(now - self.timestamp)


@dataclass
class JointCommand:
    """One command written to the robot."""

    mode: CommandMode
    values: np.ndarray
    timestamp: float = 0.0
    feedforward: np.ndarray | None = None
    source: str = "runtime"

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float).reshape(-1)
        if self.feedforward is not None:
            self.feedforward = np.asarray(self.feedforward, dtype=float).reshape(-1)

    @property
    def n_joints(self) -> int:
        return int(self.values.size)

    def copy(self) -> "JointCommand":
        return JointCommand(
            mode=self.mode,
            values=self.values.copy(),
            timestamp=self.timestamp,
            feedforward=None if self.feedforward is None else self.feedforward.copy(),
            source=self.source,
        )


@dataclass
class BackendStatus:
    """Health information a backend reports to the runtime."""

    connected: bool
    healthy: bool
    message: str = ""
    last_state_age: float = float("inf")
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.connected and self.healthy
