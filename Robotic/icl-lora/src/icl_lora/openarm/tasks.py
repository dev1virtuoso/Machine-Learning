"""The OpenArm task family: linear control laws in a fixed feature space.

Why this design
---------------
The translation layer (``icl_lora.translation``) is exact only when the task is
linear in the policy features.  On the planar arm of the reference experiment
that was automatic: the task *was* a gain matrix on the Cartesian error.  For a
7-DOF arm we keep the same structure and make it explicit.  A task is a
servo law with error feedback and reference feed-forward:

.. math::

    x_p = (q_ref - q) / s_q, \\qquad x_v = \\dot q_ref / s_{\\dot q}
    \\qquad a = G x_p + F x_v + b

for **joint tasks**, and the same structure on the end-effector position error
and reference velocity for **Cartesian tasks**, where a *frozen* damped
resolved-rate layer maps the Cartesian action to joint velocities.  The
resolved-rate layer is where the arm's non-planar kinematics enters the loop:
the head still learns a linear map in R^3, but the plant sees a nonlinear
Jacobian pseudoinverse.

Both families therefore produce demonstration pairs ``(h, a)`` that satisfy the
linear-regression premise *by construction*, which is what makes the analytic
LoRA comparison meaningful rather than approximate.  The OpenArm experiment then
asks a genuinely empirical question: once the analytic rank-``r`` update is
merged into the head and the loop is closed through a torque-level PD controller
with gravity compensation, does it track as well as the gradient-descent LoRA it
is supposed to reproduce?

The feed-forward block matters for measurement quality.  Without it the oracle
itself lags the reference by ``v / (G / s_q)`` and the tracking error is
dominated by the task's proportional gain rather than by how well the adapted
head matches that gain.  With it, the oracle tracks almost perfectly and the
ADE differences between adapted policies are meaningful.

Held-out tasks use gain matrices that never appear during base-prior fitting.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import ee_position
from .reference import Reference
from .spec import ArmSpec


class TaskKind(str, enum.Enum):
    """How the action relates to the plant."""

    JOINT = "joint"
    CARTESIAN = "cartesian"


#: Normalisation of the joint-error feature (rad).
JOINT_FEATURE_SCALE = 0.30
#: Normalisation of the joint-velocity feature (rad/s).
JOINT_VELOCITY_SCALE = 0.50
#: Normalisation of the Cartesian-error feature (m).
CARTESIAN_FEATURE_SCALE = 0.10
#: Normalisation of the Cartesian-velocity feature (m/s).
CARTESIAN_VELOCITY_SCALE = 0.10


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angles to ``[-pi, pi)``."""
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def _rot3(axis: str, degrees: float) -> np.ndarray:
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(f"unknown axis {axis!r}")


@dataclass(frozen=True)
class ControlTask:
    """One instruction-conditioned linear control law.

    Attributes:
        key: short stable identifier used in result tables.
        instruction: natural-language instruction (the "I" in an ICL prompt).
        kind: joint-space or Cartesian-space action.
        gain: ``(n_actions, n_error_dims)`` error-feedback gain.
        feedforward: ``(n_actions, n_error_dims)`` reference-velocity gain.
        bias: ``(n_actions,)`` constant action offset.
        split: ``"meta_train"`` or ``"heldout"``.
    """

    key: str
    instruction: str
    kind: TaskKind
    gain: np.ndarray
    feedforward: np.ndarray
    bias: np.ndarray
    split: str = "meta_train"
    error_scale: np.ndarray = field(default=None)  # type: ignore[assignment]
    velocity_scale: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        gain = np.asarray(self.gain, dtype=float)
        feedforward = np.asarray(self.feedforward, dtype=float)
        bias = np.asarray(self.bias, dtype=float)
        if gain.ndim != 2:
            raise ValueError("gain must be 2-D")
        if feedforward.shape != gain.shape:
            raise ValueError("feedforward must have the same shape as gain")
        if bias.shape != (gain.shape[0],):
            raise ValueError("bias must match the action dimension")
        object.__setattr__(self, "gain", gain)
        object.__setattr__(self, "feedforward", feedforward)
        object.__setattr__(self, "bias", bias)
        if self.error_scale is None:
            scale = JOINT_FEATURE_SCALE if self.kind is TaskKind.JOINT else CARTESIAN_FEATURE_SCALE
            object.__setattr__(self, "error_scale", np.full(gain.shape[1], scale))
        else:
            scale = np.asarray(self.error_scale, dtype=float)
            if scale.shape != (gain.shape[1],):
                raise ValueError("error_scale has the wrong shape")
            object.__setattr__(self, "error_scale", scale)
        if self.velocity_scale is None:
            scale = (
                JOINT_VELOCITY_SCALE if self.kind is TaskKind.JOINT else CARTESIAN_VELOCITY_SCALE
            )
            object.__setattr__(self, "velocity_scale", np.full(gain.shape[1], scale))
        else:
            scale = np.asarray(self.velocity_scale, dtype=float)
            if scale.shape != (gain.shape[1],):
                raise ValueError("velocity_scale has the wrong shape")
            object.__setattr__(self, "velocity_scale", scale)

    # ------------------------------------------------------------------
    # Dimensions
    # ------------------------------------------------------------------

    @property
    def n_error_dims(self) -> int:
        return int(self.gain.shape[1])

    @property
    def n_actions(self) -> int:
        return int(self.gain.shape[0])

    @property
    def n_features(self) -> int:
        """Feature vector size: bias + normalised error + normalised velocity."""
        return 1 + 2 * self.n_error_dims

    # ------------------------------------------------------------------
    # Features and oracle
    # ------------------------------------------------------------------

    def error_vector(self, spec: ArmSpec, q: np.ndarray, reference: Reference, index: int) -> np.ndarray:
        """Raw error of the task at reference index ``index``."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if self.kind is TaskKind.JOINT:
            return wrap_angle(reference.q[index] - q)
        return np.asarray(reference.p[index] - ee_position(spec, q), dtype=float)

    def velocity_vector(self, reference: Reference, index: int) -> np.ndarray:
        """Raw reference velocity at index ``index``."""
        if self.kind is TaskKind.JOINT:
            return np.asarray(reference.qd[index], dtype=float)
        assert reference.pd is not None
        return np.asarray(reference.pd[index], dtype=float)

    def features(self, spec: ArmSpec, q: np.ndarray, reference: Reference, index: int) -> np.ndarray:
        """Normalised feature vector ``[1, x_p, x_v]`` fed to the action head."""
        error = self.error_vector(spec, q, reference, index) / self.error_scale
        velocity = self.velocity_vector(reference, index) / self.velocity_scale
        return np.concatenate([[1.0], error, velocity])

    def features_batch(
        self, spec: ArmSpec, q_batch: np.ndarray, references: list[Reference], index: int
    ) -> np.ndarray:
        """Feature matrix for a batch of episodes sharing a time index."""
        rows = [
            self.features(spec, q, reference, index)
            for q, reference in zip(np.asarray(q_batch), references)
        ]
        return np.stack(rows)

    def oracle_action(self, features: np.ndarray) -> np.ndarray:
        """The analytic control law applied to one feature vector."""
        features = np.asarray(features, dtype=float).reshape(-1)
        if features.size != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {features.size}")
        d = self.n_error_dims
        return self.gain @ features[1 : 1 + d] + self.feedforward @ features[1 + d :] + self.bias

    def oracle_action_batch(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("features must be (N, n_features)")
        d = self.n_error_dims
        return (
            features[:, 1 : 1 + d] @ self.gain.T
            + features[:, 1 + d :] @ self.feedforward.T
            + self.bias
        )

    def oracle_head(self) -> np.ndarray:
        """The exact linear head ``W`` with ``a = W [1, x_p, x_v]``."""
        return np.concatenate([self.bias[:, None], self.gain, self.feedforward], axis=1)

    def action_to_joint_velocity(
        self, spec: ArmSpec, q: np.ndarray, action: np.ndarray, damping: float = 0.08
    ) -> np.ndarray:
        """Map an action to the joint-velocity command sent to the controller."""
        action = np.asarray(action, dtype=float).reshape(-1)
        if self.kind is TaskKind.JOINT:
            return action
        from .kinematics import damped_pseudoinverse, position_jacobian

        return damped_pseudoinverse(position_jacobian(spec, q), damping=damping) @ action

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def describe(self) -> dict:
        return {
            "key": self.key,
            "instruction": self.instruction,
            "kind": self.kind.value,
            "split": self.split,
            "n_features": self.n_features,
            "n_actions": self.n_actions,
            "gain": self.gain.tolist(),
            "feedforward": self.feedforward.tolist(),
            "bias": self.bias.tolist(),
        }


# ---------------------------------------------------------------------------
# Task catalogue
# ---------------------------------------------------------------------------


def _joint_task(
    key: str,
    instruction: str,
    gain: np.ndarray,
    *,
    feedforward: np.ndarray | None = None,
    split: str = "meta_train",
    bias: np.ndarray | None = None,
) -> ControlTask:
    gain = np.asarray(gain, dtype=float)
    return ControlTask(
        key=key,
        instruction=instruction,
        kind=TaskKind.JOINT,
        gain=gain,
        feedforward=(
            np.eye(7) * JOINT_VELOCITY_SCALE if feedforward is None else feedforward
        ),
        bias=np.zeros(7) if bias is None else np.asarray(bias, dtype=float),
        split=split,
    )


def _cart_task(
    key: str,
    instruction: str,
    gain: np.ndarray,
    *,
    feedforward: np.ndarray | None = None,
    split: str = "meta_train",
    bias: np.ndarray | None = None,
) -> ControlTask:
    gain = np.asarray(gain, dtype=float)
    return ControlTask(
        key=key,
        instruction=instruction,
        kind=TaskKind.CARTESIAN,
        gain=gain,
        feedforward=(
            np.eye(3) * CARTESIAN_VELOCITY_SCALE if feedforward is None else feedforward
        ),
        bias=np.zeros(3) if bias is None else np.asarray(bias, dtype=float),
        split=split,
    )


def _joint_gain(diagonal, cross_pairs=(), cross=0.0) -> np.ndarray:
    """Diagonal joint gains with skew-symmetric cross-coupling ``a_ij = -a_ji``."""
    gain = np.diag(np.asarray(diagonal, dtype=float))
    for i, j in cross_pairs:
        gain[i, j] = cross
        gain[j, i] = -cross
    return gain


JOINT_BASE = np.ones(7) * 1.15

JOINT_TASKS: tuple[ControlTask, ...] = (
    _joint_task(
        "joint_direct",
        "track the joint reference directly",
        np.diag(JOINT_BASE),
    ),
    _joint_task(
        "joint_quick",
        "track the joint reference quickly",
        np.diag(np.ones(7) * 1.75),
    ),
    _joint_task(
        "joint_gentle",
        "track the joint reference gently",
        np.diag(np.ones(7) * 0.72),
    ),
    _joint_task(
        "joint_wrist",
        "move the wrist faster than the shoulder",
        np.diag(np.array([1.05, 1.05, 1.05, 1.05, 1.70, 1.70, 1.70])),
    ),
    _joint_task(
        "joint_mix",
        "track with a slight coordinated curve",
        _joint_gain(JOINT_BASE, cross_pairs=((0, 1), (2, 3), (4, 5)), cross=0.42),
    ),
    # Held-out behaviours are deliberately *outside* the meta-training range:
    # stronger gains, stronger cross-coupling, feed-forward mismatch, and a
    # constant offset.  A prior pooled over the meta-training tasks is a good
    # zero-shot controller but cannot represent these laws, which is what makes
    # the few-shot adaptation measurable.
    _joint_task(
        "joint_curl",
        "track with a strong coordinated curl",
        _joint_gain(
            np.ones(7) * 2.3, cross_pairs=((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)), cross=0.95
        ),
        split="heldout",
    ),
    _joint_task(
        "joint_aniso",
        "track the long links aggressively and the wrist loosely",
        np.diag(np.array([3.0, 3.0, 1.05, 1.05, 2.4, 2.4, 2.4])),
        split="heldout",
    ),
    _joint_task(
        "joint_drift",
        "track while correcting a constant downward offset",
        np.diag(np.ones(7) * 1.45),
        split="heldout",
        bias=np.array([0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ),
    _joint_task(
        "joint_precise",
        "track gently with reduced joint velocity feed-forward",
        np.diag(np.array([0.55, 0.55, 0.55, 0.55, 0.95, 0.95, 0.95])),
        split="heldout",
        feedforward=JOINT_VELOCITY_SCALE
        * np.diag(np.array([0.70, 0.70, 0.85, 0.85, 0.75, 0.75, 0.75])),
    ),
)

CARTESIAN_TASKS: tuple[ControlTask, ...] = (
    _cart_task(
        "cart_direct",
        "move the gripper straight to the reference point",
        np.diag(np.ones(3) * 0.085),
    ),
    _cart_task(
        "cart_slow",
        "approach the reference point slowly",
        np.diag(np.ones(3) * 0.050),
    ),
    _cart_task(
        "cart_aniso_z",
        "move horizontally, be gentle in height",
        np.diag(np.array([0.090, 0.090, 0.048])),
    ),
    _cart_task(
        "cart_xy_priority",
        "correct the horizontal error before the vertical error",
        np.diag(np.array([0.100, 0.062, 0.080])),
    ),
    # Held-out: rotated, stronger, and biased behaviours.
    _cart_task(
        "cart_rot_xy",
        "approach along a rotated diagonal",
        _rot3("z", 35.0) @ np.diag(np.ones(3) * 0.165),
        split="heldout",
    ),
    _cart_task(
        "cart_rot_xz",
        "approach along a tilted vertical arc",
        _rot3("y", 25.0) @ np.diag(np.ones(3) * 0.155),
        split="heldout",
    ),
    _cart_task(
        "cart_fast",
        "move the gripper to the reference point quickly",
        np.diag(np.ones(3) * 0.20),
        split="heldout",
    ),
    _cart_task(
        "cart_bias",
        "follow the reference point while compensating a constant offset",
        np.diag(np.ones(3) * 0.12),
        split="heldout",
        feedforward=CARTESIAN_VELOCITY_SCALE * np.eye(3) * 0.82,
        bias=np.array([0.035, 0.0, 0.028]),
    ),
)

ALL_TASKS: tuple[ControlTask, ...] = JOINT_TASKS + CARTESIAN_TASKS
TASKS_BY_KEY: dict[str, ControlTask] = {task.key: task for task in ALL_TASKS}
META_TRAIN_TASKS: tuple[ControlTask, ...] = tuple(t for t in ALL_TASKS if t.split == "meta_train")
HELDOUT_TASKS: tuple[ControlTask, ...] = tuple(t for t in ALL_TASKS if t.split == "heldout")


def get_task(key: str) -> ControlTask:
    if key not in TASKS_BY_KEY:
        raise KeyError(f"unknown task {key!r}; available: {sorted(TASKS_BY_KEY)}")
    return TASKS_BY_KEY[key]


def tasks_for_kind(kind: TaskKind | str, split: str | None = None) -> tuple[ControlTask, ...]:
    kind = TaskKind(kind) if isinstance(kind, str) else kind
    return tuple(
        task for task in ALL_TASKS if task.kind is kind and (split is None or task.split == split)
    )


def task_counts() -> dict[str, int]:
    return {
        "meta_train": len(META_TRAIN_TASKS),
        "heldout": len(HELDOUT_TASKS),
        "joint": len(JOINT_TASKS),
        "cartesian": len(CARTESIAN_TASKS),
    }
