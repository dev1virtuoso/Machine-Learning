"""OpenArm robot specification: joints, limits, inertials, and mounting.

The numbers in :mod:`icl_lora.openarm.openarm_params` are extracted from the
upstream MJCF description of the OpenArm arm (``enactic/openarm_mujoco``,
Apache-2.0) by ``tools/extract_openarm_params.py``.  See
``THIRD_PARTY_NOTICES.md`` for provenance and the exact upstream commit.

Two hardware revisions are supported:

* ``v2`` -- the current OpenArm 2.0 arm (7 DOF, in-hand camera, MK4 gripper).
* ``v1`` -- the original OpenArm 1.0 arm (7 DOF, hand + two-finger gripper).

Both revisions are modelled for the left and the right arm.  The gripper is
welded shut: its distal mass and inertia are kept, its joints are not actuated,
because the gripper is driven by a separate controller on the real robot.

Coordinate conventions
----------------------
* World frame: Z up, X forward, Y left (right-handed).
* The arm base is mounted at ``mount`` in the world frame (identity rotation).
* Each body frame is the parent frame translated by ``pos`` and rotated by
  ``quat``; the joint rotation acts about ``axis`` expressed in the body frame.
* The end-effector frame is the last arm link frame translated by ``ee_offset``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

GRAVITY = 9.81
_PARAMS_PATH = Path(__file__).with_name("openarm_params.json")

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


def _as_vec(values: Iterable[float], n: int) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if len(out) != n:
        raise ValueError(f"expected {n} values, got {len(out)}")
    return out


def quat_to_matrix(quat: Quat) -> np.ndarray:
    """Rotation matrix of a ``(w, x, y, z)`` unit quaternion."""
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def axis_angle_matrix(axis: Vec3, angle: float) -> np.ndarray:
    """Rotation matrix for a rotation of ``angle`` about a unit ``axis``."""
    ax, ay, az = (float(v) for v in axis)
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n == 0.0:
        raise ValueError("zero rotation axis")
    ax, ay, az = ax / n, ay / n, az / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * ax * ax + c, t * ax * ay - s * az, t * ax * az + s * ay],
            [t * ax * ay + s * az, t * ay * ay + c, t * ay * az - s * ax],
            [t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c],
        ]
    )


@dataclass(frozen=True)
class Inertial:
    """Rigid-body inertial properties expressed in the body frame."""

    mass: float
    com: Vec3
    inertia: tuple[float, float, float, float, float, float]  # ixx iyy izz ixy ixz iyz

    def __post_init__(self) -> None:
        if not self.mass > 0.0:
            raise ValueError(f"mass must be positive, got {self.mass}")

    @property
    def inertia_matrix(self) -> np.ndarray:
        ixx, iyy, izz, ixy, ixz, iyz = self.inertia
        return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)

    @property
    def com_array(self) -> np.ndarray:
        return np.array(self.com, dtype=float)


@dataclass(frozen=True)
class Joint:
    """A revolute (or, for welded gripper bodies, fixed) joint."""

    name: str
    index: int  # 1-based position in the arm chain; 0 for welded bodies
    axis: Vec3
    limits: tuple[float, float]
    velocity_limit: float
    accel_limit: float
    torque_limit: float
    motor: str
    damping: float
    armature: float
    frictionloss: float
    position_kp: float = 0.0
    position_kv: float = 0.0
    fixed: bool = False

    @property
    def range(self) -> float:
        return float(self.limits[1] - self.limits[0])


@dataclass(frozen=True)
class Body:
    """One rigid body of the serial chain."""

    name: str
    parent: int | None  # index into ArmSpec.bodies
    pos: Vec3
    quat: Quat
    inertial: Inertial
    joint: Joint | None
    radius: float = 0.03

    @property
    def is_actuated(self) -> bool:
        return self.joint is not None and not self.joint.fixed


@dataclass(frozen=True)
class ArmSpec:
    """A complete single-arm description."""

    key: str
    version: str
    side: str
    model_name: str
    mount: Vec3
    base_inertial: Inertial
    bodies: tuple[Body, ...]
    ee_offset: Vec3
    home_q: np.ndarray = field(repr=False, compare=False)

    # ------------------------------------------------------------------
    # Derived views
    # ------------------------------------------------------------------

    @property
    def actuated(self) -> tuple[Body, ...]:
        return tuple(b for b in self.bodies if b.is_actuated)

    @property
    def n_joints(self) -> int:
        return len(self.actuated)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(b.joint.name for b in self.actuated)  # type: ignore[union-attr]

    @property
    def joint_axes(self) -> np.ndarray:
        return np.array([b.joint.axis for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def lower_limits(self) -> np.ndarray:
        return np.array([b.joint.limits[0] for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def upper_limits(self) -> np.ndarray:
        return np.array([b.joint.limits[1] for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.array([b.joint.velocity_limit for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def accel_limits(self) -> np.ndarray:
        return np.array([b.joint.accel_limit for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def torque_limits(self) -> np.ndarray:
        return np.array([b.joint.torque_limit for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def damping(self) -> np.ndarray:
        return np.array([b.joint.damping for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def armature(self) -> np.ndarray:
        return np.array([b.joint.armature for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def frictionloss(self) -> np.ndarray:
        return np.array([b.joint.frictionloss for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def position_kp(self) -> np.ndarray:
        """Vendor position-loop gains (the loop ros2_control closes on hardware)."""
        return np.array([b.joint.position_kp for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def position_kv(self) -> np.ndarray:
        return np.array([b.joint.position_kv for b in self.actuated], dtype=float)  # type: ignore[union-attr]

    @property
    def mass_total(self) -> float:
        return self.base_inertial.mass + sum(b.inertial.mass for b in self.bodies)

    @property
    def ee_body_index(self) -> int:
        return max(i for i, b in enumerate(self.bodies) if b.is_actuated)

    @property
    def ee_body(self) -> Body:
        return self.bodies[self.ee_body_index]

    def clamp_joints(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        return np.clip(q, self.lower_limits, self.upper_limits)

    def within_limits(self, q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        return (q >= self.lower_limits + margin) & (q <= self.upper_limits - margin)

    def as_dict(self) -> dict:
        """YAML/JSON-friendly description used by deployment configurations."""
        return {
            "key": self.key,
            "version": self.version,
            "side": self.side,
            "model_name": self.model_name,
            "mount": list(self.mount),
            "joint_names": list(self.joint_names),
            "lower_limits": self.lower_limits.tolist(),
            "upper_limits": self.upper_limits.tolist(),
            "velocity_limits": self.velocity_limits.tolist(),
            "accel_limits": self.accel_limits.tolist(),
            "torque_limits": self.torque_limits.tolist(),
            "home_q": np.asarray(self.home_q, dtype=float).tolist(),
            "mass_total": self.mass_total,
        }

    def validate(self) -> None:
        """Structural invariants; cheap enough to run at import time."""
        if not self.bodies:
            raise ValueError(f"{self.key}: empty body chain")
        actuated = self.actuated
        if len(actuated) != 7:
            raise ValueError(f"{self.key}: expected 7 actuated joints, got {len(actuated)}")
        for i, body in enumerate(actuated):
            if body.joint is None or body.joint.index != i + 1:  # type: ignore[union-attr]
                raise ValueError(f"{self.key}: joint ordering is broken at {body.name}")
            if not body.joint.limits[0] < body.joint.limits[1]:  # type: ignore[union-attr]
                raise ValueError(f"{self.key}: invalid limits for {body.joint.name}")  # type: ignore[union-attr]
        if not np.all(self.torque_limits > 0):
            raise ValueError(f"{self.key}: non-positive torque limit")
        if np.any(np.asarray(self.home_q) < self.lower_limits) or np.any(
            np.asarray(self.home_q) > self.upper_limits
        ):
            raise ValueError(f"{self.key}: home configuration violates joint limits")

    def suggested_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Conservative PD gains for torque control in simulation.

        ``kp`` is scaled with the joint torque limit so that the wrist does not
        try to act like the shoulder.  ``kd`` targets a damping ratio of roughly
        ``0.7`` against the diagonal of the inertial mass matrix at the home
        pose; the exact values are refined in ``configs/`` for real hardware.
        """
        # A joint-torque-limited arm with 40 N m shoulders does not want
        # kp = 1000 N m/rad: it would saturate on every reference step.  The
        # heuristic below lands at ~29 rad/s shoulder bandwidth.  The damping
        # ratio is chosen so that the explicit velocity feedback stays stable
        # down to a 100 Hz control period on the low-inertia wrist joints:
        # ``kd * dt / I_wrist`` must stay well below 2.
        kp = 8.0 * self.torque_limits
        kd = 0.020 * kp
        return kp, kd


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_params() -> dict:
    with _PARAMS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_spec(key: str, raw: dict) -> ArmSpec:
    bodies: list[Body] = []
    name_to_index: dict[str, int] = {}
    base_name = raw["base"]["name"]

    for i, entry in enumerate(raw["bodies"]):
        joint = entry["joint"]
        inert = entry["inertial"]
        if inert is None:
            raise ValueError(f"{key}: actuated body {entry['name']} has no inertial")
        jdata = Joint(
            name=joint["name"],
            index=i + 1,
            axis=_as_vec(joint["axis"], 3),  # type: ignore[arg-type]
            limits=(float(joint["range"][0]), float(joint["range"][1])),
            velocity_limit=float(joint["velocity_limit"]),
            accel_limit=float(joint["accel_limit"]),
            torque_limit=float(joint["torque_limit"]),
            motor=str(joint["motor"]),
            damping=float(joint["damping"]),
            armature=float(joint["armature"]),
            frictionloss=float(joint["frictionloss"]),
            position_kp=float(joint.get("position_kp", 0.0)),
            position_kv=float(joint.get("position_kv", 0.0)),
        )
        parent_name = entry.get("parent", base_name)
        parent_index = name_to_index.get(parent_name, -1 if parent_name == base_name else None)
        if parent_index is None:
            raise ValueError(f"{key}: unknown parent {parent_name!r} for {entry['name']}")
        bodies.append(
            Body(
                name=entry["name"],
                parent=None if parent_index == -1 else parent_index,
                pos=_as_vec(entry["pos"], 3),  # type: ignore[arg-type]
                quat=_as_vec(entry["quat"], 4),  # type: ignore[arg-type]
                inertial=Inertial(
                    mass=float(inert["mass"]),
                    com=_as_vec(inert["com"], 3),  # type: ignore[arg-type]
                    inertia=_as_vec(inert["inertia"], 6),  # type: ignore[arg-type]
                ),
                joint=jdata,
                radius=float(entry.get("radius", 0.03)),
            )
        )
        name_to_index[entry["name"]] = len(bodies) - 1

    for entry in raw["welded"]:
        inert = entry["inertial"]
        if inert is None:
            continue
        parent_name = entry.get("parent") or raw["ee"]["frame_body"]
        parent_index = name_to_index.get(parent_name)
        if parent_index is None:
            raise ValueError(f"{key}: unknown welded parent {parent_name!r}")
        bodies.append(
            Body(
                name=entry["name"],
                parent=parent_index,
                pos=_as_vec(entry["pos"], 3),  # type: ignore[arg-type]
                quat=_as_vec(entry["quat"], 4),  # type: ignore[arg-type]
                inertial=Inertial(
                    mass=float(inert["mass"]),
                    com=_as_vec(inert["com"], 3),  # type: ignore[arg-type]
                    inertia=_as_vec(inert["inertia"], 6),  # type: ignore[arg-type]
                ),
                joint=Joint(
                    name=f"{entry['name']}_fixed",
                    index=0,
                    axis=(0.0, 0.0, 0.0),
                    limits=(0.0, 0.0),
                    velocity_limit=0.0,
                    accel_limit=0.0,
                    torque_limit=0.0,
                    motor="welded",
                    damping=0.0,
                    armature=0.0,
                    frictionloss=0.0,
                    fixed=True,
                ),
                radius=float(entry.get("radius", 0.025)),
            )
        )
        name_to_index[entry["name"]] = len(bodies) - 1

    base_inertial_raw = raw["base"]["inertial"]
    if base_inertial_raw is None:
        raise ValueError(f"{key}: base link has no inertial")
    spec = ArmSpec(
        key=key,
        version=str(raw["version"]),
        side=str(raw["side"]),
        model_name=str(raw["model_name"]),
        mount=_as_vec(raw["mount"], 3),  # type: ignore[arg-type]
        base_inertial=Inertial(
            mass=float(base_inertial_raw["mass"]),
            com=_as_vec(base_inertial_raw["com"], 3),  # type: ignore[arg-type]
            inertia=_as_vec(base_inertial_raw["inertia"], 6),  # type: ignore[arg-type]
        ),
        bodies=tuple(bodies),
        ee_offset=_as_vec(raw["ee"]["offset"], 3),  # type: ignore[arg-type]
        home_q=np.array(raw["home_q"], dtype=float),
    )
    spec.validate()
    return spec


_PARAMS = _load_params()
ARM_SPECS: dict[str, ArmSpec] = {
    key: _build_spec(key, raw) for key, raw in _PARAMS["robots"].items()
}
UPSTREAM = _PARAMS["provenance"]


def load_arm(version: str = "v2", side: str = "left") -> ArmSpec:
    """Return the arm specification for a hardware revision and side."""
    key = f"{version}_{side}"
    if key not in ARM_SPECS:
        raise KeyError(f"unknown OpenArm variant {key!r}; available: {sorted(ARM_SPECS)}")
    return ARM_SPECS[key]


def available_arms() -> list[str]:
    return sorted(ARM_SPECS)


DEFAULT_ARM = load_arm("v2", "left")
