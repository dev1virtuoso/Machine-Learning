"""Kinematics for the OpenArm 7-DoF arm: model loading, FK, Jacobian, damped-least-squares IK.

Frame conventions (the same everywhere in :mod:`fable.robot`)
---------------------------------------------------------------
* **World / base frame** = ``model.base_frame`` (``base_link``).  ROS REP-103:
  +X forward, +Y left, +Z up.  A pose is ``(position_m, rotation_world_from_frame)``.
* **Joint transform**: for joint ``i`` the chain is

      T_world_eef(q) = prod_i [ origin_i * Rot(axis_i, q_i) ]

  where ``origin_i`` is the fixed ``parent -> child`` transform at ``q_i = 0``
  (URDF convention: translation then ``Rz(yaw) Ry(pitch) Rx(roll)``) and the
  rotation ``Rot(axis_i, q_i)`` is applied in the *child* joint frame.  ``q`` is
  in radians, positive about ``axis_i`` following the right-hand rule.
* **Tool frame** = ``model.eef_frame``.  ``openarm_description`` attaches
  ``arm_end_link`` to the last link with a zero offset; if ``eef_frame`` is not
  the last chain child, this loader assumes that zero offset (a warning is
  recorded in ``ArmModel.warnings``) and the deployment must verify it against
  TF (``scripts/openarm_smoke.py`` does, when TF is available).
* **Units**: metres, radians, seconds.  Angles everywhere: radians.

What is verified where
----------------------
The geometry here is transcribed from ``configs/robots/*.yaml`` (itself
transcribed from ``openarm_description``).  FK/IK/Jacobian are verified against
finite differences and FK/IK round trips *in this repository's tests*; nothing
in this module has been checked against a physical arm.  Run
``scripts/openarm_smoke.py --execute`` on the robot for that.

Fail-closed behaviour
---------------------
* Malformed models raise :class:`RobotModelError` (a :class:`ValueError`); a bad
  model is never silently "repaired".
* Non-finite joint vectors / targets raise :class:`KinematicsError`.  FK and the
  Jacobian never return NaN/inf for finite input.
* :meth:`ArmKinematics.inverse` never returns NaN/inf: on failure it returns the
  best finite iterate with ``ok=False`` (singularities, unreachable targets and
  exhausted iterations all take that path).  Callers must treat ``ok=False`` as
  "do not move".
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from ..deploy.api import pose_error
from ..utils import get_logger

__all__ = [
    "RobotModelError",
    "KinematicsError",
    "JointLimit",
    "JointSpec",
    "GripperSpec",
    "WorkspaceSpec",
    "ArmModel",
    "IKResult",
    "load_arm_model",
    "ArmKinematics",
    "eef_delta_to_joints",
    "rpy_to_matrix",
    "matrix_to_rpy",
    "axis_angle_matrix",
    "numeric_jacobian",
]

log = get_logger("fable.robot.kinematics")

_EPS = 1e-12
#: Maximum norm of one null-space (posture-bias) joint step, rad.
_NULL_SPACE_STEP = 0.10


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
class RobotModelError(ValueError):
    """The arm model description is malformed (bad chain, limits, axis, ...)."""


class KinematicsError(ValueError):
    """A kinematics query received a non-finite or wrong-shaped input."""


# --------------------------------------------------------------------------------------
# Rotation helpers (kept local: robot layer must not import torch-heavy modules)
# --------------------------------------------------------------------------------------
def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> rotation matrix ``Rz(yaw) Ry(pitch) Rx(roll)``."""
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def matrix_to_rpy(rot: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rpy_to_matrix` for non-singular rotations (``[roll, pitch, yaw]``)."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    pitch = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:  # gimbal lock
        roll = math.atan2(-float(m[1, 2]), float(m[1, 1]))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about a *unit* axis."""
    ax = np.asarray(axis, dtype=np.float64).reshape(3)
    k = np.array(
        [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64
    )
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )


def _so3_log(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle), robust at 0 and pi."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip((np.trace(m) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-9:
        return 0.5 * np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    if abs(math.pi - theta) < 1e-6:
        # near pi: recover the axis from the symmetric part
        diag = np.clip((np.diag(m) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        if idx == 0:
            axis[1] = m[0, 1] / (2.0 * axis[0]) if axis[0] > _EPS else 0.0
            axis[2] = m[0, 2] / (2.0 * axis[0]) if axis[0] > _EPS else 0.0
        elif idx == 1:
            axis[0] = m[0, 1] / (2.0 * axis[1]) if axis[1] > _EPS else 0.0
            axis[2] = m[1, 2] / (2.0 * axis[1]) if axis[1] > _EPS else 0.0
        else:
            axis[0] = m[0, 2] / (2.0 * axis[2]) if axis[2] > _EPS else 0.0
            axis[1] = m[1, 2] / (2.0 * axis[2]) if axis[2] > _EPS else 0.0
        norm = float(np.linalg.norm(axis))
        axis = axis / max(norm, _EPS)
        return axis * theta
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (2.0 * math.sin(theta))
    return axis * theta


def _project_to_so3(rot: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (SVD projection) for a numerically noisy target."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(m)):
        raise KinematicsError("target rotation contains NaN/inf")
    u, _, vt = np.linalg.svd(m)
    d = float(np.linalg.det(u @ vt))
    out = u @ np.diag([1.0, 1.0, d]) @ vt
    return out


# --------------------------------------------------------------------------------------
# Model description
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class JointLimit:
    """One joint's declared limits (rad / rad/s / Nm)."""

    lower: float
    upper: float
    velocity: float
    effort: float

    @property
    def range(self) -> float:
        return self.upper - self.lower


@dataclass(frozen=True)
class JointSpec:
    """One revolute joint of the serial chain."""

    name: str
    ros_suffix: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    origin_matrix: np.ndarray
    axis: np.ndarray
    limit: JointLimit

    def __post_init__(self) -> None:
        for attr in ("origin_xyz", "origin_rpy", "origin_matrix", "axis"):
            arr = np.asarray(getattr(self, attr), dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise RobotModelError(f"joint {self.name!r}: {attr} is not finite")
            object.__setattr__(self, attr, arr)
        if self.axis.shape != (3,):
            raise RobotModelError(f"joint {self.name!r}: axis must have 3 components")
        if self.origin_matrix.shape != (3, 3):
            raise RobotModelError(f"joint {self.name!r}: origin_matrix must be (3,3)")


@dataclass(frozen=True)
class GripperSpec:
    """Normalised gripper <-> finger-joint mapping from the YAML ``gripper:`` block.

    The OpenArm model file defines the mapping as ``joint = g * normalised_lower``
    with ``normalised_upper == 0``: ``g = 0`` (closed, as required by
    :class:`~fable.deploy.api.RobotCommand.gripper`) maps to
    ``normalised_upper`` and ``g = 1`` (open) maps to ``normalised_lower``.  This
    module follows that direction (it is the only explicit statement in the shared
    config) and generalises it to a linear blend between the two endpoint angles.
    Whether ``normalised_lower`` physically means "closed" or "open" on a given
    robot must be verified on hardware (``scripts/openarm_smoke.py --execute``);
    see ``docs/dev/notes-robot.md``.
    """

    ros_suffix: str = "finger_joint1"
    mimic_suffix: str = "finger_joint2"
    open_m: float = 0.044
    closed_m: float = 0.0
    limit: Optional[JointLimit] = None
    normalised_lower: float = -0.7854
    normalised_upper: float = 0.0

    def normalised_to_joint(self, value: float) -> float:
        """Command-space ``g in [0, 1]`` -> finger joint angle (rad).

        ``g = 0`` (closed) -> ``normalised_upper``, ``g = 1`` (open) ->
        ``normalised_lower`` (the OpenArm YAML comment's ``g * lower_limit``).
        """
        g = float(np.clip(value, 0.0, 1.0))
        return float(self.normalised_upper + g * (self.normalised_lower - self.normalised_upper))

    def joint_to_normalised(self, angle: float) -> float:
        """Finger joint angle (rad) -> command-space ``g in [0, 1]``."""
        span = self.normalised_upper - self.normalised_lower
        if abs(span) < _EPS:
            return 0.0
        return float(np.clip((self.normalised_upper - float(angle)) / span, 0.0, 1.0))


@dataclass(frozen=True)
class WorkspaceSpec:
    """Axis-aligned Cartesian envelope of the *tool* frame, world frame, metres."""

    minimum: np.ndarray
    maximum: np.ndarray
    table_z: float = -0.02

    @property
    def lower_z(self) -> float:
        """Effective lowest allowed tool z: the plane is never below the table."""
        return float(max(self.minimum[2], self.table_z))

    def contains(self, position: np.ndarray, *, tol: float = 0.0) -> bool:
        p = np.asarray(position, dtype=np.float64).reshape(3)
        lo = np.array([self.minimum[0], self.minimum[1], self.lower_z])
        return bool(np.all(p >= lo - tol) and np.all(p <= self.maximum + tol))

    def clamp(self, position: np.ndarray) -> np.ndarray:
        p = np.asarray(position, dtype=np.float64).reshape(3).copy()
        lo = np.array([self.minimum[0], self.minimum[1], self.lower_z])
        return np.clip(p, lo, self.maximum)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "table_z": float(self.table_z),
        }


@dataclass(frozen=True)
class ArmModel:
    """A validated serial arm model loaded from ``configs/robots/*.yaml``."""

    name: str
    dof: int
    base_frame: str
    eef_frame: str
    joints: Tuple[JointSpec, ...]
    nominal_posture: np.ndarray
    gripper: Optional[GripperSpec] = None
    workspace: Optional[WorkspaceSpec] = None
    payload_kg: float = 4.1
    payload_peak_kg: float = 6.0
    source: str = ""
    warnings: Tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        joints = tuple(self.joints)
        object.__setattr__(self, "joints", joints)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        if len(joints) != self.dof:
            raise RobotModelError(f"model {self.name!r}: dof={self.dof} but {len(joints)} joints given")
        nominal = np.asarray(self.nominal_posture, dtype=np.float64).reshape(-1)
        if nominal.size != self.dof:
            raise RobotModelError(f"model {self.name!r}: nominal_posture must have {self.dof} entries")
        object.__setattr__(self, "nominal_posture", nominal)

    # -- convenience -------------------------------------------------------------------
    @property
    def joint_names(self) -> Tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def ros_suffixes(self) -> Tuple[str, ...]:
        return tuple(j.ros_suffix for j in self.joints)

    @property
    def has_gripper(self) -> bool:
        return self.gripper is not None

    @property
    def axes(self) -> np.ndarray:
        """Joint axes in their local joint frames, ``(dof, 3)``."""
        return np.stack([j.axis for j in self.joints]) if self.joints else np.zeros((0, 3))

    @property
    def lower_limits(self) -> np.ndarray:
        return np.array([j.limit.lower for j in self.joints], dtype=np.float64)

    @property
    def upper_limits(self) -> np.ndarray:
        return np.array([j.limit.upper for j in self.joints], dtype=np.float64)

    @property
    def velocity_limits(self) -> np.ndarray:
        return np.array([j.limit.velocity for j in self.joints], dtype=np.float64)

    @property
    def effort_limits(self) -> np.ndarray:
        return np.array([j.limit.effort for j in self.joints], dtype=np.float64)

    def joint_index(self, name: str) -> int:
        for i, joint in enumerate(self.joints):
            if joint.name == name or joint.ros_suffix == name:
                return i
        raise KeyError(f"model {self.name!r} has no joint named {name!r}")

    def ros_joint_name(self, index: int, prefix: str = "") -> str:
        return f"{prefix}{self.joints[index].ros_suffix}"

    def ros_joint_names(self, prefix: str = "") -> Tuple[str, ...]:
        return tuple(f"{prefix}{j.ros_suffix}" for j in self.joints)

    def margins(self, q: np.ndarray) -> np.ndarray:
        """Distance to the nearer joint limit (rad, >= 0 inside the limits)."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        return np.minimum(q - self.lower_limits, self.upper_limits - q)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dof": int(self.dof),
            "base_frame": self.base_frame,
            "eef_frame": self.eef_frame,
            "source": self.source,
            "joint_names": list(self.joint_names),
            "nominal_posture": self.nominal_posture.tolist(),
            "gripper": None
            if self.gripper is None
            else {
                "ros_suffix": self.gripper.ros_suffix,
                "open_m": self.gripper.open_m,
                "normalised_lower": self.gripper.normalised_lower,
                "normalised_upper": self.gripper.normalised_upper,
            },
            "workspace": None if self.workspace is None else self.workspace.to_dict(),
        }


# --------------------------------------------------------------------------------------
# YAML loading / validation
# --------------------------------------------------------------------------------------
_REQUIRED_KEYS = ("name", "dof", "base_frame", "eef_frame", "joints", "nominal_posture")


def _as_float(value: Any, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise RobotModelError(f"{what} must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise RobotModelError(f"{what} must be finite, got {value!r}")
    return out


def _parse_limit(raw: Mapping[str, Any], joint_name: str) -> JointLimit:
    if not isinstance(raw, Mapping):
        raise RobotModelError(f"joint {joint_name!r}: 'limit' must be a mapping")
    for key in ("lower", "upper", "velocity", "effort"):
        if key not in raw:
            raise RobotModelError(f"joint {joint_name!r}: limit.{key} missing")
    limit = JointLimit(
        lower=_as_float(raw["lower"], f"joint {joint_name} lower"),
        upper=_as_float(raw["upper"], f"joint {joint_name} upper"),
        velocity=_as_float(raw["velocity"], f"joint {joint_name} velocity"),
        effort=_as_float(raw["effort"], f"joint {joint_name} effort"),
    )
    if limit.upper <= limit.lower:
        raise RobotModelError(
            f"joint {joint_name!r}: upper ({limit.upper}) must exceed lower ({limit.lower})"
        )
    if limit.velocity <= 0.0:
        raise RobotModelError(f"joint {joint_name!r}: velocity limit must be positive")
    if limit.effort <= 0.0:
        raise RobotModelError(f"joint {joint_name!r}: effort limit must be positive")
    return limit


def _parse_joint(i: int, raw: Mapping[str, Any], *, chain_parent: str) -> JointSpec:
    if not isinstance(raw, Mapping):
        raise RobotModelError(f"joints[{i}] must be a mapping")
    for key in ("name", "ros_suffix", "parent", "child", "origin", "axis", "limit"):
        if key not in raw:
            raise RobotModelError(f"joints[{i}]: '{key}' missing")
    name = str(raw["name"])
    parent = str(raw["parent"])
    child = str(raw["child"])
    if parent != chain_parent:
        raise RobotModelError(
            f"joint {name!r}: parent {parent!r} does not match previous child {chain_parent!r}; "
            "the joints must form a single base->eef chain in order"
        )
    origin = raw["origin"]
    if not isinstance(origin, Mapping):
        raise RobotModelError(f"joint {name!r}: 'origin' must be a mapping")
    xyz = np.array(
        [
            _as_float(origin.get("x", 0.0), f"joint {name} origin.x"),
            _as_float(origin.get("y", 0.0), f"joint {name} origin.y"),
            _as_float(origin.get("z", 0.0), f"joint {name} origin.z"),
        ],
        dtype=np.float64,
    )
    rpy = np.array(
        [
            _as_float(origin.get("roll", 0.0), f"joint {name} origin.roll"),
            _as_float(origin.get("pitch", 0.0), f"joint {name} origin.pitch"),
            _as_float(origin.get("yaw", 0.0), f"joint {name} origin.yaw"),
        ],
        dtype=np.float64,
    )
    axis = np.asarray(raw["axis"], dtype=np.float64).reshape(-1)
    if axis.size != 3:
        raise RobotModelError(f"joint {name!r}: axis must have 3 components")
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        raise RobotModelError(f"joint {name!r}: axis has zero length")
    axis = axis / norm
    return JointSpec(
        name=name,
        ros_suffix=str(raw["ros_suffix"]),
        parent=parent,
        child=child,
        origin_xyz=xyz,
        origin_rpy=rpy,
        origin_matrix=rpy_to_matrix(*rpy),
        axis=axis,
        limit=_parse_limit(raw["limit"], name),
    )


def _parse_gripper(raw: Optional[Mapping[str, Any]]) -> Optional[GripperSpec]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise RobotModelError("'gripper' must be a mapping or null")
    limit = _parse_limit(raw["limit"], "gripper") if "limit" in raw else None
    lower = _as_float(raw.get("normalised_lower", -0.7854), "gripper.normalised_lower")
    upper = _as_float(raw.get("normalised_upper", 0.0), "gripper.normalised_upper")
    if abs(upper - lower) < _EPS:
        raise RobotModelError("gripper: normalised_lower and normalised_upper must differ")
    return GripperSpec(
        ros_suffix=str(raw.get("ros_suffix", "finger_joint1")),
        mimic_suffix=str(raw.get("mimic_suffix", "finger_joint2")),
        open_m=_as_float(raw.get("open_m", 0.044), "gripper.open_m"),
        closed_m=_as_float(raw.get("closed_m", 0.0), "gripper.closed_m"),
        limit=limit,
        normalised_lower=lower,
        normalised_upper=upper,
    )


def _parse_workspace(raw: Optional[Mapping[str, Any]]) -> Optional[WorkspaceSpec]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise RobotModelError("'workspace' must be a mapping or null")
    lo = np.asarray(raw["min"], dtype=np.float64).reshape(-1)
    hi = np.asarray(raw["max"], dtype=np.float64).reshape(-1)
    if lo.size != 3 or hi.size != 3:
        raise RobotModelError("workspace min/max must have 3 components")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise RobotModelError("workspace min/max must be finite")
    if np.any(hi <= lo):
        raise RobotModelError(f"workspace max {hi.tolist()} must exceed min {lo.tolist()} per axis")
    table_z = _as_float(raw.get("table_z", lo[2]), "workspace.table_z")
    return WorkspaceSpec(minimum=lo, maximum=hi, table_z=table_z)


def load_arm_model(path_or_dict: Union[str, Path, Mapping[str, Any]]) -> ArmModel:
    """Load and validate an arm model from a YAML path or an already-parsed mapping.

    Raises
    ------
    FileNotFoundError
        The path does not exist.
    RobotModelError
        The description is malformed; nothing is repaired silently.
    """
    if isinstance(path_or_dict, Mapping):
        raw: Dict[str, Any] = copy.deepcopy(dict(path_or_dict))
        origin_desc = "<dict>"
    elif isinstance(path_or_dict, (str, Path)):
        path = Path(path_or_dict)
        if not path.exists():
            raise FileNotFoundError(f"arm model not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise RobotModelError(f"{path}: arm model YAML must be a mapping")
        raw = dict(loaded)
        origin_desc = str(path)
    else:
        raise TypeError(f"load_arm_model expects a path or mapping, got {type(path_or_dict).__name__}")

    missing = [key for key in _REQUIRED_KEYS if key not in raw]
    if missing:
        raise RobotModelError(f"arm model {origin_desc}: missing required keys {missing}")

    name = str(raw["name"])
    dof_raw = raw["dof"]
    if isinstance(dof_raw, bool) or not isinstance(dof_raw, (int, np.integer)):
        raise RobotModelError(f"arm model {name!r}: dof must be an integer")
    dof = int(dof_raw)
    if dof < 1 or dof > 16:
        raise RobotModelError(f"arm model {name!r}: implausible dof {dof}")

    joints_raw = raw["joints"]
    if not isinstance(joints_raw, Sequence) or isinstance(joints_raw, (str, bytes)):
        raise RobotModelError(f"arm model {name!r}: 'joints' must be a sequence")
    joints = []
    chain_parent = str(raw["base_frame"])
    for i, joint_raw in enumerate(joints_raw):
        joint = _parse_joint(i, joint_raw, chain_parent=chain_parent)
        joints.append(joint)
        chain_parent = joint.child
    if len(joints) != dof:
        raise RobotModelError(f"arm model {name!r}: dof={dof} but {len(joints)} joints listed")

    names = [j.name for j in joints]
    if len(set(names)) != len(names):
        raise RobotModelError(f"arm model {name!r}: duplicate joint names {names}")
    suffixes = [j.ros_suffix for j in joints]
    if len(set(suffixes)) != len(suffixes):
        raise RobotModelError(f"arm model {name!r}: duplicate ros_suffix values {suffixes}")

    warnings = []
    eef_frame = str(raw["eef_frame"])
    if eef_frame != joints[-1].child:
        warnings.append(
            f"eef_frame {eef_frame!r} differs from the last chain child {joints[-1].child!r}; "
            "assuming a zero fixed transform between them (verify against TF on hardware)"
        )

    nominal = np.asarray(raw["nominal_posture"], dtype=np.float64).reshape(-1)
    if nominal.size != dof:
        raise RobotModelError(f"arm model {name!r}: nominal_posture must have {dof} entries")
    if not np.all(np.isfinite(nominal)):
        raise RobotModelError(f"arm model {name!r}: nominal_posture must be finite")
    lower = np.array([j.limit.lower for j in joints])
    upper = np.array([j.limit.upper for j in joints])
    if np.any(nominal < lower) or np.any(nominal > upper):
        raise RobotModelError(
            f"arm model {name!r}: nominal_posture {nominal.tolist()} lies outside joint limits "
            f"[{lower.tolist()}, {upper.tolist()}]"
        )

    model = ArmModel(
        name=name,
        dof=dof,
        base_frame=str(raw["base_frame"]),
        eef_frame=eef_frame,
        joints=tuple(joints),
        nominal_posture=nominal,
        gripper=_parse_gripper(raw.get("gripper")),
        workspace=_parse_workspace(raw.get("workspace")),
        payload_kg=_as_float(raw.get("payload_kg", 4.1), "payload_kg"),
        payload_peak_kg=_as_float(raw.get("payload_peak_kg", 6.0), "payload_peak_kg"),
        source=str(raw.get("source", "")),
        warnings=tuple(warnings),
        raw=raw,
    )
    for warning in warnings:
        log.warning("arm model %s: %s", name, warning)
    return model


# --------------------------------------------------------------------------------------
# Forward / inverse kinematics
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class IKResult:
    """Outcome of one IK solve.

    ``q`` is always finite.  ``ok`` is the *only* success indicator; a caller must
    not move the arm when ``ok`` is False.
    """

    q: np.ndarray
    ok: bool
    iterations: int
    pos_error: float
    rot_error: float
    saturated: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "iterations": int(self.iterations),
            "pos_error": float(self.pos_error),
            "rot_error": float(self.rot_error),
            "saturated": bool(self.saturated),
            "q": self.q.tolist(),
        }


def numeric_jacobian(kin: "ArmKinematics", q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian (verification fallback; never used on the control path).

    Uses a local finite difference, so it does not depend on the analytic Jacobian.
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(q)):
        raise KinematicsError("q contains NaN/inf")
    pos0, rot0 = kin.forward(q)
    n = q.size
    jac = np.zeros((6, n), dtype=np.float64)
    for i in range(n):
        dq = np.zeros(n, dtype=np.float64)
        dq[i] = eps
        pos_p, rot_p = kin.forward(q + dq)
        pos_m, rot_m = kin.forward(q - dq)
        jac[:3, i] = (pos_p - pos_m) / (2.0 * eps)
        # angular velocity from R(q+eps) R(q-eps)^T = exp(so3(2 eps w))
        r_delta = rot_p @ rot_m.T
        jac[3:, i] = np.array(
            [
                r_delta[2, 1] - r_delta[1, 2],
                r_delta[0, 2] - r_delta[2, 0],
                r_delta[1, 0] - r_delta[0, 1],
            ]
        ) / (4.0 * eps)
    return jac


@dataclass
class _StepOutcome:
    q: np.ndarray
    pos_error: float
    rot_error: float
    merit: float


class ArmKinematics:
    """FK / geometric Jacobian / DLS IK for one :class:`ArmModel`.

    Parameters
    ----------
    model:
        A validated arm model.
    use_numeric_jacobian:
        Verification flag.  When True the analytic Jacobian is replaced by the
        finite-difference version; this is only for cross-checks and tests, it is
        far too slow for a control loop.
    numeric_eps:
        Finite-difference step for that flag.
    """

    def __init__(self, model: ArmModel, *, use_numeric_jacobian: bool = False, numeric_eps: float = 1e-6) -> None:
        if not isinstance(model, ArmModel):
            raise TypeError(f"ArmKinematics expects an ArmModel, got {type(model).__name__}")
        self.model = model
        self.dof = model.dof
        self.use_numeric_jacobian = bool(use_numeric_jacobian)
        self.numeric_eps = float(numeric_eps)
        self._origin = np.stack([j.origin_matrix for j in model.joints])          # (n,3,3)
        self._origin_xyz = np.stack([j.origin_xyz for j in model.joints])          # (n,3)
        self._axis = np.stack([j.axis for j in model.joints])                      # (n,3)
        self._lower = model.lower_limits.copy()
        self._upper = model.upper_limits.copy()
        self._nominal = model.nominal_posture.copy()

    # -- helpers -----------------------------------------------------------------------
    def home_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """FK of the model's nominal posture (a convenient mock-twin anchor)."""
        return self.forward(self._nominal)

    def joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()

    def _check_q(self, q: Any) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64).reshape(-1)
        if arr.size != self.dof:
            raise KinematicsError(f"q must have {self.dof} entries, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise KinematicsError("q contains NaN/inf")
        return arr

    # -- forward kinematics ------------------------------------------------------------
    def forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of ``model.eef_frame`` in ``model.base_frame``.

        Returns ``(position (3,), rotation matrix (3,3))``; world-from-eef.
        """
        q = self._check_q(q)
        rot = np.eye(3, dtype=np.float64)
        pos = np.zeros(3, dtype=np.float64)
        for i in range(self.dof):
            # fixed parent -> joint origin
            pos = pos + rot @ self._origin_xyz[i]
            rot = rot @ self._origin[i]
            # revolute joint rotation about its local axis
            rot = rot @ axis_angle_matrix(self._axis[i], q[i])
        return pos, rot

    def all_frames(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Intermediate joint frames: ``(positions (n,3), axes (n,3), eef_pose)``.

        ``axes[i]`` is joint ``i``'s axis expressed in the world frame and
        ``positions[i]`` the joint origin; the third entry is the eef pose.
        """
        q = self._check_q(q)
        rot = np.eye(3, dtype=np.float64)
        pos = np.zeros(3, dtype=np.float64)
        positions = np.zeros((self.dof, 3), dtype=np.float64)
        axes = np.zeros((self.dof, 3), dtype=np.float64)
        for i in range(self.dof):
            pos = pos + rot @ self._origin_xyz[i]
            rot = rot @ self._origin[i]
            positions[i] = pos
            axes[i] = rot @ self._axis[i]
            rot = rot @ axis_angle_matrix(self._axis[i], q[i])
        return positions, axes, (pos, rot)

    # -- Jacobian ----------------------------------------------------------------------
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Geometric Jacobian ``(6, dof)`` in the world frame, tool origin at the eef.

        Rows 0:3 are linear velocity, rows 3:6 angular velocity, both expressed in
        the world/base frame (NOT the tool frame).  ``dq`` maps to a *world-frame*
        twist ``[v; w] = J dq``.  Positions in metres, angles in radians.
        """
        if self.use_numeric_jacobian:
            return numeric_jacobian(self, q, self.numeric_eps)
        q = self._check_q(q)
        positions, axes, (eef_pos, _) = self.all_frames(q)
        jac = np.zeros((6, self.dof), dtype=np.float64)
        jac[:3, :] = np.cross(axes, eef_pos[None, :] - positions).T
        jac[3:, :] = axes.T
        return jac

    def manipulability(self, q: np.ndarray) -> float:
        """Yoshikawa manipulability ``sqrt(det(J J^T))`` (>= 0; 0 at singularities)."""
        jac = self.jacobian(q)
        prod = jac @ jac.T
        det = float(np.linalg.det(prod))
        return math.sqrt(max(det, 0.0))

    # -- inverse kinematics ------------------------------------------------------------
    def inverse(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q0: Optional[np.ndarray] = None,
        max_iters: int = 50,
        damping: float = 0.05,
        tol: float = 1e-4,
        step_limit: float = 0.3,
        posture_bias: bool = True,
        joint_margin: Union[float, Sequence[float], None] = None,
    ) -> IKResult:
        """Damped-least-squares IK with line search, joint clamping and null-space bias.

        Parameters
        ----------
        target_pos, target_rot:
            Desired tool pose in the world frame (metres / rotation matrix).  The
            rotation is projected onto SO(3) (SVD) so small numerical drift in a
            caller-built rotation is tolerated; a NaN target raises.
        q0:
            Initial guess (rad); ``None`` uses ``model.nominal_posture``.  This is
            the seed and also the posture the null-space bias pulls toward.
        max_iters:
            Iteration cap.
        damping:
            DLS damping ``lambda`` in ``(J J^T + lambda^2 I)^-1``; larger = more
            conservative near singularities.
        tol:
            Convergence threshold applied separately to the position error (m) and
            the rotation error (rad).
        step_limit:
            Maximum Euclidean norm of one joint update (rad).  Steps are scaled
            down, never truncated per joint (direction preserved).
        posture_bias:
            Add a null-space term pulling the 7-DoF redundancy toward
            ``model.nominal_posture`` (keeps the elbow out of the fully extended
            singular configuration).  Never allowed to increase the task error
            (line search rejects such steps).
        joint_margin:
            Keep ``joint_margin`` rad away from every joint limit; scalar or
            per-joint vector.  ``None`` = 0 (hard limits only).

        Returns
        -------
        IKResult
            ``ok`` is the only success signal.  ``q`` is always finite: on failure
            it is the best (lowest-error) finite iterate visited.

        Notes
        -----
        This is a *local* solver: reachability is only established by trying.  A
        singular Jacobian is damped, a step that increases the 6-D error is
        rejected by halving, and exhausted iterations return ``ok=False``.
        """
        pos_t = np.asarray(target_pos, dtype=np.float64).reshape(-1)
        if pos_t.size != 3:
            raise KinematicsError(f"target_pos must have 3 entries, got {pos_t.size}")
        if not np.all(np.isfinite(pos_t)):
            raise KinematicsError("target_pos contains NaN/inf")
        rot_t = _project_to_so3(np.asarray(target_rot, dtype=np.float64))

        margin = self._resolve_margin(joint_margin)
        lower = self._lower + margin
        upper = self._upper - margin
        if np.any(upper <= lower):
            raise ValueError("joint_margin leaves no valid range for some joint")

        if q0 is None:
            q = np.clip(self._nominal.copy(), lower, upper)
        else:
            q = np.clip(self._check_q(q0), lower, upper)

        if max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        if damping <= 0.0:
            raise ValueError("damping must be positive")
        if step_limit <= 0.0:
            raise ValueError("step_limit must be positive")

        def _evaluate(candidate: np.ndarray) -> _StepOutcome:
            pos_c, rot_c = self.forward(candidate)
            err = pose_error(pos_t, rot_t, pos_c, rot_c)
            return _StepOutcome(
                q=candidate,
                pos_error=float(np.linalg.norm(err[:3])),
                rot_error=float(np.linalg.norm(err[3:])),
                merit=float(np.linalg.norm(err)),
            )

        best = _evaluate(q)
        saturated = False
        iterations = 0

        for iteration in range(1, max_iters + 1):
            iterations = iteration
            if best.pos_error <= tol and best.rot_error <= tol:
                break
            pos_c, rot_c = self.forward(q)
            err = pose_error(pos_t, rot_t, pos_c, rot_c)
            jac = self.jacobian(q)
            # Levenberg-style damping schedule: full damping while the target is far
            # away (safe near singularities), fading out near convergence so the last
            # millimetres are not limited by the damping term.
            damping_eff = damping * max(0.02, min(1.0, best.merit / 0.02))
            damping_sq = damping_eff * damping_eff
            try:
                jjt = jac @ jac.T + damping_sq * np.eye(6, dtype=np.float64)
                dq_task = jac.T @ np.linalg.solve(jjt, err)
            except np.linalg.LinAlgError:  # pragma: no cover - damped matrix is SPD
                log.warning("IK: damped normal equations singular, aborting")
                return IKResult(best.q, False, iterations, best.pos_error, best.rot_error, saturated)

            dq_task = jac.T @ np.linalg.solve(jjt, err)
            if not np.all(np.isfinite(dq_task)):
                log.warning("IK: non-finite task update at iteration %d, aborting", iteration)
                return IKResult(best.q, False, iterations, best.pos_error, best.rot_error, saturated)

            dq = dq_task
            null_step = np.zeros(self.dof, dtype=np.float64)
            if posture_bias:
                # Exact null-space projection (SVD pseudo-inverse) so the posture term
                # cannot oppose the task descent direction; then bound its magnitude so
                # the 7-DoF redundancy drifts toward the nominal posture slowly.
                j_pinv = np.linalg.pinv(jac, rcond=1e-6)
                projector = np.eye(self.dof) - j_pinv @ jac
                null_step = projector @ (0.5 * (self._nominal - q))
                # fade the posture bias out near convergence so it cannot slow the
                # final task iterations (it only resolves redundancy while moving)
                null_step = null_step * min(1.0, best.merit / 0.05)
                null_norm = float(np.linalg.norm(null_step))
                if null_norm > _NULL_SPACE_STEP:
                    null_step = null_step * (_NULL_SPACE_STEP / null_norm)
                dq = dq_task + null_step

            if not np.all(np.isfinite(dq)):
                log.warning("IK: non-finite update at iteration %d, aborting", iteration)
                return IKResult(best.q, False, iterations, best.pos_error, best.rot_error, saturated)

            norm = float(np.linalg.norm(dq))
            if norm > step_limit:
                dq = dq * (step_limit / norm)

            # line search: never accept a step that increases the 6-D error.  The
            # combined (task + posture) direction is tried first; if the posture term
            # spoils every halving, retry with the pure task direction before giving up.
            best_q = q
            for _direction, _label in ((dq, "task+posture"), (dq_task, "task")):
                if _label == "task" and not posture_bias:
                    break
                if _label == "task" and float(np.linalg.norm(_direction)) <= 1e-15:
                    break
                alpha = 1.0
                accepted = False
                for _ in range(8):
                    q_try_raw = q + alpha * _direction
                    q_try = np.clip(q_try_raw, lower, upper)
                    if np.any(q_try != q_try_raw):
                        saturated = True
                    outcome = _evaluate(q_try)
                    if outcome.merit < best.merit - 1e-15:
                        best_q = q_try
                        best = outcome
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
            if not accepted:
                log.debug("IK: no error-decreasing step at iteration %d (stuck)", iteration)
                break
            q = best_q

        ok = bool(best.pos_error <= tol and best.rot_error <= tol)
        if not np.all(np.isfinite(best.q)):  # defensive; cannot happen for finite input
            log.error("IK: non-finite solution, falling back to the seed")
            seed = np.clip(self._nominal if q0 is None else np.asarray(q0, dtype=np.float64), lower, upper)
            return IKResult(seed, False, iterations, float("inf"), float("inf"), True)
        return IKResult(
            q=best.q.copy(),
            ok=ok,
            iterations=iterations,
            pos_error=best.pos_error,
            rot_error=best.rot_error,
            saturated=bool(saturated),
        )

    # -- internals ---------------------------------------------------------------------
    def _resolve_margin(self, joint_margin: Union[float, Sequence[float], None]) -> np.ndarray:
        if joint_margin is None:
            return np.zeros(self.dof, dtype=np.float64)
        if np.isscalar(joint_margin):
            margin = np.full(self.dof, float(joint_margin), dtype=np.float64)
        else:
            margin = np.asarray(joint_margin, dtype=np.float64).reshape(-1)
            if margin.size != self.dof:
                raise ValueError(f"joint_margin must be scalar or length {self.dof}")
        if not np.all(np.isfinite(margin)) or np.any(margin < 0.0):
            raise ValueError("joint_margin must be finite and non-negative")
        half = 0.5 * (self._upper - self._lower)
        if np.any(margin >= half):
            raise ValueError("joint_margin too large: it must leave a non-empty joint range")
        return margin


def eef_delta_to_joints(
    delta_xyz: np.ndarray,
    q: np.ndarray,
    model: ArmModel,
    gain: float = 1.0,
) -> IKResult:
    """Resolve a **world-frame** Cartesian delta into a joint target via IK.

    The delta is *not* rotated into the tool frame: FABLE's policy emits deltas in
    the robot base/world frame (``RobotConfig.command_frame = "world"``), matching
    the geometric Jacobian's frame convention above.  Orientation is *preserved*
    (target rotation = current tool rotation), so this is a position-only motion.

    Parameters
    ----------
    delta_xyz:
        ``(3,)`` metres, world frame.
    q:
        Current joint configuration (rad), used as the IK seed.
    model:
        The arm model (a new :class:`ArmKinematics` is built per call; for hot
        paths construct one ``ArmKinematics`` and call ``inverse`` directly).
    gain:
        Scale applied to the delta (``1.0`` = as commanded).

    Returns
    -------
    IKResult
        ``ok=False`` means "do not move" (unreachable / singular / clamped).
    """
    delta = np.asarray(delta_xyz, dtype=np.float64).reshape(-1)
    if delta.size != 3:
        raise KinematicsError(f"delta_xyz must have 3 entries, got {delta.size}")
    if not np.all(np.isfinite(delta)):
        raise KinematicsError("delta_xyz contains NaN/inf")
    if not math.isfinite(gain):
        raise ValueError("gain must be finite")
    kin = ArmKinematics(model)
    pos, rot = kin.forward(q)
    target = pos + float(gain) * delta
    # preserve orientation: the eef rotates with the arm but the command has no
    # rotational component, so hold the current rotation
    return kin.inverse(target, rot, q0=q)
