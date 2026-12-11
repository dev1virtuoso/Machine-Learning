"""The embodiment interface shared by the analytic arm and the MuJoCo twin.

Everything downstream of the simulator (the task-space expert, the theory
instantiation, the projection initialisation and the training/evaluation loops)
only needs the handful of kinematic operations defined here.  Two very different
backends implement them:

``SerialArm``
    the dependency-free analytic serial chain used for the 6-DoF source arm
    (``S6``) and the legacy abstract 7-DoF arm (``T7``);
``OpenArmModel``
    the official OpenArm v2 MuJoCo model (MJCF from ``enactic/openarm_mujoco``),
    which provides the real joint limits, inertias, collision geometry and
    actuator model.

This is the seam that lets the project move from "abstract kinematics" to an
"OpenArm digital twin" without rewriting the theory or the learning code.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["Embodiment"]


@runtime_checkable
class Embodiment(Protocol):
    """Kinematic + actuation contract for one robot arm."""

    name: str
    kind: str  # "serial" | "mujoco"
    n_joints: int
    action_dim: int
    home: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    damping: float

    def clip(self, q: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...

    def in_limits(self, q: np.ndarray) -> bool:  # pragma: no cover - protocol
        ...

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover
        ...

    def ee_pose(self, q: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...

    def jacobian(self, q: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...

    def twist_to_joint_velocity(self, q: np.ndarray, twist: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...

    def joint_positions(self, q: np.ndarray) -> np.ndarray:  # pragma: no cover
        ...
