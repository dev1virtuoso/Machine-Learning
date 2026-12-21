"""Motion primitives: Cartesian min-jerk segments and admittance force control.

Two controllers are used by the episode runner:

``CartesianMinJerk``
    Straight-line TCP motion with slerped orientation and a polynomial
    (minimum-jerk) time law.  Straight-line motion about the TCP keeps the
    tool inside a 0.11 m ball around a point that is always above the table,
    so the approach cannot clip the cell furniture.

``AdmittanceForceController``
    The force loop.  The plant is a linear spring (the foam), so commanding the
    nominal TCP height is equivalent to commanding the compression
    ``delta = F / k``; the admittance law adds integral action on the measured
    normal force to reject the static error caused by pad pose uncertainty,
    tool drag and joint compliance::

        dz = -clip(gain * (F_target - F_measured), -v_max, v_max) * dt

    Positive measured force means the pad pushes the tip along +z, so the TCP is
    lowered (negative dz) while the force is still below its target.
"""
from __future__ import annotations

import numpy as np

from pdl_openarm.sim.kinematics import quat_conj, quat_mul


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    """Minimum-jerk time law on s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def slerp(rot0: np.ndarray, rot1: np.ndarray, s: float) -> np.ndarray:
    """Spherical interpolation between two rotation matrices."""
    import mujoco

    q0 = np.zeros(4)
    q1 = np.zeros(4)
    mujoco.mju_mat2Quat(q0, np.ascontiguousarray(rot0).flatten())
    mujoco.mju_mat2Quat(q1, np.ascontiguousarray(rot1).flatten())
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1.0 - s) * theta) * q0 + np.sin(s * theta) * q1) / np.sin(theta)
    q /= np.linalg.norm(q)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


class CartesianMinJerk:
    """A single straight-line, fixed-duration TCP segment."""

    def __init__(
        self,
        p0: np.ndarray,
        r0: np.ndarray,
        p1: np.ndarray,
        r1: np.ndarray,
        n_steps: int,
    ):
        self.p0 = np.asarray(p0, dtype=float)
        self.p1 = np.asarray(p1, dtype=float)
        self.r0 = np.asarray(r0, dtype=float)
        self.r1 = np.asarray(r1, dtype=float)
        self.n_steps = max(int(n_steps), 1)
        self.k = 0

    def done(self) -> bool:
        return self.k >= self.n_steps

    def step(self) -> tuple[np.ndarray, np.ndarray]:
        s = float(min_jerk(self.k / max(self.n_steps - 1, 1)))
        self.k += 1
        return self.p0 + s * (self.p1 - self.p0), slerp(self.r0, self.r1, s)


class AdmittanceForceController:
    """Integral admittance on the measured axial force."""

    def __init__(self, gain: float = 4.0e-3, max_speed: float = 0.06, dt: float = 0.002):
        self.gain = float(gain)
        self.max_speed = float(max_speed)
        self.dt = float(dt)

    def step(self, force_measured: float, force_target: float) -> float:
        """Advance/displacement along the pressing axis for this control step.

        Positive means "move further into the surface".  The plant is a spring,
        so the integral of the force error is exactly the depth correction the
        compliant tool has to make.
        """
        speed = self.gain * (force_target - force_measured)
        speed = float(np.clip(speed, -self.max_speed, self.max_speed))
        return speed * self.dt


class GripForceServo:
    """Integral force controller for the Galbot gripper drive.

    The plant is the silicone pad spring: commanding the drive hinge deeper by
    ``dq`` compresses the pads by ``dx ~ 0.039 m * dq`` (per radian of the
    official linkage), so force rises steeply with the command.  The servo
    integrates the force error into the hinge command, with three rates:

    * free travel  — no contact yet (``F < contact_eps``): close at ``free_rate``;
    * regulation   — ``dq/dt = clip(gain * (F_target - F), -max_rate, max_rate)``;
    * release      — ``F_target <= 0``: open at ``open_rate`` until fully open.

    The actuator itself is the gripper's stock position servo (kp 200, kv 0.35,
    torque limit 3.825 N m), so the command written here is a hinge angle.
    """

    def __init__(
        self,
        gain: float = 0.02,
        max_rate: float = 2.0,
        free_rate: float = 1.5,
        open_rate: float = 3.0,
        open_angle: float = 0.0,
        close_angle: float = 1.703,
        dt: float = 0.002,
        contact_eps: float = 0.5,
        lead: float = 0.35,
    ):
        self.gain = float(gain)
        self.max_rate = float(max_rate)
        self.free_rate = float(free_rate)
        self.open_rate = float(open_rate)
        self.open_angle = float(open_angle)
        self.close_angle = float(close_angle)
        self.dt = float(dt)
        self.contact_eps = float(contact_eps)
        self.lead = float(lead)

    def reset(self, angle: float | None = None) -> None:
        self._angle = self.open_angle if angle is None else float(angle)

    def step(self, target: float, force: float, command: float, angle: float | None = None,
             open_loop: bool = False) -> float:
        """Return the next hinge command angle (rad).

        ``angle`` is the measured hinge angle; during free travel the command is
        kept at most ``lead`` rad ahead of it so it cannot wind up against the
        mechanical stop before the pads even touch.
        """
        dt = self.dt
        if target <= 0.0:                       # release: open the fingers
            return max(self.open_angle, command - self.open_rate * dt)
        if open_loop or force < self.contact_eps:   # free travel until contact
            nxt = min(self.close_angle, command + self.free_rate * dt)
            if angle is not None:
                nxt = min(nxt, angle + self.lead)
            return nxt
        rate = float(np.clip(self.gain * (target - force), -self.max_rate, self.max_rate))
        return float(np.clip(command + rate * dt, self.open_angle, self.close_angle))
