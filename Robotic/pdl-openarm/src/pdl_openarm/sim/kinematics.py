"""Kinematics of the OpenArm right arm: FK, Jacobian, damped-least-squares IK.

The arm is a 7-DOF redundant manipulator.  All control in this project is
expressed on the *nominal tool centre point* (``pdl_tool_tcp``): the
uncompressed tip of the series-elastic tool, i.e. a frame that is rigidly
attached to the flange.  Using the nominal TCP (rather than the compressed tip)
keeps the force loop a pure position loop on a compliant plant, which is what
makes the admittance controller stable at 500 Hz.
"""
from __future__ import annotations

import mujoco
import numpy as np

from pdl_openarm.sim.scene import TOOL_TCP

ARM_JOINT_TEMPLATE = "openarm_right_joint{}"
ARM_ACTUATOR_TEMPLATE = "right_joint{}_ctrl"
N_ARM_JOINTS = 7


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.ascontiguousarray(a), np.ascontiguousarray(b))
    return out


def rotation_error(rot_current: np.ndarray, rot_desired: np.ndarray) -> np.ndarray:
    """Rotation vector (angle * axis, rad) taking ``rot_current`` to ``rot_desired``."""
    qc = np.zeros(4)
    qd = np.zeros(4)
    mujoco.mju_mat2Quat(qc, np.ascontiguousarray(rot_current).flatten())
    mujoco.mju_mat2Quat(qd, np.ascontiguousarray(rot_desired).flatten())
    qe = quat_mul(qd, quat_conj(qc))
    if qe[0] < 0.0:
        qe = -qe
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, qe, 1.0)
    return vel


class ArmKinematics:
    """Articulated kinematics helper bound to one ``MjModel``/``MjData`` pair."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, tcp_site: str = TOOL_TCP):
        self.model = model
        self.data = data
        #: scratch state used for all FK/IK queries so the live simulation state
        #: is never written by a kinematic query
        self.scratch = mujoco.MjData(model)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site)
        if self.site < 0:
            raise ValueError(f"site {tcp_site!r} not found")
        self.joints = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, ARM_JOINT_TEMPLATE.format(i + 1))
            for i in range(N_ARM_JOINTS)
        ]
        self.dofs = np.array([model.jnt_dofadr[j] for j in self.joints], dtype=int)
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.joints], dtype=int)
        self.actuators = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, ARM_ACTUATOR_TEMPLATE.format(i + 1))
            for i in range(N_ARM_JOINTS)
        ]
        self.lower = np.array([model.jnt_range[j][0] for j in self.joints])
        self.upper = np.array([model.jnt_range[j][1] for j in self.joints])

    # -- state ------------------------------------------------------------
    def joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.dofs].copy()

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self.site].copy(),
            self.data.site_xmat[self.site].reshape(3, 3).copy(),
        )

    def flange_rotation(self) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "openarm_right_ee_base_link")
        return self.data.xmat[bid].reshape(3, 3).copy()

    def press_axis(self) -> np.ndarray:
        """World unit vector of the pressing direction (flange -> tool tip).

        The tool is mounted along the gripper axis, i.e. the flange's ``-z``.
        """
        return -self.flange_rotation()[:, 2]

    def jacobian(self) -> np.ndarray:
        """6x7 Jacobian of the nominal TCP in world coordinates (live state)."""
        return self._jacobian(self.data)

    def _jacobian(self, data: mujoco.MjData) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jacp, jacr, self.site)
        return np.vstack([jacp[:, self.dofs], jacr[:, self.dofs]])

    # -- forward kinematics for arbitrary q -------------------------------
    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """FK at joint configuration ``q`` (evaluated on the scratch state).

        The scratch state inherits every joint not in the arm (lifter, fingers,
        left arm) from the live state so that FK is bit-identical to the
        simulator's own kinematics.
        """
        self.scratch.qpos[:] = self.data.qpos
        self.scratch.qvel[:] = self.data.qvel
        self.scratch.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)
        return (
            self.scratch.site_xpos[self.site].copy(),
            self.scratch.site_xmat[self.site].reshape(3, 3).copy(),
        )

    def jacobian_at(self, q: np.ndarray) -> np.ndarray:
        """6x7 Jacobian at joint configuration ``q`` (scratch state)."""
        self.forward(q)
        return self._jacobian(self.scratch)

    # -- inverse kinematics ----------------------------------------------
    def ik(
        self,
        q0: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        iters: int = 200,
        damping: float = 0.02,
        max_step: float = 0.15,
        tol_pos: float = 1e-5,
        tol_rot: float = 1e-4,
    ) -> np.ndarray:
        """Damped least-squares IK with joint-limit clamping."""
        q = np.clip(np.asarray(q0, dtype=float).copy(), self.lower, self.upper)
        for _ in range(iters):
            pos, rot = self.forward(q)
            err_p = np.asarray(position, dtype=float) - pos
            err_r = rotation_error(rot, rotation)
            if np.linalg.norm(err_p) < tol_pos and np.linalg.norm(err_r) < tol_rot:
                break
            jac = self.jacobian_at(q)
            mat = jac @ jac.T + damping**2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(mat, np.concatenate([err_p, err_r]))
            dq = np.clip(dq, -max_step, max_step)
            q = np.clip(q + dq, self.lower, self.upper)
        return q

    def ik_error(self, q: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> tuple[float, float]:
        pos, rot = self.forward(q)
        return float(np.linalg.norm(np.asarray(position) - pos)), float(
            np.linalg.norm(rotation_error(rot, rotation))
        )

    def ik_global(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        restarts: int = 24,
        seed: int = 0,
        prefer: np.ndarray | None = None,
    ) -> np.ndarray:
        """Multi-start IK; returns the feasible solution closest to ``prefer``."""
        rng = np.random.default_rng(seed)
        candidates: list[tuple[float, np.ndarray]] = []
        for _ in range(restarts):
            q0 = rng.uniform(self.lower, self.upper)
            q = self.ik(q0, position, rotation, iters=300)
            ep, er = self.ik_error(q, position, rotation)
            if ep < 2e-4 and er < 2e-3:
                score = 0.0 if prefer is None else float(np.linalg.norm(q - prefer))
                candidates.append((score, q))
        if not candidates:
            raise RuntimeError(f"IK failed for target {position} (no feasible start found)")
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    # -- actuation --------------------------------------------------------
    def set_command(self, q: np.ndarray) -> None:
        for act, value in zip(self.actuators, q):
            self.data.ctrl[act] = float(value)
