"""Kinematics invariants: the Jacobian, the home pose and IK."""

from __future__ import annotations

import numpy as np

from lowrank_vla.sim.embodiments import DOWN_ROTATION, S6, T7
from lowrank_vla.sim.expert import ExpertConfig, TaskSpaceExpert, solve_ik
from lowrank_vla.sim.kinematics import rot_error, rotation_log, so3_exp

ARMS = (S6, T7)


def test_home_pose_points_down():
    for arm in ARMS:
        _, R = arm.fk(arm.home)
        assert np.allclose(R, DOWN_ROTATION, atol=1e-6), arm.name
        assert np.allclose(arm.fk(arm.home)[1][:, 2], [0, 0, -1], atol=1e-6)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    for arm in ARMS:
        q = arm.clip(arm.home + rng.normal(0, 0.2, arm.n_joints))
        J = arm.jacobian(q)
        eps = 1e-6
        p0, R0 = arm.fk(q)
        for i in range(arm.n_joints):
            dq = np.zeros(arm.n_joints)
            dq[i] = eps
            p1, _ = arm.fk(q + dq)
            assert np.allclose((p1 - p0) / eps, J[:3, i], atol=1e-5)
            # angular part: R(q+dq) R(q)^T ~ exp(skew(omega eps))
            _, R1 = arm.fk(q + dq)
            omega = rotation_log(R1 @ R0.T) / eps
            assert np.allclose(omega, J[3:, i], atol=1e-4)


def test_twist_maps_to_expected_motion():
    rng = np.random.default_rng(1)
    for arm in ARMS:
        q = arm.clip(arm.home + rng.normal(0, 0.2, arm.n_joints))
        p0, R0 = arm.fk(q)
        tw = np.array([0.01, -0.02, 0.0, 0.0, 0.0, 0.03])
        dq = arm.twist_to_joint_velocity(q, tw)
        p1, R1 = arm.fk(q + dq)
        # damped pseudo-inverse: the achieved twist is close to the command
        assert np.linalg.norm((p1 - p0) - tw[:3]) < 5e-3
        assert np.linalg.norm(rot_error(so3_exp(tw[3:]), R1 @ R0.T)) < 5e-2


def test_rotation_log_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(50):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(0, np.pi)
        R = so3_exp(axis * angle)
        omega = rotation_log(R)
        assert np.isclose(np.linalg.norm(omega), angle, atol=1e-6)
        assert np.allclose(so3_exp(omega), R, atol=1e-6)


def test_ik_reaches_home():
    for arm in ARMS:
        p, _ = arm.fk(arm.home)
        q, ep, er = solve_ik(arm, p, DOWN_ROTATION, q0=arm.home + 0.05, iters=200)
        assert ep < 1e-2 and er < 0.08, (arm.name, ep, er)


def test_expert_reaches_nearby_goal():
    for arm in ARMS:
        p, _ = arm.fk(arm.home)
        goal = p + np.array([0.04, 0.03, 0.0])
        expert = TaskSpaceExpert(arm, ExpertConfig())
        traj = expert.rollout(arm.home.copy(), goal, 24)
        assert np.linalg.norm(traj["ee"][-1] - goal) < 0.02
