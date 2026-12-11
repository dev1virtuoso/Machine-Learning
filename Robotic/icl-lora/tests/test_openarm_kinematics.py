"""Tests for OpenArm forward/inverse kinematics and the Jacobian."""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.kinematics import (
    body_transforms,
    damped_pseudoinverse,
    ee_position,
    forward_kinematics,
    interpolate_min_jerk,
    inverse_kinematics,
    jacobian,
    sample_reachable_position,
)
from icl_lora.openarm.spec import load_arm


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


def test_home_end_effector_is_finite(spec):
    pose = forward_kinematics(spec, spec.home_q)
    assert pose.shape == (4, 4)
    assert np.allclose(pose[3], [0, 0, 0, 1])
    rotation = pose[:3, :3]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    position = ee_position(spec, spec.home_q)
    assert np.all(np.isfinite(position))
    # The arm is mounted at ~0.7 m and reaches down/forward at the home pose.
    assert 0.2 < position[2] < 1.0


def test_forward_kinematics_changes_with_joints(spec):
    base = ee_position(spec, spec.home_q)
    moved = ee_position(spec, spec.home_q + np.array([0.2, 0, 0, 0, 0, 0, 0]))
    assert np.linalg.norm(moved - base) > 1e-3


def test_jacobian_matches_finite_differences(spec):
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
        jac = jacobian(spec, q)
        assert jac.shape == (6, 7)
        numeric = np.zeros((3, 7))
        eps = 1e-7
        for j in range(7):
            delta = np.zeros(7)
            delta[j] = eps
            numeric[:, j] = (ee_position(spec, q + delta) - ee_position(spec, q - delta)) / (2 * eps)
        assert np.allclose(jac[:3], numeric, atol=1e-6)
        # Angular part must be the world-frame joint axes.
        transforms = body_transforms(spec, q)
        for i, body in enumerate(spec.actuated):
            axis = transforms[list(spec.bodies).index(body)][:3, :3] @ np.asarray(body.joint.axis)
            assert np.allclose(jac[3:, i], axis, atol=1e-12)


def test_damped_pseudoinverse_properties():
    jac = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pinv = damped_pseudoinverse(jac, damping=1e-6)
    assert pinv.shape == (3, 2)
    assert np.allclose(jac @ pinv, np.eye(2), atol=1e-4)


def test_inverse_kinematics_reaches_sampled_positions(spec):
    rng = np.random.default_rng(1)
    errors = []
    for _ in range(6):
        q = rng.uniform(spec.lower_limits + 0.2, spec.upper_limits - 0.2)
        target = ee_position(spec, q)
        solution, converged, error = inverse_kinematics(spec, target, seed=spec.home_q)
        errors.append(error)
        assert converged
        assert spec.within_limits(solution, margin=1e-6).all()
        assert np.linalg.norm(ee_position(spec, solution) - target) < 1e-3
    assert max(errors) < 1e-3


def test_inverse_kinematics_reports_unreachable_target(spec):
    target = np.array([5.0, 5.0, 5.0])
    _, converged, error = inverse_kinematics(spec, target, restarts=2)
    assert not converged
    assert error > 1.0


def test_min_jerk_interpolation_endpoints_and_smoothness():
    q0 = np.zeros(7)
    q1 = np.ones(7) * 0.5
    trajectory = interpolate_min_jerk(q0, q1, 101)
    assert np.allclose(trajectory[0], q0)
    assert np.allclose(trajectory[-1], q1)
    # Zero velocity at both ends.
    assert np.linalg.norm(trajectory[1] - trajectory[0]) < 1e-4
    assert np.linalg.norm(trajectory[-1] - trajectory[-2]) < 1e-4
    # Monotone progression in each joint.
    assert np.all(np.diff(trajectory, axis=0) >= -1e-12)


def test_sample_reachable_position_is_inside_limits(spec):
    rng = np.random.default_rng(4)
    for _ in range(10):
        q, p = sample_reachable_position(spec, rng)
        assert spec.within_limits(q, margin=0.1).all()
        assert np.linalg.norm(ee_position(spec, q) - p) < 1e-12
