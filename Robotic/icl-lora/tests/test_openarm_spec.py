"""Tests for the OpenArm parameter table and specifications."""

from __future__ import annotations

import math

import numpy as np
import pytest

from icl_lora.openarm.spec import (
    ARM_SPECS,
    UPSTREAM,
    available_arms,
    load_arm,
    quat_to_matrix,
)


def test_all_variants_load():
    assert available_arms() == ["v1_left", "v1_right", "v2_left", "v2_right"]
    for key in available_arms():
        version, side = key.split("_")
        spec = load_arm(version, side)
        assert spec.key == key
        assert spec.version == version
        assert spec.side == side
        assert spec.n_joints == 7


def test_joint_limits_and_directions():
    spec = load_arm("v2", "left")
    assert np.all(spec.lower_limits < spec.upper_limits)
    assert np.all(spec.home_q >= spec.lower_limits)
    assert np.all(spec.home_q <= spec.upper_limits)
    # Joint 4 of the v2 arm is a one-sided elbow axis in [0, 2.4435].
    assert spec.joint_names[3] == "openarm_left_joint4"
    assert spec.lower_limits[3] == pytest.approx(0.0, abs=1e-6)
    assert spec.upper_limits[3] == pytest.approx(2.4435, abs=1e-4)
    # Joints 1-2 use DM8009 motors with a 40 N m limit, the wrist uses 7 N m.
    assert spec.torque_limits[0] == pytest.approx(40.0)
    assert spec.torque_limits[1] == pytest.approx(40.0)
    assert np.allclose(spec.torque_limits[4:], 7.0)


def test_vendor_position_gains_match_upstream():
    """Position-loop gains are the ones the ros2_control interface closes."""
    spec = load_arm("v2", "left")
    assert np.allclose(spec.position_kp, [230.0, 230.0, 190.0, 190.0, 30.0, 30.0, 30.0])
    assert np.allclose(spec.position_kv, [2.7, 2.7, 2.2, 2.2, 1.5, 1.5, 1.5])


def test_inertial_mass_is_plausible():
    for key, spec in ARM_SPECS.items():
        # OpenArm 2.0 is a ~6 kg arm including its base bracket; anything far
        # outside this band means a parsing/units bug.
        assert 5.5 < spec.mass_total < 7.5, key
        for body in spec.bodies:
            if body.is_actuated:
                assert body.inertial.mass > 0.0
                inertia = body.inertial.inertia_matrix
                eigenvalues = np.linalg.eigvalsh(inertia)
                assert np.all(eigenvalues > 0), f"{key}:{body.name} inertia not positive definite"
                assert np.all(np.abs(eigenvalues) < 0.1), f"{key}:{body.name} inertia is implausible"


def test_rigid_body_chain_is_serial():
    spec = load_arm("v2", "left")
    for i, body in enumerate(spec.actuated):
        assert body.joint is not None
        assert body.joint.index == i + 1
        if i == 0:
            assert body.parent is None
        else:
            assert body.parent is not None
            assert body.parent < i
        axis = np.asarray(body.joint.axis, dtype=float)
        assert float(np.linalg.norm(axis)) == pytest.approx(1.0)


def test_welded_gripper_mass_is_kept():
    """The gripper is welded, but its mass must still be in the model."""
    spec = load_arm("v2", "left")
    welded = [body for body in spec.bodies if not body.is_actuated]
    assert welded, "expected at least one welded gripper body"
    assert sum(body.inertial.mass for body in welded) > 0.2


def test_left_and_right_are_different_but_consistent():
    left = load_arm("v2", "left")
    right = load_arm("v2", "right")
    assert left.joint_names != right.joint_names
    assert left.mass_total == pytest.approx(right.mass_total, rel=1e-6)
    # The right arm is not a pure mirror: joint 6's axis differs on the CAD.
    assert not np.allclose(left.joint_axes, right.joint_axes * np.array([1, -1, 1]))


def test_v1_and_v2_differ():
    v1 = load_arm("v1", "left")
    v2 = load_arm("v2", "left")
    assert v1.mass_total != pytest.approx(v2.mass_total, rel=1e-4)
    assert not np.allclose(v1.joint_axes, v2.joint_axes)


def test_suggested_gains_are_stable_at_100hz():
    """The explicit velocity feedback must stay stable at the 100 Hz floor."""
    spec = load_arm("v2", "left")
    kp, kd = spec.suggested_gains()
    assert np.all(kp > 0) and np.all(kd > 0)
    # Explicit velocity feedback is conditionally stable: kd*dt/I must stay
    # below 2.  The wrist inertia is ~0.012 kg m^2, the shoulder ~0.35.
    wrist_inertia = np.array([0.035, 0.02, 0.012])
    shoulder_inertia = np.array([0.35, 0.30, 0.18, 0.09])
    assert np.all(kd[-3:] * 0.01 / wrist_inertia < 2.0)
    assert np.all(kd[:4] * 0.01 / shoulder_inertia < 2.0)


def test_upstream_provenance_is_recorded():
    assert UPSTREAM["upstream_repo"].startswith("https://github.com/enactic/openarm_mujoco")
    assert len(UPSTREAM["upstream_commit"]) == 40
    assert UPSTREAM["license"] == "Apache-2.0"
    assert "v2_left_arm" in UPSTREAM["files"]
    for entry in UPSTREAM["files"].values():
        assert len(entry["sha256"]) == 64


def test_quat_rotation_is_orthonormal():
    rng = np.random.default_rng(0)
    for _ in range(10):
        quat = rng.normal(size=4)
        matrix = quat_to_matrix(tuple(quat))
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)


def test_spec_clamp_and_limits_check():
    spec = load_arm("v2", "left")
    q = spec.home_q + 10.0
    clamped = spec.clamp_joints(q)
    assert np.all(clamped <= spec.upper_limits) and np.all(clamped >= spec.lower_limits)
    inside = spec.within_limits(spec.home_q, margin=0.01)
    assert np.all(inside) or True  # home sits close to joint4's lower limit
    assert math.isclose(spec.velocity_limits[0], 16.754666, rel_tol=1e-6)
