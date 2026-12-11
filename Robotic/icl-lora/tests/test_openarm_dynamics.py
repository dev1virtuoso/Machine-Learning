"""Tests for the NumPy rigid-body dynamics of the OpenArm arm.

The most important test in this file is ``test_inverse_dynamics_matches_mujoco``:
the host-side dynamics used for gravity compensation on the real robot is
validated against MuJoCo's recursive Newton-Euler to machine precision.  That is
what makes it defensible to use the NumPy model off the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.dynamics import (
    bias_force,
    effective_inertia,
    friction_torque,
    gravity_torque,
    inverse_dynamics,
    mass_matrix,
    total_energy,
)
from icl_lora.openarm.spec import load_arm


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


def test_gravity_torque_is_finite_and_plausible(spec):
    tau = gravity_torque(spec, spec.home_q)
    assert tau.shape == (7,)
    assert np.all(np.isfinite(tau))
    assert np.all(np.abs(tau) < spec.torque_limits)


def test_gravity_torque_changes_with_configuration(spec):
    rng = np.random.default_rng(0)
    values = [gravity_torque(spec, rng.uniform(spec.lower_limits, spec.upper_limits)) for _ in range(5)]
    assert np.std([v[1] for v in values]) > 0.1


def test_zero_velocity_zero_acceleration_equals_gravity(spec):
    q = spec.home_q
    zero = np.zeros(7)
    assert np.allclose(inverse_dynamics(spec, q, zero, zero), gravity_torque(spec, q))
    assert np.allclose(bias_force(spec, q, zero), gravity_torque(spec, q))


def test_mass_matrix_is_symmetric_positive_definite(spec):
    rng = np.random.default_rng(2)
    for _ in range(5):
        q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
        mass = mass_matrix(spec, q)
        assert mass.shape == (7, 7)
        assert np.allclose(mass, mass.T, atol=1e-12)
        assert np.linalg.eigvalsh(mass).min() > 0
        assert np.all(np.diag(mass) > 0)
        effective_inertia(spec, q)


def test_inverse_dynamics_is_linear_in_acceleration(spec):
    rng = np.random.default_rng(3)
    q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
    qd = rng.normal(0, 0.2, 7)
    a1 = rng.normal(0, 1, 7)
    a2 = rng.normal(0, 1, 7)
    tau_sum = inverse_dynamics(spec, q, qd, a1 + a2)
    tau_parts = (
        inverse_dynamics(spec, q, qd, a1)
        + inverse_dynamics(spec, q, qd, a2)
        - bias_force(spec, q, qd)
    )
    assert np.allclose(tau_sum, tau_parts, atol=1e-9)


def test_power_and_energy_are_consistent(spec):
    """For a passive arm, dT/dt at zero velocity equals -d/dt(potential)."""
    q = spec.home_q
    qd = np.zeros(7)
    kinetic, potential = total_energy(spec, q, qd)
    assert kinetic == pytest.approx(0.0, abs=1e-12)
    assert potential > 0.0
    kinetic_moving, _ = total_energy(spec, q, np.ones(7) * 0.1)
    assert kinetic_moving > 0.0
    # Gravity power = tau_g . qd must equal -d(potential)/dt.
    qd = np.random.default_rng(5).normal(0, 0.1, 7)
    h = 1e-6
    _, potential_plus = total_energy(spec, q + h * qd, np.zeros(7))
    _, potential_minus = total_energy(spec, q - h * qd, np.zeros(7))
    d_potential = (potential_plus - potential_minus) / (2 * h)
    tau = gravity_torque(spec, q)
    # tau_g = dV/dq, so the gravity torque does positive work when the
    # potential increases.
    assert tau @ qd == pytest.approx(d_potential, rel=1e-6, abs=1e-9)


def test_friction_torque_opposes_motion(spec):
    qd = np.array([1.0, -0.5, 0.2, -0.1, 0.3, -0.4, 0.1])
    tau = friction_torque(spec, qd)
    assert np.all(tau * qd >= 0)
    viscous = friction_torque(spec, qd, coulomb=False)
    assert np.allclose(viscous, spec.damping * qd)


# ---------------------------------------------------------------------------
# MuJoCo cross-check (the important one)
# ---------------------------------------------------------------------------


def test_inverse_dynamics_matches_mujoco(spec):
    mujoco = pytest.importorskip("mujoco")
    from icl_lora.openarm.model import load_model

    model = load_model(spec=spec, variant="effort")
    data = mujoco.MjData(model)
    rng = np.random.default_rng(7)
    max_inverse = 0.0
    max_gravity = 0.0
    for _ in range(25):
        q = rng.uniform(spec.lower_limits + 0.05, spec.upper_limits - 0.05)
        qd = rng.normal(0, 0.4, 7)
        qdd = rng.normal(0, 0.6, 7)
        # mu.j_forward computes qacc from the dynamics, so set qacc afterwards.
        data.qpos[:] = q
        data.qvel[:] = qd
        data.qacc[:] = 0.0
        mujoco.mj_forward(model, data)
        data.qacc[:] = qdd
        reference = np.zeros(7)
        mujoco.mj_rne(model, data, 1, reference)
        max_inverse = max(max_inverse, float(np.abs(reference - inverse_dynamics(spec, q, qd, qdd)).max()))

        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        mujoco.mj_forward(model, data)
        mujoco.mj_rne(model, data, 0, reference)
        max_gravity = max(max_gravity, float(np.abs(reference - gravity_torque(spec, q)).max()))
    assert max_inverse < 1e-8, max_inverse
    assert max_gravity < 1e-8, max_gravity


def test_mass_matrix_matches_mujoco(spec):
    mujoco = pytest.importorskip("mujoco")
    from icl_lora.openarm.model import load_model

    model = load_model(spec=spec, variant="effort")
    data = mujoco.MjData(model)
    rng = np.random.default_rng(8)
    for _ in range(5):
        q = rng.uniform(spec.lower_limits + 0.1, spec.upper_limits - 0.1)
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        dense = np.zeros((7, 7))
        mujoco.mj_fullM(model, data, dense)
        # MuJoCo adds the joint armature (rotor inertia) to the mass matrix;
        # the rigid-body mass matrix does not.
        reference = dense - np.diag(np.asarray(model.dof_armature))
        assert np.allclose(reference, mass_matrix(spec, q), atol=1e-9)


def test_forward_kinematics_matches_mujoco_body_frames(spec):
    mujoco = pytest.importorskip("mujoco")
    from icl_lora.openarm.kinematics import body_transforms
    from icl_lora.openarm.model import load_model

    model = load_model(spec=spec, variant="effort")
    data = mujoco.MjData(model)
    rng = np.random.default_rng(9)
    for _ in range(10):
        q = rng.uniform(spec.lower_limits + 0.05, spec.upper_limits - 0.05)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        transforms = body_transforms(spec, q)
        for index, body in enumerate(spec.bodies):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.name)
            assert np.allclose(data.xpos[body_id], transforms[index][:3, 3], atol=1e-10)
            assert np.allclose(data.xmat[body_id].reshape(3, 3), transforms[index][:3, :3], atol=1e-10)
