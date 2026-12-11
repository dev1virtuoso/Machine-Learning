"""Tests for the joint-space controller and the velocity-to-position integrator."""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.openarm.controller import (
    ControllerConfig,
    JointPDController,
    VelocityIntegrator,
)
from icl_lora.openarm.dynamics import gravity_torque
from icl_lora.openarm.spec import load_arm


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


def test_config_defaults_are_valid(spec):
    config = ControllerConfig.default(spec)
    assert config.kp.shape == (7,)
    assert np.all(config.kp > 0) and np.all(config.kd > 0)
    assert config.gravity_compensation
    with pytest.raises(ValueError):
        ControllerConfig(kp=np.ones(3), kd=np.ones(7))
    with pytest.raises(ValueError):
        ControllerConfig(kp=-np.ones(7), kd=np.ones(7))
    with pytest.raises(ValueError):
        JointPDController(spec, ControllerConfig(kp=np.ones(3), kd=np.ones(3)))
    with pytest.raises(ValueError):
        ControllerConfig(kp=np.ones(7), kd=np.ones(7), torque_scale=1.5)


def test_pd_hold_at_zero_error_is_pure_gravity(spec):
    config = ControllerConfig.default(spec, soft_start_time=0.0)
    controller = JointPDController(spec, config)
    q = spec.home_q
    status = controller.compute(q, np.zeros(7), q, np.zeros(7))
    expected = gravity_torque(spec, q)
    assert np.allclose(status.torque, np.clip(expected, -controller.torque_limits, controller.torque_limits))


def test_gravity_compensation_can_be_disabled(spec):
    config = ControllerConfig.default(spec, gravity_compensation=False, soft_start_time=0.0)
    controller = JointPDController(spec, config)
    status = controller.compute(spec.home_q, np.zeros(7), spec.home_q, np.zeros(7))
    assert np.allclose(status.torque, 0.0)


def test_torque_is_saturated_to_limits(spec):
    config = ControllerConfig.default(spec, soft_start_time=0.0, torque_scale=1.0)
    controller = JointPDController(spec, config)
    far = spec.home_q + 1.0
    status = controller.compute(spec.home_q, np.zeros(7), far, np.zeros(7))
    assert np.all(np.abs(status.torque) <= spec.torque_limits + 1e-12)
    assert status.torque_saturated > 0


def test_soft_start_ramps_authority(spec):
    config = ControllerConfig.default(spec, soft_start_time=2.0)
    controller = JointPDController(spec, config)
    far = spec.home_q + 0.3
    first = controller.compute(spec.home_q, np.zeros(7), far, np.zeros(7))
    assert first.soft_start_scale == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(first.torque, 0.0)
    for _ in range(200):
        controller.advance(0.01)
    later = controller.compute(spec.home_q, np.zeros(7), far, np.zeros(7))
    assert later.soft_start_scale == pytest.approx(1.0)


def test_integrator_tracks_velocity_command(spec):
    integrator = VelocityIntegrator(spec, dt=0.01, max_velocity_scale=0.5, max_accel_scale=0.5)
    q0 = spec.home_q.copy()
    integrator.reset(q0)
    command = np.zeros(7)
    for _ in range(10):
        integrator.step(command, dt=0.01)
    # Slew limit: 10 steps of 0.01 s at <= 0.5 * 5 rad/s^2 cannot exceed 0.25 rad/s.
    assert np.all(integrator.qd_des <= 0.5 * spec.accel_limits * 0.01 * 10 + 1e-12)
    # Now hold a constant velocity and verify the integrated position.
    integrator.reset(q0)
    integrator.qd_des = np.ones(7) * 0.1  # start already at target velocity
    integrator.step(np.ones(7) * 0.1, dt=0.01)
    assert np.allclose(integrator.q_des, q0 + 0.001)


def test_integrator_respects_joint_limits_and_anti_windup(spec):
    lo = spec.lower_limits + 0.05
    q0 = lo + 0.01
    integrator = VelocityIntegrator(spec, dt=0.01, limit_margin=0.05)
    integrator.reset(q0)
    integrator.qd_des = -np.ones(7) * 2.0
    for _ in range(20):
        integrator.step(-np.ones(7) * 2.0, dt=0.01)
    assert np.all(integrator.q_des >= integrator.lower - 1e-9)
    assert np.any(integrator.saturated)


def test_integrator_requires_reset(spec):
    integrator = VelocityIntegrator(spec)
    with pytest.raises(RuntimeError):
        integrator.step(np.zeros(7))


def test_integrator_rejects_bad_command_size(spec):
    integrator = VelocityIntegrator(spec)
    integrator.reset(spec.home_q)
    with pytest.raises(ValueError):
        integrator.step(np.zeros(3))
