"""Tests for the deterministic mock backend.

The mock is the plant used by the runtime and calibration tests, so its three
command modes, its limit behaviour, and every fault-injection switch are
verified here.
"""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.hardware.mock import MockBackend
from icl_lora.hardware.types import CommandMode, JointCommand, RobotState
from icl_lora.openarm.dynamics import gravity_torque
from icl_lora.openarm.spec import load_arm

SPEC = load_arm("v2", "left")
N = SPEC.n_joints


def command(values, mode):
    return JointCommand(mode=mode, values=np.asarray(values, dtype=float))


def run(backend: MockBackend, target, mode=CommandMode.POSITION, cycles: int = 400):
    state: RobotState | None = None
    for _ in range(cycles):
        backend.write(command(target, mode))
        state = backend.read()
    assert state is not None
    return state


# ---------------------------------------------------------------------------
# Position mode
# ---------------------------------------------------------------------------


def test_position_tracking_converges_to_the_setpoint():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION)
    backend.connect()
    target = SPEC.home_q + np.array([0.3, -0.2, 0.1, 0.1, 0.2, -0.1, 0.2])
    state = run(backend, target)
    assert np.max(np.abs(state.q - target)) < 1e-3
    assert np.max(np.abs(state.qd)) < 1e-2
    assert state.tau is not None and np.all(np.isfinite(state.tau))


def test_position_commands_respect_the_joint_limits():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION)
    backend.connect()
    state = run(backend, SPEC.upper_limits + 1.0, cycles=200)
    assert np.all(state.q <= SPEC.upper_limits + 1e-9)
    assert np.all(state.q >= SPEC.lower_limits - 1e-9)


def test_measured_effort_in_position_mode_matches_the_gravity_model():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION)
    backend.connect()
    state = run(backend, SPEC.home_q)
    assert state.tau is not None
    assert np.max(np.abs(state.tau - gravity_torque(SPEC, state.q))) < 1e-6


# ---------------------------------------------------------------------------
# Velocity mode
# ---------------------------------------------------------------------------


def test_velocity_mode_tracks_the_commanded_velocity():
    backend = MockBackend(SPEC, mode=CommandMode.VELOCITY)
    backend.connect()
    velocity = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    state = run(backend, velocity, mode=CommandMode.VELOCITY, cycles=200)
    assert abs(state.qd[0] - 0.2) < 1e-6
    # Acceleration limits keep the first cycles finite and bounded.
    assert np.all(np.abs(state.qd) <= SPEC.velocity_limits + 1e-9)


# ---------------------------------------------------------------------------
# Torque mode
# ---------------------------------------------------------------------------


def test_torque_mode_sags_under_gravity_without_compensation():
    backend = MockBackend(SPEC, mode=CommandMode.TORQUE)
    backend.connect()
    start = backend.read().q
    state = run(backend, np.zeros(N), mode=CommandMode.TORQUE, cycles=200)
    assert np.max(np.abs(state.q - start)) > 0.2


def test_torque_mode_holds_with_gravity_compensation():
    backend = MockBackend(SPEC, mode=CommandMode.TORQUE)
    backend.connect()
    for _ in range(400):
        state = backend.read()
        backend.write(command(gravity_torque(SPEC, state.q), CommandMode.TORQUE))
    settled = backend.read()
    assert np.max(np.abs(settled.q - SPEC.home_q)) < 1e-3
    assert np.max(np.abs(settled.qd)) < 1e-3


def test_torque_mode_accepts_an_additive_feedforward():
    backend = MockBackend(SPEC, mode=CommandMode.TORQUE)
    backend.connect()
    state = backend.read()
    ff = gravity_torque(SPEC, state.q)
    for _ in range(200):
        backend.write(
            JointCommand(mode=CommandMode.TORQUE, values=np.zeros(N), feedforward=ff)
        )
    settled = backend.read()
    assert np.max(np.abs(settled.q - SPEC.home_q)) < 1e-3


def test_torque_plant_uses_rotor_armature_in_its_inertia():
    backend = MockBackend(SPEC, mode=CommandMode.TORQUE)
    # The default inertia must not be the bare link inertia: wrist joints would
    # then be numerically unstable at a 100 Hz control period.
    from icl_lora.openarm.dynamics import effective_inertia

    expected = effective_inertia(SPEC, SPEC.home_q) + SPEC.armature
    assert np.allclose(backend.plant_inertia, expected)
    assert np.all(backend.plant_inertia > 0)


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------


def test_freeze_states_produces_a_stale_reading():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION, freeze_states=True)
    backend.connect()
    backend.write(command(SPEC.home_q, CommandMode.POSITION))
    first = backend.read()
    backend.write(command(SPEC.home_q + 0.1, CommandMode.POSITION))
    second = backend.read()
    assert second.timestamp == first.timestamp
    assert np.array_equal(second.q, first.q)
    assert second.age(second.timestamp + 1.0) > 0.5


def test_invalid_state_flag_is_reported():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION, invalid_state=True)
    backend.connect()
    state = backend.read()
    assert state.valid is False


def test_duplicate_last_state_keeps_a_fresh_timestamp_and_frozen_physics():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION, duplicate_last_state=True)
    backend.connect()
    backend.write(command(SPEC.home_q + 0.3, CommandMode.POSITION))
    first = backend.read()
    backend.write(command(SPEC.home_q + 0.3, CommandMode.POSITION))
    second = backend.read()
    assert np.array_equal(second.q, first.q)
    assert second.timestamp >= first.timestamp


def test_overcurrent_injection_reports_an_effort_above_the_limit():
    backend = MockBackend(SPEC, mode=CommandMode.POSITION, overcurrent_scale=2.0)
    backend.connect()
    state = backend.read()
    assert state.tau is not None
    ratio = np.abs(state.tau) / SPEC.torque_limits
    assert np.allclose(ratio, 2.0)


def test_noise_is_deterministic_for_a_fixed_seed():
    a = MockBackend(SPEC, mode=CommandMode.POSITION, seed=3, state_noise=0.01, velocity_noise=0.01)
    b = MockBackend(SPEC, mode=CommandMode.POSITION, seed=3, state_noise=0.01, velocity_noise=0.01)
    a.connect()
    b.connect()
    for _ in range(20):
        a.write(command(SPEC.home_q, CommandMode.POSITION))
        b.write(command(SPEC.home_q, CommandMode.POSITION))
        sa, sb = a.read(), b.read()
        assert np.array_equal(sa.q, sb.q)
        assert np.array_equal(sa.qd, sb.qd)


# ---------------------------------------------------------------------------
# Interface / metadata
# ---------------------------------------------------------------------------


def test_backend_metadata_and_supported_modes():
    backend = MockBackend(SPEC, mode=CommandMode.TORQUE)
    assert backend.supported_modes == (
        CommandMode.POSITION,
        CommandMode.VELOCITY,
        CommandMode.TORQUE,
    )
    assert backend.joint_names == tuple(SPEC.joint_names)
    info = backend.describe()
    assert info["backend"] == "mock"
    assert info["spec"] == SPEC.key
    assert info["faults"]["freeze_states"] is False


def test_gravity_torque_matches_the_host_model():
    backend = MockBackend(SPEC)
    q = SPEC.home_q + np.array([0.2, -0.1, 0.0, 0.1, 0.0, 0.0, 0.0])
    assert np.allclose(backend.gravity_torque(q), gravity_torque(SPEC, q))


def test_write_rejects_a_wrong_sized_command():
    backend = MockBackend(SPEC)
    backend.connect()
    with pytest.raises(ValueError):
        backend.write(command(np.zeros(N - 1), CommandMode.POSITION))


def test_write_before_connect_raises():
    backend = MockBackend(SPEC)
    with pytest.raises(RuntimeError):
        backend.write(command(np.zeros(N), CommandMode.POSITION))
