"""Unit tests for the software safety supervisor.

These are the tests that must never be flaky: they exercise limit clipping, the
jump guard, the watchdog, the over-current trip, and the emergency-stop latch
without any backend, simulator, or hardware involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.hardware.safety import SafetyConfig, SafetyLevel, SafetySupervisor
from icl_lora.hardware.types import CommandMode, JointCommand, RobotState
from icl_lora.openarm.dynamics import gravity_torque
from icl_lora.openarm.spec import load_arm

SPEC = load_arm("v2", "left")
N = SPEC.n_joints


def make_state(
    q: np.ndarray | None = None,
    qd: np.ndarray | None = None,
    tau: np.ndarray | None = None,
    *,
    timestamp: float = 0.0,
    valid: bool = True,
) -> RobotState:
    q = np.asarray(SPEC.home_q if q is None else q, dtype=float)
    qd = np.zeros(N) if qd is None else np.asarray(qd, dtype=float)
    return RobotState(q=q, qd=qd, tau=tau, timestamp=timestamp, valid=valid)


def make_command(value, mode: CommandMode = CommandMode.POSITION) -> JointCommand:
    values = np.full(N, float(value)) if np.isscalar(value) else np.asarray(value, dtype=float)
    return JointCommand(mode=mode, values=values)


def fresh_supervisor(**config_kwargs) -> SafetySupervisor:
    return SafetySupervisor(SPEC, SafetyConfig(**config_kwargs))


# ---------------------------------------------------------------------------
# Limit clipping and jump guard
# ---------------------------------------------------------------------------


def test_position_command_is_clipped_to_the_limit_margin():
    supervisor = fresh_supervisor()
    command = make_command(SPEC.upper_limits + 1.0)
    report = supervisor.filter(make_state(), command, now=0.0)
    assert report.command.mode is CommandMode.POSITION
    assert np.all(report.command.values <= supervisor.upper + 1e-12)
    assert np.all(report.command.values >= supervisor.lower - 1e-12)
    assert report.level is SafetyLevel.CLIPPED
    assert "clipped" in report.flags
    assert np.any(report.clipped)


def test_jump_guard_limits_the_step_after_the_first_command():
    supervisor = SafetySupervisor(SPEC, SafetyConfig(max_command_delta=0.05))
    state = make_state()
    # Establish the reference state with a legal command first (no jump).
    first = supervisor.filter(state, make_command(SPEC.home_q), now=0.0)
    assert first.level is SafetyLevel.OK
    # Now request a large step; the supervisor must scale it down.
    target = SPEC.home_q + 0.5
    second = supervisor.filter(state, make_command(target), now=0.0)
    assert second.level is SafetyLevel.CLIPPED
    assert "jump_guard" in second.flags
    delta = np.abs(second.command.values - first.command.values)
    assert np.max(delta) <= 0.05 + 1e-12


def test_velocity_command_is_clipped_to_the_velocity_cap():
    supervisor = fresh_supervisor()
    command = make_command(1e6, CommandMode.VELOCITY)
    report = supervisor.filter(make_state(), command, now=0.0)
    assert np.all(np.abs(report.command.values) <= supervisor.velocity_cap + 1e-12)
    assert report.level is SafetyLevel.CLIPPED


def test_torque_command_is_clipped_to_the_torque_cap():
    supervisor = fresh_supervisor()
    command = make_command(1e6, CommandMode.TORQUE)
    report = supervisor.filter(make_state(), command, now=0.0)
    assert np.all(np.abs(report.command.values) <= supervisor.torque_cap + 1e-12)
    assert report.level is SafetyLevel.CLIPPED


# ---------------------------------------------------------------------------
# Watchdog and invalid state
# ---------------------------------------------------------------------------


def test_watchdog_trips_on_a_stale_state():
    supervisor = fresh_supervisor(watchdog_timeout=0.1)
    state = make_state(timestamp=0.0)
    report = supervisor.filter(state, make_command(SPEC.home_q), now=1.0)
    assert report.level is SafetyLevel.WATCHDOG
    assert "watchdog" in report.flags
    assert supervisor.watchdog_count == 1
    # The replacement command must be a hold at the measured state.
    assert np.allclose(report.command.values, SPEC.home_q)


def test_invalid_state_is_reported_and_held():
    supervisor = fresh_supervisor()
    report = supervisor.filter(make_state(valid=False), make_command(SPEC.home_q), now=0.0)
    assert report.level is SafetyLevel.INVALID_STATE
    assert "invalid_state" in report.flags


# ---------------------------------------------------------------------------
# Emergency stop
# ---------------------------------------------------------------------------


def test_estop_latches_and_requires_explicit_acknowledge():
    supervisor = fresh_supervisor()
    supervisor.trigger_estop("operator pressed the software stop")
    report = supervisor.filter(make_state(), make_command(SPEC.home_q), now=0.0)
    assert report.level is SafetyLevel.ESTOP
    assert report.estop_latched
    assert supervisor.estop_latched
    with pytest.raises(PermissionError):
        supervisor.clear_estop()
    # Still latched after a failed clear attempt.
    assert supervisor.estop_latched
    supervisor.clear_estop(acknowledge=True)
    assert not supervisor.estop_latched
    clear = supervisor.filter(make_state(), make_command(SPEC.home_q), now=0.0)
    assert clear.level is SafetyLevel.OK


def test_overcurrent_trip_latches_the_estop():
    cycles = 4
    supervisor = fresh_supervisor(overcurrent_ratio=1.1, overcurrent_cycles=cycles)
    tau = SPEC.torque_limits * 1.5
    state = make_state(tau=tau)
    last = None
    for _ in range(cycles):
        last = supervisor.filter(state, make_command(SPEC.home_q), now=0.0)
    assert last is not None
    assert last.level is SafetyLevel.ESTOP
    assert "overcurrent" in last.flags and "estop" in last.flags
    assert supervisor.estop_latched
    assert "over-current" in supervisor.estop_reason


def test_overcurrent_trip_resets_when_effort_drops():
    supervisor = fresh_supervisor(overcurrent_ratio=1.1, overcurrent_cycles=3)
    high = make_state(tau=SPEC.torque_limits * 1.5)
    low = make_state(tau=np.zeros(N))
    for _ in range(2):
        supervisor.filter(high, make_command(SPEC.home_q), now=0.0)
    report = supervisor.filter(low, make_command(SPEC.home_q), now=0.0)
    assert report.level is SafetyLevel.OK
    assert not supervisor.estop_latched
    assert report.overcurrent_count == 0


# ---------------------------------------------------------------------------
# Hold command semantics
# ---------------------------------------------------------------------------


def test_hold_command_in_torque_mode_is_the_gravity_feed_forward():
    supervisor = fresh_supervisor()
    state = make_state(q=SPEC.home_q + np.array([0.1, 0, 0, 0, 0, 0, 0]))
    hold = supervisor.hold_command(state, CommandMode.TORQUE)
    assert hold.mode is CommandMode.TORQUE
    assert np.allclose(hold.values, 0.0)
    assert np.allclose(hold.feedforward, gravity_torque(SPEC, state.q))


def test_hold_command_in_position_mode_is_the_measured_pose():
    supervisor = fresh_supervisor()
    state = make_state(q=SPEC.home_q)
    hold = supervisor.hold_command(state, CommandMode.POSITION)
    assert np.allclose(hold.values, SPEC.home_q)
    assert hold.source == "safety_hold"


def test_no_command_requests_a_hold():
    supervisor = fresh_supervisor()
    report = supervisor.filter(make_state(), None, now=0.0)
    assert "hold_requested" in report.flags
    assert np.allclose(report.command.values, SPEC.home_q)


def test_measured_position_outside_limits_latches_the_estop():
    supervisor = fresh_supervisor()
    outside = SPEC.upper_limits + 0.5
    report = supervisor.filter(make_state(q=outside), make_command(SPEC.home_q), now=0.0)
    assert report.level is SafetyLevel.ESTOP
    assert supervisor.estop_latched


def test_statistics_are_recorded():
    supervisor = fresh_supervisor()
    supervisor.filter(make_state(), make_command(SPEC.upper_limits + 1.0), now=0.0)
    stats = supervisor.statistics()
    assert stats["cycles"] == 1
    assert stats["clipped_cycles"] == 1
    assert stats["estop_latched"] is False
