"""Tests for the safety supervisor and watchdog (projections, latch, fail-closed).

The supervisor is exercised against simulated :class:`RobotState` snapshots built
from the OpenArm v2 model.  No hardware is involved; the on-robot equivalent is
``scripts/openarm_smoke.py --execute``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from fable.deploy.api import ControlMode, Health, RobotCapabilities, RobotCommand, RobotState
from fable.deploy.config import RobotConfig, SafetyConfig
from fable.robot.base import capabilities_from_model, load_robot_model
from fable.robot.kinematics import ArmKinematics, load_arm_model
from fable.robot.safety import (
    SafetyEvent,
    SafetyEventLog,
    SafetySupervisor,
    Watchdog,
    severity_at_least,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "configs" / "robots" / "openarm_v2.yaml"
NOW = 1_000_000  # 1 ms after t=0: a state stamped 0 is fresh


@pytest.fixture(scope="module")
def model():
    return load_arm_model(MODEL_PATH)


@pytest.fixture(scope="module")
def kinematics(model) -> ArmKinematics:
    return ArmKinematics(model)


@pytest.fixture(scope="module")
def capabilities(model) -> RobotCapabilities:
    return capabilities_from_model(model, RobotConfig(backend="mock"), update_rate_hz=100.0)


def make_state(
    kinematics: ArmKinematics,
    capabilities: RobotCapabilities,
    *,
    q: Optional[np.ndarray] = None,
    eef_position: Optional[np.ndarray] = None,
    gripper: float = 0.5,
    timestamp_ns: int = 0,
    healthy: bool = True,
) -> RobotState:
    q = np.asarray(capabilities.joint_lower + 0.0 if q is None else q, dtype=np.float64)
    if q is None:  # pragma: no cover - defensive
        q = np.zeros(capabilities.dof)
    position, rotation = kinematics.forward(q)
    if eef_position is not None:
        position = np.asarray(eef_position, dtype=np.float64)
    return RobotState(
        timestamp_ns=int(timestamp_ns),
        joints=q,
        joint_velocity=np.zeros(capabilities.dof),
        joint_effort=np.zeros(capabilities.dof),
        eef_position=position,
        eef_rotation=rotation,
        gripper=float(gripper),
        healthy=healthy,
    )


def joint_command(joints: np.ndarray, *, scale: float = 1.0, gripper: Optional[float] = None) -> RobotCommand:
    return RobotCommand(
        timestamp_ns=0,
        mode=ControlMode.JOINT_POSITION,
        joints=np.asarray(joints, dtype=np.float64),
        gripper=gripper,
        velocity_scale=scale,
    )


def eef_command(delta: np.ndarray, *, scale: float = 1.0, gripper: Optional[float] = None) -> RobotCommand:
    return RobotCommand(
        timestamp_ns=0,
        mode=ControlMode.EEF_DELTA,
        eef_delta=np.asarray(delta, dtype=np.float64),
        gripper=gripper,
        velocity_scale=scale,
    )


def supervisor(capabilities, *, cfg: Optional[SafetyConfig] = None, kinematics=None) -> SafetySupervisor:
    return SafetySupervisor(cfg or SafetyConfig(), capabilities, kinematics=kinematics, clock=lambda: NOW)


# --------------------------------------------------------------------------------------
# Clean command / basic bookkeeping
# --------------------------------------------------------------------------------------
def test_clean_joint_command_passes(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    desired = joint_command(model.nominal_posture + 0.005, gripper=0.5)
    command, event = sup.step(state, desired, now_ns=NOW)
    assert event.clamped is False
    assert event.severity == "info"
    assert event.reason == ""
    assert event.tick == 1
    assert np.allclose(command.joints, desired.joints)
    assert command.timestamp_ns == NOW
    assert sup.health == Health.OK
    assert sup.counters["steps"] == 1
    assert sup.counters["clamped"] == 0


def test_clean_eef_delta_passes(capabilities, kinematics) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.20, 0.00, 0.20]))
    command, event = sup.step(state, eef_command([0.001, 0.0, 0.0]), now_ns=NOW)
    assert event.clamped is False
    assert np.allclose(command.eef_delta, [0.001, 0.0, 0.0])


# --------------------------------------------------------------------------------------
# Joint limits
# --------------------------------------------------------------------------------------
def test_joint_limits_are_projected_with_margin(model, kinematics, capabilities) -> None:
    cfg = SafetyConfig(joint_margin_rad=0.02)
    sup = supervisor(capabilities, cfg=cfg)
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    desired = joint_command(model.upper_limits + 1.0)
    command, event = sup.step(state, desired, now_ns=NOW)
    assert event.clamped is True
    assert "joint_limit" in event.reasons
    assert event.severity == "warn"
    assert np.all(command.joints <= model.upper_limits - 0.02 + 1e-12)
    assert np.all(command.joints >= model.lower_limits + 0.02 - 1e-12)
    assert sup.counters["joint_limit"] >= 1


def test_joint_step_is_clamped(model, kinematics, capabilities) -> None:
    cfg = SafetyConfig(max_joint_step=0.04, max_joint_velocity_scale=1.0)
    sup = supervisor(capabilities, cfg=cfg)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)
    command, event = sup.step(state, joint_command(q0 + 0.5), now_ns=NOW)
    delta = command.joints - q0
    assert "joint_step" in event.reasons
    assert np.max(np.abs(delta)) <= 0.04 + 1e-12
    assert np.max(np.abs(delta)) > 0.0


def test_joint_velocity_scale_is_clamped(model, kinematics, capabilities) -> None:
    cfg = SafetyConfig(max_joint_step=1.0, max_joint_velocity_scale=0.1)
    sup = supervisor(capabilities, cfg=cfg)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)
    command, event = sup.step(state, joint_command(q0 + 0.5), now_ns=NOW)
    per_tick_cap = model.velocity_limits * 0.1 * sup.period_s
    delta = np.abs(command.joints - q0)
    assert "joint_velocity" in event.reasons
    assert np.all(delta <= per_tick_cap + 1e-12)


def test_zero_velocity_scale_holds(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)
    command, event = sup.step(state, joint_command(q0 + 0.05, scale=0.0), now_ns=NOW)
    assert command.velocity_scale == 0.0
    assert np.allclose(command.joints, q0)
    assert "zero_velocity_scale" in event.reasons


# --------------------------------------------------------------------------------------
# Cartesian workspace / table / step / speed
# --------------------------------------------------------------------------------------
def test_workspace_aabb_is_projected(capabilities, kinematics) -> None:
    cfg = SafetyConfig(max_eef_step=1.0, max_eef_speed=1000.0)
    sup = supervisor(capabilities, cfg=cfg)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.20, 0.00, 0.20]))
    command, event = sup.step(state, eef_command([1.0, 0.0, 0.0]), now_ns=NOW)
    assert "workspace" in event.reasons and event.clamped
    target = np.asarray(state.eef_position) + np.asarray(command.eef_delta)
    assert target[0] == pytest.approx(cfg.workspace_max[0])


def test_table_z_is_enforced(capabilities, kinematics) -> None:
    cfg = SafetyConfig(max_eef_step=1.0, max_eef_speed=1000.0, table_z=-0.02)
    sup = supervisor(capabilities, cfg=cfg)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.0, 0.0, 0.20]))
    command, event = sup.step(state, eef_command([0.0, 0.0, -1.0]), now_ns=NOW)
    assert "workspace" in event.reasons
    target = np.asarray(state.eef_position) + np.asarray(command.eef_delta)
    assert target[2] == pytest.approx(cfg.table_z)


def test_eef_step_is_clamped(capabilities, kinematics) -> None:
    cfg = SafetyConfig(max_eef_step=0.02, max_eef_speed=1000.0)
    sup = supervisor(capabilities, cfg=cfg)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.0, 0.0, 0.20]))
    command, event = sup.step(state, eef_command([0.5, 0.0, 0.0]), now_ns=NOW)
    assert "eef_step" in event.reasons
    assert np.linalg.norm(command.eef_delta) == pytest.approx(0.02)


def test_eef_speed_is_clamped(capabilities) -> None:
    # speed clamp: one tick may move at most max_eef_speed / update_rate_hz
    cfg = SafetyConfig(max_eef_step=1.0, max_eef_speed=0.2)
    sup = supervisor(capabilities)
    state = make_state(ArmKinematics(load_arm_model(MODEL_PATH)), capabilities,
                       eef_position=np.array([0.0, 0.0, 0.20]))
    command, event = sup.step(state, eef_command([0.5, 0.0, 0.0]), now_ns=NOW)
    assert "eef_speed" in event.reasons
    assert np.linalg.norm(command.eef_delta) == pytest.approx(0.2 / capabilities.update_rate_hz)


def test_workspace_disabled_allows_outside_but_still_rate_limits(capabilities, kinematics) -> None:
    cfg = SafetyConfig(require_eef_inside_workspace=False, max_eef_step=0.02, max_eef_speed=1000.0)
    sup = supervisor(capabilities, cfg=cfg)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.50, 0.0, 0.20]))
    command, event = sup.step(state, eef_command([0.5, 0.0, 0.0]), now_ns=NOW)
    assert "workspace" not in event.reasons
    assert np.linalg.norm(command.eef_delta) == pytest.approx(0.02)


def test_eef_pose_command_is_clamped_and_validated(capabilities, kinematics) -> None:
    sup = supervisor(capabilities, cfg=SafetyConfig(max_eef_step=1.0, max_eef_speed=1000.0))
    state = make_state(kinematics, capabilities, eef_position=np.array([0.0, 0.0, 0.20]))
    target = np.array([0.0, 0.0, 5.0])
    pose_cmd = RobotCommand(
        timestamp_ns=0,
        mode=ControlMode.EEF_POSE,
        eef_position=target,
        eef_rotation=state.eef_rotation,
    )
    command, event = sup.step(state, pose_cmd, now_ns=NOW)
    assert "workspace" in event.reasons
    assert np.all(command.eef_position <= np.asarray(sup.safety_cfg.workspace_max))

    bad_rotation = RobotCommand(
        timestamp_ns=0,
        mode=ControlMode.EEF_POSE,
        eef_position=np.zeros(3),
        eef_rotation=np.zeros((3, 3)),
    )
    command, event = sup.step(state, bad_rotation, now_ns=NOW)
    assert "invalid_rotation" in event.reasons
    assert event.severity == "violation"
    assert command.velocity_scale == 0.0


# --------------------------------------------------------------------------------------
# Gripper
# --------------------------------------------------------------------------------------
def test_gripper_rate_is_clamped(model, kinematics, capabilities) -> None:
    cfg = SafetyConfig(max_gripper_rate=3.0)
    sup = supervisor(capabilities, cfg=cfg)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0, gripper=0.0)
    command, event = sup.step(state, joint_command(q0, gripper=1.0), now_ns=NOW)
    expected_step = cfg.max_gripper_rate * sup.period_s  # 3.0 / 100 = 0.03
    assert "gripper_rate" in event.reasons
    assert command.gripper == pytest.approx(expected_step)


def test_gripper_range_is_clamped(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities, cfg=SafetyConfig(max_gripper_rate=100.0))
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0, gripper=0.0)
    command, event = sup.step(state, joint_command(q0, gripper=2.0), now_ns=NOW)
    assert "gripper_range" in event.reasons
    assert command.gripper <= 1.0


def test_gripper_command_defaults_to_hold(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0, gripper=0.4)
    command, _ = sup.step(state, joint_command(q0), now_ns=NOW)
    assert command.gripper is not None and command.gripper == pytest.approx(0.4)


# --------------------------------------------------------------------------------------
# NaN / invalid state / stale state
# --------------------------------------------------------------------------------------
def test_nan_joint_command_is_rejected(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)
    bad = np.full(capabilities.dof, np.nan)
    command, event = sup.step(state, joint_command(bad), now_ns=NOW)
    assert event.severity == "violation"
    assert "invalid_command:joints" in event.reasons
    assert command.velocity_scale == 0.0
    assert np.all(np.isfinite(command.joints))
    assert np.allclose(command.joints, q0)
    assert sup.counters["nan_rejected"] >= 1


def test_nan_eef_delta_is_rejected(capabilities, kinematics) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, eef_position=np.array([0.0, 0.0, 0.2]))
    command, event = sup.step(state, eef_command([np.nan, 0.0, 0.0]), now_ns=NOW)
    assert event.severity == "violation"
    assert command.velocity_scale == 0.0


def test_invalid_state_is_rejected(capabilities, kinematics) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities)
    object.__setattr__(state, "joints", np.full(capabilities.dof, np.nan))
    command, event = sup.step(state, joint_command(np.zeros(capabilities.dof)), now_ns=NOW)
    assert event.severity == "violation"
    assert "invalid_state" in event.reason
    assert np.all(np.isfinite(command.joints))
    assert command.velocity_scale == 0.0


def test_stale_state_holds_and_stops(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, q=model.nominal_posture, timestamp_ns=0)
    # 500 ms old: past the 300 ms freshness window but before the stop threshold
    command, event = sup.step(state, joint_command(model.nominal_posture), now_ns=500_000_000)
    assert command.velocity_scale == 0.0
    assert "stale_state:hold" in event.reasons
    assert event.severity == "warn"
    assert sup.counters["stale_hold"] == 1
    # 1000 ms old: stop threshold -> violation and health SAFE_HOLD
    command, event = sup.step(state, joint_command(model.nominal_posture), now_ns=1_000_000_000)
    assert "stale_state:stop" in event.reasons
    assert event.severity == "violation"
    assert sup.health == Health.SAFE_HOLD


# --------------------------------------------------------------------------------------
# E-stop latch
# --------------------------------------------------------------------------------------
def test_estop_latches_and_holds_until_reset(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)
    sup.estop("unit test")
    assert sup.estop_latched is True
    assert sup.health == Health.ESTOP
    for _ in range(3):
        command, event = sup.step(state, joint_command(q0 + 0.01), now_ns=NOW)
        assert command.velocity_scale == 0.0
        assert np.allclose(command.joints, q0)
        assert "estop_latched" in event.reasons
        assert event.severity == "violation"
    assert sup.health == Health.ESTOP
    # only an explicit reset clears the latch
    sup.reset()
    assert sup.estop_latched is False
    command, event = sup.step(state, joint_command(q0 + 0.01), now_ns=NOW)
    assert event.clamped is False
    assert sup.health == Health.OK


def test_estop_survives_disabled_envelope(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities, cfg=SafetyConfig(enabled=False))
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    sup.estop("disabled-envelope test")
    command, event = sup.step(state, joint_command(model.nominal_posture + 0.01), now_ns=NOW)
    assert command.velocity_scale == 0.0
    assert event.severity == "violation"


# --------------------------------------------------------------------------------------
# Fail-closed paths
# --------------------------------------------------------------------------------------
def test_exception_inside_step_fails_closed(model, kinematics, capabilities, monkeypatch) -> None:
    sup = supervisor(capabilities)
    q0 = model.nominal_posture
    state = make_state(kinematics, capabilities, q=q0)

    def boom(state, desired, now, flag):  # noqa: ANN001 - monkeypatched internal
        raise RuntimeError("synthetic supervisor failure")

    monkeypatch.setattr(sup, "_project_joint_command", boom)
    command, event = sup.step(state, joint_command(q0 + 0.01), now_ns=NOW)
    assert command.velocity_scale == 0.0
    assert event.severity == "violation"
    assert "exception" in event.reason
    assert np.allclose(command.joints, q0)
    assert sup.health == Health.DEGRADED
    assert sup.counters["exceptions"] == 1
    # three consecutive failures -> FAULT
    for _ in range(2):
        sup.step(state, joint_command(q0 + 0.01), now_ns=NOW)
    assert sup.health == Health.FAULT


def test_disabled_envelope_passes_through(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities, cfg=SafetyConfig(enabled=False))
    state = make_state(kinematics, capabilities, q=model.nominal_posture, timestamp_ns=0)
    desired = joint_command(model.upper_limits + 1.0)
    command, event = sup.step(state, desired, now_ns=5_000_000_000)
    assert event.clamped is False
    assert np.allclose(command.joints, desired.joints)


def test_unknown_control_mode_holds(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    weird = RobotCommand(timestamp_ns=0, mode="not_a_mode")  # type: ignore[arg-type]
    command, event = sup.step(state, weird, now_ns=NOW)
    assert event.severity == "violation"
    assert command.velocity_scale == 0.0


# --------------------------------------------------------------------------------------
# Kinematic-consistency diagnostic
# --------------------------------------------------------------------------------------
def test_kinematic_inconsistency_is_reported_without_clamping(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities, kinematics=kinematics)
    good = make_state(kinematics, capabilities, q=model.nominal_posture)
    _, event = sup.step(good, joint_command(model.nominal_posture), now_ns=NOW)
    assert "kinematic_inconsistency" not in event.reasons

    bad = make_state(kinematics, capabilities, q=model.nominal_posture)
    object.__setattr__(bad, "eef_position", np.asarray(good.eef_position) + np.array([0.05, 0.0, 0.0]))
    command, event = sup.step(bad, joint_command(model.nominal_posture), now_ns=NOW)
    assert "kinematic_inconsistency" in event.reasons
    assert event.severity == "warn"
    assert event.clamped is False  # diagnostic only: the command is unchanged
    assert sup.counters["inconsistent_state"] == 1


# --------------------------------------------------------------------------------------
# Watchdog
# --------------------------------------------------------------------------------------
def test_watchdog_status_transitions() -> None:
    clock = lambda: int(clock.now)  # noqa: E731
    clock.now = 0
    watchdog = Watchdog(SafetyConfig(state_freshness_ms=100.0), clock=clock)
    assert watchdog.status() == "stop"  # no state ever seen: fail-closed
    watchdog.feed(0)
    assert watchdog.status(0) == "ok"
    assert watchdog.status(50_000_000) == "ok"
    clock.now = 200_000_000
    assert watchdog.status() == "hold"
    clock.now = 500_000_000
    assert watchdog.status() == "stop"
    assert watchdog.age_ms(500_000_000) == pytest.approx(500.0)
    watchdog.reset()
    assert watchdog.last_state_ns is None
    assert watchdog.status() == "stop"


def test_watchdog_ignores_backwards_timestamps() -> None:
    watchdog = Watchdog(SafetyConfig(state_freshness_ms=100.0), clock=lambda: 0)
    watchdog.feed(500)
    watchdog.feed(100)  # monotonic clock: do not rewind
    assert watchdog.last_state_ns == 500


def test_watchdog_rejects_negative_timestamps() -> None:
    watchdog = Watchdog(SafetyConfig(), clock=lambda: 0)
    with pytest.raises(ValueError):
        watchdog.feed(-1)


# --------------------------------------------------------------------------------------
# Event log / telemetry
# --------------------------------------------------------------------------------------
def test_event_log_ring_buffer_and_jsonl(model, kinematics, capabilities, tmp_path) -> None:
    sup = SafetySupervisor(
        SafetyConfig(), capabilities, clock=lambda: NOW, event_log=SafetyEventLog(capacity=4)
    )
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    for _ in range(6):
        sup.step(state, joint_command(model.upper_limits + 0.5), now_ns=NOW)
    assert sup.event_log.total == 6
    assert len(sup.event_log) == 4  # bounded ring buffer
    assert len(sup.event_log.tail(2)) == 2
    text = sup.to_jsonl()
    rows = [json.loads(line) for line in text.splitlines() if line]
    assert len(rows) == 4
    assert all({"tick", "timestamp_ns", "clamped", "reason", "severity", "reasons"} <= set(row) for row in rows)
    path = tmp_path / "events.jsonl"
    sup.to_jsonl(str(path))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4
    assert sup.event_log.events()[-1].tick == 6


def test_event_log_capacity_validation() -> None:
    with pytest.raises(ValueError):
        SafetyEventLog(capacity=0)


def test_event_serialisation_roundtrip() -> None:
    event = SafetyEvent(tick=3, timestamp_ns=42, clamped=True, reason="workspace", severity="warn",
                        reasons=("workspace",), details={"workspace_excess": 0.3})
    payload = event.to_dict()
    assert payload["reasons"] == ["workspace"]
    assert json.loads(event.to_json())["reason"] == "workspace"
    assert severity_at_least("violation", "warn") and not severity_at_least("info", "warn")
    with pytest.raises(ValueError):
        SafetyEvent(tick=0, timestamp_ns=0, clamped=False, reason="", severity="fatal")


def test_snapshot_is_json_safe(model, kinematics, capabilities) -> None:
    sup = supervisor(capabilities)
    state = make_state(kinematics, capabilities, q=model.nominal_posture)
    sup.step(state, joint_command(model.upper_limits + 0.5), now_ns=NOW)
    payload = sup.snapshot()
    json.dumps(payload)  # must not raise
    assert payload["counters"]["steps"] == 1
    assert payload["health"] == sup.health.value
    assert "event_log_len" in payload


def test_supervisor_rejects_wrong_state_type(capabilities) -> None:
    sup = supervisor(capabilities)
    with pytest.raises(TypeError):
        sup.step({"not": "a state"}, joint_command(np.zeros(capabilities.dof)), now_ns=NOW)  # type: ignore[arg-type]
