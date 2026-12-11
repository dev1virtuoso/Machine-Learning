"""Commissioning-procedure tests.

The mock backend has a modeled gravity model and exact position tracking, so it
must PASS every check.  MuJoCo (marked ``sim``) is the parity dry run: the
vendor position actuators hold the arm against gravity and the measured effort
is compared with ``mj_rne``.  A deliberate over-current injection proves the
procedures abort and hold instead of continuing to drive.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from icl_lora.deploy.calibrate import (
    CalibrationConfig,
    CalibrationThresholds,
    MotionRunner,
    check_gravity_model,
    check_joint_mapping,
    check_joint_signs,
    run_calibration,
)
from icl_lora.hardware.mock import MockBackend
from icl_lora.hardware.types import CommandMode
from icl_lora.openarm.spec import load_arm

SPEC = load_arm("v2", "left")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fast_thresholds() -> CalibrationThresholds:
    """Shorter dwell/move windows keep the test suite quick."""
    return CalibrationThresholds(
        settle_timeout_s=4.0,
        dwell_cycles=12,
        average_cycles=6,
        move_cycles=15,
        steady_velocity=0.30,
        coupling_warn=0.75,
    )


def fast_config() -> CalibrationConfig:
    return CalibrationConfig(
        thresholds=fast_thresholds(),
        rate_hz=100.0,
        real_time=False,
    )


def mock(mode: CommandMode = CommandMode.POSITION, **kwargs) -> MockBackend:
    backend = MockBackend(SPEC, mode=mode, **kwargs)
    backend.connect()
    return backend


# ---------------------------------------------------------------------------
# Mock: the checks must pass
# ---------------------------------------------------------------------------


def test_mock_position_calibration_passes(tmp_path: Path):
    backend = mock(CommandMode.POSITION)
    result = run_calibration(
        backend,
        SPEC,
        config=fast_config(),
        output_path=tmp_path / "calibration",
    )
    assert result["verdict"] == "pass", result["checks"]
    names = [check["check"] for check in result["checks"]]
    assert names == ["joint_mapping", "gravity_model", "joint_signs", "home_offset"]
    gravity = result["checks"][1]
    assert gravity["verdict"] == "pass"
    assert gravity["worst_ratio"] < 0.20
    signs = result["checks"][2]
    assert signs["verdict"] == "pass"
    assert all(joint["sign_ok"] for joint in signs["joints"])
    assert result["verification"]["on_hardware"] is False

    report = tmp_path / "calibration" / "calibration.json"
    assert report.exists()
    payload = json.loads(report.read_text())
    assert payload["schema_version"] == 1
    assert payload["verdict"] == "pass"
    assert payload["robot"]["spec_key"] == SPEC.key


def test_mock_torque_calibration_gravity_and_signs():
    backend = mock(CommandMode.TORQUE)
    result = run_calibration(
        backend,
        SPEC,
        config=fast_config(),
        procedures=("gravity", "signs"),
    )
    assert result["verdict"] == "pass", result["checks"]
    gravity = result["checks"][0]
    assert gravity["verdict"] == "pass"
    assert gravity["worst_ratio"] < 0.20
    assert result["checks"][1]["verdict"] == "pass"


def test_gravity_residual_is_reported_per_joint():
    backend = mock(CommandMode.POSITION)
    runner = MotionRunner(backend, SPEC, fast_config())
    check = check_gravity_model(backend, SPEC, runner=runner)
    assert check["verdict"] == "pass"
    assert len(check["per_joint_rms"]) == SPEC.n_joints
    assert len(check["per_joint_ratio"]) == SPEC.n_joints
    assert len(check["poses"]) == 3


def test_joint_signs_report_per_joint_ratio():
    backend = mock(CommandMode.POSITION)
    runner = MotionRunner(backend, SPEC, fast_config())
    check = check_joint_signs(backend, SPEC, 0.05, runner=runner)
    assert check["verdict"] == "pass"
    ratios = [joint["ratio"] for joint in check["joints"]]
    assert len(ratios) == SPEC.n_joints
    assert all(ratio > 0.3 for ratio in ratios)


def test_calibration_aborts_on_a_safety_trip_and_holds(tmp_path: Path):
    backend = mock(CommandMode.POSITION, overcurrent_scale=25.0)
    result = run_calibration(
        backend,
        SPEC,
        config=fast_config(),
        procedures=("mapping", "gravity"),
        output_path=tmp_path / "calibration",
    )
    assert result["verdict"] == "fail"
    assert result["aborted_after"] in ("gravity", "safety abort")
    assert result["checks"][-1]["check"] == "abort"
    assert "over-current" in result["checks"][-1]["message"].lower() or "torque" in result["checks"][-1]["message"].lower()
    # The JSON report records the failure.
    payload = json.loads((tmp_path / "calibration" / "calibration.json").read_text())
    assert payload["verdict"] == "fail"


def test_motion_timeout_aborts(tmp_path: Path):
    from icl_lora.deploy.calibrate import CalibrationAbort

    backend = mock(CommandMode.POSITION)
    thresholds = fast_thresholds()
    thresholds.settle_timeout_s = 0.001
    runner = MotionRunner(backend, SPEC, CalibrationConfig(thresholds=thresholds))
    with pytest.raises(CalibrationAbort, match="did not reach"):
        runner.drive_to(SPEC.home_q + 0.5)


# ---------------------------------------------------------------------------
# Joint mapping
# ---------------------------------------------------------------------------


class MissingJointBackend:
    """Delegating wrapper whose state omits the last joint name."""

    name = "mock"

    def __init__(self, inner: MockBackend):
        self.inner = inner

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def read(self):
        state = self.inner.read()
        state.extra["joint_names"] = tuple(SPEC.joint_names[:-1])
        return state


def test_joint_mapping_detects_a_missing_joint():
    inner = mock(CommandMode.POSITION)
    check = check_joint_mapping(MissingJointBackend(inner), SPEC)
    assert check["verdict"] == "fail"
    assert "do not match" in check["message"]


def test_joint_mapping_passes_on_the_mock():
    backend = mock(CommandMode.POSITION)
    check = check_joint_mapping(backend, SPEC)
    assert check["verdict"] == "pass"


# ---------------------------------------------------------------------------
# MuJoCo parity (marked sim; skipped when mujoco is not installed)
# ---------------------------------------------------------------------------


@pytest.mark.sim
def test_mujoco_position_gravity_check_passes():
    pytest.importorskip("mujoco")
    from icl_lora.hardware.mujoco_backend import MuJoCoBackend

    backend = MuJoCoBackend(SPEC, mode=CommandMode.POSITION, control_dt=0.01)
    backend.connect()
    try:
        runner = MotionRunner(backend, SPEC, fast_config())
        check = check_gravity_model(backend, SPEC, runner=runner)
    finally:
        backend.disconnect()
    assert check["verdict"] == "pass", check["message"]
    assert check["worst_ratio"] < 0.20


@pytest.mark.sim
def test_mujoco_torque_gravity_check_passes():
    pytest.importorskip("mujoco")
    from icl_lora.hardware.mujoco_backend import MuJoCoBackend

    backend = MuJoCoBackend(SPEC, mode=CommandMode.TORQUE, control_dt=0.01)
    backend.connect()
    try:
        runner = MotionRunner(backend, SPEC, fast_config())
        check = check_gravity_model(backend, SPEC, runner=runner)
    finally:
        backend.disconnect()
    assert check["verdict"] == "pass", check["message"]
    assert check["worst_ratio"] < 0.20
