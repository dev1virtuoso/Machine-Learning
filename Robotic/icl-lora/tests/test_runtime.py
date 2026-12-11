"""End-to-end runtime tests on the mock backend, plus config/doctor tests.

No ROS, no MuJoCo, no network: these are the tests that gate a merge.  They
cover the full path config -> checkpoint -> policy -> runtime -> log -> replay.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from icl_lora.deploy.checkpoint import FeatureConfig, save_checkpoint
from icl_lora.deploy.config import ConfigError, load_config
from icl_lora.deploy.doctor import run_doctor
from icl_lora.deploy.log import load_episode, load_run_metadata, summarize
from icl_lora.deploy.runtime import create_runtime
from icl_lora.openarm.reference import min_jerk_reference
from icl_lora.openarm.spec import load_arm
from icl_lora.openarm.tasks import JOINT_TASKS

SPEC = load_arm("v2", "left")
TASK = next(task for task in JOINT_TASKS if task.key == "joint_direct")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_checkpoint(tmp_path: Path) -> Path:
    """A checkpoint whose frozen head is the exact joint-task linear law."""
    feature = FeatureConfig(
        kind="joint",
        error_scale=np.asarray(TASK.error_scale, dtype=float),
        velocity_scale=np.asarray(TASK.velocity_scale, dtype=float),
    )
    head = TASK.oracle_head()
    path = tmp_path / "head.npz"
    save_checkpoint(
        path,
        head_w0=head,
        delta=np.zeros_like(head),
        feature=feature,
        spec=SPEC,
        task=TASK.describe(),
        metrics={"synthetic": True},
        method="oracle",
    )
    return path


def write_config(
    tmp_path: Path,
    checkpoint: Path,
    *,
    name: str = "deploy.yaml",
    duration: float = 1.0,
    settle: float = 0.2,
    rate: float = 100.0,
    mode: str = "position",
    backend: str = "mock",
    backend_extra: str = "",
    safety_extra: str = "",
    trajectory: Path | None = None,
    log_dir: Path | None = None,
) -> Path:
    log_dir = log_dir or (tmp_path / "logs")
    reference_block = (
        "type: hold\n  home: true"
        if trajectory is None
        else f"type: trajectory\n  file: {trajectory}"
    )
    text = f"""\
robot: {{version: v2, side: left}}
controller: {{soft_start_time: 0.2}}
runtime:
  rate_hz: {rate}
  duration_s: {duration}
  settle_s: {settle}
  real_time: false
  log_dir: {log_dir}
  command_mode: {mode}
safety:
  watchdog_timeout: 0.25
  limit_margin: 0.05
  max_command_delta: 0.20
  overcurrent_cycles: 3
  {safety_extra}
backend:
  type: {backend}
  {backend_extra}
reference:
  {reference_block}
checkpoint: {checkpoint}
"""
    path = tmp_path / name
    path.write_text(text)
    return path


def make_trajectory(tmp_path: Path) -> Path:
    goal = SPEC.home_q + np.array([0.4, -0.3, 0.25, 0.15, 0.3, -0.2, 0.3])
    reference = min_jerk_reference(SPEC, SPEC.home_q, goal, duration=2.0, control_dt=0.01)
    path = tmp_path / "traj.npz"
    np.savez(path, q=reference.q, dt=reference.dt)
    return path


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_runtime_end_to_end_mock_writes_a_replayable_log(tmp_path: Path):
    config = load_config(write_config(tmp_path, make_checkpoint(tmp_path)))
    runtime = create_runtime(config)
    result = runtime.run()

    assert result.ok, result.reason
    assert result.backend == "mock"
    assert result.command_mode == "position"
    assert result.cycles == 100
    assert result.log_dir is not None
    run_dir = Path(result.log_dir)
    assert (run_dir / "episode.npz").exists()
    assert (run_dir / "run.json").exists()
    assert result.log_path == str(run_dir / "episode.npz")

    meta = load_run_metadata(run_dir)
    assert meta["status"] == "ok"
    assert meta["robot"]["spec_key"] == SPEC.key
    assert meta["checkpoint"]["sha256"]
    assert meta["timing"]["cycles"] == 100

    episode = load_episode(run_dir)
    assert episode.n_cycles == 100
    for field in ("t", "q", "qd", "tau", "q_cmd", "qd_cmd", "tau_cmd", "ref_q", "ref_qd", "ref_p"):
        assert field in episode, field
    assert episode["q"].shape == (100, SPEC.n_joints)
    assert episode["ref_p"].shape == (100, 3)

    replay = summarize(load_episode(result.log_path))
    assert replay["cycles"] == 100
    assert replay["joint_rmse"] == pytest.approx(result.metrics["joint_rmse"], abs=1e-12)
    assert replay["joint_ade"] == pytest.approx(result.metrics["joint_ade"], abs=1e-12)
    assert np.isfinite(replay["ee_ade"])
    assert replay["duration_s"] > 0.9


def test_runtime_tracks_a_trajectory_and_reports_ee_error(tmp_path: Path):
    traj = make_trajectory(tmp_path)
    checkpoint = make_checkpoint(tmp_path)
    path = write_config(tmp_path, checkpoint, duration=2.5, settle=0.3, trajectory=traj)
    result = create_runtime(load_config(path)).run()
    assert result.ok, result.reason
    assert result.metrics["joint_rmse"] < 0.05
    assert result.metrics["joint_ade"] < 0.08
    assert np.isfinite(result.metrics["ee_ade"])
    assert result.metrics["ee_ade"] < 0.03


def test_runtime_torque_mode_with_soft_start(tmp_path: Path):
    path = write_config(
        tmp_path,
        make_checkpoint(tmp_path),
        name="torque.yaml",
        mode="torque",
        duration=1.5,
        settle=0.3,
    )
    result = create_runtime(load_config(path)).run()
    assert result.ok, result.reason
    episode = load_episode(result.log_dir)
    tau_cmd = episode["tau_cmd"]
    assert np.all(np.isfinite(tau_cmd))
    assert np.all(np.abs(tau_cmd) <= SPEC.torque_limits + 1e-9)
    assert result.metrics["joint_rmse"] < 0.1


def test_runtime_duration_override(tmp_path: Path):
    config = load_config(write_config(tmp_path, make_checkpoint(tmp_path)))
    result = create_runtime(config).run(duration_s=0.5)
    assert result.cycles == 50


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------


def test_overcurrent_trips_the_latched_estop(tmp_path: Path):
    path = write_config(
        tmp_path,
        make_checkpoint(tmp_path),
        name="estop.yaml",
        backend_extra="overcurrent_scale: 25.0",
        safety_extra="overcurrent_ratio: 1.1\n  overcurrent_cycles: 3",
    )
    result = create_runtime(load_config(path)).run()
    assert result.status == "estop", result.reason
    assert result.safety["estop_latched"] is True
    assert "over-current" in result.reason or "torque" in result.reason
    meta = load_run_metadata(result.log_dir)
    assert meta["status"] == "estop"
    # The run must stop after the trip instead of driving on.
    assert result.cycles <= 5


def test_watchdog_aborts_on_a_stale_state(tmp_path: Path):
    path = write_config(
        tmp_path,
        make_checkpoint(tmp_path),
        name="watchdog.yaml",
        backend_extra="freeze_states: true",
        safety_extra="watchdog_timeout: 0.000001",
    )
    result = create_runtime(load_config(path)).run()
    assert result.status == "watchdog", result.reason
    assert "ms old" in result.reason


def test_invalid_state_aborts_with_a_clear_status(tmp_path: Path):
    path = write_config(
        tmp_path,
        make_checkpoint(tmp_path),
        name="invalid.yaml",
        backend_extra="invalid_state: true",
    )
    result = create_runtime(load_config(path)).run()
    assert result.status == "invalid_state", result.reason
    assert result.exit_code == 1


def test_graceful_stop_request_is_latched_and_holds(tmp_path: Path):
    config = load_config(write_config(tmp_path, make_checkpoint(tmp_path)))
    runtime = create_runtime(config)
    backend = runtime.backend
    runtime.request_stop("test stop request")
    result = runtime.run()
    assert result.status == "interrupted"
    assert "test stop request" in result.reason
    assert Path(result.log_dir).exists()
    # A hold command was still written even though zero cycles ran.
    assert backend.describe()["writes"] >= 1


# ---------------------------------------------------------------------------
# Doctor / config
# ---------------------------------------------------------------------------


def test_doctor_passes_on_a_valid_config(tmp_path: Path):
    config = load_config(write_config(tmp_path, make_checkpoint(tmp_path)))
    report = run_doctor(config)
    assert report.ok, report.format()
    assert not report.has_fail
    assert report.backend == "mock"
    dry = run_doctor(config, dry_run=True)
    assert dry.ok
    assert any(check.name == "backend_connectivity" and check.status == "warn" for check in dry.checks)


def test_doctor_fails_on_a_missing_checkpoint(tmp_path: Path):
    config = load_config(write_config(tmp_path, tmp_path / "missing.npz"))
    report = run_doctor(config, dry_run=True)
    assert report.has_fail
    assert report.exit_code == 1


def test_config_rejects_unknown_sections_and_keys(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("robot: {version: v2, side: left}\nmystery: 1\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)
    path.write_text("safety: {watchdog_timeout: 0.1, bogus: 2}\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)
    path.write_text("backend: {type: mock, not_an_option: 1}\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_minimal_config_uses_documented_defaults(tmp_path: Path):
    path = tmp_path / "minimal.yaml"
    path.write_text("robot: {version: v2, side: left}\nbackend: {type: mock}\ncheckpoint: null\n")
    config = load_config(path)
    assert config.runtime.rate_hz == 100.0
    assert config.runtime.real_time is True
    assert config.runtime.command_mode == "position"
    assert config.safety.watchdog_timeout == 0.25
    assert config.build_spec().key == "v2_left"
    assert config.build_backend(config.build_spec()).name == "mock"


def test_ros2_torque_mode_is_rejected_by_validation(tmp_path: Path):
    path = write_config(
        tmp_path,
        make_checkpoint(tmp_path),
        name="ros2_torque.yaml",
        backend="ros2",
        mode="torque",
    )
    config = load_config(path)
    with pytest.raises(ConfigError):
        config.validate(config.build_spec())


# ---------------------------------------------------------------------------
# CLI integration (no subprocess: the argparse entry point must work)
# ---------------------------------------------------------------------------


def test_cli_deploy_entrypoint(tmp_path: Path, capsys):
    from icl_lora.deploy.cli_deploy import main

    checkpoint = make_checkpoint(tmp_path)
    path = write_config(tmp_path, checkpoint, duration=0.3, settle=0.1)
    code = main(["run", "--config", str(path)])
    captured = capsys.readouterr().out
    assert code == 0
    assert "status        : OK" in captured
    assert "log           :" in captured


def test_cli_doctor_exit_code(tmp_path: Path, capsys):
    from icl_lora.deploy.cli_deploy import main

    path = write_config(tmp_path, tmp_path / "missing.npz")
    code = main(["doctor", "--config", str(path), "--dry-run"])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out
