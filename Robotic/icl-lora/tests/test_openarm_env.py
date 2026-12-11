"""Tests for the MuJoCo environment and the closed-loop tracking rollouts."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from icl_lora.openarm.controller import ControllerConfig  # noqa: E402
from icl_lora.openarm.env import (  # noqa: E402
    OpenArmSim,
    TrackingConfig,
    oracle_policy_for,
    run_tracking,
    tracking_metrics,
)
from icl_lora.openarm.evaluation import (  # noqa: E402
    EvalConfig,
    sample_static_poses,
    static_gravity_sag,
)
from icl_lora.openarm.reference import sample_min_jerk_reference  # noqa: E402
from icl_lora.openarm.spec import load_arm  # noqa: E402
from icl_lora.openarm.tasks import get_task  # noqa: E402


@pytest.fixture(scope="module")
def spec():
    return load_arm("v2", "left")


@pytest.fixture(scope="module")
def sim(spec):
    return OpenArmSim(spec, variant="effort", control_dt=0.01, physics_dt=0.002)


@pytest.fixture(scope="module")
def reference(spec):
    return sample_min_jerk_reference(spec, np.random.default_rng(0), duration=1.5, control_dt=0.01)


def test_environment_dimensions(sim):
    assert sim.model.nq == 7
    assert sim.model.nu == 7
    assert sim.model.opt.timestep == pytest.approx(0.002)
    assert sim.substeps == 5


def test_reset_and_state(spec, sim):
    sim.reset(spec.home_q)
    assert np.allclose(sim.q, spec.home_q)
    assert np.allclose(sim.qd, 0.0)
    pose = sim.ee_pose()
    assert pose.shape == (4, 4)


def test_determinism(spec):
    sim = OpenArmSim(spec, variant="effort", control_dt=0.01, physics_dt=0.002)
    reference = sample_min_jerk_reference(spec, np.random.default_rng(1), duration=1.0, control_dt=0.01)
    task = get_task("joint_direct")
    config = TrackingConfig(controller=ControllerConfig.default(spec, soft_start_time=0.0), control_dt=0.01)
    first = run_tracking(sim, task, oracle_policy_for(task), reference, config=config, record=False)
    second = run_tracking(sim, task, oracle_policy_for(task), reference, config=config, record=False)
    assert first.metrics["ade_joint"] == pytest.approx(second.metrics["ade_joint"], abs=1e-12)


def test_oracle_tracks_well(sim, reference):
    task = get_task("joint_direct")
    config = TrackingConfig(controller=ControllerConfig.default(sim.spec, soft_start_time=0.0), control_dt=0.01)
    result = run_tracking(sim, task, oracle_policy_for(task), reference, config=config, record=True)
    assert len(result) == len(reference)
    assert result.metrics["ade_joint"] < 0.01
    assert result.metrics["ade_ee"] < 0.002
    assert result.q.shape == (len(reference), 7)
    assert result.features.shape == (len(reference), task.n_features)


def test_cartesian_oracle_tracks_end_effector(sim, reference):
    task = get_task("cart_direct")
    config = TrackingConfig(controller=ControllerConfig.default(sim.spec, soft_start_time=0.0), control_dt=0.01)
    result = run_tracking(sim, task, oracle_policy_for(task), reference, config=config, record=True)
    # Joint-space error is not meaningful for a redundant arm; EE error is.
    assert result.metrics["ade_ee"] < 0.004
    assert result.metrics["success"]


def test_gravity_compensation_reduces_static_droop(sim):
    poses = sample_static_poses(sim.spec, 4, seed=3)
    with_gc = static_gravity_sag(sim, poses, gravity_compensation=True, hold_time=0.6)
    without_gc = static_gravity_sag(sim, poses, gravity_compensation=False, hold_time=0.6)
    assert with_gc["mean_ee_droop"] < 0.001
    assert without_gc["mean_ee_droop"] > 5 * with_gc["mean_ee_droop"]


def test_position_variant_runs(spec, reference):
    sim = OpenArmSim(spec, variant="position", control_dt=0.01, physics_dt=0.002)
    task = get_task("joint_direct")
    result = run_tracking(
        sim,
        task,
        oracle_policy_for(task),
        reference,
        config=TrackingConfig(control_dt=0.01),
        record=False,
    )
    assert result.metrics["ade_joint"] < 0.05


def test_tracking_metrics_are_sane():
    q = np.zeros((10, 7))
    p = np.zeros((10, 3))
    metrics = tracking_metrics(q, p, q, p, kind="joint")
    assert metrics["ade_joint"] == 0.0
    assert metrics["success"]
    q_off = q + 0.2
    metrics_off = tracking_metrics(q_off, p, q, p, kind="joint")
    assert metrics_off["ade_joint"] == pytest.approx(0.2 * np.sqrt(7), rel=1e-6)
    assert not metrics_off["success"]


def test_eval_config_is_deterministic(spec):
    a = EvalConfig(n_episodes=3).episodes(spec)
    b = EvalConfig(n_episodes=3).episodes(spec)
    for first, second in zip(a, b):
        assert np.allclose(first.initial_q, second.initial_q)
        assert np.allclose(first.reference.q, second.reference.q)
    assert all(np.linalg.norm(ep.initial_q - ep.reference.q[0]) > 0 for ep in a)


def test_render_returns_rgb(sim):
    sim.reset(sim.spec.home_q)
    try:
        frame = sim.render(width=240, height=180)
    except Exception as exc:  # pragma: no cover - depends on the GL context
        # Headless CI without EGL/OSMesa has no offscreen renderer.  Rendering
        # is a presentation feature; the control and calibration paths do not
        # need it.
        import pytest as _pytest

        _pytest.skip(f"offscreen rendering unavailable: {type(exc).__name__}: {exc}")
    assert frame.shape == (180, 240, 3)
    assert frame.dtype == np.uint8
    assert frame.std() > 1.0  # not a blank image
