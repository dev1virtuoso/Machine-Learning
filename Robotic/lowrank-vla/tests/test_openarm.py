"""OpenArm v2 digital-twin tests (skipped when MuJoCo is not installed)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("openarm_mujoco")

from lowrank_vla.config import OpenArmCfg  # noqa: E402
from lowrank_vla.sim.embodiments import make_arm  # noqa: E402
from lowrank_vla.sim.expert import ExpertConfig  # noqa: E402
from lowrank_vla.sim.openarm.render import project_points  # noqa: E402
from lowrank_vla.sim.openarm.scene import (  # noqa: E402
    TASK_GOAL_Z,
    OpenArmCellEnv,
    build_openarm_goal_pool,
    expert_rollout,
)

pytestmark = pytest.mark.openarm


@pytest.fixture(scope="module")
def arm():
    return make_arm("OPENARM", OpenArmCfg(image_size=64, render_size=192, settle_steps=30))


def test_official_model_and_limits(arm):
    assert arm.kind == "mujoco"
    assert arm.n_joints == 7
    # Real OpenArm v2 joint ranges from the official MJCF.
    assert arm.lower[0] == pytest.approx(-1.3963, abs=1e-4)
    assert arm.upper[0] == pytest.approx(3.4907, abs=1e-4)
    assert arm.lower[4] == pytest.approx(-1.5708, abs=1e-4)
    assert arm.upper[6] == pytest.approx(1.5708, abs=1e-4)
    assert np.all(arm.lower <= arm.home) and np.all(arm.home <= arm.upper)


def test_jacobian_matches_finite_differences(arm):
    rng = np.random.default_rng(0)
    q = arm.clip(arm.home + rng.normal(0.0, 0.15, arm.n_joints))
    J = arm.jacobian(q)
    assert J.shape == (6, 7)
    p0, _ = arm.fk(q)
    eps = 1e-6
    for i in range(arm.n_joints):
        dq = np.zeros(arm.n_joints)
        dq[i] = eps
        p1, _ = arm.fk(q + dq)
        assert np.allclose((p1 - p0) / eps, J[:3, i], atol=1e-4)


def test_render_crop_contains_task_workspace(arm):
    arm.reset(q=arm.home)
    img = arm.render_observation()
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8
    assert img.mean() > 80
    u0, v0, u1, v1 = arm._crop_px
    assert abs((u1 - u0) - (v1 - v0)) <= 10
    uv, depth = project_points(
        arm.model, arm.data, arm.camera_id,
        np.array([[0.35, -0.10, TASK_GOAL_Z]]), arm.cfg.render_size,
    )
    assert depth[0] > 0
    assert u0 <= uv[0, 0] <= u1 and v0 <= uv[0, 1] <= v1


def test_numpy_renderer_fallback():
    cfg = OpenArmCfg(image_size=64, render_size=160, settle_steps=20, render="numpy")
    a = make_arm("OPENARM", cfg)
    a.reset(q=a.home)
    a.place_object("target", [0.44, -0.12], "cube", "red")
    a.place_object("distractor", [0.33, -0.26], "cylinder", "blue")
    a.settle(20)
    img = a.render_observation()
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 20
    assert a.render_backend == "numpy"


def test_expert_reaches_goal_in_physics(arm):
    goal = np.array([0.45, -0.14, TASK_GOAL_Z])
    res = expert_rollout(arm, goal, ExpertConfig(kp=2.0, kw=1.5, dq_max=0.10), horizon=60)
    assert res["dist"] < 0.01, res
    assert res["collision"] == 0.0


def test_goal_pool_and_environment(arm, tmp_path):
    goals = build_openarm_goal_pool(arm, n_goals=6, seed=0, cache_dir=tmp_path, horizon=50)
    assert goals.shape == (6, 3)
    assert np.allclose(goals[:, 2], TASK_GOAL_Z)
    env = OpenArmCellEnv(arm, goals, horizon=40, seed=1, init_jitter=0.05, image_size=64)
    obs = env.reset(0)
    assert obs.image.shape == (64, 64, 3)
    assert obs.proprio.shape == (30,)
    dq, grip, z = env.expert_action()
    assert dq.shape == (7,) and z.shape == (6,)
    obs, info = env.step(dq, grip)
    assert "dist" in info and "limit_hits" in info
    assert info["render_backend"] in ("native", "numpy")


def test_position_and_effort_control_modes():
    for mode in ("position", "effort"):
        cfg = OpenArmCfg(control_mode=mode, image_size=32, render_size=128, settle_steps=10, render="numpy")
        a = make_arm("OPENARM", cfg)
        a.reset(q=a.home)
        q_target = a.clip(a.home + 0.05)
        info = a.step_targets(q_target, a.gripper_target(0.0), substeps=10)
        assert np.all(np.isfinite(a.q))
        assert 0.0 <= float(info["actuator_saturation"]) <= 1.5


def test_home_projection_is_rank_six(arm):
    from lowrank_vla.projection import home_jacobian_pinv, rank_of

    P = home_jacobian_pinv(arm)
    assert P.shape == (7, 6)
    assert rank_of(P) == 6
