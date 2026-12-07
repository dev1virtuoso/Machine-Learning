"""Simulator and data-generation invariants."""

from __future__ import annotations

import numpy as np

from lowrank_vla.sim.embodiments import S6, T7
from lowrank_vla.sim.expert import ExpertConfig, TaskSpaceExpert
from lowrank_vla.sim.render import Camera, render_scene
from lowrank_vla.sim.scene import PROPRIO_DIM, build_goal_pool, generate_episodes, proprio_vector


def test_proprio_dim():
    for arm in (S6, T7):
        p = proprio_vector(arm, arm.home)
        assert p.shape == (PROPRIO_DIM,)
        assert p.dtype == np.float32
        assert np.isfinite(p).all()


def test_goal_pool_is_feasible(tmp_path):
    for arm in (S6, T7):
        goals = build_goal_pool(arm, n_goals=12, seed=0, cache_dir=tmp_path)
        assert goals.shape == (12, 3)
        assert np.allclose(goals[:, 2], 0.10)
        expert = TaskSpaceExpert(arm, ExpertConfig())
        traj = expert.rollout(arm.home.copy(), goals[0], 40)
        assert np.linalg.norm(traj["ee"][-1] - goals[0]) < 0.01


def test_success_metrics_are_bounded(tmp_path):
    goals = build_goal_pool(S6, n_goals=12, seed=1, cache_dir=tmp_path)
    data = generate_episodes(S6, goals, n_episodes=4, horizon=40, seed=2)
    n = len(data["dq"])
    assert data["dq"].shape == (n, S6.n_joints)
    assert data["image"].shape == (n, 64, 64, 3)
    assert data["gripper"].shape == (n,)
    # truncated episodes are shorter than the horizon on average
    assert data["lengths"].mean() < 40
    assert np.all(data["lengths"] >= 8)


def test_renderer_output_range():
    cam = Camera()
    rng = np.random.default_rng(0)
    img = render_scene(
        S6, S6.home, np.array([0.4, 0.0]), "red", "cube",
        np.array([0.5, 0.1]), "blue", "cylinder", cam=cam, rng=rng,
    )
    assert img.shape == (64, 64, 3)
    assert img.dtype == np.uint8
    assert img.max() > 100 and img.min() < 250
    # the red object must be visible somewhere
    red = (img[:, :, 0] > 150) & (img[:, :, 1] < 120)
    assert red.sum() > 10


def test_projection_camera_is_invertible_on_plane():
    cam = Camera()
    for x, y in [(0.3, -0.1), (0.5, 0.2), (0.6, 0.0)]:
        uv = cam.project(np.array([x, y, 0.10]))
        xr = cam.x_range[0] + uv[0] / cam.size * (cam.x_range[1] - cam.x_range[0])
        yr = cam.y_range[1] - uv[1] / cam.size * (cam.y_range[1] - cam.y_range[0])
        assert abs(xr - x) < 1e-6 and abs(yr - y) < 1e-6
