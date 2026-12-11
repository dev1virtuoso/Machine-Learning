"""Deployment-stack tests: safety, mock robot, preprocessing, bundle export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lowrank_vla.config import load_config
from lowrank_vla.deploy.camera import NullCamera, preprocess_frame
from lowrank_vla.deploy.robot import MockOpenArm
from lowrank_vla.deploy.safety import SafetyLimiter, SafetyLimits

pytestmark = pytest.mark.deploy


def _limits():
    return SafetyLimits(
        lower=np.array([-1.0, -0.2, -1.5, 0.0, -1.5, -0.8, -1.5]),
        upper=np.array([3.0, 3.0, 1.5, 2.4, 1.5, 0.8, 1.5]),
        control_dt=1 / 30,
        max_delta=0.05,
        max_velocity=2.5,
    )


def test_safety_clips_joint_limits():
    lim = SafetyLimiter(_limits())
    q = np.zeros(7)
    target = q + 10.0
    res = lim.check(q, target)
    assert res.adjusted and res.reason == "joint_limit_clip"
    assert np.all(res.q_target <= lim.limits.upper)


def test_safety_limits_delta_and_velocity():
    lim = SafetyLimiter(_limits())
    q = np.zeros(7)
    target = q + 0.5
    res = lim.check(q, target)
    assert np.max(np.abs(res.q_target - q)) <= lim.limits.max_delta + 1e-9
    assert res.details["max_velocity"] <= lim.limits.max_velocity + 1e-6


def test_safety_workspace_force_stop():
    limits = _limits()
    limits.workspace = {"x": [0.2, 0.6], "y": [-0.3, 0.1], "z": [1.0, 1.2]}
    lim = SafetyLimiter(limits)
    res = lim.check(np.zeros(7), np.zeros(7), tool_pos=np.array([0.9, 0.0, 1.1]))
    assert res.force_stop and res.reason == "workspace_exceeded"


def test_safety_temperature_force_stop():
    lim = SafetyLimiter(_limits())
    res = lim.check(np.zeros(7), np.zeros(7), temperatures=np.full(7, 95.0))
    assert res.force_stop and res.reason == "motor_overtemperature"


def test_safety_measured_velocity_needs_consecutive_samples():
    lim = SafetyLimiter(_limits())
    q = np.zeros(7)
    fast = np.full(7, 5.0)
    assert not lim.check(q, q, qvel=fast).force_stop
    assert not lim.check(q, q, qvel=fast).force_stop
    assert lim.check(q, q, qvel=fast).force_stop


def test_mock_robot_converges_and_stops():
    home = np.zeros(7)
    robot = MockOpenArm(home, np.full(7, -1.0), np.full(7, 1.0))
    robot.connect()
    target = np.full(7, 0.1)
    robot.command(target, -0.7)
    for _ in range(200):
        state = robot.read_state()
    assert np.allclose(state.q, target, atol=2e-3)
    assert state.gripper == pytest.approx(-0.7)
    robot.estop()
    assert robot.command(target, 0.0) is False


def test_preprocess_frame_normalisation():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 0] = 255
    x = preprocess_frame(frame, 64, mean=0.5, std=0.5)
    assert x.shape == (1, 3, 64, 64)
    assert x.dtype == torch.float32
    assert float(x[:, 0].mean()) > 0.5
    assert float(x[:, 1].mean()) < -0.9


def test_null_camera():
    cam = NullCamera(64, 48)
    assert cam.capture().shape == (48, 64, 3)


def _tiny_checkpoint(tmp_path: Path, image_size: int = 64) -> Path:
    from lowrank_vla.config import ModelCfg
    from lowrank_vla.models.vla import build_policy

    cfg = ModelCfg(
        image_size=image_size, patch_size=8, d_model=32, depth=1, n_heads=2,
        proprio_dim=30, use_target_pose=True, joint_dim=6, vocab_size=13,
    )
    policy = build_policy(cfg)
    policy.set_head_lora(cfg.d_model)
    policy.set_projection(cfg.canonical_dim)
    path = tmp_path / "ckpt.pt"
    torch.save(
        {"state_dict": policy.state_dict(), "model_cfg": cfg.__dict__, "arm": "S6",
         "joint_dim": 6, "metrics": {}},
        path,
    )
    return path


@pytest.mark.openarm
def test_export_and_selftest(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("openarm_mujoco")
    from lowrank_vla.deploy.bundle import export_bundle
    from lowrank_vla.deploy.runner import run_selftest

    cfg = load_config(
        "configs/quick_cpu.yaml",
        overrides={
            "data.dir": str(tmp_path / "data"),
            "model.image_size": 64,
            "openarm.image_size": 64,
            "openarm.render_size": 128,
            "openarm.settle_steps": 10,
            "openarm.render": "numpy",
        },
    )
    ckpt = _tiny_checkpoint(tmp_path)
    export_bundle(cfg, ckpt, tmp_path / "bundle", rp=4, rl=4, instruction="reach the red cube")
    assert (tmp_path / "bundle" / "policy.ts").exists()
    res = run_selftest(cfg, tmp_path / "bundle", steps=4)
    assert res["ok"]
    assert np.isfinite(res["final_dist"])


def test_colour_perception_detects_blobs():
    from lowrank_vla.deploy.perception import detect_color_centroid

    img = np.zeros((96, 96, 3), dtype=np.uint8)
    img[20:40, 30:50] = (220, 40, 30)     # red blob
    img[60:80, 60:80] = (30, 50, 220)     # blue blob
    red = detect_color_centroid(img, "red")
    blue = detect_color_centroid(img, "blue")
    assert red is not None and red[2] >= 200
    assert blue is not None and blue[2] >= 200
    assert abs(red[0] - (40 / 96)) < 0.05 and abs(red[1] - (30 / 96)) < 0.05
    assert detect_color_centroid(img, "red", min_pixels=10_000) is None


def test_target_pose_estimator_affine():
    from lowrank_vla.deploy.perception import TargetPoseEstimator

    # Linear map u -> y, v -> x on the unit square.
    estimator = TargetPoseEstimator(
        crop_world=(0.2, 0.6, -0.3, 0.1),
        goal_z=1.08,
        target_color="red",
        pixel_to_world_affine=[[0.0, -0.4, 0.6], [-0.4, 0.0, 0.1]],
    )
    pose = estimator.pixel_to_world(0.25, 0.5)
    assert np.allclose(pose, [0.4, 0.0])
