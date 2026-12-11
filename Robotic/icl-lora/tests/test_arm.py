from __future__ import annotations

import math

import torch

from icl_lora.arm_sim import (
    TASKS,
    ArmSimulator,
    collect_pair_demos,
    collect_trajectory_demos,
    forward_kinematics,
    jacobian,
    sample_joint_configuration,
    state_features,
)


def test_jacobian_matches_finite_difference():
    q = torch.tensor([0.4, 1.3], dtype=torch.float64)
    j = jacobian(q)
    eps = 1e-6
    numeric = torch.zeros(2, 2, dtype=torch.float64)
    for i in range(2):
        dq = torch.zeros(2, dtype=torch.float64)
        dq[i] = eps
        numeric[:, i] = (
            forward_kinematics((q + dq).unsqueeze(0))[0]
            - forward_kinematics((q - dq).unsqueeze(0))[0]
        ) / (2 * eps)
    assert torch.allclose(j, numeric, atol=1e-5)


def test_step_moves_end_effector_along_velocity():
    sim = ArmSimulator(dt=0.005, v_max=10.0, damping=1e-4)
    q = torch.tensor([0.5, 1.2])
    ee0 = forward_kinematics(q.unsqueeze(0))[0]
    v = torch.tensor([0.4, 0.2])
    q1 = sim.step(q, v)
    ee1 = forward_kinematics(q1.unsqueeze(0))[0]
    displacement = ee1 - ee0
    assert torch.allclose(displacement, v * sim.dt, atol=2e-3)


def test_state_feature_contract():
    q = torch.tensor([[0.2, 1.1], [0.5, 0.9]])
    target = torch.tensor([[1.0, 0.4], [0.8, 0.2]])
    feat = state_features(q, target)
    assert feat.shape == (2, 3)
    assert torch.allclose(feat[:, 0], torch.ones(2))
    ee = forward_kinematics(q)
    assert torch.allclose(feat[:, 1:], (target - ee) / 2.5, atol=1e-6)


def test_demo_collection_state_mode():
    task = TASKS[0]
    feat, act, q, target = collect_pair_demos(
        task, 12, encoder=None, seed=3, use_vision=False
    )
    assert feat.shape == (12, 3)
    assert act.shape == (12, 2)
    assert q.shape == (12, 2)
    assert target.shape == (12, 2)


def test_trajectory_demo_shapes_and_noise():
    task = TASKS[1]
    sim = ArmSimulator()
    feat, act, trajs = collect_trajectory_demos(
        task,
        2,
        encoder=None,
        sim=sim,
        seed=4,
        use_vision=False,
        pairs_per_demo=5,
        action_noise=0.01,
    )
    assert feat.shape == (10, 3)
    assert act.shape == (10, 2)
    assert len(trajs) == 2


def test_tracking_oracle_against_itself():
    task = TASKS[0]
    sim = ArmSimulator()
    rng = __import__("numpy").random.default_rng(0)
    q0 = torch.stack([sample_joint_configuration(rng) for _ in range(4)])
    target = torch.tensor([1.2, 0.6]).expand(4, 2)

    def oracle(feat):
        return task.oracle_action(feat[:, 1:] * 2.5)

    metrics = sim.track_batch(q0, target, oracle, task, horizon=80, ade_success=0.05)
    assert metrics["mean_ade"] < 1e-5
    assert metrics["reach_rate"] == 1.0
    assert metrics["success_rate"] == 1.0
