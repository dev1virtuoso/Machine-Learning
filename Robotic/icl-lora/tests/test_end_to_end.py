from __future__ import annotations

import math

import torch

from icl_lora.arm_sim import (
    ArmSimulator,
    TASKS,
    collect_trajectory_demos,
    sample_joint_configuration,
)
from icl_lora.icl_pretrain import ICLTrainConfig, evaluate_icl, train_icl
from icl_lora.sandbox import Sandbox, SandboxConfig


def test_icl_training_smoke():
    cfg = ICLTrainConfig(
        steps=40,
        eval_every=20,
        d_in=6,
        n_support=8,
        n_query=4,
        d_model=32,
        n_heads=4,
        n_layers=2,
        batch_size=16,
        lr=2e-3,
        device="cpu",
    )
    model, meta = train_icl(cfg, verbose=False)
    assert "final" in meta
    assert math.isfinite(meta["final"]["mse_model"])
    metrics = evaluate_icl(
        model, d_in=6, n_support=8, n_query=4, noise=0.05, n_tasks=16, device="cpu"
    )
    assert set(metrics) >= {"mse_model", "mse_ridge", "mse_zero"}
    assert metrics["mse_model"] > 0


def test_translation_chain_end_to_end():
    sb = Sandbox(
        SandboxConfig(use_vision=False, n_meta_pairs=60, n_eval_pairs=96, verbose=False)
    )
    task = TASKS[-1]  # orbit, held out
    sim = ArmSimulator()
    feat, act, _ = collect_trajectory_demos(
        task, 4, encoder=None, sim=sim, seed=5, use_vision=False
    )
    result = sb.translator.adapt(feat, act, method="rrr", rank=2)
    policy = sb.policy_from_result(result)
    rng = __import__("numpy").random.default_rng(3)
    q0 = torch.stack([sample_joint_configuration(rng) for _ in range(8)])
    target = torch.tensor([1.2, 0.6]).expand(8, 2)
    metrics = sim.track_batch(q0, target, policy, task, horizon=50, ade_success=0.12)
    assert metrics["reach_rate"] >= 0.5
    assert metrics["mean_ade"] < 0.2
