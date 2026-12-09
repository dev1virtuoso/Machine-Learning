from __future__ import annotations

import torch

from icl_lora.sandbox import Sandbox, SandboxConfig, evaluate_rank_sweep, make_rank_problem


def test_rank_problem_shapes_and_true_rank():
    problem = make_rank_problem(n_train=20, n_eval=30, d_in=8, d_out=4, true_rank=2, seed=0)
    assert problem.h_train.shape == (20, 8)
    assert problem.a_train.shape == (20, 4)
    assert torch.linalg.matrix_rank(problem.true_delta).item() == 2


def test_rrr_recovers_known_rank_two_problem():
    problem = make_rank_problem(
        n_train=128, n_eval=256, d_in=24, d_out=8, true_rank=2, noise=0.0, seed=1
    )
    rows = evaluate_rank_sweep(problem, ranks=(1, 2, 4), ridge=1e-8)
    by_key = {(r["method"], r["rank"]): r["mse"] for r in rows}
    assert by_key[("rrr", 2)] < by_key[("rrr", 1)] * 0.5
    assert by_key[("rrr", 2)] < 1e-6
    assert by_key[("rrr", 2)] <= by_key[("rrr", 4)] + 1e-9


def test_sandbox_state_mode_adaptation_improves_heldout_mse():
    sb = Sandbox(
        SandboxConfig(
            use_vision=False,
            n_meta_pairs=60,
            n_eval_pairs=96,
            rank=2,
            verbose=False,
        )
    )
    task = "rot_cw_strong"
    zero = sb.evaluate(task, 12, method="zero")
    adapted = sb.evaluate(task, 12, method="rrr")
    assert adapted["mse"] < zero["mse"] * 0.2
    assert adapted["adapter_bytes"] > 0
    assert adapted["latency_ms"] > 0
