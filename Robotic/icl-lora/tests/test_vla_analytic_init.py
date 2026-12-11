"""Tests for the closed-form analytic initialiser (RRR + hooks)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from icl_lora.lora import LinearActionHead
from icl_lora.translation import ICLToLoRATranslator
from icl_lora.vla.analytic_init import (
    AnalyticInitializer,
    capture_gradient_problems,
    capture_output_residual,
    layer_energy_table,
    rrr_solve,
)
from icl_lora.vla.data import ChunkDataset, VLADataConfig, generate_dataset
from icl_lora.vla.lora_all import inject_lora
from icl_lora.vla.model import VLAModel, VLAModelConfig, gather_chunks


def tiny_model_config() -> VLAModelConfig:
    return VLAModelConfig(
        d_model=32,
        n_heads=2,
        n_blocks=2,
        image_size=32,
        vision_channels=(8, 16),
        chunk=4,
    )


def test_rrr_matches_project_translator_to_1e8():
    """The closed form must be exactly the project's RRR projection."""
    torch.manual_seed(0)
    features = torch.randn(80, 12, dtype=torch.float64)
    targets = torch.randn(80, 5, dtype=torch.float64)
    rank, ridge = 3, 1e-6
    ours = rrr_solve(features, targets, rank=rank, ridge=ridge)

    head = LinearActionHead(12, 5, weight=torch.zeros(5, 12, dtype=torch.float64), dtype=torch.float64)
    translator = ICLToLoRATranslator(
        head, rank=rank, ridge=ridge, method="rrr", solver_dtype=torch.float64
    )
    reference = translator.adapt(features, targets, return_diagnostics=False)
    assert torch.allclose(ours["delta"], reference.delta, atol=1e-8, rtol=0)
    # The unconstrained ridge solution should match the translator's "full" mode.
    full = ICLToLoRATranslator(
        head, rank=rank, ridge=ridge, method="full", solver_dtype=torch.float64
    ).adapt(features, targets, return_diagnostics=False)
    assert torch.allclose(ours["full_delta"], full.delta, atol=1e-8, rtol=0)


def test_rrr_respects_rank_and_reduces_error():
    torch.manual_seed(1)
    h = torch.randn(60, 7, dtype=torch.float64)
    true_delta = torch.randn(3, 7, dtype=torch.float64)  # rank 3 true map
    residual = h @ true_delta.T + 0.01 * torch.randn(60, 3, dtype=torch.float64)
    solution = rrr_solve(h, residual, rank=3, ridge=0.0)
    delta = solution["delta"]
    mse_before = float(((residual) ** 2).mean())
    mse_after = float(((residual - h @ delta.T) ** 2).mean())
    assert mse_after < 0.01 * mse_before
    # Rank constraint: singular values beyond r must be (numerically) zero.
    sv = torch.linalg.svdvals(delta)
    assert int((sv > 1e-8).sum()) <= 3
    assert solution["effective_rank"] == 3
    assert 0.0 < solution["captured_energy"] <= 1.0 + 1e-9


def test_rrr_rejects_bad_inputs():
    ok = torch.randn(10, 4)
    for args in ((torch.randn(4), ok), (ok, torch.randn(5, 2))):
        try:
            rrr_solve(*args, rank=1)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected a ValueError")


def _setup():
    torch.manual_seed(0)
    model = VLAModel(tiny_model_config())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    wrappers = inject_lora(model, rank=4, target="action_expert", init="zero", seed=0)
    dataset = generate_dataset(
        VLADataConfig(n_train=16, n_meta_val=8, n_heldout=12, n_heldout_demo=6, image_size=32, seed=4)
    )
    demo = gather_chunks(ChunkDataset(dataset, "train"), np.arange(8))
    return model, wrappers, demo


def test_capture_gradient_problems_shapes():
    model, wrappers, demo = _setup()
    problems = capture_gradient_problems(
        model, wrappers, demo["obs"], demo["tokens"], demo["action"], n_times=2, seed=0
    )
    assert len(problems) == len(wrappers)
    for name, problem in problems.items():
        wrapper = wrappers[name]
        assert problem.features.dim() == 2 and problem.targets.dim() == 2
        assert problem.features.shape[1] == wrapper.in_features
        assert problem.targets.shape[1] == wrapper.out_features
        assert problem.features.shape[0] == problem.targets.shape[0]
        assert problem.features.shape[0] > 0


def test_capture_output_residual_is_forward_only():
    model, wrappers, demo = _setup()
    output_name = "action_expert.out"
    problem = capture_output_residual(
        model, wrappers, output_name, demo["obs"], demo["tokens"], demo["action"], seed=0
    )
    wrapper = wrappers[output_name]
    assert problem.features.shape == (8 * int(model.config.chunk), wrapper.in_features)
    assert problem.targets.shape == (8 * int(model.config.chunk), wrapper.out_features)
    assert model.training is False
    assert problem.mode == "output"


def test_analytic_init_reduces_demo_loss_and_reports_diagnostics():
    model, wrappers, demo = _setup()
    for mode in ("output_only", "gradient_all"):
        initializer = AnalyticInitializer(
            model, wrappers, ridge=1e-6, eta_grid=(0.0, 0.5, 1.0), probe_seed=0
        )
        result = initializer.fit(demo, mode=mode)
        assert result.probe_loss_after <= result.probe_loss_before + 1e-9
        assert result.eta in (0.0, 0.5, 1.0)
        assert result.uses_backward == (mode == "gradient_all")
        assert len(result.layer_diagnostics) >= 1
        assert all(np.isfinite(d["captured_energy"]) for d in result.layer_diagnostics)
        table = layer_energy_table(result)
        assert len(table) == len(result.layer_diagnostics)
        summary = result.to_dict()
        assert summary["mode"] == mode
        assert "probe_loss_before" in summary
        # All applied deltas have rank <= r (the LoRA factorisation is exact).
        for name, delta in result.deltas.items():
            wrapper = wrappers[name]
            sv = torch.linalg.svdvals(delta.double())
            assert int((sv > 1e-7 * sv.max()).sum()) <= wrapper.rank


def test_analytic_init_eta_zero_gives_zero_delta():
    model, wrappers, demo = _setup()
    initializer = AnalyticInitializer(
        model, wrappers, ridge=1e-6, eta_grid=(0.0,), probe_seed=0
    )
    result = initializer.fit(demo, mode="output_only")
    assert result.eta == 0.0
    for delta in result.deltas.values():
        assert float(delta.abs().max()) == 0.0


def test_gradient_mode_is_one_backward_pass(monkeypatch):
    model, wrappers, demo = _setup()
    calls = {"n": 0}
    original = torch.Tensor.backward

    def counting_backward(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", counting_backward)
    AnalyticInitializer(model, wrappers, ridge=1e-6, eta_grid=(0.0, 1.0)).fit(
        demo, mode="gradient_all"
    )
    assert calls["n"] == 1
