"""Tests for the forgetting ledger, the gate and the gated optimiser."""

import numpy as np
import pytest
import torch

from fable.config import SchedulerConfig
from fable.continual.gated_optim import GatedAdam
from fable.continual.scheduler import FABLEScheduler
from fable.models.lora import AdapterStack, ProjectedLoRA
from fable.theory.linear_regression import exact_forgetting
from fable.theory.risk import RiskLedger
from fable.theory.subspace import CovarianceSketch


def _toy_ledger(m: int = 4, d: int = 6, ref_loss: float = 1.0, budget_frac: float = 1.0):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, d))
    Y = rng.normal(size=(256, m))
    sigma = X.T @ X / len(X)
    cross = Y.T @ X / len(X)
    sketch = CovarianceSketch(*_eig(sigma))
    W_ref = rng.normal(size=(m, d)) * 0.1
    residual_corr = W_ref @ sigma - cross
    from fable.theory.linear_regression import TaskLossMoments

    ledger = RiskLedger(budget_frac=budget_frac)
    ledger.register_task(
        task_id=0,
        moments={"head_out": TaskLossMoments(sigma=sketch, residual_corr=residual_corr, n=256)},
        weights_ref={"head_out": W_ref},
        ref_loss=ref_loss,
    )
    return ledger, W_ref


def _eig(sigma):
    lam, U = np.linalg.eigh(0.5 * (sigma + sigma.T))
    order = np.argsort(lam)[::-1]
    return U[:, order], np.clip(lam[order], 0, None), float(np.trace(sigma))


def test_ledger_zero_at_reference():
    ledger, W_ref = _toy_ledger()
    estimates = ledger.evaluate({"head_out": W_ref})
    assert estimates[0] == pytest.approx(0.0, abs=1e-12)


def test_ledger_matches_exact_forgetting():
    ledger, W_ref = _toy_ledger()
    rng = np.random.default_rng(1)
    W = W_ref + rng.normal(size=W_ref.shape) * 0.2
    rec = ledger.records[0]
    moments = rec.layers["head_out"]
    expected = exact_forgetting(W, W_ref, moments.sigma, moments.residual_corr)
    assert ledger.evaluate({"head_out": W})[0] == pytest.approx(expected)


def test_budget_and_utilisation():
    ledger, W_ref = _toy_ledger(ref_loss=1.0, budget_frac=0.5)
    assert ledger.budget_of(0) == pytest.approx(0.5)
    rng = np.random.default_rng(2)
    W_big = W_ref + rng.normal(size=W_ref.shape) * 1.0
    estimates = ledger.evaluate({"head_out": W_big})
    util, worst = ledger.utilisation(estimates)
    assert worst == 0
    assert util > 1.0
    assert not ledger.admits(estimates)
    assert ledger.admits({0: 0.1})


def test_gate_rejects_large_step_and_accepts_small():
    ledger, W_ref = _toy_ledger()
    cfg = SchedulerConfig()
    cfg.rank_controller.max_rank = 4
    cfg.rank_ladder = [4, 2, 1]
    stack = AdapterStack()
    torch.manual_seed(0)
    layer = ProjectedLoRA(torch.nn.Linear(6, 4), rank_cap=4, name="head_out")
    with torch.no_grad():
        layer.delta.copy_(torch.zeros_like(layer.delta))
    stack.add("head_out", layer)

    class FakeModel:
        def __init__(self, stack):
            self.adapters = stack

    model = FakeModel(stack)
    scheduler = FABLEScheduler(cfg, ledger, model)
    small = {"head_out": np.full((4, 6), 1e-4)}
    large = {"head_out": np.full((4, 6), 10.0)}
    assert scheduler.gate(small).accepted
    assert not scheduler.gate(large).accepted


def test_gated_adam_respects_rank_cap_and_skip():
    torch.manual_seed(0)
    stack = AdapterStack()
    stack.add("head_out", ProjectedLoRA(torch.nn.Linear(8, 6), rank_cap=3, name="head_out"))
    opt = GatedAdam(stack, lr=0.1, rank_ladder=[3, 1], gate=None)
    for _ in range(5):
        layer = stack["head_out"]
        layer.delta.grad = torch.ones_like(layer.delta)
        outcome = opt.step()
        assert outcome.accepted
    assert stack.delta_ranks()["head_out"] <= 3


def test_gated_adam_skip_is_noop():
    torch.manual_seed(0)
    stack = AdapterStack()
    stack.add("head_out", ProjectedLoRA(torch.nn.Linear(8, 6), rank_cap=3, name="head_out"))
    opt = GatedAdam(stack, lr=0.1, rank_ladder=[3], gate=lambda deltas: _reject())
    before = stack["head_out"].delta.detach().clone()
    stack["head_out"].delta.grad = torch.ones_like(stack["head_out"].delta)
    outcome = opt.step()
    assert not outcome.accepted
    assert torch.equal(stack["head_out"].delta.detach(), before)
    assert opt.t == 0


def _reject():
    from fable.continual.gated_optim import GateDecision

    return GateDecision(accepted=False, utilisation=5.0, worst_task=0, reason="test")


def test_anchor_gradient_descends_the_bound():
    ledger, W_ref = _toy_ledger()
    cfg = SchedulerConfig(anchor=__import__("fable.config", fromlist=["AnchorConfig"]).AnchorConfig())
    cfg.rank_controller.max_rank = 4
    stack = AdapterStack()
    layer = ProjectedLoRA(torch.nn.Linear(6, 4), rank_cap=4, name="head_out")
    with torch.no_grad():
        layer.delta.copy_(torch.as_tensor(W_ref + 0.3, dtype=torch.float32))
    stack.add("head_out", layer)

    class FakeModel:
        def __init__(self, stack):
            self.adapters = stack

    model = FakeModel(stack)
    scheduler = FABLEScheduler(cfg, ledger, model)
    scheduler.anchor_remaining = 2
    layer.delta.grad = torch.ones_like(layer.delta)
    grads = scheduler.anchor_gradient()
    assert grads is not None and "head_out" in grads
    before = ledger.evaluate(stack.effective_weights())[0]
    with torch.no_grad():
        layer.delta.add_(-1e-3 * grads["head_out"])
    after = ledger.evaluate(stack.effective_weights())[0]
    assert after < before


def test_ledger_serialisation_roundtrip():
    ledger, _ = _toy_ledger()
    clone = RiskLedger.from_dict(ledger.to_dict())
    assert clone.task_ids == ledger.task_ids
    rec = clone.records[0]
    assert rec.ref_loss == pytest.approx(ledger.records[0].ref_loss)
    assert rec.budget == pytest.approx(ledger.records[0].budget)
