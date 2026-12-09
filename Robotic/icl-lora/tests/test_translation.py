from __future__ import annotations

import torch
import torch.nn.functional as F

from icl_lora.lora import LinearActionHead
from icl_lora.translation import ICLToLoRATranslator


def _problem(seed: int = 0, n: int = 30, d_in: int = 5, d_out: int = 3):
    torch.manual_seed(seed)
    w0 = 0.2 * torch.randn(d_out, d_in, dtype=torch.float64)
    h = torch.randn(n, d_in, dtype=torch.float64)
    a = torch.randn(n, d_out, dtype=torch.float64)
    head = LinearActionHead(d_in, d_out, weight=w0, dtype=torch.float64)
    return head, h, a


def test_full_ridge_matches_implicit_solution():
    head, h, a = _problem(0)
    lam = 1e-6
    translator = ICLToLoRATranslator(head, rank=3, ridge=lam, method="full")
    result = translator.adapt(h, a)
    residual = a - h @ head.weight.T
    g = residual.T @ h
    s = h.T @ h + lam * torch.eye(h.shape[1], dtype=torch.float64)
    expected = g @ torch.linalg.inv(s)
    assert torch.allclose(result.delta, expected, atol=1e-9)


def test_rrr_is_optimal_rank_one_solution():
    """Compare RRR with a direct Adam optimisation of rank-1 factors."""
    head, h, a = _problem(1, n=24, d_in=4, d_out=2)
    translator = ICLToLoRATranslator(head, rank=1, ridge=1e-10, method="rrr")
    result = translator.adapt(h, a, return_diagnostics=False)
    rrr_loss = float(
        ((a - h @ (head.weight + result.delta).T) ** 2).sum().detach()
    )

    torch.manual_seed(0)
    b = torch.randn(2, 1, dtype=torch.float64, requires_grad=True)
    aa = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([b, aa], lr=0.05)
    for _ in range(2000):
        opt.zero_grad()
        loss = ((a - h @ (head.weight + b @ aa).T) ** 2).sum()
        loss.backward()
        opt.step()
    optimized_loss = float(loss.item())
    assert rrr_loss <= optimized_loss + 1e-6


def test_rrr_no_worse_than_spectral_on_training_objective():
    wins = 0
    for seed in range(5):
        head, h, a = _problem(seed, n=40, d_in=6, d_out=4)
        rrr = ICLToLoRATranslator(head, rank=1, ridge=1e-8, method="rrr").adapt(h, a)
        spec = ICLToLoRATranslator(head, rank=1, ridge=1e-8, method="spectral").adapt(h, a)
        rrr_loss = float(((a - h @ (head.weight + rrr.delta).T) ** 2).sum().detach())
        spec_loss = float(((a - h @ (head.weight + spec.delta).T) ** 2).sum().detach())
        wins += int(rrr_loss <= spec_loss + 1e-8)
    assert wins == 5


def test_rank_zero_is_pure_prior_and_rank_monotone():
    head, h, a = _problem(2, n=50, d_in=8, d_out=4)
    losses = []
    for r in (0, 1, 2, 4, 8):
        translator = ICLToLoRATranslator(head, rank=r, ridge=1e-8, method="rrr")
        result = translator.adapt(h, a, return_diagnostics=False)
        if r == 0:
            assert torch.count_nonzero(result.delta) == 0
        losses.append(float(((a - h @ (head.weight + result.delta).T) ** 2).sum().detach()))
    assert all(losses[i] >= losses[i + 1] - 1e-7 for i in range(len(losses) - 1))


def test_factorization_error_is_small():
    head, h, a = _problem(3, n=50, d_in=7, d_out=4)
    translator = ICLToLoRATranslator(head, rank=2, ridge=1e-8, method="rrr")
    result = translator.adapt(h, a)
    assert result.factors.rank == 2
    assert result.diagnostics["factorization_error"] < 1e-5
    assert torch.allclose(result.factors.delta(), result.delta, atol=1e-5)
    pred = translator.predict(h[:3], result)
    assert pred.shape == (3, 4)
