from __future__ import annotations

import torch

from icl_lora.linear_attention import (
    linear_attention,
    one_step_gd_predict,
    one_step_gd_weights,
    ridge_predict,
    ridge_weights,
    sufficient_statistics,
)


def test_unnormalized_linear_attention_is_one_gradient_step():
    torch.manual_seed(0)
    n, d, dv = 17, 5, 3
    x = torch.randn(n, d, dtype=torch.float64)
    y = torch.randn(n, dv, dtype=torch.float64)
    q = torch.randn(4, d, dtype=torch.float64)

    attention = linear_attention(q, x, y, normalize=False)
    weights = one_step_gd_weights(x, y, lr=1.0)
    expected = q @ weights
    assert torch.allclose(attention, expected, atol=1e-12)


def test_ridge_readout_matches_explicit_solve():
    torch.manual_seed(1)
    n, d, dv = 23, 4, 2
    x = torch.randn(n, d, dtype=torch.float64)
    y = torch.randn(n, dv, dtype=torch.float64)
    q = torch.randn(6, d, dtype=torch.float64)
    lam = 1e-4

    pred = ridge_predict(x, y, q, ridge=lam)
    w = torch.linalg.solve(x.T @ x + lam * torch.eye(d, dtype=torch.float64), x.T @ y)
    assert torch.allclose(pred, q @ w, atol=1e-10)


def test_sufficient_statistics_shapes_and_gradient_identity():
    torch.manual_seed(2)
    n, d, dv = 11, 3, 2
    x = torch.randn(n, d)
    y = torch.randn(n, dv)
    kv, kk = sufficient_statistics(x, y)
    assert kv.shape == (d, dv)
    assert kk.shape == (d, d)
    # K^T V is the negative gradient of 0.5*||Y - X W^T||^2 at W=0.
    w = torch.zeros(dv, d, requires_grad=True)
    loss = 0.5 * ((y - x @ w.T) ** 2).sum()
    loss.backward()
    assert torch.allclose(-w.grad.T, kv, atol=1e-6)


def test_ridge_weights_dtype_roundtrip():
    torch.manual_seed(3)
    x = torch.randn(9, 3)
    y = torch.randn(9, 1)
    w = ridge_weights(x, y, ridge=1e-5)
    assert w.dtype == torch.float32
    pred = one_step_gd_predict(x, y, x[:2], lr=0.1)
    assert pred.shape == (2, 1)
