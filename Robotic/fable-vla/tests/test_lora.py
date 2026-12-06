"""Tests for the low-rank adapter (rank control, exact effective weight)."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from fable.models.lora import AdapterStack, ProjectedLoRA, truncate_rank_np, truncate_rank_torch


def _layer(m: int = 6, d: int = 5, cap: int = 3, bias: bool = False) -> ProjectedLoRA:
    torch.manual_seed(0)
    return ProjectedLoRA(nn.Linear(d, m, bias=bias), rank_cap=cap, name="test")


def test_forward_matches_effective_weight():
    layer = _layer()
    with torch.no_grad():
        layer.delta.copy_(torch.randn_like(layer.delta) * 0.3)
    x = torch.randn(4, 5)
    assert torch.allclose(layer(x), x @ layer.effective_weight.T, atol=1e-6)


def test_bias_is_frozen_and_preserved():
    layer = _layer(bias=True)
    with torch.no_grad():
        layer.delta.copy_(torch.randn_like(layer.delta) * 0.3)
    x = torch.randn(4, 5)
    expected = x @ layer.effective_weight.T + layer.base.bias
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_starts_at_zero_delta():
    layer = _layer()
    assert torch.count_nonzero(layer.delta) == 0
    assert layer.delta_rank() == 0


def test_truncate_rank_shapes():
    mat = torch.randn(6, 5)
    truncated = truncate_rank_torch(mat, 2)
    assert torch.linalg.matrix_rank(truncated, rtol=1e-5, atol=1e-6) <= 2
    np_trunc = truncate_rank_np(mat.numpy(), 2)
    assert np.linalg.matrix_rank(np_trunc, tol=1e-6) <= 2
    assert truncate_rank_torch(mat, 0).abs().sum() == 0


def test_project_reduces_rank():
    layer = _layer(cap=6)
    with torch.no_grad():
        layer.delta.copy_(torch.randn_like(layer.delta))
    assert layer.delta_rank() == 5  # min(6, 5)
    layer.project(2)
    assert layer.delta_rank() <= 2


def test_rank_cap_enforced_on_shrink():
    layer = _layer(cap=5)
    with torch.no_grad():
        layer.delta.copy_(torch.randn_like(layer.delta))
    layer.set_rank_cap(2)
    assert layer.rank_cap == 2
    assert layer.delta_rank() <= 2


def test_rank_cap_without_apply_keeps_weights():
    layer = _layer(cap=5)
    with torch.no_grad():
        layer.delta.copy_(torch.randn_like(layer.delta))
    before = layer.effective_numpy().copy()
    layer.set_rank_cap(1, apply_now=False)
    assert np.allclose(layer.effective_numpy(), before)


def test_adapter_stack_views():
    stack = AdapterStack()
    stack.add("head_out", _layer())
    stack.add("head_fusion", _layer(m=4, d=6, cap=2))
    weights = stack.effective_weights()
    assert set(weights) == {"head_out", "head_fusion"}
    assert stack.rank_caps() == {"head_out": 3, "head_fusion": 2}
    assert stack.memory_mb() > 0
    stack.set_rank_caps(1)
    assert set(stack.rank_caps().values()) == {1}
    assert all(r <= 1 for r in stack.delta_ranks().values())


def test_zero_rank_cap_rejected():
    with pytest.raises(ValueError):
        ProjectedLoRA(nn.Linear(3, 3), rank_cap=0)
