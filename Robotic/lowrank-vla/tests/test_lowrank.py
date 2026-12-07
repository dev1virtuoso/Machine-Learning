"""Low-rank parameterisations: rank constraints, initialisation, LoRA zero-start."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from lowrank_vla.models.layers import (
    LoRALinear,
    LowRankProjection,
    LowRankResidual,
    inject_lora,
    lora_parameter_count,
)


def test_projection_rank_and_shape():
    rng = torch.Generator().manual_seed(0)
    target = torch.randn(7, 6, generator=rng)
    for rp in (0, 1, 3, 6):
        proj = LowRankProjection(6, 7, rp, init_matrix=target)
        assert proj.weight().shape == (7, 6)
        rank = torch.linalg.matrix_rank(proj.weight())
        assert int(rank) <= rp
        if rp > 0:
            assert int(rank) == rp


def test_projection_init_is_best_truncation():
    rng = torch.Generator().manual_seed(1)
    target = torch.randn(7, 6, generator=rng)
    proj = LowRankProjection(6, 7, 4, init_matrix=target)
    err = torch.linalg.matrix_norm(proj.weight() - target).item()
    U, S, Vh = torch.linalg.svd(target)
    best = torch.linalg.matrix_norm(
        target - (U[:, :4] * S[:4]) @ Vh[:4]
    ).item()
    assert abs(err - best) < 1e-4


def test_projection_zero_rank_is_zero():
    proj = LowRankProjection(6, 7, 0)
    z = torch.randn(5, 6)
    assert torch.allclose(proj(z), torch.zeros(5, 7))


def test_lora_linear_starts_as_identity_adapter():
    base = nn.Linear(8, 4)
    x = torch.randn(3, 8)
    lora = LoRALinear(base, rank=2)
    assert torch.allclose(lora(x), base(x), atol=1e-6)
    lora.lora_B.data.normal_()
    assert not torch.allclose(lora(x), base(x))
    assert lora_parameter_count(lora) == 2 * (8 + 4)


def test_head_residual_zero_init():
    res = LowRankResidual(16, 6, 4)
    phi = torch.randn(5, 16)
    assert torch.allclose(res(phi), torch.zeros(5, 6))
    assert res.weight().shape == (6, 16)
    assert int(torch.linalg.matrix_rank(res.weight())) <= 4


def test_inject_lora_replaces_and_freezes():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(8, 24)
            self.proj = nn.Linear(24, 8)
            self.other = nn.Linear(8, 8)

    net = Net()
    n = inject_lora(net, ("qkv",), 2)
    assert n == 1
    assert isinstance(net.qkv, LoRALinear)
    assert not isinstance(net.proj, LoRALinear)
    assert all(not p.requires_grad for p in net.qkv.base.parameters())
    assert net.qkv.lora_A.requires_grad
