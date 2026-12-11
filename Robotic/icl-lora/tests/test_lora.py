from __future__ import annotations

import torch

from icl_lora.lora import (
    LinearActionHead,
    LoRAAdapter,
    LoRABank,
    factorize_delta,
    spectral_truncate,
)


def test_factorize_delta_is_exact_at_full_rank():
    torch.manual_seed(0)
    delta = torch.randn(5, 7)
    factors = factorize_delta(delta)
    assert factors.rank == 5
    assert torch.allclose(factors.delta(), delta, atol=1e-6)


def test_factorize_delta_respects_rank():
    torch.manual_seed(1)
    delta = torch.randn(6, 4)
    factors = factorize_delta(delta, rank=2)
    assert factors.A.shape == (2, 4)
    assert factors.B.shape == (6, 2)
    assert factors.delta().shape == delta.shape
    assert torch.linalg.matrix_rank(factors.delta()).item() <= 2


def test_spectral_truncate_matches_svd():
    torch.manual_seed(2)
    delta = torch.randn(8, 6)
    r = 3
    truncated = spectral_truncate(delta, r)
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    expected = (u[:, :r] * s[:r]) @ vh[:r, :]
    assert torch.allclose(truncated, expected, atol=1e-6)


def test_lora_adapter_forward_matches_delta():
    torch.manual_seed(3)
    _head = LinearActionHead(4, 2, weight=torch.randn(2, 4))
    adapter = LoRAAdapter(4, 2, rank=2)
    with torch.no_grad():
        adapter.A.normal_()
        adapter.B.normal_()
    x = torch.randn(3, 4)
    delta = adapter.delta()
    assert torch.allclose(adapter(x), x @ delta.T, atol=1e-6)


def test_adapter_bank_activate_switches_exactly():
    torch.manual_seed(4)
    head = LinearActionHead(3, 2, weight=torch.randn(2, 3))
    base = head.weight.clone()
    bank = LoRABank(head)
    f1 = factorize_delta(torch.randn(2, 3), rank=1)
    f2 = factorize_delta(torch.randn(2, 3), rank=1)
    bank.add("a", f1)
    bank.add("b", f2)
    bank.activate("a")
    assert torch.allclose(head.weight, base + f1.delta(), atol=1e-6)
    bank.activate("b")
    assert torch.allclose(head.weight, base + f2.delta(), atol=1e-6)
    bank.deactivate()
    assert torch.allclose(head.weight, base, atol=1e-6)
