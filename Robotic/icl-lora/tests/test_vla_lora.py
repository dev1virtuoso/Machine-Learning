"""Tests for the generic LoRA-everywhere injector."""

from __future__ import annotations

import torch
import torch.nn as nn

from icl_lora.vla.lora_all import (
    LoRALinear,
    count_lora_parameters,
    describe_lora,
    initial_delta_norms,
    inject_lora,
    lora_fraction,
    lora_parameters,
    lora_wrappers,
    merge_lora,
    merged,
    remove_lora,
    set_lora_deltas,
    unmerge_lora,
    zero_lora,
)


class TinyBlock(nn.Module):
    def __init__(self, d_model: int = 16):
        super().__init__()
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.out(self.qkv(self.norm(x))[..., : x.shape[-1]])
        return x + self.mlp(self.norm(x))


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 12, d_model: int = 16, n_blocks: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([TinyBlock(d_model) for _ in range(n_blocks)])
        self.head = nn.Linear(d_model, 3)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(dim=1))


def test_inject_lora_replaces_every_linear():
    torch.manual_seed(0)
    model = TinyTransformer()
    expected = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    wrappers = inject_lora(model, rank=2, target="all_linear", init="zero", seed=0)
    assert len(wrappers) == expected
    assert len(lora_wrappers(model)) == expected
    for wrapper in wrappers.values():
        assert isinstance(wrapper, LoRALinear)
        assert not wrapper.base.weight.requires_grad


def test_zero_init_is_a_no_op_and_delta_is_zero():
    torch.manual_seed(1)
    model = TinyTransformer()
    tokens = torch.randint(0, 12, (4, 7))
    before = model(tokens).detach().clone()
    inject_lora(model, rank=3, target="all_linear", init="zero", seed=0)
    after = model(tokens)
    assert torch.allclose(before, after, atol=0.0)
    for wrapper in lora_wrappers(model).values():
        assert float(wrapper.delta().detach().abs().max()) == 0.0
    assert initial_delta_norms(model)["__total__"] == 0.0


def test_merge_and_unmerge_are_exact():
    torch.manual_seed(2)
    model = TinyTransformer()
    tokens = torch.randint(0, 12, (5, 7))
    wrappers = inject_lora(model, rank=2, target="all_linear", init="zero", seed=0)
    with torch.no_grad():
        for index, wrapper in enumerate(wrappers.values()):
            wrapper.lora_B.normal_(0.0, 0.1, generator=torch.Generator().manual_seed(index))
    unmerged = model(tokens).detach().clone()
    merge_lora(model)
    assert merged(model)
    merged_out = model(tokens)
    assert torch.allclose(unmerged, merged_out, atol=1e-5)
    unmerge_lora(model)
    assert not merged(model)
    assert torch.allclose(model(tokens), unmerged, atol=1e-6)


def test_parameter_fraction_matches_manual_count():
    torch.manual_seed(3)
    model = TinyTransformer()
    base_total = sum(p.numel() for p in model.parameters())
    rank = 2
    wrappers = inject_lora(model, rank=rank, target="all_linear", init="zero", seed=0)
    manual = sum(rank * w.in_features + w.out_features * rank for w in wrappers.values())
    lora, total, fraction = lora_fraction(model)
    assert lora == manual
    assert count_lora_parameters(model) == manual
    assert total == base_total + manual
    assert abs(fraction - manual / total) < 1e-12
    assert len(lora_parameters(model)) == 2 * len(wrappers)


def test_set_delta_is_exact_for_low_rank_delta():
    torch.manual_seed(4)
    model = TinyTransformer()
    wrappers = inject_lora(model, rank=3, target="all_linear", init="zero", seed=0)
    name, wrapper = next(iter(wrappers.items()))
    u = torch.randn(wrapper.out_features, 3)
    v = torch.randn(3, wrapper.in_features)
    delta = 0.05 * (u @ v)
    error = wrapper.set_delta(delta)
    assert error < 1e-5
    assert torch.allclose(wrapper.delta(), delta, atol=1e-6)
    # Applying through the helper is equivalent.
    errors = set_lora_deltas(model, {name: delta})
    assert errors[name] < 1e-5


def test_gaussian_init_scale_controls_delta_norm():
    torch.manual_seed(5)
    model = TinyTransformer()
    wrappers = inject_lora(model, rank=2, target="all_linear", init="zero", seed=0)
    wrapper = next(iter(wrappers.values()))
    wrapper.reset_parameters("gaussian", gaussian_scale=0.1, generator=torch.Generator().manual_seed(0))
    small = wrapper.delta_norm()
    wrapper.reset_parameters("gaussian", gaussian_scale=0.2, generator=torch.Generator().manual_seed(0))
    large = wrapper.delta_norm()
    assert large > small > 0.0
    weight_norm = float(torch.linalg.matrix_norm(wrapper.base.weight, ord="fro"))
    assert abs(small / weight_norm - 0.1) < 1e-4
    assert abs(large / weight_norm - 0.2) < 1e-4


def test_zero_lora_clears_gaussian_init():
    torch.manual_seed(6)
    model = TinyTransformer()
    _wrappers = inject_lora(model, rank=2, target="all_linear", init="gaussian", seed=0)
    assert initial_delta_norms(model)["__total__"] > 0
    zero_lora(model)
    assert initial_delta_norms(model)["__total__"] == 0.0


def test_remove_lora_restores_the_original_model():
    torch.manual_seed(7)
    model = TinyTransformer()
    tokens = torch.randint(0, 12, (3, 7))
    before = model(tokens).detach().clone()
    params_before = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=2, target="all_linear", init="gaussian", seed=0)
    remove_lora(model)
    assert sum(p.numel() for p in model.parameters()) == params_before
    assert torch.allclose(model(tokens), before, atol=0.0)
    assert not lora_wrappers(model)


def test_names_targeting_and_describe():
    torch.manual_seed(8)
    model = TinyTransformer()
    names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)][:2]
    wrappers = inject_lora(model, rank=1, target="names", names=names, seed=0)
    assert set(wrappers) == set(names)
    description = describe_lora(model)
    assert description["n_wrappers"] == 2
    assert description["n_lora_parameters"] == count_lora_parameters(model)
    assert description["rank"] == [1]


def test_inject_lora_rejects_bad_targets():
    model = TinyTransformer()
    try:
        inject_lora(model, rank=1, target="names", names=None)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected a ValueError")
    try:
        inject_lora(model, rank=1, target="unknown")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected a ValueError")
