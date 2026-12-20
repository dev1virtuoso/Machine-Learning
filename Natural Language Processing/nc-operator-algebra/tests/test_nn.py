"""Tests for composition, readout, models and the commutative ablation."""

from __future__ import annotations

import pytest
import torch

from ncalg.algebras import GroupAlgebraS3, MatrixAlgebra, WeylAlgebra
from ncalg.nn.compose import (
    CommutativeComposer,
    OrderedComposer,
    build_composer,
    commutator_magnitude,
)
from ncalg.nn.models import ModelConfig, OperatorClassifier, build_model, count_parameters
from ncalg.nn.operators import TokenOperatorEncoder

torch.set_num_threads(2)


def _random_ops(alg, batch=3, time=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    ops = torch.randn(batch, time, alg.dim, generator=g)
    mask = torch.ones(batch, time, dtype=torch.long)
    mask[0, -2:] = 0
    return ops, mask


@pytest.mark.parametrize("alg", [MatrixAlgebra(3), GroupAlgebraS3(), WeylAlgebra(q=3)], ids=lambda a: a.name)
def test_ordered_product_matches_manual_multiplication(alg):
    ops, mask = _random_ops(alg)
    composer = OrderedComposer(alg)
    out = composer(ops, mask)
    manual = alg.identity((ops.shape[0],))
    for t in range(ops.shape[1]):
        step = torch.where(mask[:, t].bool().unsqueeze(-1), ops[:, t], alg.identity())
        manual = alg.mul(manual, step)
    assert torch.allclose(out, manual, atol=1e-5)


def test_masking_padding_is_neutral():
    alg = MatrixAlgebra(3)
    ops, mask = _random_ops(alg)
    composer = OrderedComposer(alg)
    padded = composer(ops, mask)
    # zero out padded operator rows: result must not change
    ops2 = ops.clone()
    ops2[mask.bool() == False] = 123.0  # noqa: E712
    padded2 = composer(ops2, mask)
    assert torch.allclose(padded, padded2, atol=1e-5)


def test_reversal_changes_ordered_but_not_commutative():
    alg = MatrixAlgebra(3)
    ops, mask = _random_ops(alg)
    ordered = OrderedComposer(alg)
    fwd = ordered(ops, mask)
    rev = ordered(ops.flip(1), mask.flip(1))
    assert not torch.allclose(fwd, rev, atol=1e-3)

    comm = CommutativeComposer(alg, mode="sum")
    fwd_c = comm(ops, mask)
    rev_c = comm(ops.flip(1), mask.flip(1))
    assert torch.allclose(fwd_c, rev_c, atol=1e-5)


def test_commutator_magnitude_is_zero_for_commutative_composition():
    alg = MatrixAlgebra(2)
    ops, mask = _random_ops(alg)
    mag = commutator_magnitude(alg, ops, mask)
    assert (mag > 0).all()
    # a single token and its reverse are identical
    single, single_mask = ops[:, :1], mask[:, :1]
    assert torch.allclose(commutator_magnitude(alg, single, single_mask), torch.zeros(ops.shape[0]), atol=1e-6)


def test_composer_registry():
    alg = MatrixAlgebra(2)
    assert isinstance(build_composer(alg, "ordered"), OrderedComposer)
    assert isinstance(build_composer(alg, "sum"), CommutativeComposer)
    with pytest.raises(ValueError):
        build_composer(alg, "nope")


def test_operator_classifier_forward_and_gradients():
    cfg = ModelConfig(kind="operator", algebra="matrix:3", compose="ordered", hidden=16, num_classes=6)
    model = OperatorClassifier(vocab_size=7, num_classes=6, cfg=cfg)
    ids = torch.randint(1, 7, (4, 6))
    mask = torch.ones_like(ids)
    logits = model(ids, mask)
    assert logits.shape == (4, 6)
    loss = logits.sum()
    loss.backward()
    assert model.encoder.embedding.weight.grad is not None
    assert torch.isfinite(model.encoder.embedding.weight.grad).all()
    assert count_parameters(model) > 0


def test_fixed_generator_encoder_uses_algebra_elements():
    alg = GroupAlgebraS3()
    # build a valid generator table: pad identity + six group elements
    gens = torch.cat([alg.identity().unsqueeze(0), alg.basis()[:6]])
    enc = TokenOperatorEncoder(7, alg, mode="fixed", fixed_elements=gens)
    ids = torch.tensor([[1, 2, 3]])
    ops = enc(ids)
    assert ops.shape == (1, 3, 6)
    # the second token is the third group element (index 2) exactly
    assert torch.allclose(ops[0, 1], alg.basis()[1])


def test_sum_and_ordered_share_parameters():
    """The matched ablation must have identical parameter counts."""
    sum_cfg = ModelConfig(kind="operator", algebra="matrix:3", compose="sum", hidden=16)
    ord_cfg = ModelConfig(kind="operator", algebra="matrix:3", compose="ordered", hidden=16)
    m_sum = build_model(sum_cfg, 7)
    m_ord = build_model(ord_cfg, 7)
    assert count_parameters(m_sum) == count_parameters(m_ord)


def test_transformer_and_gru_shapes():
    for kind in ("transformer", "gru", "bag"):
        cfg = ModelConfig(kind=kind, hidden=16, layers=1, heads=2, num_classes=3)
        model = build_model(cfg, 9)
        ids = torch.randint(1, 9, (2, 5))
        mask = torch.ones_like(ids)
        assert model(ids, mask).shape == (2, 3), kind
