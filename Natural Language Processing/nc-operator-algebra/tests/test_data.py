"""Tests for tasks, padding, balance and the exact commutative ceiling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ncalg.data.base import Vocab
from ncalg.data.order import (
    OrderTaskConfig,
    PermutationOrderTask,
    WeylOrderTask,
    build_order_task,
    exact_multiset_ceiling,
)

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def s3_task():
    cfg = OrderTaskConfig(
        n_train_per_class=4, n_val_per_class=2, n_iid=100, n_ood=100, seed=0, include_ceiling=False
    )
    return build_order_task(cfg)


def test_vocab_roundtrip():
    v = Vocab(["a", "b"])
    assert v.pad_id == 0
    assert v.encode(["a", "b"]) == [1, 2]
    assert v.decode([0, 1, 2]) == ["<pad>", "a", "b"]


def test_splits_are_consistent(s3_task):
    for name in ("train", "val", "iid", "ood"):
        split = s3_task[name]
        assert split.input_ids.shape == split.attention_mask.shape
        assert len(split) == split.labels.shape[0] == len(split)
        lengths = split.attention_mask.sum(-1)
        for row in range(min(20, len(split))):
            n = int(lengths[row])
            assert (split.input_ids[row, n:] == 0).all()
            assert (split.attention_mask[row, n:] == 0).all()
        assert int(split.labels.min()) >= 0


def test_train_is_balanced(s3_task):
    counts = s3_task["train"].labels.bincount()
    assert counts.min().item() == counts.max().item()


def test_ood_lengths_are_longer(s3_task):
    train_max = int(s3_task["train"].lengths.max())
    ood_max = int(s3_task["ood"].lengths.max())
    assert ood_max > train_max


def test_permutation_ceiling_is_exact_and_falls():
    # length 2: 1/6 of multisets are singletons (deterministic), the rest split 1/2
    table = PermutationOrderTask(OrderTaskConfig()).mul_table
    ceiling = exact_multiset_ceiling([2, 3, 12, 16], 6, 6, list(range(6)), table)
    assert ceiling[2] == pytest.approx(0.75, abs=1e-6)
    assert ceiling[3] < ceiling[2]
    assert ceiling[12] < ceiling[3]
    # asymptotically exactly 1/3: the multiset determines the sign, the rest is uniform
    assert ceiling[16] == pytest.approx(1 / 3, abs=0.01)


def test_permutation_labels_match_algebra():
    cfg = OrderTaskConfig(n_train_per_class=2, n_val_per_class=1, n_iid=50, n_ood=50, seed=1)
    task = PermutationOrderTask(cfg)
    split = task.sample(20, [2, 3], np.random.default_rng(0))
    alg = task.algebra
    for row in range(20):
        n = int(split.attention_mask[row].sum())
        prod = alg.identity()
        for t in range(n):
            prod = alg.mul(prod, alg.basis()[int(split.input_ids[row, t]) - 1])
        assert int(split.labels[row]) == int(prod.argmax())


def test_weyl_labels_match_matrix_products():
    cfg = OrderTaskConfig(
        kind="weyl", weyl_q=3, n_train_per_class=2, n_val_per_class=1, n_iid=50, n_ood=50, seed=0
    )
    task = WeylOrderTask(cfg)
    split = task.sample(15, [2, 3], np.random.default_rng(2))
    alg = task.algebra
    q = cfg.weyl_q
    token_mats = [task.token_elements[i] for i in range(task.n_tokens)]
    for row in range(15):
        n = int(split.attention_mask[row].sum())
        P = alg.identity()
        for t in range(n):
            P = alg.mul(P, token_mats[int(split.input_ids[row, t]) - 1])
        z = torch.complex(P.reshape(2, q, q)[0], P.reshape(2, q, q)[1])
        # find the monomial and phase matching P
        best_phase = None
        for mat in alg.monomial_table()[0]:
            mz = torch.complex(mat.reshape(2, q, q)[0], mat.reshape(2, q, q)[1])
            lam = (z * mz.conj()).sum() / (mz * mz.conj()).sum()
            if abs(abs(lam) - 1) < 1e-3:
                best_phase = round(float(torch.angle(lam)) / (2 * np.pi / q)) % q
                break
        assert best_phase is not None
        assert best_phase == int(split.labels[row])


def test_commutative_ceiling_is_bounded_by_chance_plus_one():
    """For the Weyl phase task all labels are uniform given a multiset, up to symmetry."""
    cfg = OrderTaskConfig(
        kind="weyl", weyl_q=3, n_train_per_class=2, n_val_per_class=1, n_iid=10, n_ood=10,
        include_ceiling=True,
    )
    task = WeylOrderTask(cfg).build()
    for value in task["ceiling"].values():
        assert 1 / 3 <= value <= 1.0
