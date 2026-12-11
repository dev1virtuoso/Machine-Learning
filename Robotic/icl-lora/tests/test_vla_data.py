"""Tests for the rendered 2-D VLA data suite.

Covers determinism, shapes/ranges, tokenisation, split/domain construction and
persistence.  All tests use tiny configurations so they run in a couple of
seconds on CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.vla.data import (
    BOS_ID,
    EOS_ID,
    FAMILIES,
    HELD_OUT_COMPOSITIONS,
    PAD_ID,
    TRAIN_COMPOSITIONS,
    ChunkDataset,
    Tokenizer,
    VLADataConfig,
    VLADataset,
    build_or_load_dataset,
    generate_dataset,
    instruction_for,
    sample_episode_indices,
)


def tiny_cfg(**overrides) -> VLADataConfig:
    base = dict(
        n_train=48,
        n_meta_val=20,
        n_heldout=36,
        n_heldout_demo=12,
        image_size=32,
        seed=5,
    )
    base.update(overrides)
    return VLADataConfig(**base)


@pytest.fixture(scope="module")
def dataset() -> VLADataset:
    return generate_dataset(tiny_cfg())


def test_generation_is_deterministic():
    cfg = tiny_cfg(seed=3)
    first = generate_dataset(cfg)
    second = generate_dataset(cfg)
    assert np.array_equal(first.obs, second.obs)
    assert np.array_equal(first.tokens, second.tokens)
    assert np.array_equal(first.actions, second.actions)
    assert np.array_equal(first.ee_traj, second.ee_traj)
    assert list(first.instructions) == list(second.instructions)


def test_shapes_dtypes_and_ranges(dataset: VLADataset):
    n = dataset.n_episodes
    horizon = dataset.horizon
    assert dataset.obs.shape == (n, horizon, 32, 32, 3)
    assert dataset.obs.dtype == np.uint8
    assert dataset.tokens.shape == (n, 16)
    assert dataset.tokens.dtype == np.int64
    assert dataset.actions.shape == (n, horizon, 3)
    assert dataset.actions.dtype == np.float32
    assert dataset.ee_traj.shape == (n, horizon + 1, 2)
    assert dataset.target.shape == (n, 2)
    assert np.all(dataset.actions >= -1.0) and np.all(dataset.actions <= 1.0)
    assert np.all(dataset.tokens >= 0) and np.all(dataset.tokens < 20)
    # The rendered images are not constant (the scene really is visible).
    per_frame_std = dataset.obs.astype(np.float32).std(axis=(1, 2, 3, 4))
    assert np.all(per_frame_std > 1.0)


def test_tokenizer_roundtrip_and_padding():
    tokenizer = Tokenizer(max_len=16)
    text = "put the red cube on the blue pad"
    ids = tokenizer.encode(text)
    assert len(ids) == 16
    n_words = len(text.split())
    assert ids[0] == BOS_ID and ids[n_words + 1] == EOS_ID
    assert np.all(ids[n_words + 2 :] == PAD_ID)
    assert tokenizer.decode(ids) == text
    assert tokenizer.vocab_size == 20


def test_tokenizer_rejects_unknown_words():
    tokenizer = Tokenizer(max_len=16)
    with pytest.raises(ValueError):
        tokenizer.encode("teleport the red cube to mars")


def test_instructions_follow_the_three_templates(dataset: VLADataset):
    seen = set()
    for instruction in dataset.instructions:
        words = instruction.split()
        if words[0] == "put":
            assert words[3] == "cube" and words[-1] == "pad"
            seen.add("put")
        elif words[0] == "push":
            assert words[3] == "cylinder" and words[-1] in ("left", "right")
            seen.add("push")
        elif words[0] == "move":
            assert words[3] == "peg" and words[-1] == "slot"
            seen.add("move")
        else:  # pragma: no cover - defensive
            raise AssertionError(f"unexpected instruction {instruction!r}")
    assert seen == set(FAMILIES)


def test_heldout_compositions_are_unseen_in_training():
    for family in FAMILIES:
        for combo in HELD_OUT_COMPOSITIONS[family]:
            assert combo not in TRAIN_COMPOSITIONS[family]
        assert TRAIN_COMPOSITIONS[family], "training split must contain compositions"


def test_splits_and_domains(dataset: VLADataset):
    assert len(dataset.indices("train")) == 48
    assert len(dataset.indices("meta_val")) == 20
    assert len(dataset.indices("heldout")) == 36
    assert set(np.unique(dataset.domain[dataset.indices("train")])) == {0}
    assert set(np.unique(dataset.domain[dataset.indices("meta_val")])) == {0}
    assert set(np.unique(dataset.domain[dataset.indices("heldout")])) == {1}
    demo_pool = dataset.demo_pool_indices()
    test_pool = dataset.test_indices()
    assert len(demo_pool) == 12 and len(test_pool) == 24
    assert not set(demo_pool.tolist()) & set(test_pool.tolist())
    assert set(demo_pool.tolist()) | set(test_pool.tolist()) == set(
        dataset.indices("heldout").tolist()
    )


def test_visual_domain_shift_is_visible(dataset: VLADataset):
    train_frame = dataset.obs[dataset.indices("train")[0], 0].astype(np.float32)
    heldout_frame = dataset.obs[dataset.indices("heldout")[0], 0].astype(np.float32)
    assert heldout_frame.mean() < train_frame.mean() - 30.0


def test_chunk_dataset_shapes(dataset: VLADataset):
    chunks = ChunkDataset(dataset, "train")
    expected = len(dataset.indices("train")) * (dataset.horizon - int(dataset.meta["chunk"]) + 1)
    assert len(chunks) == expected
    item = chunks[0]
    assert item["obs"].shape == (32, 32, 3)
    assert item["tokens"].shape == (16,)
    assert item["action"].shape == (int(dataset.meta["chunk"]), 3)
    assert item["ee"].shape == (2,) and item["target"].shape == (2,)


def test_save_load_roundtrip(tmp_path, dataset: VLADataset):
    path = tmp_path / "dataset.npz"
    dataset.save(path)
    loaded = VLADataset.load(path)
    assert np.array_equal(loaded.obs, dataset.obs)
    assert np.array_equal(loaded.tokens, dataset.tokens)
    assert np.array_equal(loaded.actions, dataset.actions)
    assert list(loaded.instructions) == list(dataset.instructions)
    assert loaded.meta["config"] == dataset.meta["config"]
    assert loaded.summary()["splits"] == dataset.summary()["splits"]


def test_build_or_load_uses_cache(tmp_path):
    cfg = tiny_cfg(seed=9)
    path = tmp_path / "cached.npz"
    first = build_or_load_dataset(path, cfg)
    second = build_or_load_dataset(path, cfg)
    assert np.array_equal(first.obs, second.obs)
    # A changed config must invalidate the cache instead of reusing stale data.
    changed = build_or_load_dataset(path, tiny_cfg(seed=10))
    assert changed.meta["seed"] == 10


def test_sample_episode_indices_is_deterministic():
    pool = np.arange(20)
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    a = sample_episode_indices(pool, 8, rng_a)
    b = sample_episode_indices(pool, 8, rng_b)
    assert np.array_equal(a, b)
    assert len(np.unique(a)) == 8
    assert len(sample_episode_indices(pool, 0, rng_a)) == 0


def test_expert_success_rates_are_high(dataset: VLADataset):
    rates = dataset.meta["expert_success_rate"]
    for split in ("train", "meta_val", "heldout"):
        assert rates[split] > 0.9


def test_instruction_for_is_canonical():
    assert instruction_for("put", "red", "blue") == "put the red cube on the blue pad"
    assert instruction_for("push", "green", "left") == "push the green cylinder left"
    assert instruction_for("move", "yellow", "right") == "move the yellow peg to the right slot"
    with pytest.raises(ValueError):
        instruction_for("teleport", "red", "blue")
