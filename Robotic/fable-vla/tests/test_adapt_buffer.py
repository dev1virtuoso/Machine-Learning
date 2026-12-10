"""Tests for the labelled ring buffer (fable.deploy.adapt.buffer).

Covers FIFO order, overwrite-on-full, TTL pruning, per-task bookkeeping, sampling
without replacement, the conformal ``take`` drain, validation, copy isolation and
concurrent add/stats access.
"""

from __future__ import annotations

import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fable.deploy.adapt.buffer import LabeledBuffer, LabeledSample

DIM = 4
TARGET_DIM = 2


def _sample(i: int, *, task: int = 0, timestamp_ns: int = 0, episode: int = 0):
    """Deterministic sample whose features/targets encode ``i`` and its task."""
    features = np.full(DIM, float(i), dtype=np.float32)
    targets = np.array([float(i), float(task)], dtype=np.float32)
    return features, targets, dict(task_index=task, timestamp_ns=timestamp_ns, episode=episode)


def _add(buf: LabeledBuffer, i: int, **kwargs) -> None:
    features, targets, meta = _sample(i, **kwargs)
    buf.add(features, targets, **meta)


def _first_features(out) -> list[int]:
    return [int(round(float(row[0]))) for row in out[0]]


# --------------------------------------------------------------------------------------
# Construction / validation
# --------------------------------------------------------------------------------------
def test_constructor_and_nbytes():
    buf = LabeledBuffer(dim=8, target_dim=3, capacity=64, ttl_s=12.5, seed=1)
    assert buf.dim == 8 and buf.target_dim == 3
    assert buf.capacity == 64 and buf.ttl_s == 12.5
    assert len(buf) == 0 and buf.n == 0
    expected = 64 * 8 * 4 + 64 * 3 * 4 + 64 * 8 * 3  # features+targets float32, 3 int64 arrays
    assert buf.nbytes() == expected  # constant, preallocated
    assert buf.tasks() == [] and buf.per_task() == {}
    assert buf.sample(4) is None
    assert buf.take(4) is None
    assert buf.prune(10**18) == 0
    assert buf.clear_task(0) == 0
    assert buf.stats()["n"] == 0

    for kwargs in (
        dict(dim=0, target_dim=1),
        dict(dim=1, target_dim=0),
        dict(dim=1, target_dim=1, capacity=0),
        dict(dim=1, target_dim=1, ttl_s=-1.0),
        dict(dim=1, target_dim=1, ttl_s=float("nan")),
    ):
        with pytest.raises(ValueError):
            LabeledBuffer(**kwargs)


def test_add_validation():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8)
    with pytest.raises(ValueError):
        buf.add(np.zeros(DIM + 1, dtype=np.float32), np.zeros(TARGET_DIM), task_index=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        buf.add(np.zeros(DIM, dtype=np.float32), np.zeros(TARGET_DIM + 1), task_index=0, timestamp_ns=0)
    bad = np.zeros(DIM, dtype=np.float32)
    bad[1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        buf.add(bad, np.zeros(TARGET_DIM, dtype=np.float32), task_index=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        buf.add_batch(np.zeros((3, DIM - 1)), np.zeros((3, TARGET_DIM)), task_index=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        buf.add_batch(np.zeros((3, DIM)), np.zeros((3, TARGET_DIM - 1)), task_index=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        buf.add_batch(np.zeros((3, DIM)), np.zeros((2, TARGET_DIM)), task_index=0, timestamp_ns=0)
    with pytest.raises(ValueError):
        buf.add_batch(np.zeros((2, DIM)), np.zeros((2, TARGET_DIM)), task_index=0, timestamp_ns=[1, 2, 3])
    with pytest.raises(ValueError):
        buf.sample(-1)
    with pytest.raises(ValueError):
        buf.take(-1)
    assert buf.n == 0


# --------------------------------------------------------------------------------------
# FIFO semantics
# --------------------------------------------------------------------------------------
def test_take_is_fifo_and_drains():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=16)
    for i in range(10):
        _add(buf, i, timestamp_ns=i)
    assert buf.n == 10

    features, targets, task_ids = buf.take(3)
    assert _first_features((features, targets)) == [0, 1, 2]
    assert task_ids.shape == (3,)
    assert all(int(t) == 0 for t in task_ids)
    assert targets[1, 0] == pytest.approx(1.0)
    assert buf.n == 7

    out = buf.take(100)  # short drain: returns what exists
    assert out is not None
    assert _first_features((out[0], out[1])) == [3, 4, 5, 6, 7, 8, 9]
    assert buf.n == 0
    assert buf.take(1) is None  # None iff empty


def test_ring_overwrites_oldest_when_full():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=4)
    for i in range(6):
        _add(buf, i, timestamp_ns=i)
    assert buf.n == 4
    out = buf.take(10)
    assert _first_features((out[0], out[1])) == [2, 3, 4, 5]
    stats = buf.stats()
    assert stats["total_added"] == 6
    assert stats["total_overwritten"] == 2


def test_batch_add_preserves_fifo_order_and_per_sample_timestamps():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8)
    features = np.arange(6, dtype=np.float32)[:, None] * np.ones((1, DIM), dtype=np.float32)
    targets = np.arange(6, dtype=np.float32)[:, None] * np.ones((1, TARGET_DIM), dtype=np.float32)
    added = buf.add_batch(
        features, targets, task_index=2, timestamp_ns=np.arange(6, dtype=np.int64) * 10, episode=4
    )
    assert added == 6 and buf.n == 6
    assert buf.per_task() == {2: 6}
    assert buf.tasks() == [2]
    assert buf.at(0).task_index == 2 and buf.at(0).episode == 4
    assert buf.at(5).timestamp_ns == 50
    assert _first_features(buf.take(2)) == [0, 1]
    # Empty batch is a no-op.
    assert buf.add_batch(np.zeros((0, DIM)), np.zeros((0, TARGET_DIM)), task_index=0, timestamp_ns=0) == 0


# --------------------------------------------------------------------------------------
# TTL pruning
# --------------------------------------------------------------------------------------
def test_prune_drops_expired_prefix_and_reports_count():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=16, ttl_s=1.0)
    for i in range(6):
        _add(buf, i, timestamp_ns=i * 10**9)  # 0s .. 5s
    removed = buf.prune(now_ns=int(3.5e9))
    assert removed == 3  # ts 0, 1, 2 are older than 1.0 s; ts 3 is 0.5 s old
    assert buf.n == 3
    assert _first_features(buf.take(5)) == [3, 4, 5]
    assert buf.prune(int(100e9)) == 0  # already empty


def test_prune_keeps_future_timestamps_and_handles_gaps():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=16, ttl_s=5.0)
    _add(buf, 0, timestamp_ns=0)          # age 6 s at now=6e9 -> expired
    _add(buf, 1, timestamp_ns=10 * 10**9)  # future timestamp -> kept
    _add(buf, 2, timestamp_ns=2 * 10**9)   # age 4 s -> kept
    removed = buf.prune(int(6e9))
    assert removed == 1
    # Future clock skew must not delete data the worker just produced.
    assert _first_features(buf.take(5)) == [1, 2]

    # Expired sample in the middle (non-monotone timestamps) -> compaction path,
    # FIFO order of survivors preserved.
    buf2 = LabeledBuffer(DIM, TARGET_DIM, capacity=16, ttl_s=5.0)
    _add(buf2, 10, timestamp_ns=10**9)
    _add(buf2, 11, timestamp_ns=0)
    _add(buf2, 12, timestamp_ns=12 * 10**9)
    assert buf2.prune(int(6e9)) == 1
    assert _first_features(buf2.take(5)) == [10, 12]


def test_prune_after_wrap():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=4, ttl_s=2.0)
    for i in range(6):
        _add(buf, i, timestamp_ns=i * 10**9)  # slots wrapped: holds 2..5
    assert buf.n == 4
    assert buf.prune(int(5.5e9)) == 2  # ts 2 (age 3.5 s) and 3 (2.5 s) expired
    assert _first_features(buf.take(5)) == [4, 5]


def test_zero_ttl_expires_everything_but_now():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8, ttl_s=0.0)
    for i in range(3):
        _add(buf, i, timestamp_ns=100)
    assert buf.prune(now_ns=100) == 0  # age == 0 is not older than the TTL
    assert buf.n == 3
    assert buf.prune(now_ns=101) == 3  # one nanosecond of age expires all of them
    assert buf.n == 0


# --------------------------------------------------------------------------------------
# Task bookkeeping
# --------------------------------------------------------------------------------------
def test_per_task_and_clear_task():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8)
    _add(buf, 0, task=0)
    _add(buf, 1, task=1)
    _add(buf, 2, task=0)
    _add(buf, 3, task=2)
    assert buf.per_task() == {0: 2, 1: 1, 2: 1}
    assert buf.tasks() == [0, 1, 2]
    removed = buf.clear_task(0)
    assert removed == 2
    assert buf.per_task() == {1: 1, 2: 1}
    assert _first_features(buf.take(8)) == [1, 3]
    assert buf.clear_task(5) == 0


def test_clear_task_after_wrap_keeps_order():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=6)
    for i, task in enumerate([0, 1, 0, 1, 0, 1]):
        _add(buf, i, task=task)
    buf.take(2)  # window now starts at slot 2
    assert buf.clear_task(0) == 2  # removes logical positions 0 (i=2) and 2 (i=4)
    out = buf.take(8)
    assert _first_features((out[0], out[1])) == [3, 5]
    assert list(int(t) for t in out[2]) == [1, 1]


def test_clear():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8)
    for i in range(5):
        _add(buf, i)
    buf.clear()
    assert buf.n == 0 and buf.take(1) is None
    _add(buf, 9)
    assert _first_features(buf.take(1)) == [9]


# --------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------
def test_sample_without_replacement_and_short_batches():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=16, seed=0)
    for i in range(5):
        _add(buf, i)
    features, targets = buf.sample(3)
    assert features.shape == (3, DIM) and targets.shape == (3, TARGET_DIM)
    assert len({int(round(float(row[0]))) for row in features}) == 3  # no duplicates in batch
    # Requesting more than available returns the short batch instead of failing.
    features, targets = buf.sample(50)
    assert features.shape == (5, DIM)
    assert buf.n == 5  # sampling never removes


def test_sample_is_deterministic_per_seed():
    a = LabeledBuffer(DIM, TARGET_DIM, capacity=16, seed=42)
    b = LabeledBuffer(DIM, TARGET_DIM, capacity=16, seed=42)
    for i in range(8):
        _add(a, i)
        _add(b, i)
    for _ in range(3):
        fa, _ = a.sample(4)
        fb, _ = b.sample(4)
        assert np.array_equal(fa, fb)


def test_sample_task_is_restricted_and_returns_none_without_task():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=16, seed=3)
    for i in range(4):
        _add(buf, i, task=0)
    for i in range(4, 7):
        _add(buf, i, task=1)
    features, targets = buf.sample_task(task_index=1, batch_size=2)
    assert features.shape == (2, DIM)
    assert set(int(round(float(row[0]))) for row in features).issubset({4, 5, 6})
    assert buf.sample_task(task_index=9, batch_size=2) is None
    assert buf.sample_task(task_index=0, batch_size=100)[0].shape == (4, DIM)


def test_returns_are_copies():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8)
    _add(buf, 1)
    features, targets = buf.sample(1)
    features[0, :] = -1.0
    targets[0, :] = -1.0
    taken = buf.take(1)
    assert _first_features((taken[0], taken[1])) == [1]
    # And mutating the caller's input after add does not change the buffer.
    source = np.zeros(DIM, dtype=np.float32)
    buf.add(source, np.zeros(TARGET_DIM, dtype=np.float32), task_index=0, timestamp_ns=0)
    source[:] = 7.0
    assert np.all(buf.at(0).features == 0.0)  # the stored copy, not the caller's array


# --------------------------------------------------------------------------------------
# LabeledSample
# --------------------------------------------------------------------------------------
def test_labeled_sample_is_frozen_and_copied():
    features = np.arange(DIM, dtype=np.float32)
    targets = np.arange(TARGET_DIM, dtype=np.float32)
    sample = LabeledSample(
        features=features, targets=targets, task_index=2, timestamp_ns=99, episode=1
    )
    features[:] = -1.0
    assert np.all(sample.features == np.arange(DIM, dtype=np.float32))
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.task_index = 3  # type: ignore[misc]

    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=4)
    buf.add_sample(sample)
    assert buf.n == 1
    restored = buf.at(0)
    assert isinstance(restored, LabeledSample)
    assert np.array_equal(restored.features, np.arange(DIM, dtype=np.float32))
    assert restored.task_index == 2 and restored.timestamp_ns == 99 and restored.episode == 1
    assert buf.at(-1).timestamp_ns == 99
    with pytest.raises(IndexError):
        buf.at(5)


# --------------------------------------------------------------------------------------
# Stats + concurrency
# --------------------------------------------------------------------------------------
def test_stats_snapshot():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=8, ttl_s=3.0, seed=0)
    for i in range(3):
        _add(buf, i, task=i, timestamp_ns=i * 10**9)
    stats = buf.stats()
    assert stats["n"] == 3 and stats["capacity"] == 8
    assert stats["fill_frac"] == pytest.approx(3 / 8)
    assert stats["oldest_ns"] == 0 and stats["newest_ns"] == 2 * 10**9
    assert stats["span_s"] == pytest.approx(2.0)
    assert stats["per_task"] == {0: 1, 1: 1, 2: 1}
    assert stats["ttl_s"] == 3.0 and stats["nbytes"] == buf.nbytes()
    assert stats["total_added"] == 3


def test_concurrent_add_and_stats():
    n_writers, per_writer = 4, 100
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=n_writers * per_writer + 16, seed=0)
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer(worker: int) -> None:
        try:
            for i in range(per_writer):
                _add(buf, worker * per_writer + i, task=worker, timestamp_ns=i)
        except BaseException as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    def observer() -> None:
        try:
            while not stop.is_set():
                stats = buf.stats()
                assert stats["n"] == sum(stats["per_task"].values())
                assert 0 <= stats["n"] <= stats["capacity"]
        except BaseException as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=n_writers + 1) as pool:
        watcher = pool.submit(observer)
        futures = [pool.submit(writer, w) for w in range(n_writers)]
        for future in futures:
            future.result()
        stop.set()
        watcher.result()

    assert not errors, errors
    assert buf.n == n_writers * per_writer
    assert sum(buf.per_task().values()) == buf.n
    live = buf.n
    drained = buf.take(live)
    assert drained is not None and drained[2].shape == (live,)


def test_sampled_or_taken_rows_are_consistent_pairs():
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=10)
    for i in range(10):
        _add(buf, i, task=i, timestamp_ns=i)
    features, targets = buf.sample(10)
    # features[i] and targets[i] must come from the same stored sample.
    assert np.array_equal(features[:, 0], targets[:, 0])
    out = buf.take(10)
    assert np.array_equal(out[0][:, 0], out[1][:, 0])
    assert np.array_equal(out[2], np.arange(10))


# --------------------------------------------------------------------------------------
# Differential test: ring operations versus a plain list model
# --------------------------------------------------------------------------------------
def test_differential_against_list_model():
    """Random add/prune/clear/take sequence must match a naive list-of-samples model."""
    rng = np.random.default_rng(0)
    capacity = 6
    ttl_s = 2.0
    ttl_ns = int(ttl_s * 1e9)
    buf = LabeledBuffer(DIM, TARGET_DIM, capacity=capacity, ttl_s=ttl_s, seed=1)
    model: list[tuple[int, int, int]] = []  # (feature_id, task, timestamp), oldest first

    def check() -> None:
        rows = [buf.at(i) for i in range(buf.n)]
        assert [int(round(float(row.features[0]))) for row in rows] == [m[0] for m in model]
        assert [row.task_index for row in rows] == [m[1] for m in model]
        assert [row.timestamp_ns for row in rows] == [m[2] for m in model]
        assert buf.per_task() == {
            task: sum(1 for m in model if m[1] == task) for task in {m[1] for m in model}
        }

    for step in range(250):
        op = int(rng.integers(0, 4))
        if op < 2:  # add (exercises overwrite once full)
            feature_id = step
            task = int(rng.integers(0, 3))
            timestamp = int(rng.integers(0, 10)) * 10**9
            _add(buf, feature_id, task=task, timestamp_ns=timestamp)
            model.append((feature_id, task, timestamp))
            if len(model) > capacity:
                model.pop(0)
        elif op == 2:  # prune
            now = int(rng.integers(0, 15)) * 10**9
            expected = [m for m in model if now - m[2] <= ttl_ns]
            assert buf.prune(now) == len(model) - len(expected)
            model = expected
        elif rng.random() < 0.5:  # clear_task
            task = int(rng.integers(0, 3))
            expected = [m for m in model if m[1] != task]
            assert buf.clear_task(task) == len(model) - len(expected)
            model = expected
        else:  # FIFO drain
            k = int(rng.integers(0, 4))
            drained = buf.take(k)
            take = min(k, len(model))
            if take == 0:
                assert drained is None
            else:
                assert drained is not None
                assert _first_features((drained[0], drained[1])) == [m[0] for m in model[:take]]
                assert [int(t) for t in drained[2]] == [m[1] for m in model[:take]]
                model = model[take:]
        check()
