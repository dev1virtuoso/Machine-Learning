"""Tests for the adapter bank: atomic publish, monotonicity, rollback, pinning, threads."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from fable.deploy.api import AdapterVersion, adapter_fingerprint
from fable.deploy.runtime.clock import FakeClock
from fable.deploy.runtime.swap import AdapterBank


def make_adapter(version: int, value: float | None = None, task_index: int = 0) -> AdapterVersion:
    payload = float(version if value is None else value)
    return AdapterVersion(
        version=int(version),
        task_index=int(task_index),
        created_ns=int(version) * 1_000_000,
        state={"head": np.full((2, 2), payload, dtype=np.float32)},
        certificate_id=f"cert-{version}",
    )


# --------------------------------------------------------------------------------------
# Publish / read
# --------------------------------------------------------------------------------------
def test_publish_monotonic_and_read():
    bank = AdapterBank(capacity=8)
    assert bank.latest() is None
    assert bank.history() == []
    for version in range(1, 6):
        assert bank.publish(make_adapter(version)) is True
    latest = bank.latest()
    assert latest is not None and latest.version == 5
    assert [a.version for a in bank.history()] == [5, 4, 3, 2, 1]  # newest first
    assert bank.get(3).version == 3
    assert bank.get(999) is None
    assert bank.stats().publishes == 5
    assert bank.stats().rejected == 0


def test_publish_rejects_non_monotonic_version():
    bank = AdapterBank()
    assert bank.publish(make_adapter(5)) is True
    assert bank.publish(make_adapter(3)) is False  # backwards version
    assert bank.publish(make_adapter(5)) is False  # equal version
    assert bank.latest().version == 5
    assert bank.stats().rejected == 2


def test_publish_rejects_duplicate_content():
    bank = AdapterBank()
    first = make_adapter(1, value=1.0)
    assert bank.publish(first) is True
    duplicate = make_adapter(2, value=1.0)  # new version, identical content
    assert duplicate.fingerprint == first.fingerprint
    assert bank.publish(duplicate) is False
    assert bank.latest().version == 1
    assert bank.stats().rejected == 1


def test_publish_requires_adapter_type():
    bank = AdapterBank()
    with pytest.raises(TypeError):
        bank.publish(object())


# --------------------------------------------------------------------------------------
# Rollback
# --------------------------------------------------------------------------------------
def test_rollback_publishes_new_version_with_target_content_and_fingerprint():
    bank = AdapterBank()
    target = make_adapter(1, value=1.0)
    bank.publish(target)
    bank.publish(make_adapter(2, value=2.0))

    rolled = bank.rollback(1)
    assert rolled.version == 3  # a new version, not a resurrection of 1
    assert rolled.parent_version == 1
    assert rolled.task_index == target.task_index
    # Content-based equality: the rollback adapter IS the target adapter.
    assert rolled.fingerprint == target.fingerprint
    assert adapter_fingerprint(rolled.state) == target.fingerprint
    assert np.array_equal(rolled.state["head"], target.state["head"])
    assert rolled.meta["rollback"] is True
    assert rolled.meta["rollback_of"] == 1
    assert bank.latest() is rolled
    assert [a.version for a in bank.history()] == [3, 2, 1]


def test_rollback_missing_version_raises():
    bank = AdapterBank(capacity=2)
    for version in (1, 2, 3):
        bank.publish(make_adapter(version))
    assert bank.get(1) is None  # evicted from a 2-slot history
    with pytest.raises(KeyError):
        bank.rollback(1)


# --------------------------------------------------------------------------------------
# Listeners
# --------------------------------------------------------------------------------------
def test_listeners_are_notified_after_publish():
    bank = AdapterBank()
    seen = []
    bank.register_listener(lambda adapter: seen.append(adapter.version))
    for version in (1, 2):
        bank.publish(make_adapter(version))
    assert seen == [1, 2]
    # A broken listener is counted, never allowed to break admission.
    bank.register_listener(lambda adapter: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bank.publish(make_adapter(3)) is True
    assert bank.stats().listener_errors == 1
    assert bank.latest().version == 3


# --------------------------------------------------------------------------------------
# Pinning
# --------------------------------------------------------------------------------------
def test_pinning_prevents_eviction_until_released():
    bank = AdapterBank(capacity=3)
    for version in (1, 2, 3):
        bank.publish(make_adapter(version))
    with bank.pinned() as pinned:
        assert pinned is not None and pinned.version == 3
        assert bank.pin_count() == 1
        for version in (4, 5, 6, 7):
            bank.publish(make_adapter(version))
        # The pinned version survives even though capacity eviction ran repeatedly.
        assert bank.get(3) is not None
        assert bank.latest().version == 7
    assert bank.pin_count() == 0
    bank.publish(make_adapter(8))
    assert bank.get(3) is None  # unpinned: the oldest entry is evicted again


def test_pinned_on_empty_bank_yields_none():
    bank = AdapterBank()
    with bank.pinned() as adapter:
        assert adapter is None
    assert bank.pin_count() == 0


def test_acquire_pinned_returns_snapshot_and_idempotent_release():
    bank = AdapterBank()
    bank.publish(make_adapter(1))
    adapter, release = bank.acquire_pinned()
    assert adapter.version == 1 and bank.pin_count() == 1
    release()
    release()  # idempotent
    assert bank.pin_count() == 0
    empty_adapter, empty_release = AdapterBank().acquire_pinned()
    assert empty_adapter is None
    empty_release()


# --------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------
def test_stats_clock_and_nbytes():
    clock = FakeClock(now_ns=123)
    bank = AdapterBank(clock=clock)
    bank.publish(make_adapter(1))
    assert bank.stats().last_swap_ns == 123
    clock.advance(500)
    bank.publish(make_adapter(2))
    assert bank.stats().last_swap_ns == 623
    expected_bytes = sum(adapter.nbytes() for adapter in bank.history())
    assert expected_bytes > 0
    assert bank.nbytes() == expected_bytes
    bank.note_served()
    bank.note_served()
    snapshot = bank.stats()
    assert snapshot.swaps_served == 2
    # A stats snapshot is a copy: mutating it does not touch the bank.
    snapshot.publishes = 999
    assert bank.stats().publishes == 2


# --------------------------------------------------------------------------------------
# Concurrency: no torn adapter, monotone reads, bounded history
# --------------------------------------------------------------------------------------
def test_concurrent_publish_and_read_never_torn():
    bank = AdapterBank(capacity=32)
    total = 200
    counter_lock = threading.Lock()
    next_version = [0]
    published: list[int] = []
    failures: list[str] = []
    stop = threading.Event()

    def publisher() -> None:
        while not stop.is_set():
            with counter_lock:
                version = next_version[0]
                if version >= total:
                    return
                next_version[0] += 1
            assert bank.publish(make_adapter(version)) is True
            with counter_lock:
                published.append(version)

    def reader() -> None:
        last_version = -1
        while not stop.is_set():
            adapter = bank.latest()
            if adapter is not None:
                value = float(adapter.state["head"].ravel()[0])
                if int(value) != adapter.version:
                    failures.append(f"torn adapter: version={adapter.version} value={value}")
                if adapter_fingerprint(adapter.state) != adapter.fingerprint:
                    failures.append(f"fingerprint mismatch at version={adapter.version}")
                if adapter.version < last_version:
                    failures.append(f"non-monotone read: {adapter.version} < {last_version}")
                last_version = adapter.version
            with bank.pinned() as pinned:
                if pinned is not None and int(pinned.state["head"].ravel()[0]) != pinned.version:
                    failures.append("torn pinned adapter")

    threads = [threading.Thread(target=publisher) for _ in range(2)]
    threads += [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 5.0
    while next_version[0] < total and time.monotonic() < deadline:
        time.sleep(0.001)
    stop.set()
    for thread in threads:
        thread.join(timeout=5.0)

    assert not failures, failures[:5]
    assert sorted(published) == list(range(total))
    assert bank.stats().publishes == total
    assert bank.latest().version == total - 1
    assert len(bank) <= 32  # bounded history even after 200 publishes
