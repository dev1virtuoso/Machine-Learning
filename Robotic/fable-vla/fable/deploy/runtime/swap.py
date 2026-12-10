"""Adapter hot-swap: one immutable adapter version visible to the control path.

Timing contract
---------------
The control path only ever *reads* the current adapter: ``latest()`` takes the bank
lock once and returns an already-immutable :class:`~fable.deploy.api.AdapterVersion`.
The adaptation worker *publishes* new versions from a background thread.  The two
paths meet only through :class:`AdapterBank`.

What this module guarantees
---------------------------
* **Atomic publish.** A new adapter is appended to an immutable tuple under the lock
  and the tuple is swapped in one assignment.  A reader either sees the old tuple or
  the new one, never a partially built adapter.  ``AdapterVersion`` is itself frozen
  and its weight arrays are never mutated after construction (``__post_init__`` copies
  them to contiguous float32), so a reader that holds a version can use it forever.
* **Monotonic versions.** ``publish`` rejects a version whose ``version`` is not
  strictly greater than the current latest.  Version numbers are the audit trail;
  going backwards silently would make the certificate log lie.
* **Content deduplication.** Publishing content identical to the *current* adapter is
  rejected: the state did not change, so there is no update to admit.  ``rollback`` is
  the one operation allowed to repeat content — it republishes the target's state at a
  **new** version number, with ``meta`` recording the rollback, and its fingerprint
  (content hash) is therefore *identical to the target's*.  Equality of adapters is
  content-based, not version-based.
* **Pinning.** ``with bank.pinned() as adapter:`` pins the current version so eviction
  skips it; a caller holding a snapshot across a chunk boundary is not surprised by
  the bank dropping it from history.
* **Thread safety.** All state lives behind one ``threading.RLock``; publish, latest,
  get, history, rollback, pinning and stats may be called from any thread.  The lock is
  held only for tuple/dict bookkeeping — never while a listener callback runs, so a
  slow listener cannot block the control path.  Listener exceptions are swallowed and
  counted: an observer must never be able to break admission.
* **Bounded memory.** At most ``capacity`` versions are retained (plus any pinned
  version), so a long deployment cannot grow without bound.  ``nbytes`` reports the
  resident adapter payload.

What this module does NOT guarantee
-----------------------------------
* Events are *not* exactly-once: ``publish`` returns ``False`` on rejection and the
  stats counters are incremented under the lock, but a listener sees the version only
  after it is published.  A listener crash loses that notification, not the adapter.
* Eviction is best-effort under pinning: if every retained version is pinned, the bank
  temporarily exceeds ``capacity`` rather than dropping a pinned version.  A caller
  that leaks pins (never exits ``pinned()``) can therefore pin memory.
* No cross-process synchronisation.  The bank is a single-process object; the
  adaptation worker must run in the same process as the control loop.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from ..api import AdapterVersion

__all__ = ["AdapterBank", "SwapStats"]


def _noop() -> None:
    """Release callback for the empty-bank case."""



@dataclass
class SwapStats:
    """Counters for one bank.  Read with :meth:`AdapterBank.stats` (a copy)."""

    publishes: int = 0
    rejected: int = 0
    swaps_served: int = 0
    listener_errors: int = 0
    last_swap_ns: int = 0


class AdapterBank:
    """Versioned, immutable, thread-safe store of adapter snapshots.

    Parameters
    ----------
    capacity:
        Maximum number of adapter versions retained in history (default 8).  At least
        2 is required so that rollback has a target after a publish.
    clock:
        Optional clock used for ``last_swap_ns`` and rollback timestamps.  Defaults to
        ``time.monotonic_ns``; inject a fake clock in tests.
    """

    def __init__(self, capacity: int = 8, clock=None) -> None:
        if capacity < 2:
            raise ValueError("capacity must be >= 2 (rollback needs history)")
        self.capacity = int(capacity)
        self._clock = clock
        self._lock = threading.RLock()
        self._versions: Tuple[AdapterVersion, ...] = ()
        self._pins: Dict[int, int] = {}
        self._listeners: List[Callable[[AdapterVersion], None]] = []
        self._stats = SwapStats()

    # -- helpers ---------------------------------------------------------------------
    def _now_ns(self) -> int:
        if self._clock is not None:
            return int(self._clock.now_ns())
        return int(time.monotonic_ns())

    def _find(self, version: int) -> Optional[AdapterVersion]:
        for adapter in reversed(self._versions):
            if adapter.version == int(version):
                return adapter
        return None

    def _append_locked(self, adapter: AdapterVersion) -> None:
        """Append + evict under the (held) lock; never evicts pinned or latest."""
        versions = list(self._versions)
        versions.append(adapter)
        while len(versions) > self.capacity:
            victim_index = None
            # Never evict the just-published adapter (last entry) or a pinned one.
            for index, candidate in enumerate(versions[:-1]):
                if self._pins.get(candidate.version, 0) > 0:
                    continue
                victim_index = index
                break
            if victim_index is None:
                break  # everything before the latest is pinned: keep the extra version
            versions.pop(victim_index)
        self._versions = tuple(versions)
        self._stats.last_swap_ns = self._now_ns()

    def _notify_locked(self, adapter: AdapterVersion) -> List[Callable[[AdapterVersion], None]]:
        return list(self._listeners)

    # -- publish ---------------------------------------------------------------------
    def publish(self, adapter: AdapterVersion) -> bool:
        """Publish a new adapter version; returns ``False`` if rejected.

        Rejection rules (documented contract):

        1. ``adapter.version`` must be strictly greater than the current latest
           version (monotonicity — the audit trail must not go backwards).
        2. The adapter's fingerprint must differ from the current latest's
           fingerprint (no redundant content re-publication).

        A successfully published adapter is visible to ``latest()`` immediately and
        listeners are notified after the lock is released.
        """
        if not isinstance(adapter, AdapterVersion):
            raise TypeError(f"publish expects AdapterVersion, got {type(adapter).__name__}")
        with self._lock:
            latest = self._versions[-1] if self._versions else None
            if latest is not None:
                if int(adapter.version) <= int(latest.version):
                    self._stats.rejected += 1
                    return False
                if adapter.fingerprint == latest.fingerprint:
                    self._stats.rejected += 1
                    return False
            self._append_locked(adapter)
            self._stats.publishes += 1
            listeners = self._notify_locked(adapter)
        self._fire(listeners, adapter)
        return True

    def _publish_unchecked(self, adapter: AdapterVersion) -> AdapterVersion:
        """Internal publish used by rollback: keeps unique version, permits content."""
        with self._lock:
            latest = self._versions[-1] if self._versions else None
            if latest is not None and int(adapter.version) <= int(latest.version):
                raise RuntimeError(
                    f"internal publish version {adapter.version} is not above latest {latest.version}"
                )
            self._append_locked(adapter)
            self._stats.publishes += 1
            listeners = self._notify_locked(adapter)
        self._fire(listeners, adapter)
        return adapter

    def _fire(self, listeners: List[Callable[[AdapterVersion], None]], adapter: AdapterVersion) -> None:
        for callback in listeners:
            try:
                callback(adapter)
            except Exception:  # pragma: no cover - observer must not break admission
                with self._lock:
                    self._stats.listener_errors += 1

    # -- read path -------------------------------------------------------------------
    def latest(self) -> Optional[AdapterVersion]:
        """Current adapter, or ``None`` when nothing has been published yet.

        One lock acquisition; returns an immutable object that stays valid forever.
        """
        with self._lock:
            return self._versions[-1] if self._versions else None

    def get(self, version: int) -> Optional[AdapterVersion]:
        """Adapter with ``version`` if still in history, else ``None``."""
        with self._lock:
            return self._find(version)

    def history(self) -> List[AdapterVersion]:
        """Retained versions, newest first (a fresh list; safe to mutate)."""
        with self._lock:
            return list(reversed(self._versions))

    def versions(self) -> List[int]:
        with self._lock:
            return [adapter.version for adapter in reversed(self._versions)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._versions)

    # -- rollback --------------------------------------------------------------------
    def rollback(self, version: int) -> AdapterVersion:
        """Republish the content of ``version`` as a new adapter version.

        The returned adapter has a fresh version number (latest + 1), the *state* and
        *fingerprint* of the target, ``parent_version == target.version`` and
        ``meta["rollback"] == True``.  Raises ``KeyError`` if the target has been
        evicted from history.
        """
        with self._lock:
            target = self._find(version)
            if target is None:
                raise KeyError(f"adapter version {version} is not in the bank history")
            latest_version = int(self._versions[-1].version) if self._versions else int(target.version)
            next_version = latest_version + 1
            now = self._now_ns()
            meta = dict(target.meta)
            meta.update(
                {
                    "rollback": True,
                    "rollback_of": int(target.version),
                    "rollback_at_ns": now,
                }
            )
            rolled = AdapterVersion(
                version=next_version,
                task_index=int(target.task_index),
                created_ns=now,
                state=target.state,  # immutable arrays: sharing is safe and intentional
                certificate_id=target.certificate_id,
                parent_version=int(target.version),
                fingerprint=target.fingerprint,  # content equality is the contract
                meta=meta,
            )
        return self._publish_unchecked(rolled)

    # -- pinning ---------------------------------------------------------------------
    def acquire_pinned(
        self, *, served_if_newer_than: Optional[int] = None
    ) -> Tuple[Optional[AdapterVersion], Callable[[], None]]:
        """Return ``(adapter, release)`` with the latest version pinned, in ONE lock.

        This is the control-loop primitive: a servo-tick boundary check must not pay
        two lock acquisitions (``latest()`` then ``pinned()`` then ``note_served()``).
        The returned adapter is an immutable snapshot; ``release()`` may be called from
        any thread and is idempotent.  When the bank is empty ``(None, noop)`` is
        returned.

        ``served_if_newer_than`` lets the control path report "I adopted a different
        version" in the same critical section, so ``SwapStats.swaps_served`` stays
        accurate without a second lock acquisition.
        """
        with self._lock:
            snapshot = self._versions[-1] if self._versions else None
            if snapshot is None:
                return None, _noop
            version = snapshot.version
            self._pins[version] = self._pins.get(version, 0) + 1
            if served_if_newer_than is not None and int(version) != int(served_if_newer_than):
                self._stats.swaps_served += 1
        released = False

        def _release() -> None:
            nonlocal released
            if released:
                return
            released = True
            with self._lock:
                remaining = self._pins.get(version, 0) - 1
                if remaining <= 0:
                    self._pins.pop(version, None)
                else:
                    self._pins[version] = remaining

        return snapshot, _release

    @contextmanager
    def pinned(self) -> Iterator[Optional[AdapterVersion]]:
        """Yield the current adapter while preventing its eviction from history.

        Yields ``None`` when the bank is empty (nothing to pin).  Pins are reference
        counted, so nested ``pinned()`` blocks are safe.
        """
        snapshot, release = self.acquire_pinned()
        try:
            yield snapshot
        finally:
            release()

    def pin_count(self) -> int:
        """Number of live pins (diagnostics: a leaked pin is a capacity leak)."""
        with self._lock:
            return sum(self._pins.values())

    # -- listeners -------------------------------------------------------------------
    def register_listener(self, callback: Callable[[AdapterVersion], None]) -> None:
        """Register a listener called (outside the lock) after every publish."""
        if not callable(callback):
            raise TypeError("listener must be callable")
        with self._lock:
            self._listeners.append(callback)

    def unregister_listener(self, callback: Callable[[AdapterVersion], None]) -> bool:
        with self._lock:
            try:
                self._listeners.remove(callback)
            except ValueError:
                return False
            return True

    # -- telemetry -------------------------------------------------------------------
    def stats(self) -> SwapStats:
        """Snapshot of the counters (a copy; mutating it does not affect the bank)."""
        with self._lock:
            return replace(self._stats)

    def note_served(self) -> int:
        """Record that the control path picked up a new adapter; returns swap count."""
        with self._lock:
            self._stats.swaps_served += 1
            return self._stats.swaps_served

    def nbytes(self) -> int:
        """Resident adapter payload in bytes (all retained versions)."""
        with self._lock:
            return int(sum(adapter.nbytes() for adapter in self._versions))

    def clear(self) -> None:
        """Drop history and reset counters (test/teardown helper; not thread-safe with
        concurrent publishes by design — the caller must quiesce adaptation first)."""
        with self._lock:
            self._versions = ()
            self._pins.clear()
            self._stats = SwapStats()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        with self._lock:
            versions = [a.version for a in reversed(self._versions)]
        return f"AdapterBank(capacity={self.capacity}, versions={versions})"
