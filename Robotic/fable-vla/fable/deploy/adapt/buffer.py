"""Labelled ring buffer for on-robot continual adaptation.

The adaptation worker learns from a *bounded, expiring* window of labelled
action-head samples.  This module is that window.

Privacy / retention model
-------------------------
A sample is **features and action targets only** -- ``h`` (the action head's input
feature vector) and ``y`` (the flattened action chunk).  No images, no raw
observations, no robot state, no human identifiers are retained.  The feature
vector is already the policy's internal representation for the action head; the
action target is the commanded action.  Retention is bounded twice:

* by **capacity** -- at most ``capacity`` samples; adding past that overwrites the
  oldest (a ring buffer, so memory is preallocated and never grows), and
* by **TTL** -- :meth:`LabeledBuffer.prune` drops samples whose ``timestamp_ns`` is
  older than ``ttl_s`` against the caller's monotonic clock.  The TTL is a
  deployment/privacy decision (900 s by default); set it from the deployment
  config and do not raise it without a data-retention review.

Memory model
------------
The arrays are preallocated at construction; :meth:`nbytes` is constant::

    features   capacity * dim        float32
    targets    capacity * target_dim float32
    tasks      capacity              int64
    timestamps capacity              int64
    episodes   capacity              int64

At the deployment defaults ``capacity = 4096``, ``dim = 4096``, ``target_dim = 56``
that is 64 MiB + 0.9 MiB + 96 KiB, i.e. **~65 MiB**, allocated once.  (The
``edge_8gb`` profile leaves room for this; a smaller ``capacity`` linearly reduces
it.)  Returns from :meth:`sample` / :meth:`take` are fresh copies, so callers can
never mutate the buffer's storage.

Thread safety
-------------
Every read and every mutation takes one internal :class:`threading.Lock`.  The
UI/telemetry thread may call :meth:`stats`, :meth:`per_task`, :meth:`tasks` or
:meth:`nbytes` while the adaptation thread adds and samples; neither blocks for
longer than one insertion or one bounded batch copy.  The random generator is
owned by the buffer (seeded from ``seed``), so sampling is deterministic per
buffer and never touches numpy's global RNG.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = ["LabeledSample", "LabeledBuffer"]


@dataclass(frozen=True)
class LabeledSample:
    """One labelled action-head sample; the buffer's element type.

    ``features`` is ``h`` of shape ``(d,)`` float32 and ``targets`` is the flattened
    action target ``y`` of shape ``(m,)`` float32.  Frozen to make accidental
    mutation a programming error; the arrays themselves are copied in
    ``__post_init__`` and :meth:`LabeledBuffer` always returns copies, so the
    buffer's storage is never aliased.  See the module docstring for the privacy
    model (features and action targets only).
    """

    features: np.ndarray   # (d,) float32
    targets: np.ndarray    # (m,) float32
    task_index: int
    timestamp_ns: int
    episode: int = 0

    def __post_init__(self) -> None:
        feats = np.array(self.features, dtype=np.float32, copy=True).reshape(-1)
        targets = np.array(self.targets, dtype=np.float32, copy=True).reshape(-1)
        object.__setattr__(self, "features", feats)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "task_index", int(self.task_index))
        object.__setattr__(self, "timestamp_ns", int(self.timestamp_ns))
        object.__setattr__(self, "episode", int(self.episode))

    def __repr__(self) -> str:
        return (
            f"LabeledSample(dim={self.features.size}, target_dim={self.targets.size}, "
            f"task_index={self.task_index}, timestamp_ns={self.timestamp_ns}, "
            f"episode={self.episode})"
        )


class LabeledBuffer:
    """Bounded, expiring FIFO ring buffer of labelled action-head samples.

    Semantics
    ---------
    * ``capacity`` samples, preallocated; adding past capacity overwrites the oldest
      sample (FIFO ring).
    * :meth:`take` drains oldest-first -- the calibration stream for the conformal
      correction, so order matters.
    * :meth:`sample` returns a random **without replacement** within a batch; if
      fewer than ``batch_size`` samples exist it returns the short batch (never
      fewer than requested unless the buffer cannot fill it, and ``None`` iff the
      buffer is empty).
    * :meth:`prune` is explicit: the buffer does not consult a clock.  The caller
      passes ``now_ns`` (monotonic nanoseconds, the same clock as ``timestamp_ns``);
      samples with ``now_ns - timestamp_ns > ttl_s`` are dropped.
    * ``add`` does not prune: capacity and TTL are independent bounds, and the
      worker controls when retention is enforced (e.g. once per update cycle).

    All mutating and reading operations are guarded by one lock; see the module
    docstring for the memory and privacy model.
    """

    def __init__(
        self,
        dim: int,
        target_dim: int,
        capacity: int = 4096,
        ttl_s: float = 900.0,
        seed: int = 0,
    ) -> None:
        self.dim = int(dim)
        self.target_dim = int(target_dim)
        self.capacity = int(capacity)
        self.ttl_s = float(ttl_s)
        self.seed = int(seed)
        if self.dim <= 0 or self.target_dim <= 0:
            raise ValueError(f"dim and target_dim must be positive, got {dim}, {target_dim}")
        if self.capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if not np.isfinite(self.ttl_s) or self.ttl_s < 0.0:
            raise ValueError(f"ttl_s must be finite and >= 0, got {ttl_s}")
        self._ttl_ns = int(round(self.ttl_s * 1e9))
        self._features = np.zeros((self.capacity, self.dim), dtype=np.float32)
        self._targets = np.zeros((self.capacity, self.target_dim), dtype=np.float32)
        self._tasks = np.full(self.capacity, -1, dtype=np.int64)
        self._timestamps = np.zeros(self.capacity, dtype=np.int64)
        self._episodes = np.zeros(self.capacity, dtype=np.int64)
        self._start = 0   # physical index of the oldest valid sample
        self._count = 0   # number of valid samples in [0, capacity]
        self._rng = np.random.default_rng(self.seed)
        self._lock = threading.Lock()
        # telemetry counters (monotone; never reset by take/prune)
        self._total_added = 0
        self._total_overwritten = 0
        self._total_pruned = 0
        self._total_taken = 0

    # -- internal helpers (call only while holding self._lock) --------------------
    def _physical(self, index: int) -> int:
        """Physical slot of logical (FIFO) position ``index``."""
        return (self._start + int(index)) % self.capacity

    def _indices(self) -> np.ndarray:
        """Physical slot indices of the valid window, oldest first."""
        return (self._start + np.arange(self._count)) % self.capacity

    def _as_row(self, value, width: int, name: str) -> np.ndarray:
        arr = np.asarray(value)
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
        if arr.ndim == 2 and arr.shape == (1, width):
            arr = arr.reshape(width)
        if arr.ndim != 1 or arr.shape[0] != width:
            raise ValueError(f"{name} must have shape ({width},), got {arr.shape}")
        arr = np.asarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains a non-finite value")
        return arr

    def _append_locked(
        self, features: np.ndarray, targets: np.ndarray, task_index: int, timestamp_ns: int, episode: int
    ) -> None:
        if self._count == self.capacity:
            write = self._start
            self._start = (self._start + 1) % self.capacity
            self._total_overwritten += 1
        else:
            write = (self._start + self._count) % self.capacity
            self._count += 1
        self._features[write] = features
        self._targets[write] = targets
        self._tasks[write] = int(task_index)
        self._timestamps[write] = int(timestamp_ns)
        self._episodes[write] = int(episode)
        self._total_added += 1

    def _compact_locked(self, keep: np.ndarray) -> int:
        """Keep ``keep`` (boolean over the FIFO window, oldest first); return removed count.

        Surviving rows stay in FIFO order, rotated so that the oldest survivor is at
        ``self._start`` (the ring window is preserved, never re-anchored to slot 0 --
        re-anchoring would clobber not-yet-read sources when the window wraps).
        """
        removed = int(self._count - int(np.count_nonzero(keep)))
        if removed == 0:
            return 0
        sources = self._indices()[keep]
        for new_index, source in enumerate(sources):
            destination = (self._start + new_index) % self.capacity
            if destination == source:
                continue
            self._features[destination] = self._features[source]
            self._targets[destination] = self._targets[source]
            self._tasks[destination] = self._tasks[source]
            self._timestamps[destination] = self._timestamps[source]
            self._episodes[destination] = self._episodes[source]
        self._count = int(sources.shape[0])
        return removed

    # -- insertion -----------------------------------------------------------------
    def add(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        task_index: int,
        timestamp_ns: int,
        episode: int = 0,
    ) -> None:
        """Append one labelled sample (overwriting the oldest when full)."""
        feats = self._as_row(features, self.dim, "features")
        targs = self._as_row(targets, self.target_dim, "targets")
        with self._lock:
            self._append_locked(feats, targs, int(task_index), int(timestamp_ns), int(episode))

    def add_sample(self, sample: LabeledSample) -> None:
        """Append a :class:`LabeledSample` (convenience for callers that build one)."""
        if not isinstance(sample, LabeledSample):
            raise TypeError(f"expected LabeledSample, got {type(sample).__name__}")
        with self._lock:
            self._as_row(sample.features, self.dim, "sample.features")
            self._as_row(sample.targets, self.target_dim, "sample.targets")
            self._append_locked(
                np.asarray(sample.features, dtype=np.float32),
                np.asarray(sample.targets, dtype=np.float32),
                int(sample.task_index),
                int(sample.timestamp_ns),
                int(sample.episode),
            )

    def add_batch(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        task_index: int,
        timestamp_ns: int,
        episode: int = 0,
    ) -> int:
        """Append ``n`` aligned samples (oldest evicted first when capacity is hit).

        Parameters
        ----------
        features:
            ``(n, dim)`` (a single ``(dim,)`` sample is accepted as ``n = 1``).
        targets:
            ``(n, target_dim)``.
        task_index, episode:
            Applied to every sample in the batch.
        timestamp_ns:
            Monotonic timestamp applied to the whole batch, or a length-``n`` array
            (per-sample timestamps for delayed labels).

        Returns
        -------
        int
            The number of samples appended (``0`` for an empty batch).
        """
        X = np.asarray(features)
        Y = np.asarray(targets)
        if X.dtype.kind not in "fiu" or Y.dtype.kind not in "fiu":
            raise ValueError(f"features and targets must be numeric, got {X.dtype}, {Y.dtype}")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != self.dim:
            raise ValueError(f"features must be (n, {self.dim}), got {X.shape}")
        if Y.ndim == 1:
            Y = Y.reshape(1, -1)
        if Y.ndim != 2 or Y.shape[1] != self.target_dim:
            raise ValueError(f"targets must be (n, {self.target_dim}), got {Y.shape}")
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"features and targets disagree on batch size: {X.shape[0]} vs {Y.shape[0]}"
            )
        n = int(X.shape[0])
        if n == 0:
            return 0
        if not np.all(np.isfinite(X)):
            raise ValueError("features contain a non-finite value")
        if not np.all(np.isfinite(Y)):
            raise ValueError("targets contain a non-finite value")
        stamps = np.asarray(timestamp_ns)
        if stamps.ndim == 0:
            stamps = np.full(n, int(stamps), dtype=np.int64)
        else:
            stamps = stamps.reshape(-1)
            if stamps.shape[0] != n:
                raise ValueError(
                    f"timestamp_ns must be a scalar or length-{n}, got {stamps.shape[0]}"
                )
            stamps = stamps.astype(np.int64)
        feats = np.asarray(X, dtype=np.float32)
        targs = np.asarray(Y, dtype=np.float32)
        with self._lock:
            for i in range(n):
                self._append_locked(
                    feats[i], targs[i], int(task_index), int(stamps[i]), int(episode)
                )
        return n

    # -- sampling / draining -------------------------------------------------------
    def sample(self, batch_size: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Random sample **without replacement within the batch**.

        Returns ``(features (k, d), targets (k, m))`` with ``k = min(batch_size, n)``,
        or ``None`` iff the buffer is empty.  A short batch (``k < batch_size``) is
        returned when fewer samples exist; callers must therefore use ``len(out[0])``
        as the true batch size.
        """
        k = int(batch_size)
        if k < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}")
        with self._lock:
            if self._count == 0 or k == 0:
                return None
            take = min(k, self._count)
            chosen = self._rng.choice(self._count, size=take, replace=False)
            slots = (self._start + chosen) % self.capacity
            return (
                self._features[slots].copy(),
                self._targets[slots].copy(),
            )

    def sample_task(
        self, task_index: int, batch_size: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Random sample restricted to one task (measure a registered task's live loss).

        Random without replacement within the batch, ``None`` iff that task has no
        live samples.  The worker must never mix tasks when measuring a task-specific
        forgetting delta, which is why this restriction lives in the buffer rather
        than in a caller-side filter.
        """
        k = int(batch_size)
        if k < 0:
            raise ValueError(f"batch_size must be >= 0, got {batch_size}")
        with self._lock:
            if self._count == 0 or k == 0:
                return None
            positions = np.flatnonzero(self._tasks[self._indices()] == int(task_index))
            if positions.size == 0:
                return None
            take = min(k, int(positions.size))
            chosen = self._rng.choice(int(positions.size), size=take, replace=False)
            slots = self._indices()[positions[chosen]]
            return (
                self._features[slots].copy(),
                self._targets[slots].copy(),
            )

    def take(self, n: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Drain the ``n`` **oldest** samples: ``(features, targets, task_ids)``.

        Used by the conformal-calibration stream, which must see labels in arrival
        order.  Returns ``None`` iff the buffer is empty; otherwise the first
        ``min(n, len(buffer))`` samples are removed, with ``task_ids`` of shape
        ``(k,)`` (int64).
        """
        k = int(n)
        if k < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        with self._lock:
            if self._count == 0 or k == 0:
                return None
            take = min(k, self._count)
            slots = self._indices()[:take]
            out = (
                self._features[slots].copy(),
                self._targets[slots].copy(),
                self._tasks[slots].copy(),
            )
            self._start = (self._start + take) % self.capacity
            self._count -= take
            self._total_taken += take
            return out

    # -- retention -----------------------------------------------------------------
    def prune(self, now_ns: int) -> int:
        """Drop samples older than ``ttl_s`` relative to ``now_ns``; return the count.

        ``now_ns`` must be monotonic nanoseconds on the same clock as the samples'
        ``timestamp_ns``.  Samples with a future timestamp are kept (clock skew is
        not a reason to delete data the worker just produced).
        """
        now = int(now_ns)
        with self._lock:
            if self._count == 0:
                return 0
            timestamps = self._timestamps[self._indices()]
            expired = (now - timestamps) > self._ttl_ns
            k = int(np.count_nonzero(expired))
            if k == 0:
                return 0
            if k <= self._count and bool(np.all(expired[:k])) and not bool(np.any(expired[k:])):
                # Common case: monotone timestamps, expired samples form a prefix.
                self._start = (self._start + k) % self.capacity
                self._count -= k
            else:
                self._compact_locked(~expired)
            self._total_pruned += k
            return k

    def clear_task(self, task_index: int) -> int:
        """Remove every live sample of ``task_index``; return the number removed."""
        with self._lock:
            if self._count == 0:
                return 0
            keep = self._tasks[self._indices()] != int(task_index)
            return self._compact_locked(keep)

    def clear(self) -> None:
        """Drop all samples (capacity/TTL configuration is preserved)."""
        with self._lock:
            self._count = 0
            self._start = 0

    # -- inspection ----------------------------------------------------------------
    def __len__(self) -> int:
        return self._count

    @property
    def n(self) -> int:
        """Number of live samples."""
        with self._lock:
            return self._count

    def at(self, index: int) -> LabeledSample:
        """Return the ``index``-th sample in FIFO order (0 = oldest) as a LabeledSample."""
        with self._lock:
            if self._count == 0:
                raise IndexError("buffer is empty")
            if index < 0:
                index += self._count
            if not 0 <= index < self._count:
                raise IndexError(f"index {index} out of range for {self._count} samples")
            slot = self._physical(index)
            return LabeledSample(
                features=self._features[slot],
                targets=self._targets[slot],
                task_index=int(self._tasks[slot]),
                timestamp_ns=int(self._timestamps[slot]),
                episode=int(self._episodes[slot]),
            )

    def per_task(self) -> Dict[int, int]:
        """Live sample count per task index (``{task_index: count}``)."""
        with self._lock:
            return self._per_task_locked()

    def _per_task_locked(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        if self._count == 0:
            return counts
        tasks, values = np.unique(self._tasks[self._indices()], return_counts=True)
        for task, count in zip(tasks.tolist(), values.tolist()):
            counts[int(task)] = int(count)
        return counts

    def tasks(self) -> List[int]:
        """Sorted task indices currently present (counts via :meth:`per_task`)."""
        with self._lock:
            return sorted(self._per_task_locked())

    def nbytes(self) -> int:
        """Bytes allocated by the preallocated ring arrays (constant)."""
        return int(
            self._features.nbytes
            + self._targets.nbytes
            + self._tasks.nbytes
            + self._timestamps.nbytes
            + self._episodes.nbytes
        )

    def stats(self) -> Dict[str, object]:
        """Cheap thread-safe telemetry snapshot for the UI / logging thread."""
        with self._lock:
            per_task = self._per_task_locked()
            if self._count:
                timestamps = self._timestamps[self._indices()]
                oldest = int(timestamps.min())
                newest = int(timestamps.max())
                span_s = (newest - oldest) / 1e9
            else:
                oldest = newest = None
                span_s = None
            return {
                "n": int(self._count),
                "capacity": int(self.capacity),
                "fill_frac": float(self._count / self.capacity),
                "dim": int(self.dim),
                "target_dim": int(self.target_dim),
                "ttl_s": float(self.ttl_s),
                "nbytes": self.nbytes(),
                "per_task": per_task,
                "oldest_ns": oldest,
                "newest_ns": newest,
                "span_s": span_s,
                "total_added": int(self._total_added),
                "total_overwritten": int(self._total_overwritten),
                "total_pruned": int(self._total_pruned),
                "total_taken": int(self._total_taken),
            }

    def __repr__(self) -> str:
        return (
            f"LabeledBuffer(dim={self.dim}, target_dim={self.target_dim}, "
            f"capacity={self.capacity}, n={self._count}, ttl_s={self.ttl_s})"
        )
