"""Clocks, drift-free periodic scheduling and deadline accounting.

Timing contract
---------------
Everything in the control path is expressed in **monotonic nanoseconds** (``int``).
``time.monotonic_ns`` is the only clock source used for scheduling: it cannot jump
backwards, so a deadline scheduled in its domain never moves relative to the past.
Wall-clock time (``time.time``) is deliberately absent — it is not used for control
and must never be used for deadline arithmetic.

What this module guarantees
---------------------------
* :class:`PeriodicTimer` schedules on **absolute deadlines** (``deadline_k = start +
  k * period``) and never adds ``period`` to "now".  Measured lateness therefore does
  not accumulate: a burst of late ticks does not shift every future deadline.  When a
  tick is late by more than one whole period the timer realigns forward and accounts
  the skipped periods as missed deadlines instead of spinning through a catch-up burst.
* :class:`FakeClock` is a deterministic stand-in: ``sleep_until`` advances virtual time
  instantly and records the requested deadline.  Tests can therefore simulate hours of
  control without waiting.
* :class:`MonotonicClock` uses hybrid sleeping: a coarse ``time.sleep`` for the bulk of
  the wait, then a busy-spin for the last ``SPIN_NS`` (~200 µs).  Plain ``time.sleep``
  on a general-purpose OS can overshoot by milliseconds; spinning the tail removes most
  of that at the cost of one pinned CPU for the final microseconds.
* :class:`DeadlineTracker` records per-tick lateness and exposes p50/p95/p99/max plus
  missed / consecutive-miss counters, with a bounded memory footprint.

What this module does NOT guarantee
-----------------------------------
Python cannot guarantee hard real-time behaviour.  The GIL, the allocator, the OS
scheduler and page faults can all delay a tick by milliseconds regardless of this
module.  The timer above is *soft* real-time with explicit deadline accounting: it
tells you, honestly, how late every tick was.  For tighter bounds run the process
with the ``realtime`` CPU scheduling hints (``cfg.runtime.nice`` / ``cpu_affinity``),
isolate a CPU, and use a ``PREEMPT_RT`` kernel.  ``PeriodicTimer`` also does not raise
on a missed deadline; it records it.  The control loop decides what a miss means.

The classes here are safe to share between a control thread and a telemetry thread
only for *reading*; mutating methods are not internally locked (the control thread is
the single writer by construction).
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, List, Optional, Protocol, runtime_checkable

__all__ = [
    "NS_PER_S",
    "NS_PER_MS",
    "SPIN_NS",
    "Clock",
    "MonotonicClock",
    "FakeClock",
    "PeriodicTimer",
    "DeadlineTracker",
    "percentile",
]

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
#: Busy-spin window at the tail of a hybrid sleep.  ~200 µs is below the typical
#: timer slack of a non-RT Linux/macOS scheduler but negligible as wasted CPU.
SPIN_NS = 200_000


@runtime_checkable
class Clock(Protocol):
    """Time source used by the control path.

    Implementations are injected so that tests can substitute
    :class:`FakeClock` and so that a hardware clock (e.g. a PTP-synchronised NIC
    clock) can replace the host monotonic clock without touching the loop.
    """

    def now_ns(self) -> int:
        """Current monotonic time in nanoseconds."""
        ...

    def sleep_until(self, ns: int) -> None:
        """Block until ``now_ns() >= ns``.  Must return immediately if already past."""
        ...


class MonotonicClock:
    """Host monotonic clock with hybrid coarse-sleep / final-spin waiting."""

    name = "monotonic"

    def __init__(self, spin_ns: int = SPIN_NS) -> None:
        if spin_ns < 0:
            raise ValueError("spin_ns must be >= 0")
        self.spin_ns = int(spin_ns)

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_until(self, ns: int) -> None:
        """Wait until ``ns`` using ``time.sleep`` for the bulk and a spin for the tail."""
        spin = self.spin_ns
        while True:
            remaining = int(ns) - time.monotonic_ns()
            if remaining <= 0:
                return
            if remaining > spin:
                # Leave a margin of `spin` nanoseconds for the final busy-wait.
                time.sleep((remaining - spin) / NS_PER_S)
            else:
                # Final approach: spin.  `time.sleep(0)` would yield the GIL and can
                # overshoot by scheduler quantum, so it is intentionally avoided here.
                while time.monotonic_ns() < int(ns):
                    pass
                return

    def sleep(self, dt_ns: int) -> None:
        """Sleep for ``dt_ns`` nanoseconds from now."""
        self.sleep_until(self.now_ns() + int(dt_ns))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MonotonicClock(spin_ns={self.spin_ns})"


class FakeClock:
    """Deterministic virtual clock for tests and simulation.

    ``sleep_until`` never blocks: it advances virtual time to the requested deadline
    (if that deadline is in the future) and appends the deadline to
    :attr:`requested_deadlines`.  ``advance`` moves the clock by an explicit amount,
    which is how tests inject lateness.

    Attributes
    ----------
    requested_deadlines:
        Every deadline passed to ``sleep_until`` that was in the future, in order.
    sleep_calls:
        Total number of ``sleep_until`` calls (future *and* already-past).
    slept_ns:
        Total virtual time slept inside ``sleep_until``.
    """

    name = "fake"

    def __init__(self, now_ns: int = 0) -> None:
        self._now = int(now_ns)
        self.requested_deadlines: List[int] = []
        self.sleep_calls: int = 0
        self.slept_ns: int = 0

    def now_ns(self) -> int:
        return self._now

    def set(self, ns: int) -> int:
        """Jump virtual time to ``ns`` (no monotonicity enforcement: tests may rewind)."""
        self._now = int(ns)
        return self._now

    def advance(self, dt_ns: int) -> int:
        """Advance virtual time by ``dt_ns`` (negative values move backwards)."""
        self._now += int(dt_ns)
        return self._now

    def sleep_until(self, ns: int) -> None:
        self.sleep_calls += 1
        ns = int(ns)
        if ns > self._now:
            self.requested_deadlines.append(ns)
            self.slept_ns += ns - self._now
            self._now = ns

    def sleep(self, dt_ns: int) -> None:
        self.sleep_until(self._now + int(dt_ns))

    def reset(self, now_ns: int = 0) -> None:
        """Reset virtual time and every counter (convenience for test setup)."""
        self._now = int(now_ns)
        self.requested_deadlines.clear()
        self.sleep_calls = 0
        self.slept_ns = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FakeClock(now_ns={self._now})"


def percentile(sorted_values: List[float], q: float) -> float:
    """Percentile of an already-sorted sequence with linear interpolation.

    ``q`` is in ``[0, 100]``.  For ``q=50`` on ``[1..100]`` the result is ``50.5``.
    Empty input yields ``0.0``.  Exposed because both :class:`DeadlineTracker` and
    :mod:`fable.deploy.runtime.latency` need the same definition — a percentile is
    meaningless unless everyone agrees on the interpolation rule.
    """
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    q = min(100.0, max(0.0, float(q)))
    rank = (q / 100.0) * (n - 1)
    lo = int(rank)
    hi = min(n - 1, lo + 1)
    frac = rank - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


class PeriodicTimer:
    """Drift-free absolute-deadline scheduler.

    ``wait()`` sleeps until the next absolute deadline, records how late it woke up
    (``now - deadline``, never negative), then advances the deadline by exactly one
    period.  Because the next deadline is computed from the *previous deadline* and
    not from the wake-up time, a late tick does not shift later ticks.

    Realignment
    -----------
    If a tick is late by a whole period or more, sleeping towards the next deadline
    would immediately return and a catch-up burst would fire several ticks back to
    back.  That is never what a control loop wants (it would command a motion burst).
    Instead the timer snaps forward to ``now + period`` and counts the skipped periods
    in :attr:`missed_periods`.  This is the documented tradeoff: bounded lateness over
    exact phase preservation.

    Attributes
    ----------
    ticks:
        Number of completed waits.
    late_ns:
        Lateness of each wait in nanoseconds.  Bounded to ``history`` entries;
        aggregates (``max_late_ns``, ``sum_late_ns``, ``missed_periods``) are lifetime.
    next_deadline:
        Absolute monotonic timestamp of the next ``wait()``.
    """

    def __init__(
        self,
        period_ns: int,
        clock: Clock,
        *,
        start_ns: Optional[int] = None,
        realign: bool = True,
        history: int = 4096,
    ) -> None:
        period_ns = int(period_ns)
        if period_ns <= 0:
            raise ValueError("period_ns must be positive")
        self.period_ns = period_ns
        self.clock = clock
        self.realign = bool(realign)
        self._next = int(start_ns) if start_ns is not None else int(clock.now_ns())
        self.ticks = 0
        self.missed_periods = 0
        self.max_late_ns = 0
        self.sum_late_ns = 0
        self.late_ns: Deque[int] = deque(maxlen=max(1, int(history)))

    @property
    def next_deadline(self) -> int:
        return self._next

    def wait(self) -> int:
        """Sleep until the next deadline; return the number of completed ticks."""
        target = self._next
        self.clock.sleep_until(target)
        now = int(self.clock.now_ns())
        late = now - target
        if late < 0:
            late = 0
        self.late_ns.append(late)
        self.sum_late_ns += late
        if late > self.max_late_ns:
            self.max_late_ns = late
        self.ticks += 1
        if self.realign and late >= self.period_ns:
            # We are at least one whole period behind: do not burst.  Snap the phase
            # to now and account the periods we chose to skip.
            skipped = late // self.period_ns
            self.missed_periods += int(skipped)
            self._next = now + self.period_ns
        else:
            self._next = target + self.period_ns
        return self.ticks

    def reset(self, start_ns: Optional[int] = None) -> None:
        """Reset tick count, lateness history and the next deadline."""
        self._next = int(start_ns) if start_ns is not None else int(self.clock.now_ns())
        self.ticks = 0
        self.missed_periods = 0
        self.max_late_ns = 0
        self.sum_late_ns = 0
        self.late_ns.clear()

    def stats(self) -> dict:
        """Small telemetry view (n, mean_late_ms, max_late_ms, missed_periods, ticks)."""
        n = len(self.late_ns)
        mean = (self.sum_late_ns / self.ticks) if self.ticks else 0.0
        return {
            "ticks": self.ticks,
            "n": n,
            "mean_late_ms": mean / NS_PER_MS,
            "max_late_ms": self.max_late_ns / NS_PER_MS,
            "missed_periods": self.missed_periods,
            "next_deadline_ns": self._next,
        }


class DeadlineTracker:
    """Per-tick lateness accounting with quantiles and miss streaks.

    A tick is *missed* when its lateness exceeds ``tolerance_ns`` (default 0: any
    positive lateness counts as a miss).  The control loop passes
    ``lateness - tolerance`` so it can only count a tick as missed when it overran a
    meaningful fraction of its period.

    Memory is bounded by ``capacity`` (ring of floats); percentile queries sort a
    snapshot and are meant for telemetry, never for the hot path.
    """

    def __init__(self, capacity: int = 4096, tolerance_ns: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.tolerance_ns = int(tolerance_ns)
        self._buf: List[float] = [0.0] * self.capacity
        self._pos = 0
        self._count = 0
        self.total = 0
        self.missed = 0
        self.consecutive_misses = 0
        self.max_consecutive_misses = 0
        self.max_late_ns = 0
        self.sum_late_ns = 0
        self._miss_streak = 0

    # -- recording -------------------------------------------------------------------
    def record(self, late_ns: int) -> bool:
        """Record one tick's lateness (ns, clamped at 0).  Returns ``True`` if missed."""
        late = int(late_ns)
        if late < 0:
            late = 0
        self._buf[self._pos] = float(late)
        self._pos = (self._pos + 1) % self.capacity
        if self._count < self.capacity:
            self._count += 1
        self.total += 1
        self.sum_late_ns += late
        if late > self.max_late_ns:
            self.max_late_ns = late
        missed = late > self.tolerance_ns
        if missed:
            self.missed += 1
            self._miss_streak += 1
            self.consecutive_misses = self._miss_streak
            if self._miss_streak > self.max_consecutive_misses:
                self.max_consecutive_misses = self._miss_streak
        else:
            self._miss_streak = 0
            self.consecutive_misses = 0
        return missed

    def record_deadline(self, now_ns: int, deadline_ns: int) -> bool:
        """Record lateness relative to an absolute deadline."""
        return self.record(int(now_ns) - int(deadline_ns))

    # -- aggregates ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self._count

    @property
    def miss_rate(self) -> float:
        return (self.missed / self.total) if self.total else 0.0

    def values(self) -> List[float]:
        """Snapshot of the recorded lateness values (ns), oldest first."""
        if self._count < self.capacity:
            return list(self._buf[: self._count])
        return list(self._buf[self._pos:]) + list(self._buf[: self._pos])

    def _quantile(self, q: float) -> float:
        vals = self.values()
        if not vals:
            return 0.0
        vals.sort()
        return percentile(vals, q)

    def p50(self) -> float:
        return self._quantile(50.0)

    def p95(self) -> float:
        return self._quantile(95.0)

    def p99(self) -> float:
        return self._quantile(99.0)

    def max(self) -> float:
        return float(max(self.values())) if self._count else 0.0

    def stats(self) -> dict:
        """Telemetry view.  Lateness values are nanoseconds."""
        return {
            "n": self._count,
            "total": self.total,
            "p50_ns": self.p50(),
            "p95_ns": self.p95(),
            "p99_ns": self.p99(),
            "max_ns": self.max(),
            "mean_ns": (self.sum_late_ns / self.total) if self.total else 0.0,
            "missed": self.missed,
            "miss_rate": self.miss_rate,
            "consecutive_misses": self.consecutive_misses,
            "max_consecutive_misses": self.max_consecutive_misses,
        }

    def reset(self) -> None:
        """Clear every counter and the ring buffer."""
        self._buf = [0.0] * self.capacity
        self._pos = 0
        self._count = 0
        self.total = 0
        self.missed = 0
        self.consecutive_misses = 0
        self.max_consecutive_misses = 0
        self.max_late_ns = 0
        self.sum_late_ns = 0
        self._miss_streak = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"DeadlineTracker(n={self._count}, total={self.total}, missed={self.missed}, "
            f"p99_ns={self.p99():.0f})"
        )
