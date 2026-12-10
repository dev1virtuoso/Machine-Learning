"""Latency measurement: ring buffers, stage timers, reports, deadline accounting.

Timing contract
---------------
Every measurement here is **wall-clock nanoseconds** (``time.perf_counter_ns`` inside
:class:`StageTimer`) converted to milliseconds at the boundary.  Latency is measured
*around* the code under test with the smallest possible overhead: one
``perf_counter_ns`` pair per stage, and a preallocated float ring buffer per stage.

What this module guarantees
---------------------------
* :class:`LatencySeries` is a fixed-capacity ring: ``add`` is O(1) and never grows
  memory, so a control loop can record every tick for hours (default 4096 samples
  ≈ 16 KiB per stage).  Percentiles are computed on a sorted snapshot: correct,
  allocation-heavy, and therefore meant for telemetry, **not** the hot path.
* Percentile semantics are stated once and shared: linear interpolation of the
  empirical CDF (``p50([1..100]) == 50.5``).  :func:`fable.deploy.runtime.clock.percentile`
  uses the identical rule.
* :class:`StageTimer` / ``LatencyReport.timer(name)`` measures **inclusive** elapsed
  time of a ``with`` block, including time spent in callees.  Nested timers are
  supported because each stage owns its own series; a stage measured twice per tick
  simply receives two samples.
* :class:`DeadlineAccount` counts how often a measured elapsed time exceeded a fixed
  deadline, which is the unit the control loop's ``sync_gate`` research mode reports.

What this module does NOT guarantee
-----------------------------------
* ``perf_counter_ns`` is not a real-time guarantee; it can itself be delayed.  On a
  general-purpose OS a single sample has ± tens of nanoseconds of read overhead plus
  possible scheduler interference.  Use it for statistics, never for control.
* ``LatencySeries.nbytes`` reports the ring's *reserved* footprint (capacity × 8
  bytes), not the Python object overhead — the point is that it is constant, not that
  it is the whole truth.
* Percentiles are only as good as the sample window: after a regime change the window
  still contains the old regime until it wraps.  Call ``clear()`` when the regime
  changes deliberately.
"""

from __future__ import annotations

import time
from array import array
from contextlib import AbstractContextManager
from typing import Dict, Iterable, List

from .clock import NS_PER_MS, percentile

__all__ = [
    "LatencySeries",
    "StageTimer",
    "LatencyReport",
    "DeadlineAccount",
    "percentile",
]


class LatencySeries:
    """Fixed-capacity ring buffer of latency samples in milliseconds.

    Samples are stored in a preallocated ``array('d')`` so adding a sample never
    allocates and the memory footprint is exact and constant:
    ``capacity * 8`` bytes.

    Parameters
    ----------
    capacity:
        Ring size.  When full, the oldest sample is overwritten.
    name:
        Optional label used by :class:`LatencyReport` and ``repr``.
    """

    __slots__ = ("capacity", "name", "_buf", "_pos", "_count", "_sum", "_max")

    def __init__(self, capacity: int = 4096, name: str = "") -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.name = name
        self._buf = array("d", bytes(8 * self.capacity))
        self._pos = 0
        self._count = 0
        self._sum = 0.0
        self._max = 0.0

    # -- recording -------------------------------------------------------------------
    def add(self, ms: float) -> float:
        """Append one latency sample (milliseconds); returns it."""
        value = float(ms)
        if value < 0.0:
            value = 0.0
        old = self._buf[self._pos]
        if self._count == self.capacity:
            self._sum -= old
        self._buf[self._pos] = value
        self._pos += 1
        if self._pos == self.capacity:
            self._pos = 0
        if self._count < self.capacity:
            self._count += 1
        self._sum += value
        if value > self._max:
            self._max = value
        return value

    # -- queries ---------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self._count

    @property
    def mean(self) -> float:
        return (self._sum / self._count) if self._count else 0.0

    def values(self) -> List[float]:
        """Snapshot of the live samples, oldest first."""
        if self._count < self.capacity:
            return list(self._buf[: self._count])
        return list(self._buf[self._pos:]) + list(self._buf[: self._pos])

    def percentile(self, q: float) -> float:
        """Linear-interpolated percentile (``q`` in ``[0, 100]``); 0.0 when empty."""
        vals = self.values()
        if not vals:
            return 0.0
        vals.sort()
        return percentile(vals, q)

    def max(self) -> float:
        if not self._count:
            return 0.0
        # `_max` is exact while the buffer is filling; after wrapping a stale max can
        # survive (the sample that set it was evicted), so recompute when wrapped.
        if self._count == self.capacity:
            return max(self.values())
        return float(self._max)

    def stats(self) -> dict:
        """``{n, mean, p50, p90, p95, p99, max}`` — the deployment telemetry shape."""
        return {
            "n": self._count,
            "mean": self.mean,
            "p50": self.percentile(50.0),
            "p90": self.percentile(90.0),
            "p95": self.percentile(95.0),
            "p99": self.percentile(99.0),
            "max": self.max(),
        }

    def nbytes(self) -> int:
        """Reserved ring bytes (constant, excludes Python object overhead)."""
        return self.capacity * 8

    def clear(self) -> None:
        """Drop every sample (keeps capacity)."""
        self._buf = array("d", bytes(8 * self.capacity))
        self._pos = 0
        self._count = 0
        self._sum = 0.0
        self._max = 0.0

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LatencySeries(name={self.name!r}, n={self._count}, "
            f"capacity={self.capacity}, mean={self.mean:.3f}ms)"
        )


class StageTimer(AbstractContextManager):
    """Context manager that measures one named stage and feeds a :class:`LatencySeries`.

    Typical use::

        with report.timer("policy"):
            chunk = policy.act(obs)

    The measurement includes everything executed inside the ``with`` block.  The timer
    is reusable but not reentrant; create one per stage per site.
    """

    __slots__ = ("_series", "last_ms", "_t0_ns")

    def __init__(self, series: LatencySeries) -> None:
        self._series = series
        self.last_ms = 0.0
        self._t0_ns = 0

    def __enter__(self) -> "StageTimer":
        self._t0_ns = time.perf_counter_ns()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        elapsed_ms = (time.perf_counter_ns() - self._t0_ns) / NS_PER_MS
        self.last_ms = self._series.add(elapsed_ms)
        return False  # never swallow exceptions: a failed stage is a failed stage


class LatencyReport:
    """Named-stage latency accounting for one control run.

    Stages are created on first use, so ``report.timer("gate")`` works without a
    registration step and an unused stage costs nothing.

    ``to_markdown`` renders the table that goes into the paper appendix / run report;
    ``to_dict`` is the machine-readable form used by telemetry writers.
    """

    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._stages: Dict[str, LatencySeries] = {}

    # -- stages ----------------------------------------------------------------------
    def series(self, name: str) -> LatencySeries:
        """Return (creating if needed) the series for stage ``name``."""
        series = self._stages.get(name)
        if series is None:
            series = LatencySeries(capacity=self.capacity, name=name)
            self._stages[name] = series
        return series

    def timer(self, name: str) -> StageTimer:
        """Context manager measuring stage ``name`` into this report."""
        return StageTimer(self.series(name))

    def add(self, name: str, ms: float) -> None:
        """Record an already-measured duration for stage ``name``."""
        self.series(name).add(ms)

    def record(self, name: str, elapsed_ns: int) -> None:
        """Record a nanosecond duration for stage ``name``."""
        self.series(name).add(elapsed_ns / NS_PER_MS)

    @property
    def stages(self) -> Dict[str, LatencySeries]:
        """Live mapping stage name -> series (do not mutate while the loop runs)."""
        return self._stages

    def names(self) -> List[str]:
        return sorted(self._stages)

    # -- aggregation -----------------------------------------------------------------
    def stats(self, name: str) -> dict:
        return self.series(name).stats()

    def to_dict(self) -> dict:
        """``{stage: {n, mean, p50, p90, p95, p99, max}}``."""
        return {name: series.stats() for name, series in sorted(self._stages.items())}

    def to_markdown(self) -> str:
        """Markdown table with one row per stage (all values in milliseconds)."""
        header = "| stage | n | mean | p50 | p90 | p95 | p99 | max |"
        divider = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        rows = [header, divider]
        for name in self.names():
            s = self.series(name).stats()
            rows.append(
                f"| {name} | {s['n']} | {s['mean']:.3f} | {s['p50']:.3f} | "
                f"{s['p90']:.3f} | {s['p95']:.3f} | {s['p99']:.3f} | {s['max']:.3f} |"
            )
        return "\n".join(rows)

    def nbytes(self) -> int:
        return sum(series.nbytes() for series in self._stages.values())

    def clear(self) -> None:
        for series in self._stages.values():
            series.clear()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"LatencyReport(stages={self.names()})"


class DeadlineAccount:
    """Counts how often a measured duration exceeded a fixed deadline.

    This is the "did the gate fit in the tick?" arithmetic used by the synchronous
    gating research mode: each observation contributes ``elapsed_ms``; an overrun is
    an observation with ``elapsed_ms > deadline_ms``.  Percentiles use the same
    linear-interpolation definition as everywhere else in this package.
    """

    def __init__(self, deadline_ms: float) -> None:
        if deadline_ms < 0:
            raise ValueError("deadline_ms must be >= 0")
        self.deadline_ms = float(deadline_ms)
        self.observations = 0
        self.overruns = 0
        self.max_ms = 0.0
        self.sum_ms = 0.0
        self.last_ms = 0.0

    def observe(self, elapsed_ms: float) -> bool:
        """Record one observation; returns ``True`` if it overran the deadline."""
        value = float(elapsed_ms)
        self.last_ms = value
        self.observations += 1
        self.sum_ms += value
        if value > self.max_ms:
            self.max_ms = value
        overrun = value > self.deadline_ms
        if overrun:
            self.overruns += 1
        return overrun

    @property
    def miss_rate(self) -> float:
        return (self.overruns / self.observations) if self.observations else 0.0

    @property
    def mean_ms(self) -> float:
        return (self.sum_ms / self.observations) if self.observations else 0.0

    def to_dict(self) -> dict:
        return {
            "deadline_ms": self.deadline_ms,
            "observations": self.observations,
            "overruns": self.overruns,
            "miss_rate": self.miss_rate,
            "mean_ms": self.mean_ms,
            "max_ms": self.max_ms,
        }

    def reset(self) -> None:
        self.observations = 0
        self.overruns = 0
        self.max_ms = 0.0
        self.sum_ms = 0.0
        self.last_ms = 0.0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"DeadlineAccount(deadline_ms={self.deadline_ms:.3f}, "
            f"overruns={self.overruns}/{self.observations}, miss_rate={self.miss_rate:.3f})"
        )


def summarize(values: Iterable[float]) -> dict:
    """Convenience: stats for an arbitrary iterable of millisecond samples."""
    samples = list(values)
    series = LatencySeries(capacity=max(1, len(samples)))
    for value in samples:
        series.add(value)
    return series.stats()
