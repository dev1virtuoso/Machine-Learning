"""Tests for the runtime clock: fake clock, drift-free timer, deadline accounting."""

from __future__ import annotations

import time

import pytest

from fable.deploy.runtime.clock import (
    DeadlineTracker,
    FakeClock,
    MonotonicClock,
    PeriodicTimer,
    percentile,
)

PERIOD = 10_000_000  # 10 ms in ns


# --------------------------------------------------------------------------------------
# FakeClock
# --------------------------------------------------------------------------------------
def test_fake_clock_advance_and_sleep_until():
    clock = FakeClock()
    assert clock.now_ns() == 0
    assert clock.advance(500) == 500
    clock.sleep_until(2_000)
    assert clock.now_ns() == 2_000  # advanced to the deadline
    assert clock.requested_deadlines == [2_000]
    assert clock.sleep_calls == 1
    assert clock.slept_ns == 1_500
    # A deadline in the past must not move the clock nor be recorded.
    clock.sleep_until(1_000)
    assert clock.now_ns() == 2_000
    assert clock.requested_deadlines == [2_000]
    assert clock.sleep_calls == 2
    clock.reset(7)
    assert clock.now_ns() == 7 and clock.requested_deadlines == []


def test_fake_clock_honours_sleep_contract():
    clock = FakeClock(now_ns=1000)
    clock.sleep_until(5_000)
    assert clock.now_ns() >= 5_000


# --------------------------------------------------------------------------------------
# MonotonicClock (very light: real sleeps only once)
# --------------------------------------------------------------------------------------
def test_monotonic_clock_is_monotone_and_sleeps():
    clock = MonotonicClock(spin_ns=50_000)
    start = clock.now_ns()
    assert isinstance(start, int)
    clock.sleep_until(start - 1)  # already past: immediate
    assert clock.now_ns() >= start - 1
    before = clock.now_ns()
    clock.sleep_until(before + 2_000_000)  # 2 ms
    assert clock.now_ns() >= before + 2_000_000


# --------------------------------------------------------------------------------------
# PeriodicTimer: no drift
# --------------------------------------------------------------------------------------
def test_periodic_timer_no_drift_over_1000_fake_periods():
    clock = FakeClock(now_ns=1_000)
    timer = PeriodicTimer(PERIOD, clock)
    start_deadline = timer.next_deadline
    assert start_deadline == 1_000
    for _ in range(1_000):
        timer.wait()
    assert timer.ticks == 1_000
    # Absolute schedule: deadline_1000 = start + 1000 * period, regardless of wakeups.
    assert timer.next_deadline == start_deadline + 1_000 * PERIOD
    assert clock.now_ns() == start_deadline + 999 * PERIOD
    assert all(late == 0 for late in timer.late_ns)
    assert timer.missed_periods == 0


def test_periodic_timer_records_lateness_without_shifting_phase():
    clock = FakeClock()
    timer = PeriodicTimer(PERIOD, clock)
    timer.wait()  # t=0, deadline 0
    clock.advance(13_000_000)  # now 13 ms, i.e. 3 ms past the 10 ms deadline
    timer.wait()  # target = 10 ms, now = 13 ms
    assert timer.late_ns[-1] == 3_000_000
    assert timer.next_deadline == 2 * PERIOD  # phase preserved, not now + period
    timer.wait()
    assert clock.now_ns() == 2 * PERIOD
    assert timer.late_ns[-1] == 0


def test_periodic_timer_realigns_after_multi_period_lateness():
    clock = FakeClock()
    timer = PeriodicTimer(PERIOD, clock)
    timer.wait()
    clock.advance(5 * PERIOD + 2_000_000)  # now 52 ms; target 10 ms -> 4 periods + 2 ms late
    timer.wait()
    assert timer.late_ns[-1] == 4 * PERIOD + 2_000_000
    assert timer.missed_periods == 4
    assert timer.next_deadline == clock.now_ns() + PERIOD  # snapped to the new phase


def test_periodic_timer_reset_and_stats():
    clock = FakeClock()
    timer = PeriodicTimer(PERIOD, clock)
    for _ in range(3):
        timer.wait()
    assert timer.stats()["ticks"] == 3
    timer.reset(50 * PERIOD)
    assert timer.next_deadline == 50 * PERIOD
    assert timer.ticks == 0 and timer.missed_periods == 0
    timer.wait()
    assert clock.now_ns() == 50 * PERIOD


# --------------------------------------------------------------------------------------
# DeadlineTracker
# --------------------------------------------------------------------------------------
def test_deadline_tracker_miss_counting_and_streaks():
    tracker = DeadlineTracker(capacity=16)
    assert tracker.record(0) is False
    assert tracker.record(1_000) is True
    assert tracker.record(2_000) is True
    assert tracker.record(0) is False
    assert tracker.record(3_000) is True
    assert tracker.total == 5
    assert tracker.missed == 3
    assert tracker.consecutive_misses == 1  # last record was a miss
    assert tracker.max_consecutive_misses == 2
    assert tracker.p50() == pytest.approx(1_000.0)  # sorted [0,0,1000,2000,3000]
    assert tracker.p95() == pytest.approx(2_800.0)
    assert tracker.p99() == pytest.approx(2_960.0)
    assert tracker.max() == pytest.approx(3_000.0)
    assert tracker.miss_rate == pytest.approx(3 / 5)
    stats = tracker.stats()
    assert stats["missed"] == 3 and stats["max_ns"] == pytest.approx(3_000.0)
    tracker.reset()
    assert tracker.total == 0 and tracker.missed == 0 and tracker.p99() == 0.0


def test_deadline_tracker_tolerance_and_ring_bounds():
    tracker = DeadlineTracker(capacity=4, tolerance_ns=1_000_000)
    assert tracker.record(1_000_000) is False  # exactly at tolerance: not a miss
    assert tracker.record(1_000_001) is True
    for _ in range(10):
        tracker.record(0)
    assert tracker.n == 4  # ring capacity
    assert tracker.total == 12
    assert tracker.values() == [0.0, 0.0, 0.0, 0.0]


def test_percentile_definition_is_linear_interpolation():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 90) == pytest.approx(90.1)
    assert percentile(values, 100) == 100.0
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 99) == 7.0


# --------------------------------------------------------------------------------------
# The clock protocol is structural
# --------------------------------------------------------------------------------------
def test_clocks_satisfy_protocol():
    from fable.deploy.runtime.clock import Clock

    assert isinstance(FakeClock(), Clock)
    assert isinstance(MonotonicClock(), Clock)
    timer = PeriodicTimer(PERIOD, FakeClock())
    assert timer.period_ns == PERIOD
    # A single real sleep sanity check: monotonic time does not go backwards.
    assert time.monotonic_ns() > 0
