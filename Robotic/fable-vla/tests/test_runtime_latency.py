"""Tests for the latency accounting: ring buffers, percentiles, stage timers, reports."""

from __future__ import annotations

import time

import pytest

from fable.deploy.runtime.latency import (
    DeadlineAccount,
    LatencyReport,
    LatencySeries,
    summarize,
)


# --------------------------------------------------------------------------------------
# LatencySeries
# --------------------------------------------------------------------------------------
def test_latency_series_known_percentiles():
    series = LatencySeries(capacity=256)
    for value in range(1, 101):  # 1.0 .. 100.0
        series.add(float(value))
    stats = series.stats()
    assert stats["n"] == 100
    assert stats["mean"] == pytest.approx(50.5)
    assert stats["p50"] == pytest.approx(50.5)
    assert stats["p90"] == pytest.approx(90.1)
    assert stats["p95"] == pytest.approx(95.05)
    assert stats["p99"] == pytest.approx(99.01)
    assert stats["max"] == pytest.approx(100.0)
    assert series.percentile(0) == pytest.approx(1.0)
    assert series.percentile(100) == pytest.approx(100.0)
    assert series.nbytes() == 256 * 8


def test_latency_series_ring_wraps_and_keeps_recent_window():
    series = LatencySeries(capacity=10)
    for value in range(1, 16):  # 1..15, capacity 10 -> keeps 6..15
        series.add(float(value))
    assert len(series) == 10
    assert series.n == 10
    assert series.values() == [float(v) for v in range(6, 16)]
    assert series.mean == pytest.approx(10.5)
    assert series.max() == pytest.approx(15.0)
    assert series.percentile(50) == pytest.approx(10.5)


def test_latency_series_empty_and_negative_clamp():
    series = LatencySeries(capacity=8)
    stats = series.stats()
    assert stats == {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    series.add(-5.0)
    assert series.values() == [0.0]
    series.clear()
    assert series.n == 0


# --------------------------------------------------------------------------------------
# StageTimer / LatencyReport
# --------------------------------------------------------------------------------------
def test_stage_timer_records_inclusive_elapsed_time():
    report = LatencyReport(capacity=64)
    with report.timer("sleep"):
        time.sleep(0.002)  # 2 ms
    series = report.series("sleep")
    assert series.n == 1
    assert 1.0 <= series.values()[0] <= 100.0  # generous CI bound
    stats = report.stats("sleep")
    assert stats["n"] == 1 and stats["p50"] == pytest.approx(series.values()[0])


def test_stage_timer_does_not_swallow_exceptions():
    report = LatencyReport()
    with pytest.raises(ValueError):
        with report.timer("boom"):
            raise ValueError("nope")
    assert report.series("boom").n == 1  # the failed stage is still measured


def test_latency_report_to_dict_and_markdown():
    report = LatencyReport(capacity=16)
    for value in (1.0, 2.0, 3.0):
        report.add("tick", value)
    report.record("policy", 5_000_000)  # 5 ms from ns
    assert report.names() == ["policy", "tick"]
    payload = report.to_dict()
    assert set(payload) == {"policy", "tick"}
    assert payload["tick"]["n"] == 3
    assert payload["tick"]["p50"] == pytest.approx(2.0)
    assert payload["policy"]["p50"] == pytest.approx(5.0)
    markdown = report.to_markdown()
    assert markdown.splitlines()[0].startswith("| stage |")
    assert "| tick | 3 |" in markdown
    assert report.nbytes() == 2 * 16 * 8
    # A timer and add() target the same series.
    assert report.timer("tick")._series is report.series("tick")


# --------------------------------------------------------------------------------------
# DeadlineAccount
# --------------------------------------------------------------------------------------
def test_deadline_account_counts_overruns():
    account = DeadlineAccount(deadline_ms=10.0)
    assert account.observe(5.0) is False
    assert account.observe(10.0) is False  # exactly at deadline: not an overrun
    assert account.observe(10.01) is True
    assert account.observe(20.0) is True
    assert account.observations == 4
    assert account.overruns == 2
    assert account.miss_rate == pytest.approx(0.5)
    assert account.max_ms == pytest.approx(20.0)
    assert account.mean_ms == pytest.approx((5.0 + 10.0 + 10.01 + 20.0) / 4)
    payload = account.to_dict()
    assert payload["overruns"] == 2 and payload["deadline_ms"] == 10.0
    account.reset()
    assert account.observations == 0 and account.miss_rate == 0.0


def test_summarize_accepts_generator():
    stats = summarize(value for value in (1.0, 2.0, 3.0, 4.0))
    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["max"] == pytest.approx(4.0)
