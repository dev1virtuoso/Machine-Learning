"""Tests for the deployment drift monitor (fable.certify.drift)."""

import numpy as np
import pytest

from fable.certify.drift import Cusum, DriftReport, FeatureMonitor, RegisteredStats
from fable.deploy.config import DriftConfig


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _features(n=512, d=16, seed=0, mean=1.0, eig=None, basis=None):
    """Gaussian features ``Z L^T + mean`` with a controlled covariance."""
    rng = np.random.default_rng(seed)
    if eig is None:
        eig = np.linspace(4.0, 0.25, d)
    if basis is None:
        basis = np.eye(d)  # deterministic: same distribution for different sample seeds
    L = basis @ np.diag(np.sqrt(np.asarray(eig, dtype=np.float64)))
    return rng.standard_normal((n, d)) @ L.T + float(mean)


def _session(registered, live, d=16, r=16, seed=0, window=256, cfg=None):
    monitor = FeatureMonitor(d, r, seed=seed, window=window)
    monitor.update(registered)
    snapshot = monitor.registered_stats("head")
    monitor.reset()
    monitor.update(live)
    return monitor.report(snapshot, cfg or DriftConfig()), snapshot, monitor


# --------------------------------------------------------------------------------------
# no drift / mean shift / covariance scaling
# --------------------------------------------------------------------------------------
def test_no_drift_is_ok():
    registered = _features(n=1024, d=16, seed=1)
    live = _features(n=1024, d=16, seed=2)
    report, snapshot, _ = _session(registered, live, window=1024)
    assert report.level == "ok", report.reason
    assert report.mean_shift < DriftConfig().mean_shift_warn
    assert report.cov_shift < DriftConfig().cov_shift_warn
    assert report.trace_ratio == pytest.approx(1.0, abs=0.15)
    assert report.subspace_angle_deg < 25.0
    assert report.n_live == 1024
    assert report.n_registered == snapshot.n == 1024
    assert report.layer == "head"


def test_mean_shift_is_detected():
    registered = _features(n=512, d=16, seed=3, mean=1.0)
    live = _features(n=256, d=16, seed=4, mean=1.0) + 3.0
    report, _, _ = _session(registered, live)
    assert report.level == "alarm", report.reason
    assert report.mean_shift >= DriftConfig().mean_shift_alarm
    assert "mean_shift" in report.reason


def test_covariance_scaling_is_detected():
    registered = _features(n=512, d=16, seed=5)
    live = 2.0 * _features(n=256, d=16, seed=6)
    report, _, _ = _session(registered, live)
    assert report.level == "alarm", report.reason
    assert report.trace_ratio == pytest.approx(4.0, rel=0.1)
    assert report.cov_shift == pytest.approx(3.0, rel=0.1)
    assert "cov_shift" in report.reason


def test_orthogonal_subspace_rotation_is_detected():
    d = 32
    eig_reg = np.concatenate([[5.0, 4.0, 3.0, 2.0], np.full(d - 4, 0.01)])
    basis_reg = np.eye(d)
    permuted = np.eye(d)
    for a, b in zip([0, 1, 2, 3], [8, 9, 10, 11]):
        permuted[:, [a, b]] = permuted[:, [b, a]]
    registered = _features(n=1024, d=d, seed=7, mean=0.0, eig=eig_reg, basis=basis_reg)
    live = _features(n=512, d=d, seed=8, mean=0.0, eig=eig_reg, basis=permuted)
    report, _, _ = _session(registered, live, d=d, r=d, seed=7, window=512)
    # The top-4 eigenspaces are disjoint (rotated by 90 degrees) in the full projection.
    assert report.subspace_angle_deg > 60.0, report.subspace_angle_deg
    assert report.level in ("warn", "alarm"), report.reason


# --------------------------------------------------------------------------------------
# CUSUM
# --------------------------------------------------------------------------------------
def test_cusum_detects_sustained_shift_and_resets():
    cusum = Cusum(slack=0.5, threshold=4.0)
    values = [cusum.update(1.0) for _ in range(10)]
    assert values == sorted(values)
    assert max(values) >= 4.0
    assert cusum.g_plus > 0.0
    cusum.reset()
    assert cusum.update(0.0) == 0.0
    # a large negative excursion drives the other side
    for _ in range(10):
        cusum.update(-1.0)
    assert cusum.g_minus > 0.0 and cusum.g_plus == 0.0
    # non-finite values are ignored, not accumulated
    assert np.isfinite(cusum.update(float("nan")))
    with pytest.raises(ValueError):
        Cusum(slack=-1.0, threshold=1.0)
    with pytest.raises(ValueError):
        Cusum(slack=1.0, threshold=0.0)


def test_cusum_fires_on_drift_after_a_few_windows():
    cfg = DriftConfig()
    registered = _features(n=512, d=16, seed=9)
    monitor = FeatureMonitor(16, 16, seed=0, window=128)
    monitor.update(registered)
    snapshot = monitor.registered_stats("head")
    monitor.reset()
    drifting = 2.0 * _features(n=128, d=16, seed=10)
    levels = []
    for _ in range(4):
        monitor.update(drifting)
        report = monitor.report(snapshot, cfg)
        levels.append(report.level)
    assert levels[-1] == "alarm"
    assert report.cusum >= cfg.cusum_threshold


# --------------------------------------------------------------------------------------
# monitor mechanics
# --------------------------------------------------------------------------------------
def test_monitor_sliding_window_semantics():
    d, window = 6, 8
    monitor = FeatureMonitor(d, 4, seed=0, window=window)
    data = np.arange(10 * d, dtype=np.float64).reshape(10, d)
    monitor.update(data[:5])
    assert monitor.n_live == 5 and monitor.n_total == 5
    monitor.update(data[5:])
    assert monitor.n_live == window and monitor.n_total == 10
    # the live window is exactly the last `window` rows
    expected_mean = data[-window:].mean(axis=0)
    z = data[-window:] @ monitor._R
    expected_projected = z.T @ z / window
    snapshot = monitor.registered_stats("head")
    assert np.allclose(snapshot.mean, expected_mean, atol=1e-12)
    assert np.allclose(snapshot.projected, expected_projected, atol=1e-10)
    assert snapshot.trace == pytest.approx(float(np.mean(np.sum(data[-window:] ** 2, axis=1))))
    monitor.reset()
    assert monitor.n_live == 0 and monitor.n_total == 0


def test_monitor_memory_is_bounded():
    d, r, window = 64, 8, 16
    monitor = FeatureMonitor(d, r, seed=2, window=window)
    monitor.update(_features(n=32, d=d, seed=0))
    for name, value in vars(monitor).items():
        if isinstance(value, np.ndarray):
            assert value.shape != (d, d), f"monitor stored a d^2 array in {name!r}"
    assert monitor._buf_h.shape == (window, d)
    assert monitor._buf_z.shape == (window, r)


def test_monitor_validation_and_degenerate_reports():
    monitor = FeatureMonitor(4, 2, seed=0, window=4)
    with pytest.raises(ValueError):
        monitor.update(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        monitor.update(np.full((2, 4), np.inf))
    # empty live window -> 'ok' with a reason, never a spurious alarm
    report = monitor.report(RegisteredStats("head", np.zeros(4), 0.0, np.zeros((2, 2)), 0), DriftConfig())
    assert report.level == "ok" and report.reason == "empty live window" and report.n_live == 0
    # registering on an empty monitor must warn, not compare against zeros
    monitor.update(_features(n=8, d=4, seed=0))
    empty_snapshot = FeatureMonitor(4, 2, seed=0).registered_stats("head")
    assert empty_snapshot.n == 0
    report = monitor.report(empty_snapshot, DriftConfig())
    assert report.level == "warn" and "empty" in report.reason
    # mismatched registration is rejected
    with pytest.raises(ValueError):
        monitor.report(RegisteredStats("head", np.zeros(5), 1.0, np.zeros((2, 2)), 1), DriftConfig())
    with pytest.raises(ValueError):
        monitor.report(RegisteredStats("head", np.zeros(4), 1.0, np.zeros((3, 3)), 1), DriftConfig())
    with pytest.raises(ValueError):
        FeatureMonitor(0, 2)
    with pytest.raises(ValueError):
        FeatureMonitor(4, 0)


# --------------------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------------------
def test_registered_stats_and_report_roundtrip():
    registered = _features(n=128, d=8, seed=11)
    monitor = FeatureMonitor(8, 4, seed=3, window=64)
    monitor.update(registered)
    snapshot = monitor.registered_stats("head")
    raw = snapshot.to_dict()
    assert RegisteredStats.from_dict(raw).to_dict() == raw
    report = monitor.report(snapshot, DriftConfig())
    assert isinstance(report, DriftReport)
    payload = report.to_dict()
    assert DriftReport.from_dict(payload).to_dict() == payload
    assert report.to_dict()["level"] in ("ok", "warn", "alarm")
    with pytest.raises(ValueError):
        DriftReport(
            mean_shift=0.0, cov_shift=0.0, subspace_angle_deg=0.0, trace_ratio=1.0,
            cusum=0.0, level="bogus", n_live=1, n_registered=1,
        )
