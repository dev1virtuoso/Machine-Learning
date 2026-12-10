"""Tests for the conformal tier (fable.certify.conformal)."""

import numpy as np
import pytest

from fable.certify.conformal import AdaptiveConformal, ConformalState, SplitConformal


# --------------------------------------------------------------------------------------
# ACI
# --------------------------------------------------------------------------------------
def test_aci_coverage_converges_to_target():
    rng = np.random.default_rng(0)
    alpha = 0.1
    aci = AdaptiveConformal(alpha=alpha, gamma=0.005, window=200, min_residuals=30)
    scores = rng.exponential(size=6000)  # 1-alpha quantile = -ln(0.1) ~= 2.3026
    for step, score in enumerate(scores):
        aci.update(float(score), now_ns=(step + 1) * 1_000_000)
    state = aci.state(now_ns=6000 * 1_000_000, staleness_ms=60_000)
    tail_coverage = float(np.mean(scores[4000:] <= state.q))
    assert tail_coverage == pytest.approx(1.0 - alpha, abs=0.02)
    assert state.q == pytest.approx(-np.log(alpha), abs=0.25)
    assert state.status == "calibrated"
    assert state.n == 6000
    assert state.coverage == pytest.approx(1.0 - alpha, abs=0.05)


def test_aci_adapts_to_scale_drift():
    rng = np.random.default_rng(1)
    alpha = 0.1
    aci = AdaptiveConformal(alpha=alpha, gamma=0.01, window=200, min_residuals=30)
    scores = np.concatenate([rng.exponential(size=3000), 3.0 * rng.exponential(size=3000)])
    for step, score in enumerate(scores):
        aci.update(float(score), now_ns=(step + 1) * 1_000_000)
    state = aci.state(now_ns=6000 * 1_000_000)
    # The quantile must have grown with the score scale, and the tail must still track.
    assert state.q > 2.5
    tail = float(np.mean(scores[4500:] <= state.q))
    assert tail >= 0.85


def test_aci_update_sign_and_clipping():
    aci = AdaptiveConformal(alpha=0.1, gamma=0.5, min_residuals=0)
    # score above q -> miscoverage -> q increases
    assert aci.update(10.0) == pytest.approx(0.45)
    # score below q -> q decreases, but never below zero
    for _ in range(10):
        aci.update(0.0)
    assert aci.q >= 0.0
    assert aci.n == 11


def test_aci_accepts_signed_residuals_as_magnitudes():
    """A signed residual stream is handled two-sided (|residual|); q must not saturate."""
    rng = np.random.default_rng(21)
    aci = AdaptiveConformal(alpha=0.1, gamma=0.01, window=200, min_residuals=20)
    residuals = rng.normal(size=3000)
    for step, value in enumerate(residuals):
        aci.update(float(value), now_ns=(step + 1) * 1_000_000)
    state = aci.state(now_ns=3000 * 1_000_000)
    magnitudes = np.abs(residuals)
    # |r| is covered at about 1-alpha (two-sided), hence r itself is at least that
    # often covered one-sided by pred + q.
    assert state.q > 0.5
    tail = float(np.mean(magnitudes[2000:] <= state.q))
    assert tail == pytest.approx(0.9, abs=0.05)
    assert state.coverage == pytest.approx(0.9, abs=0.05)
    assert all(r >= 0.0 for r in state.residuals)


def test_split_conformal_signed_residuals_use_magnitudes():
    sc = SplitConformal(alpha=0.2)
    q = sc.calibrate([-3.0, 1.0, -2.0, 4.0])
    # |r| sorted: 1,2,3,4 -> ceil(5*0.8)=4 -> q = 4.0
    assert q == 4.0
    assert sc.coverage([-4.0, 3.0, 5.0]) == pytest.approx(2.0 / 3.0)


def test_aci_reset_and_window():
    aci = AdaptiveConformal(alpha=0.1, gamma=0.01, window=5, min_residuals=2)
    for i in range(9):
        aci.update(float(i))
    assert aci.n == 9
    assert len(aci.residuals) == 5
    aci.reset()
    assert aci.n == 0 and aci.q == 0.0 and aci.residuals == []


def test_aci_state_staleness_and_uncalibrated():
    aci = AdaptiveConformal(alpha=0.1, gamma=0.01, min_residuals=5)
    for i in range(3):
        aci.update(1.0, now_ns=(i + 1) * 1_000_000_000)
    fresh = aci.state(now_ns=3 * 1_000_000_000, staleness_ms=60_000)
    assert fresh.status == "uncalibrated"
    for i in range(3, 8):
        aci.update(1.0, now_ns=(i + 1) * 1_000_000_000)
    assert aci.state(now_ns=8 * 1_000_000_000, staleness_ms=60_000).status == "calibrated"
    stale = aci.state(now_ns=8 * 1_000_000_000 + 120_000_000_000, staleness_ms=60_000)
    assert stale.status == "stale"


def test_aci_rejects_bad_scores():
    aci = AdaptiveConformal(alpha=0.1, gamma=0.01)
    with pytest.raises(ValueError):
        aci.update(float("nan"))
    with pytest.raises(ValueError):
        AdaptiveConformal(alpha=0.0, gamma=0.01)
    with pytest.raises(ValueError):
        AdaptiveConformal(alpha=0.5, gamma=-1.0)
    with pytest.raises(ValueError):
        AdaptiveConformal(alpha=0.5, gamma=0.01, window=0)


# --------------------------------------------------------------------------------------
# split conformal
# --------------------------------------------------------------------------------------
def test_split_conformal_finite_sample_rank_correction():
    sc = SplitConformal(alpha=0.1)
    # residuals 0..n-1: the corrected rank is ceil((n+1)(1-alpha)), clipped to n.
    assert sc.calibrate(list(map(float, range(9)))) == 8.0
    assert sc.calibrate(list(map(float, range(10)))) == 9.0
    assert sc.calibrate(list(map(float, range(99)))) == 89.0
    assert sc.n == 99
    # alpha = 0.5, n = 3 -> ceil(4 * 0.5) = 2 -> second smallest
    assert SplitConformal(alpha=0.5).calibrate([10.0, 20.0, 30.0]) == 20.0


def test_split_conformal_marginal_coverage():
    alpha = 0.1
    coverages = []
    for trial in range(300):
        rng = np.random.default_rng(trial)
        calibration = rng.exponential(size=99)
        test = rng.exponential(size=40)
        sc = SplitConformal(alpha)
        q = sc.calibrate(calibration)
        coverages.append(float(np.mean(test <= q)))
    assert float(np.mean(coverages)) >= 1.0 - alpha - 0.02
    # and a large single trial is close to the target
    rng = np.random.default_rng(1234)
    sc = SplitConformal(alpha)
    sc.calibrate(rng.exponential(size=5000))
    assert sc.coverage(rng.exponential(size=5000)) == pytest.approx(1.0 - alpha, abs=0.02)


def test_split_conformal_coverage_and_edge_cases():
    sc = SplitConformal(alpha=0.2)
    assert sc.calibrate([]) == 0.0
    assert sc.q == 0.0 and sc.n == 0
    assert sc.coverage([1.0, 2.0]) == 0.0  # q = 0 covers no positive score
    with pytest.raises(ValueError):
        sc.calibrate([float("inf")])
    with pytest.raises(ValueError):
        SplitConformal(alpha=1.5)


# --------------------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------------------
def test_conformal_state_roundtrip():
    state = ConformalState(
        alpha=0.1,
        gamma=0.005,
        q=1.25,
        n=42,
        coverage=0.93,
        residuals=[0.1, 1.0, 2.0],
        updated_ns=123456,
        status="calibrated",
    )
    raw = state.to_dict()
    restored = ConformalState.from_dict(raw)
    assert restored.to_dict() == raw
    assert restored.q == 1.25
    with pytest.raises(ValueError):
        ConformalState(alpha=0.1, gamma=0.0, q=1.0, n=0, coverage=0.0, residuals=[], updated_ns=0, status="weird")


def test_q_effective_staleness_inflation():
    state = ConformalState(
        alpha=0.1,
        gamma=0.005,
        q=2.0,
        n=100,
        coverage=0.9,
        residuals=[],
        updated_ns=1_000_000_000,
        status="calibrated",
    )
    # No timestamps -> raw q.
    assert state.q_effective() == 2.0
    assert state.q_effective(staleness_ms=1000.0, now_ns=1_000_000_000) == 2.0
    # Two full staleness intervals -> 1 + 0.1 * 2 = 1.2x.
    inflated = state.q_effective(
        staleness_ms=1000.0,
        now_ns=1_000_000_000 + 2_000_000_000,
        inflate_per_stale=0.1,
    )
    assert inflated == pytest.approx(2.4, rel=1e-12)
    # Negative inflation / zero staleness are guarded.
    assert state.q_effective(staleness_ms=0.0, now_ns=10 * 10**9, inflate_per_stale=1.0) == 2.0
    assert state.q_effective(staleness_ms=1000.0, now_ns=10 * 10**9, inflate_per_stale=-1.0) == 2.0
    # zero quantile cannot be inflated multiplicatively (documented limitation)
    zero = ConformalState(alpha=0.1, gamma=0.0, q=0.0, n=10, coverage=0.0, residuals=[], updated_ns=1, status="calibrated")
    assert zero.q_effective(staleness_ms=1.0, now_ns=10**9, inflate_per_stale=1.0) == 0.0
