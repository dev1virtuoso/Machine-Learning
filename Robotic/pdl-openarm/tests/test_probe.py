"""Probe utilities: linear recovery, grouped CV, extrapolation split."""
import numpy as np

from pdl_openarm.eval.benchmark import dimensional_probing_benchmark
from pdl_openarm.eval.extrapolate import piecewise_fit, zero_shot_extrapolation
from pdl_openarm.eval.probe import RidgeProbe, r2_score


def test_ridge_recovers_linear_relation():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(400, 8))
    w = np.zeros(8)
    w[2] = 1.5
    w[-1] = -0.5
    s = z @ w + 0.01 * rng.normal(size=400)
    probe = RidgeProbe(alpha=1e-6).fit(z, s)
    pred = probe.predict(z)
    assert r2_score(s, pred) > 0.998
    assert abs(probe.coef()[2] - 1.5) < 0.05


def test_probing_benchmark_reports_selectivity():
    rng = np.random.default_rng(1)
    d, n = 16, 300
    u = np.zeros(d)
    u[0] = 1.0
    s = rng.normal(scale=0.8, size=n)
    z = np.outer(s, u) + 0.05 * rng.normal(size=(n, d))
    groups = np.arange(n) // 10
    res = dimensional_probing_benchmark(z, s, groups, u=u, n_permutations=20, n_bootstrap=30)
    assert res["r2_log"] > 0.9
    assert res["selectivity"] > 0.9
    assert res["p_value"] <= 0.1


def test_piecewise_fit_detects_breakpoint():
    x = np.linspace(0, 10, 200)
    y = np.where(x < 6, 1.0 * x, 6.0 + 0.2 * (x - 6))
    fit = piecewise_fit(x, y, n_segments=2)
    assert fit["breakpoint"] is not None
    assert 5.0 < fit["breakpoint"] < 7.0


def test_zero_shot_split_uses_only_in_range_for_fitting():
    rng = np.random.default_rng(2)
    n = 400
    s = np.linspace(0.5, 4.0, n)                          # ln F from 1.6 N to 55 N
    z = np.concatenate([s[:, None], 0.05 * rng.normal(size=(n, 3))], axis=1)
    groups = np.arange(n) // 20
    res = zero_shot_extrapolation(z, s, groups, u=np.array([1.0, 0, 0, 0]), in_range_max=22.0)
    assert res["n_in"] > 0 and res["n_out"] > 0
    assert res["r2_in"] > 0.9
    assert res["r2_out"] > 0.9
    assert abs(res["delta_ext"]) < 0.1
