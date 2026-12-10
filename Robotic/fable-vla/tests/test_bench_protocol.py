"""Tests for the benchmark statistical protocol (CI-first, paired, Holm-corrected)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from fable.bench.protocol import (
    EvalProtocol,
    ComparisonRow,
    FamilySummary,
    MethodSummary,
    accuracy_ci,
    bootstrap_ci,
    compare,
    forgetting_ci,
    holm_adjust,
    min_detectable_effect,
    paired_bootstrap_ci,
    paired_bootstrap_test,
    plasticity_ci,
    protocol_signature,
    required_episodes,
    wilson_interval,
)


# --------------------------------------------------------------------------------------
# Wilson
# --------------------------------------------------------------------------------------
def test_wilson_known_value():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.490, abs=0.01)
    assert hi == pytest.approx(0.943, abs=0.01)
    assert lo < 0.8 < hi


def test_wilson_bounds_and_degenerate_cases():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert 0.8 < lo < 1.0 and hi == 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_wilson_coverage_simulation():
    """Empirical coverage of the 95% Wilson interval must be roughly nominal."""
    rng = np.random.default_rng(0)
    p_true, n, trials = 0.3, 20, 400
    hits = 0
    for _ in range(trials):
        k = int(rng.binomial(n, p_true))
        lo, hi = wilson_interval(k, n)
        hits += int(lo <= p_true <= hi)
    coverage = hits / trials
    assert 0.90 <= coverage <= 0.99, f"Wilson coverage {coverage:.3f} is off nominal 0.95"


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------
def test_bootstrap_ci_seeded_and_contains_mean():
    values = np.random.default_rng(1).normal(0.5, 0.1, size=50)
    a = bootstrap_ci(values, n_boot=500, seed=7)
    b = bootstrap_ci(values, n_boot=500, seed=7)
    assert a == b
    assert a[0] <= values.mean() + 1e-12 and values.mean() <= a[1] + 1e-12


def test_paired_bootstrap_known_shift():
    rng = np.random.default_rng(2)
    b = rng.binomial(1, 0.4, size=120).astype(float)
    a = rng.binomial(1, 0.6, size=120).astype(float)
    lo, hi = paired_bootstrap_ci(a, b, n_boot=800, seed=3)
    assert lo < hi
    assert lo > 0.0, "a 0.2 success-rate shift with 120 paired episodes must exclude zero"
    test = paired_bootstrap_test(a, b, n_boot=800, seed=3)
    assert test["delta"] == pytest.approx(a.mean() - b.mean())
    assert test["significant"] is True
    assert 0.0 <= test["p_value"] <= 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [1.0, 0.0])


def test_paired_bootstrap_no_effect_is_inconclusive():
    rng = np.random.default_rng(4)
    a = rng.binomial(1, 0.5, size=60).astype(float)
    b = a.copy()
    test = paired_bootstrap_test(a, b, n_boot=600, seed=5)
    assert test["delta"] == pytest.approx(0.0)
    assert test["significant"] is False


# --------------------------------------------------------------------------------------
# Structured CIs
# --------------------------------------------------------------------------------------
def test_accuracy_forgetting_plasticity_cis():
    # three tasks, stages: task 0 is best right after learning then decays
    stage = {
        0: np.array([[1.0] * 10, [0.8] * 10, [0.6] * 10]),
        1: np.array([[1.0] * 10, [0.7] * 10]),
        2: np.array([[0.9] * 10]),
    }
    arrays = [stage[0], stage[1], stage[2]]
    acc, lo, hi = accuracy_ci(arrays, n_boot=300)
    assert acc == pytest.approx((0.6 + 0.7 + 0.9) / 3)
    assert lo <= acc + 1e-9 and acc <= hi + 1e-9
    fog, flo, fhi = forgetting_ci(arrays, n_boot=300)
    assert fog == pytest.approx((0.4 + 0.3 + 0.0) / 3)  # (1.0-0.6 + 1.0-0.7 + 0)/3
    assert flo <= fog + 1e-9 and fog <= fhi + 1e-9
    pla, plo, phi = plasticity_ci(arrays, n_boot=300)
    assert pla == pytest.approx((1.0 + 1.0 + 0.9) / 3)
    assert plo <= pla + 1e-9 and pla <= phi + 1e-9


# --------------------------------------------------------------------------------------
# Holm / power
# --------------------------------------------------------------------------------------
def test_holm_adjust_known_values():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]) == []
    assert holm_adjust([0.5]) == pytest.approx([0.5])
    with pytest.raises(ValueError):
        holm_adjust([1.2])


def test_required_episodes_monotonicity_and_sanity():
    big = required_episodes(0.8, 0.5)
    small = required_episodes(0.8, 0.65)
    assert 20 <= big <= 60, big          # ~39 for a 0.30 effect
    assert small > big                    # smaller effect needs more episodes
    assert required_episodes(0.5, 0.9, power=0.8) < required_episodes(0.5, 0.9, power=0.9)
    with pytest.raises(ValueError):
        required_episodes(0.7, 0.7)
    with pytest.raises(ValueError):
        required_episodes(1.2, 0.5)


def test_min_detectable_effect_decreases_with_n():
    a = min_detectable_effect(10, 0.5)
    b = min_detectable_effect(100, 0.5)
    assert a > b > 0.0
    # the v0.1 budget could not resolve anything smaller than ~0.4 success points
    assert abs(min_detectable_effect(12, 0.5) - 0.40) < 0.05
    with pytest.raises(ValueError):
        min_detectable_effect(0)


# --------------------------------------------------------------------------------------
# Protocol card
# --------------------------------------------------------------------------------------
def test_protocol_rigorous_guard_and_description():
    with pytest.raises(AssertionError):
        EvalProtocol(episodes_per_task=5, rigorous=True).validate()

    quick = EvalProtocol(episodes_per_task=5, rigorous=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quick.validate()
    assert caught, "a 5-episode protocol must warn about the resolution it cannot claim"
    text = quick.describe(n_tasks=4)
    assert "half-width" in text and "WARNING" in text
    assert quick.to_dict()["half_width_per_task"] == pytest.approx(min_detectable_effect(5), abs=1e-3)

    rigorous = EvalProtocol.rigorous_preset(episodes_per_task=24)
    rigorous.validate()
    assert "24 episodes/task" in rigorous.describe()
    assert protocol_signature(rigorous) != protocol_signature(quick)
    roundtrip = EvalProtocol.from_dict(rigorous.to_dict())
    assert roundtrip.episodes_per_task == 24 and roundtrip.seeds == rigorous.seeds

    with pytest.raises(ValueError):
        EvalProtocol(episodes_per_task=12, seeds=()).validate()


# --------------------------------------------------------------------------------------
# Summaries and comparison
# --------------------------------------------------------------------------------------
def _summary(method: str, seed: int, protocol: EvalProtocol, boost: float = 0.0) -> MethodSummary:
    rng = np.random.default_rng(seed)
    stage_episodes = {}
    for t, name in enumerate(["a", "b"]):
        stages = []
        for s in range(t + 1):
            p = 0.4 + boost + 0.1 * (t == s)
            stages.append(rng.binomial(1, p, size=protocol.episodes_per_task).astype(float))
        stage_episodes[name] = np.stack(stages)
    arrays = [stage_episodes["a"], stage_episodes["b"]]
    acc, lo, hi = accuracy_ci(arrays, n_boot=300, alpha=protocol.alpha)
    fog, flo, fhi = forgetting_ci(arrays, n_boot=300, alpha=protocol.alpha)
    pla, plo, phi = plasticity_ci(arrays, n_boot=300, alpha=protocol.alpha)
    return MethodSummary(
        method=method,
        suite="test",
        protocol=protocol,
        overall_accuracy=acc,
        overall_accuracy_ci=(lo, hi),
        forgetting=fog,
        forgetting_ci=(flo, fhi),
        plasticity=pla,
        plasticity_ci=(plo, phi),
        composite=acc * (1 - fog),
        n_tasks=2,
        n_episodes=2 * protocol.episodes_per_task,
        per_task=[
            {"task": name, "forgetting": float(stage_episodes[name].mean(axis=1).max()
                                               - stage_episodes[name].mean(axis=1)[-1])}
            for name in ("a", "b")
        ],
        stage_episodes=stage_episodes,
        final_episodes={name: arr[-1] for name, arr in stage_episodes.items()},
    )


def test_method_summary_serialisation_and_markdown():
    protocol = EvalProtocol(episodes_per_task=20, seeds=(0,), bootstrap=300, rigorous=False)
    summary = _summary("m", 0, protocol)
    payload = summary.to_dict()
    assert payload["n_episodes"] == 40 and payload["method"] == "m"
    assert payload["overall_accuracy_ci"][0] <= payload["overall_accuracy"] <= payload["overall_accuracy_ci"][1]
    assert "overall_accuracy_ci" in payload and len(payload["overall_accuracy_ci"]) == 2
    md = summary.to_markdown()
    assert "[" in md and "]" in md and "tasks" in md


def test_compare_marks_noise_inconclusive_and_real_shifts_significant():
    protocol = EvalProtocol(episodes_per_task=60, seeds=(0,), bootstrap=400, rigorous=False)
    rng = np.random.default_rng(0)
    # identical outcomes under both methods -> cannot be ranked
    base = rng.binomial(1, 0.5, size=60)
    same = MethodSummary(
        **{**_summary("same", 0, protocol).__dict__,
           "stage_episodes": {"a": np.stack([base, base]), "b": np.stack([base])},
           "final_episodes": {"a": base, "b": base},
           "protocol": protocol}
    )
    ref = MethodSummary(
        **{**_summary("ref", 1, protocol).__dict__,
           "stage_episodes": {"a": np.stack([base, base]), "b": np.stack([base])},
           "final_episodes": {"a": base, "b": base},
           "protocol": protocol}
    )
    better = _summary("better", 2, protocol, boost=0.3)
    rows = compare([ref, same, better], "ref", alpha=0.05)
    assert rows, "compare must return rows"
    by_name = {(r.method, r.metric): r for r in rows}
    same_row = by_name[("same", "accuracy")]
    assert same_row.status == "inconclusive" and same_row.significant is False
    better_row = by_name[("better", "accuracy")]
    assert better_row.delta is not None and better_row.delta > 0.0
    assert better_row.status in {"ok", "inconclusive"}
    if better_row.status == "ok":
        assert better_row.significant and better_row.ci_lo > 0
    # different protocol -> refuse to compare
    other = EvalProtocol(episodes_per_task=10, seeds=(0,), bootstrap=300, rigorous=False)
    with pytest.raises(ValueError):
        compare([ref, _summary("odd", 3, other)], "ref")


def test_compare_not_run_row_is_explicit():
    protocol = EvalProtocol(episodes_per_task=20, seeds=(0,), bootstrap=200, rigorous=False)
    ref = _summary("ref", 0, protocol)
    stub = MethodSummary(
        method="clare", suite="test", protocol=protocol, overall_accuracy=0.0,
        overall_accuracy_ci=(0.0, 0.0), forgetting=0.0, forgetting_ci=(0.0, 0.0),
        plasticity=0.0, plasticity_ci=(0.0, 0.0), composite=0.0, n_tasks=0,
        n_episodes=0, status="not_run", reason="external-not-run",
    )
    rows = compare([ref, stub], "ref")
    not_run = [r for r in rows if r.status == "not_run"]
    assert len(not_run) == 2  # accuracy and forgetting
    assert all(r.delta is None for r in not_run)
    assert not any(r.significant for r in not_run)
