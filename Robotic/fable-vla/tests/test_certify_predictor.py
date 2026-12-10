"""Tests for the deployment forgetting predictor (fable.certify.predictor)."""

import numpy as np
import pytest

from fable.certify.predictor import (
    Decision,
    DeltaPredictor,
    DeltaPrediction,
    TaskStats,
)
from fable.certify.sketch import exact_sketch_from_covariance


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _data(n=300, d=16, seed=0, mean=0.3):
    rng = np.random.default_rng(seed)
    eig = np.linspace(2.0, 0.2, d)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    L = q @ np.diag(eig)
    return rng.standard_normal((n, d)) @ L.T + mean


def _stats(task_id=0, layer="head", d=16, m=3, seed=0, rank=None, n=300):
    rng = np.random.default_rng(seed + 100)
    X = _data(n=n, d=d, seed=seed)
    cov = X.T @ X / n
    sketch = exact_sketch_from_covariance(cov, d if rank is None else rank)
    W_ref = rng.normal(size=(m, d)) * 0.3
    G = rng.normal(size=(m, d)) * 0.1
    return TaskStats(
        task_id=task_id,
        layer=layer,
        W_ref=W_ref,
        G=G,
        sketch=sketch,
        ref_loss=1.0,
        n=n,
    ), cov


def _dense_prediction(cov, D, G):
    quad = float(np.trace(D @ cov @ D.T))
    cross = 2.0 * float(np.sum(D * G))
    return quad + cross, quad, cross


# --------------------------------------------------------------------------------------
# prediction equals dense float64 math
# --------------------------------------------------------------------------------------
def test_predict_equals_dense_math_on_exact_sketches():
    tasks = []
    covs = {}
    for seed in range(4):
        stats, cov = _stats(task_id=seed, seed=seed)
        tasks.append(stats)
        covs[seed] = cov
    predictor = DeltaPredictor(tasks)
    rng = np.random.default_rng(7)
    for _ in range(25):
        D = rng.normal(size=(3, 16)) * 0.25
        out = predictor.predict({"head": D})
        assert set(out) == {0, 1, 2, 3}
        for tid, dp in out.items():
            true_pred, true_quad, true_cross = _dense_prediction(covs[tid], D, tasks[tid].G)
            assert dp.pred == pytest.approx(true_pred, abs=1e-11)
            assert dp.cross == pytest.approx(true_cross, abs=1e-11)
            assert dp.upper >= true_pred - 1e-11
            assert dp.gap >= -1e-12
            assert dp.layer == "head"


def test_missing_layer_and_extra_layer():
    stats, _ = _stats()
    predictor = DeltaPredictor([stats])
    # Registered layer absent from the query: every task contributes zero.
    assert predictor.predict({})[0].pred == 0.0
    assert predictor.predict({"other": np.zeros((3, 16))})[0].upper == 0.0
    # Extra layers in the query are ignored.
    out = predictor.predict({"head": np.zeros((3, 16)), "extra": np.ones((3, 16))})
    assert out[0].upper == 0.0


def test_multi_layer_task_aggregates_and_labels():
    a, _ = _stats(task_id=0, layer="l1", seed=1)
    b, _ = _stats(task_id=0, layer="l2", seed=2)
    predictor = DeltaPredictor([a, b])
    rng = np.random.default_rng(3)
    d1 = rng.normal(size=(3, 16)) * 0.2
    d2 = rng.normal(size=(3, 16)) * 0.2
    out = predictor.predict({"l1": d1, "l2": d2})[0]
    single = DeltaPredictor([a]).predict({"l1": d1})[0]
    assert out.layer == "l1+l2"
    assert out.pred == pytest.approx(single.pred + b.sketch.predict(d2, b.G).pred, rel=1e-12)
    # The cross terms are first summed and then charged by one absolute value.
    assert out.upper == pytest.approx(
        out.pred - out.cross + out.residual + abs(out.cross), rel=1e-12
    )
    assert out.upper <= single.upper + b.sketch.predict(d2, b.G).upper + 1e-12


def test_predict_validates_shapes_and_finiteness():
    stats, _ = _stats()
    predictor = DeltaPredictor([stats])
    with pytest.raises(ValueError):
        predictor.predict({"head": np.zeros((3, 15))})
    with pytest.raises(ValueError):
        predictor.predict({"head": np.full((3, 16), np.nan)})
    with pytest.raises(ValueError):
        predictor.predict(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# decisions
# --------------------------------------------------------------------------------------
def test_decide_budget_and_worst_task():
    rng = np.random.default_rng(4)
    tasks = []
    for seed in range(3):
        stats, _ = _stats(task_id=seed, seed=seed)
        tasks.append(stats)
    predictor = DeltaPredictor(tasks)
    D = rng.normal(size=(3, 16)) * 0.25
    preds = predictor.predict({"head": D})
    budgets = {tid: 10.0 for tid in preds}
    decision = predictor.decide({"head": D}, budgets, rank=4, step_scale=0.5)
    assert isinstance(decision, Decision)
    assert decision.accepted
    assert decision.reason == "ok"
    expected_util, expected_worst = max((p.upper / budgets[t], t) for t, p in preds.items())
    assert decision.utilisation == pytest.approx(expected_util, rel=1e-12)
    assert decision.worst_task == expected_worst
    assert decision.rank == 4 and decision.step_scale == 0.5
    assert decision.latency_ms >= 0.0

    tight = {tid: 1e-6 for tid in preds}
    rejected = predictor.decide({"head": D}, tight)
    assert not rejected.accepted
    assert rejected.reason == "budget"
    assert rejected.worst_task in preds

    with pytest.raises(ValueError):
        predictor.decide({"head": D}, {0: 1.0})  # missing budgets
    with pytest.raises(ValueError):
        predictor.decide({"head": D}, {0: 0.0, 1: 1.0, 2: 1.0})  # non-positive budget


def test_decide_empty_predictor():
    predictor = DeltaPredictor([])
    decision = predictor.decide({}, {})
    assert decision.accepted and decision.utilisation == 0.0 and decision.worst_task == -1
    assert predictor.predict({}) == {}


# --------------------------------------------------------------------------------------
# growth bound
# --------------------------------------------------------------------------------------
def test_growth_bound_is_a_valid_arrival_bound():
    rng = np.random.default_rng(5)
    stats, cov = _stats(seed=5)
    predictor = DeltaPredictor([stats])
    for _ in range(200):
        D = rng.normal(size=(3, 16)) * 0.3
        sigma_max = float(np.linalg.norm(D, ord=2))
        fro = float(np.linalg.norm(D, ord="fro"))
        bound = predictor.growth_bound(0, sigma_max, fro)
        upper = stats.sketch.predict(D, stats.G).upper
        assert bound + 1e-11 >= upper
        # and it is genuinely a bound on the true forgetting, signed or absolute
        true_abs = abs(_dense_prediction(cov, D, stats.G)[0])
        assert bound + 1e-11 >= true_abs


def test_growth_bound_validation():
    stats, _ = _stats()
    predictor = DeltaPredictor([stats])
    assert predictor.growth_bound(0, 0.0, 0.0) == 0.0
    with pytest.raises(KeyError):
        predictor.growth_bound(99, 1.0, 1.0)
    with pytest.raises(ValueError):
        predictor.growth_bound(0, -1.0, 1.0)
    with pytest.raises(ValueError):
        predictor.growth_bound(0, np.nan, 1.0)


# --------------------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------------------
def test_taskstats_roundtrip_and_nbytes():
    stats, _ = _stats(d=16, rank=8)
    raw = stats.to_dict()
    restored = TaskStats.from_dict(raw)
    assert restored.to_dict() == raw
    assert np.array_equal(restored.W_ref, stats.W_ref)
    assert np.array_equal(restored.G, stats.G)
    assert restored.sketch.rank == 8
    assert stats.nbytes() == restored.nbytes()
    assert stats.nbytes() > stats.sketch.nbytes()


def test_taskstats_validation():
    stats, _ = _stats()
    with pytest.raises(ValueError):
        TaskStats(
            task_id=0,
            layer="head",
            W_ref=np.zeros((3, 15)),
            G=np.zeros((3, 15)),
            sketch=stats.sketch,
            ref_loss=1.0,
        )
    with pytest.raises(ValueError):
        TaskStats(
            task_id=0,
            layer="head",
            W_ref=np.zeros((3, 16)),
            G=np.zeros((4, 16)),
            sketch=stats.sketch,
            ref_loss=1.0,
        )
    with pytest.raises(TypeError):
        DeltaPredictor([object()])  # type: ignore[list-item]


def test_prediction_records_are_serialisable():
    stats, _ = _stats()
    predictor = DeltaPredictor([stats])
    out = predictor.predict({"head": np.zeros((3, 16))})
    assert isinstance(out[0], DeltaPrediction)
    payload = out[0].to_dict()
    assert payload["task_id"] == 0 and payload["layer"] == "head"
    assert isinstance(predictor.decide({"head": np.zeros((3, 16))}, {0: 1.0}), Decision)
