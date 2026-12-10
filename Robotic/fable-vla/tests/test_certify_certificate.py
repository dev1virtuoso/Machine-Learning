"""Tests for the immutable deployment certificate (fable.certify.certificate)."""

import dataclasses
import json

import numpy as np
import pytest

from fable.certify.certificate import (
    STALENESS_MS_DEFAULT,
    AdmissionDecision,
    Certificate,
    TaskBound,
    TaskCertificate,
)
from fable.certify.conformal import ConformalState
from fable.certify.drift import DriftReport
from fable.certify.predictor import TaskStats
from fable.certify.sketch import SpectralSketch, exact_sketch_from_covariance
from fable.deploy.api import CertificateInvalid


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _features(n=400, d=12, seed=0, mean=0.5):
    rng = np.random.default_rng(seed)
    eig = np.linspace(2.0, 0.2, d)
    L = np.diag(eig)
    return rng.standard_normal((n, d)) @ L + mean


def _task_cert(
    task_id=0,
    d=12,
    m=3,
    layer="head",
    seed=0,
    ref_loss=1.0,
    budget=0.5,
    rank=None,
    storage_dtype="float64",
    instruction="pick",
    W_ref=None,
    G=None,
):
    """Build a TaskCertificate plus its dense covariance and reference weights."""
    rng = np.random.default_rng(seed + 1000)
    X = _features(n=400, d=d, seed=seed)
    cov = X.T @ X / X.shape[0]
    sketch = exact_sketch_from_covariance(cov, d if rank is None else rank)
    if storage_dtype != "float64":
        sketch = SpectralSketch.from_dict(
            dataclasses.replace(sketch, storage_dtype=storage_dtype).to_dict()
        )
    if W_ref is None:
        W_ref = rng.normal(size=(m, d)) * 0.3
    if G is None:
        G = rng.normal(size=(m, d)) * 0.1
    stats = TaskStats(
        task_id=task_id, layer=layer, W_ref=W_ref, G=G, sketch=sketch, ref_loss=ref_loss, n=400
    )
    tcert = TaskCertificate(
        task_id=task_id,
        instruction=instruction,
        ref_loss=ref_loss,
        budget=budget,
        stats=stats,
        created_ns=1_000,
        n_samples=400,
    )
    return tcert, cov, X, W_ref, G


def _calibrated_state(alpha=0.1, q=0.2, n=100, updated_ns=1_000):
    return ConformalState(
        alpha=alpha,
        gamma=0.01,
        q=q,
        n=n,
        coverage=0.9,
        residuals=[0.0] * min(n, 50),
        updated_ns=updated_ns,
        status="calibrated",
    )


def _drift(level="alarm", trace_ratio=2.0):
    return DriftReport(
        mean_shift=0.1,
        cov_shift=0.6,
        subspace_angle_deg=20.0,
        trace_ratio=trace_ratio,
        cusum=9.0,
        level=level,
        n_live=128,
        n_registered=128,
        layer="head",
        reason="test",
    )


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------
def test_build_metadata():
    tcert, _, _, _, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, budget_frac=1.0, gate_mode="analytic", now_ns=5_000)
    assert isinstance(cert, Certificate)
    assert cert.version == 1 and cert.status == "active"
    assert cert.created_ns == 5_000
    assert cert.task_ids == [0]
    assert cert.audit["n_tasks"] == 1
    assert cert.audit["digest"] == cert.digest()
    assert cert.verify()
    assert cert.budget_of(0) == pytest.approx(0.5)
    assert cert.status_at(5_000) == "active"
    assert cert.task(0) is tcert
    with pytest.raises(KeyError):
        cert.task(7)
    with pytest.raises(ValueError):
        Certificate.build([tcert], alpha=0.1, gate_mode="nonsense")
    with pytest.raises(ValueError):
        Certificate.build([tcert], alpha=0.1, budget_frac=0.0)
    with pytest.raises(ValueError):
        Certificate.build([tcert, tcert], alpha=0.1)  # duplicate task ids


def test_build_without_conformal_creates_uncalibrated_state():
    tcert, _, _, _, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="conformal")
    assert isinstance(cert.conformal, ConformalState)
    assert cert.conformal.status == "uncalibrated"
    assert cert.conformal.q == 0.0
    assert cert.conformal.alpha == 0.1


def test_empty_certificate_is_vacuously_consistent():
    cert = Certificate.build([], alpha=0.1)
    decision = cert.decide({})
    assert decision.accepted and decision.utilisation == 0.0 and decision.worst_task == -1
    assert decision.per_task == {}
    assert cert.storage_report()["n_tasks"] == 0
    assert cert.verify()


# --------------------------------------------------------------------------------------
# gate modes and per-task references
# --------------------------------------------------------------------------------------
def test_gate_modes_use_the_right_bound():
    tcert, cov, _, W_ref, G = _task_cert()
    rng = np.random.default_rng(2)
    delta = rng.normal(size=W_ref.shape) * 0.05
    weights = {"head": W_ref + delta}
    true_quad = float(np.trace(delta @ cov @ delta.T))
    true_cross = 2.0 * float(np.sum(delta * G))

    analytic = Certificate.build([tcert], alpha=0.1, gate_mode="analytic")
    b_analytic = analytic.decide(weights).per_task[0]
    assert b_analytic.bound == pytest.approx(b_analytic.pred, rel=1e-12)
    assert b_analytic.pred == pytest.approx(true_quad + true_cross, abs=1e-10)
    assert b_analytic.quantile == 0.0

    bound = Certificate.build([tcert], alpha=0.1, gate_mode="bound")
    b_bound = bound.decide(weights).per_task[0]
    assert b_bound.bound == pytest.approx(b_bound.upper, rel=1e-12)
    assert b_bound.bound >= b_analytic.bound

    state = _calibrated_state(q=0.25, updated_ns=1_000)
    conformal = Certificate.build(
        [tcert], alpha=0.1, gate_mode="conformal", conformal=state, now_ns=1_000
    )
    b_conf = conformal.decide(weights, now_ns=1_000).per_task[0]
    assert b_conf.quantile == pytest.approx(0.25, rel=1e-12)
    assert b_conf.bound == pytest.approx(b_conf.pred + 0.25, rel=1e-12)
    assert not b_conf.drift_inflated


def test_bound_of_uses_each_task_reference_weights():
    tcert_a, cov_a, _, W_ref_a, G_a = _task_cert(task_id=0, seed=1)
    tcert_b, cov_b, _, W_ref_b, G_b = _task_cert(task_id=1, seed=2)
    cert = Certificate.build([tcert_a, tcert_b], alpha=0.1, gate_mode="analytic")
    rng = np.random.default_rng(3)
    # One shared candidate W; per-task deviations differ because W_ref differs.
    W = {"head": rng.normal(size=W_ref_a.shape) * 0.3}
    for tid, tcert, cov, W_ref, G in (
        (0, tcert_a, cov_a, W_ref_a, G_a),
        (1, tcert_b, cov_b, W_ref_b, G_b),
    ):
        D = W["head"] - W_ref
        expected = float(np.trace(D @ cov @ D.T)) + 2.0 * float(np.sum(D * G))
        bound = cert.bound_of(tid, W)
        assert bound.pred == pytest.approx(expected, abs=1e-10)
        decision = cert.decide(W)
        assert decision.per_task[tid].bound == pytest.approx(bound.bound, rel=1e-12)


def test_decide_rejects_over_budget_and_reports_utilisation():
    tcert_a, _, _, W_ref_a, _ = _task_cert(task_id=0, seed=4, budget=0.5)
    # the same deployed head is the reference for both tasks
    tcert_b, _, _, _, _ = _task_cert(task_id=1, seed=5, budget=2.0, W_ref=W_ref_a)
    cert = Certificate.build([tcert_a, tcert_b], alpha=0.1, gate_mode="bound")
    small = {"head": W_ref_a + 1e-3}
    decision = cert.decide(small)
    assert isinstance(decision, AdmissionDecision)
    assert decision.accepted and decision.reason == "ok"
    expected = max(b.bound / b.budget for b in decision.per_task.values())
    assert decision.utilisation == pytest.approx(max(expected, 0.0), rel=1e-12)
    assert decision.worst_task == max(
        decision.per_task, key=lambda tid: decision.per_task[tid].utilisation
    )
    huge = {"head": W_ref_a + 5.0}
    rejected = cert.decide(huge, rank=8, step_scale=0.25)
    assert not rejected.accepted and rejected.reason == "budget"
    assert rejected.rank == 8 and rejected.step_scale == pytest.approx(0.25)
    assert rejected.certificate_id == cert.certificate_id
    assert rejected.status == "active"
    assert rejected.latency_ms >= 0.0


def test_missing_layer_is_skipped():
    tcert, _, _, W_ref, _ = _task_cert(layer="head")
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="analytic")
    decision = cert.decide({"other": np.zeros((3, 12))})
    assert decision.accepted and decision.utilisation == 0.0 and decision.per_task == {}
    with pytest.raises(KeyError):
        cert.bound_of(0, {"other": np.zeros((3, 12))})
    with pytest.raises(ValueError):
        cert.decide({"head": np.zeros((4, 12))})  # wrong shape for this task's W_ref


# --------------------------------------------------------------------------------------
# statuses
# --------------------------------------------------------------------------------------
def test_invalidate_is_sticky_and_refuses():
    tcert, _, _, W_ref, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, now_ns=1_000)
    invalid = cert.invalidate("audit failed")
    assert invalid.status_at(1_000) == "invalid"
    assert invalid.version == cert.version + 1
    assert invalid.certificate_id != cert.certificate_id
    decision = invalid.decide({"head": W_ref}, now_ns=1_000)
    assert not decision.accepted and decision.reason == "invalid"
    assert "audit failed" in invalid.audit["invalid_reason"]
    assert cert.status_at(1_000) == "active"  # immutable original


def test_staleness_refuses_and_is_time_based():
    tcert, _, _, W_ref, _ = _task_cert()
    now = 10**12
    state = _calibrated_state(updated_ns=now)
    cert = Certificate.build(
        [tcert], alpha=0.1, gate_mode="conformal", conformal=state, now_ns=now
    )
    assert cert.status_at(now) == "active"
    stale_at = now + int(2 * STALENESS_MS_DEFAULT * 1e6)
    assert cert.status_at(stale_at) == "stale"
    decision = cert.decide({"head": W_ref}, now_ns=stale_at)
    assert not decision.accepted and decision.reason == "stale"
    # An explicitly stale conformal state also refuses.
    stale_state = _calibrated_state(updated_ns=now)
    stale_state = dataclasses.replace(stale_state, status="stale")
    stale_cert = Certificate.build(
        [tcert], alpha=0.1, gate_mode="conformal", conformal=stale_state, now_ns=now
    )
    assert stale_cert.status_at(now) == "stale"


def test_conformal_mode_refuses_uncalibrated_state():
    tcert, _, _, W_ref, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="conformal")
    decision = cert.decide({"head": W_ref})
    assert not decision.accepted and decision.reason == "conformal_uncalibrated"
    # analytic/bound modes do not need calibration
    bound_cert = Certificate.build([tcert], alpha=0.1, gate_mode="bound")
    assert bound_cert.decide({"head": W_ref}).accepted


# --------------------------------------------------------------------------------------
# immutable revisions
# --------------------------------------------------------------------------------------
def test_with_conformal_and_with_drift_are_new_versions():
    tcert, _, _, W_ref, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="conformal", now_ns=1_000)
    original_json = cert.to_json()
    original_id = cert.certificate_id

    state = _calibrated_state(q=0.3, updated_ns=1_000)
    drifted = cert.with_drift(_drift("warn", trace_ratio=3.0))
    calibrated = drifted.with_conformal(state)
    assert calibrated.version == 3
    assert calibrated.certificate_id not in {original_id, drifted.certificate_id}
    assert calibrated.last_drift.level == "warn"
    assert calibrated.conformal.q == 0.3
    assert cert.to_json() == original_json  # the original never changes
    assert cert.conformal.status == "uncalibrated"
    with pytest.raises(ValueError):
        cert.with_conformal(_calibrated_state(alpha=0.2))
    with pytest.raises(TypeError):
        cert.with_drift("not a report")  # type: ignore[arg-type]


def test_drift_alarm_inflates_conformal_bound():
    tcert, _, _, W_ref, _ = _task_cert()
    state = _calibrated_state(q=0.2, updated_ns=1_000)
    cert = Certificate.build(
        [tcert], alpha=0.1, gate_mode="conformal", conformal=state, now_ns=1_000
    )
    rng = np.random.default_rng(8)
    weights = {"head": W_ref + rng.normal(size=W_ref.shape) * 0.05}
    calm = cert.decide(weights, now_ns=1_000).per_task[0]
    alarmed = cert.with_drift(_drift("alarm", trace_ratio=2.0)).decide(weights, now_ns=1_000).per_task[0]
    assert alarmed.drift_inflated
    assert alarmed.bound == pytest.approx(
        alarmed.pred + max(alarmed.pred, 0.0) * (2.0 - 1.0) + 0.2, rel=1e-12
    )
    assert alarmed.bound > calm.bound
    # A warn-level report does not inflate.
    warned = cert.with_drift(_drift("warn", trace_ratio=2.0)).decide(weights, now_ns=1_000).per_task[0]
    assert not warned.drift_inflated
    assert warned.bound == pytest.approx(calm.bound, rel=1e-12)


def test_certificate_is_frozen():
    tcert, _, _, _, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cert.version = 2  # type: ignore[misc]
    taskbound = TaskBound(
        task_id=0, pred=0.0, upper=0.0, quantile=0.0, bound=0.0, budget=1.0, utilisation=0.0
    )
    assert taskbound.to_dict()["task_id"] == 0


# --------------------------------------------------------------------------------------
# persistence and tamper detection
# --------------------------------------------------------------------------------------
def test_json_roundtrip_and_nested_sketch_integrity():
    tcert, _, _, W_ref, _ = _task_cert(storage_dtype="float16")
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="bound", now_ns=1_000)
    raw = cert.to_dict()
    restored = Certificate.from_dict(raw)
    assert restored.to_dict() == raw
    assert restored.certificate_id == cert.certificate_id
    assert restored.status == cert.status
    assert restored.decide({"head": W_ref}).per_task[0].bound == pytest.approx(
        cert.decide({"head": W_ref}).per_task[0].bound, rel=1e-12
    )
    # tampering with a task budget breaks the digest
    tampered = cert.to_dict()
    tampered["tasks"][0]["budget"] = 99.0
    with pytest.raises(CertificateInvalid):
        Certificate.from_dict(tampered)
    # tampering with the nested sketch breaks its own digest first
    tampered = cert.to_dict()
    tampered["tasks"][0]["stats"]["sketch"]["U"][0][0] += 0.5
    with pytest.raises(ValueError):
        Certificate.from_dict(tampered)
    # a removed digest is refused
    broken = dataclasses.replace(cert, audit={})
    with pytest.raises(CertificateInvalid):
        broken.verify()


def test_save_and_load(tmp_path):
    tcert, _, _, W_ref, _ = _task_cert()
    cert = Certificate.build([tcert], alpha=0.1, gate_mode="bound", now_ns=1_000)
    path = cert.save(tmp_path / "nested" / "certificate.json")
    loaded = Certificate.load(path)
    assert loaded.to_json() == cert.to_json()
    assert loaded.decide({"head": W_ref}).accepted == cert.decide({"head": W_ref}).accepted
    with pytest.raises(FileNotFoundError):
        Certificate.load(tmp_path / "missing.json")
    # the stored JSON is valid JSON
    assert json.loads(path.read_text())["gate_mode"] == "bound"


# --------------------------------------------------------------------------------------
# storage report
# --------------------------------------------------------------------------------------
def test_storage_report_d4096_k64():
    d, k, m = 4096, 64, 4
    U = np.zeros((d, k))
    U[np.arange(k), np.arange(k)] = 1.0
    sketch = SpectralSketch(
        U=U,
        lam=np.full(k, 1.0),
        trace=float(d),
        n=1024,
        storage_dtype="float16",
    )
    stats = TaskStats(
        task_id=0,
        layer="head",
        W_ref=np.zeros((m, d)),
        G=np.zeros((m, d)),
        sketch=sketch,
        ref_loss=1.0,
        n=1024,
    )
    tcert = TaskCertificate(
        task_id=0, instruction="pick", ref_loss=1.0, budget=1.0, stats=stats, created_ns=1
    )
    cert = Certificate.build([tcert], alpha=0.1)
    report = cert.storage_report()
    row = report["per_task"][0]
    assert row["dim"] == d and row["rank"] == k and row["storage_dtype"] == "float16"
    assert row["sketch_bytes"] == 2 * (d * k + k) + 8
    assert row["dense_covariance_bytes"] == 8 * d * d
    assert row["ratio"] == pytest.approx(8 * d * d / (2 * (d * k + k) + 8), rel=1e-12)
    assert report["sketch_bytes"] == row["sketch_bytes"]
    assert report["dense_covariance_bytes"] == row["dense_covariance_bytes"]
    assert report["compression_ratio"] > 250.0
    assert report["total_bytes"] == report["sketch_bytes"] + report["aux_bytes"]


def test_storage_report_grows_with_tasks():
    a, _, _, _, _ = _task_cert(task_id=0, seed=1, d=16, rank=8)
    b, _, _, _, _ = _task_cert(task_id=1, seed=2, d=16, rank=8)
    cert = Certificate.build([a, b], alpha=0.1)
    report = cert.storage_report()
    assert report["n_tasks"] == 2
    assert len(report["per_task"]) == 2
    assert report["sketch_bytes"] == sum(r["sketch_bytes"] for r in report["per_task"])
