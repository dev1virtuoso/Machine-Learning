"""Tests for certificate auditing (fable.certify.audit)."""

import numpy as np
import pytest

from fable.certify.audit import (
    PASS_TOLERANCE_FRAC,
    AuditResult,
    CertificateAuditor,
    TaskAudit,
    audit_certificate,
)
from fable.certify.certificate import Certificate, TaskCertificate
from fable.certify.predictor import TaskStats
from fable.certify.sketch import exact_sketch_from_covariance


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _task_cert(task_id=0, d=8, m=2, seed=0, ref_loss=1.0, budget=1.0, W_ref=None):
    rng = np.random.default_rng(seed + 500)
    X = rng.standard_normal((200, d)) @ np.diag(np.linspace(2.0, 0.3, d)) + 0.5
    cov = X.T @ X / X.shape[0]
    sketch = exact_sketch_from_covariance(cov, d)
    if W_ref is None:
        W_ref = rng.normal(size=(m, d)) * 0.3
    G = rng.normal(size=(m, d)) * 0.1
    stats = TaskStats(
        task_id=task_id, layer="head", W_ref=W_ref, G=G, sketch=sketch, ref_loss=ref_loss, n=200
    )
    return TaskCertificate(
        task_id=task_id,
        instruction="pick",
        ref_loss=ref_loss,
        budget=budget,
        stats=stats,
        created_ns=1,
    )


def _cert_and_weights(n_tasks=3, budget=1.0, seed=0, delta_scale=0.05):
    rng = np.random.default_rng(seed)
    W_ref = rng.normal(size=(2, 8)) * 0.3
    tasks = [
        _task_cert(task_id=i, seed=i, budget=budget, W_ref=W_ref) for i in range(n_tasks)
    ]
    cert = Certificate.build(tasks, alpha=0.1, gate_mode="analytic")
    weights = {"head": W_ref + rng.normal(size=W_ref.shape) * delta_scale}
    return cert, weights


# --------------------------------------------------------------------------------------
# PASS / WARN / FAIL paths
# --------------------------------------------------------------------------------------
def test_audit_pass_path():
    cert, weights = _cert_and_weights(n_tasks=4, budget=1.0)
    measured = {tid: cert.bound_of(tid, weights).pred for tid in cert.task_ids}
    result = audit_certificate(cert, weights, measured)
    assert isinstance(result, AuditResult)
    assert result.n == 4
    assert result.coverage == pytest.approx(1.0)
    assert result.max_abs_error <= 1e-10
    assert result.verdict == "PASS"
    assert all(task.verdict == "PASS" for task in result.tasks)
    assert all(task.covered for task in result.tasks)
    assert result.to_dict()["verdict"] == "PASS"
    markdown = result.to_markdown()
    assert "| task |" in markdown and "verdict PASS" in markdown
    assert markdown.count("| 0 |") >= 1


def test_audit_fail_path():
    cert, weights = _cert_and_weights(n_tasks=3)
    measured = {tid: cert.bound_of(tid, weights).bound + 10.0 for tid in cert.task_ids}
    result = audit_certificate(cert, weights, measured)
    assert result.coverage == 0.0
    assert result.verdict == "FAIL"
    assert all(task.verdict == "FAIL" for task in result.tasks)
    assert all(not task.covered for task in result.tasks)


def test_audit_warn_path_coverage_deficit():
    cert, weights = _cert_and_weights(n_tasks=10, budget=1.0)
    measured = {}
    for idx, tid in enumerate(cert.task_ids):
        bound = cert.bound_of(tid, weights).bound
        measured[tid] = bound if idx < 8 else bound + 1.0
    result = audit_certificate(cert, weights, measured)
    assert result.coverage == pytest.approx(0.8)
    assert result.verdict == "WARN"  # 1-alpha-0.1 <= 0.8 < 1-alpha


def test_audit_warn_path_loose_bound():
    cert, weights = _cert_and_weights(n_tasks=2, budget=1.0)
    measured = {}
    for tid in cert.task_ids:
        bound = cert.bound_of(tid, weights).bound
        measured[tid] = bound - 5.0  # very conservative: covered but not tight
    result = audit_certificate(cert, weights, measured)
    assert result.coverage == 1.0
    assert result.max_abs_error == pytest.approx(5.0)
    assert result.verdict == "WARN"
    assert all(task.verdict == "WARN" for task in result.tasks)
    assert all(task.covered for task in result.tasks)
    # tolerance is relative to the mean budget
    assert PASS_TOLERANCE_FRAC == 0.25


def test_audit_error_sign_convention_and_rel_error():
    cert, weights = _cert_and_weights(n_tasks=1, budget=2.0)
    tid = cert.task_ids[0]
    bound = cert.bound_of(tid, weights)
    audit = audit_certificate(cert, weights, {tid: bound.pred - 2.0}).tasks[0]
    assert isinstance(audit, TaskAudit)
    assert audit.error == pytest.approx(bound.pred - (bound.pred - 2.0), rel=1e-12)
    assert audit.error > 0.0  # conservative
    assert audit.covered
    expected_measured = bound.pred - 2.0
    assert audit.rel_error == pytest.approx(
        abs(audit.error) / max(abs(expected_measured), 1e-3 * bound.budget), rel=1e-12
    )
    # measured near zero -> the relative-error floor keeps it finite
    tiny = audit_certificate(cert, weights, {tid: 0.0}).tasks[0]
    assert np.isfinite(tiny.rel_error)
    assert tiny.rel_error <= 1e6


def test_audit_skips_missing_layers_and_measured_entries():
    cert, weights = _cert_and_weights(n_tasks=2)
    # no measured values -> nothing to audit
    empty = audit_certificate(cert, weights, {})
    assert empty.n == 0 and empty.verdict == "WARN" and empty.coverage == 1.0
    # candidate does not touch the registered layer -> nothing to audit
    skipped = audit_certificate(cert, {"other": np.zeros((2, 8))}, {0: 0.0})
    assert skipped.n == 0 and skipped.verdict == "WARN"
    # alpha override is honoured
    measured = {tid: cert.bound_of(tid, weights).bound + 1.0 for tid in cert.task_ids}
    assert audit_certificate(cert, weights, measured, alpha=0.5).alpha == 0.5


# --------------------------------------------------------------------------------------
# accumulator
# --------------------------------------------------------------------------------------
def test_certificate_auditor_accumulates_observations():
    cert, weights = _cert_and_weights(n_tasks=2)
    auditor = CertificateAuditor(cert, weights, alpha=0.1)
    assert auditor.n_observations == 0 and auditor.observed_tasks == []
    tid0, tid1 = cert.task_ids
    auditor.observe(tid0, cert.bound_of(tid0, weights).pred)
    auditor.observe(tid1, cert.bound_of(tid1, weights).pred)
    auditor.observe(tid0, cert.bound_of(tid0, weights).bound + 1.0)
    assert auditor.n_observations == 3
    assert auditor.observed_tasks == [tid0, tid1]
    result = auditor.result()
    assert result.n == 3
    assert result.coverage == pytest.approx(2.0 / 3.0)
    assert result.verdict == "FAIL"
    assert len(result.tasks) == 3  # one row per observation
    assert np.isfinite(result.mean_abs_error)
    assert isinstance(result.to_dict(), dict)
    assert "verdict" in result.to_markdown().lower()
    with pytest.raises(KeyError):
        auditor.observe(99, 0.0)
    with pytest.raises(ValueError):
        auditor.observe(tid0, float("nan"))
    auditor.reset()
    assert auditor.n_observations == 0
    assert auditor.result().verdict == "WARN"


def test_auditor_bound_is_cached_and_matches_certificate():
    cert, weights = _cert_and_weights(n_tasks=2)
    auditor = CertificateAuditor(cert, weights)
    tid = cert.task_ids[0]
    cached = auditor.bound_for(tid)
    assert cached is auditor.bound_for(tid)
    direct = cert.bound_of(tid, weights)
    assert cached.bound == pytest.approx(direct.bound, rel=1e-12)
    with pytest.raises(TypeError):
        CertificateAuditor("not a cert", weights)  # type: ignore[arg-type]


def test_audit_result_validation():
    with pytest.raises(ValueError):
        AuditResult(
            tasks=[], coverage=1.0, mean_abs_error=0.0, max_abs_error=0.0,
            verdict="MAYBE", alpha=0.1, n=0,
        )
