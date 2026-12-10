"""FABLE certification stack: bounded-gap sketches, drift, conformal, certificate, audit.

This package is the deployment-side evidence chain for a continual-adaptation run.
It is organised as one narrow pipeline::

    SpectrumFitter ──▶ SpectralSketch ──▶ TaskStats ──▶ DeltaPredictor
                                             │
    FeatureMonitor ──▶ DriftReport ──────────┤
    AdaptiveConformal / SplitConformal ──▶ ConformalState
                                             ▼
                                        Certificate ──▶ AdmissionDecision
                                             │
                                             ▼
                                        audit.audit_certificate ──▶ AuditResult

The theory promise lives in :mod:`fable.theory`; this package is the *deployment*
version with bounded-gap sketches (bounded memory, no ``d^2``), drift monitoring and
finite-sample conformal validity.  Every module documents (a) what is guaranteed,
(b) under which assumption, and (c) what is explicitly **not** claimed -- the
certificate is an auditable engineering artifact, not a proof of closed-loop safety.
"""

from __future__ import annotations

from .audit import AuditResult, CertificateAuditor, TaskAudit, audit_certificate  # noqa: F401
from .certificate import (  # noqa: F401
    AdmissionDecision,
    Certificate,
    TaskBound,
    TaskCertificate,
)
from .conformal import AdaptiveConformal, ConformalState, SplitConformal  # noqa: F401
from .drift import Cusum, DriftReport, FeatureMonitor, RegisteredStats  # noqa: F401
from .predictor import Decision, DeltaPrediction, DeltaPredictor, TaskStats  # noqa: F401
from .sketch import (  # noqa: F401
    Prediction,
    SpectralSketch,
    SpectrumFitter,
    estimate_storage_bytes,
    exact_sketch_from_covariance,
)

__all__ = [
    # sketch
    "Prediction",
    "SpectralSketch",
    "SpectrumFitter",
    "exact_sketch_from_covariance",
    "estimate_storage_bytes",
    # predictor
    "TaskStats",
    "DeltaPrediction",
    "Decision",
    "DeltaPredictor",
    # drift
    "RegisteredStats",
    "DriftReport",
    "FeatureMonitor",
    "Cusum",
    # conformal
    "ConformalState",
    "AdaptiveConformal",
    "SplitConformal",
    # certificate
    "TaskCertificate",
    "TaskBound",
    "AdmissionDecision",
    "Certificate",
    # audit
    "TaskAudit",
    "AuditResult",
    "audit_certificate",
    "CertificateAuditor",
]
