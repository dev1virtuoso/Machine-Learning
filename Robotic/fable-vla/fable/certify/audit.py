"""Audit a deployed certificate against measured forgetting.

An admission gate is only trustworthy if its claims are checked.  This module
compares, for one candidate set of effective head weights, the certificate's per-task
bound with the *measured* loss change of that task and grades the result.  It is the
deployment counterpart of the theory calibration in ``fable/analysis/theory_check.py``.

What is guaranteed
------------------
``audit_certificate(cert, weights, measured, alpha=None)`` computes, for every task
that appears in both ``cert`` and ``measured``:

    D_t       = weights[layer] - W_ref_t                 (per task reference)
    pred      = cert bound's analytic prediction (cert.bound_of)
    bound     = the certificate's certified bound in the certificate's gate mode
    measured  = the caller's measured L_t(W) - L_t(W_ref_t)
    error     = bound - measured        (> 0: conservative slack; < 0: violation)
    abs_error = |error|
    rel_error = abs_error / max(|measured|, floor)
    covered   = measured <= bound + numerical tolerance

The report is a pure function of its inputs (no RNG, no I/O) and ``n`` records the
number of audited (task, measurement) pairs.

Verdict thresholds
------------------
``PASS``  coverage ``>= 1 - alpha`` **and** ``max |error| <= 0.25 * mean budget``
          (the bound is both valid and reasonably tight).
``WARN``  coverage ``>= 1 - alpha - 0.1`` (small coverage deficit -- inspect).
``FAIL``  otherwise.
Per task: ``PASS`` if covered and ``|error| <= 0.25 * budget_t``; ``WARN`` if
covered; ``FAIL`` if the measurement exceeded the bound.

Assumptions
-----------
* ``measured`` is the true loss change ``L_t(W) - L_t(W_ref_t)`` of the candidate on
  the audited distribution, computed by the caller from held-out labelled samples.
* ``weights`` is the same candidate that the certificate's bound was computed for
  (``D_t = weights[layer] - W_ref_t``).
* The audited sample is representative of the distribution the caller wants the
  verdict to apply to.

What is explicitly NOT claimed
------------------------------
* ``coverage`` here is *empirical* coverage on the audited sample, not a coverage
  guarantee.  With ``n`` tasks a single violation can move it by ``1/n``; a ``PASS``
  is evidence, not a proof, and a ``FAIL`` is not a refutation of the analytic tier
  (the measurement itself has estimation error).
* ``measured`` is trusted as given.  If it is computed on held-out data from the
  *registered* distribution, the audit checks the registration claim only; if it is
  computed in deployment, the audit is checking a distribution the certificate never
  bounded (see :mod:`fable.certify.drift`).
* The relative error uses a floor (``max(1e-3 * mean_budget, 1e-12)``) because a
  measured delta-loss near zero makes the relative error meaningless, and it uses the
  certificate's bound rather than the closed-loop task success -- success is not
  bounded by anything in this module.
* Auditing does not change the certificate; use ``Certificate.invalidate`` /
  rollback logic elsewhere to act on a bad verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

import numpy as np

from .certificate import Certificate

__all__ = [
    "TaskAudit",
    "AuditResult",
    "audit_certificate",
    "CertificateAuditor",
    "PASS_TOLERANCE_FRAC",
    "WARN_COVERAGE_SLACK",
]

#: ``max |error|`` must be within this fraction of the mean budget for ``PASS``.
PASS_TOLERANCE_FRAC = 0.25
#: Coverage slack still tolerated as ``WARN`` instead of ``FAIL``.
WARN_COVERAGE_SLACK = 0.10
_EPS = 1e-12


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------
@dataclass
class TaskAudit:
    """Audit of one task (or one observation of a task) against its certified bound.

    Sign convention: ``error = bound - measured``, so a positive error means the
    certificate was conservative and a negative error is a coverage violation.
    """

    task_id: int
    pred: float
    upper: float
    bound: float
    measured: float
    error: float
    abs_error: float
    rel_error: float
    covered: bool
    verdict: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": int(self.task_id),
            "pred": float(self.pred),
            "upper": float(self.upper),
            "bound": float(self.bound),
            "measured": float(self.measured),
            "error": float(self.error),
            "abs_error": float(self.abs_error),
            "rel_error": float(self.rel_error),
            "covered": bool(self.covered),
            "verdict": self.verdict,
        }


@dataclass
class AuditResult:
    """Aggregate audit verdict over a set of tasks/observations."""

    tasks: List[TaskAudit]
    coverage: float
    mean_abs_error: float
    max_abs_error: float
    verdict: str
    alpha: float
    n: int

    def __post_init__(self) -> None:
        verdict = str(self.verdict)
        if verdict not in {"PASS", "WARN", "FAIL"}:
            raise ValueError(f"unknown verdict {verdict!r}")
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "tasks", list(self.tasks))
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "coverage", float(self.coverage))
        object.__setattr__(self, "mean_abs_error", float(self.mean_abs_error))
        object.__setattr__(self, "max_abs_error", float(self.max_abs_error))

    def to_dict(self) -> Dict[str, object]:
        return {
            "tasks": [t.to_dict() for t in self.tasks],
            "coverage": float(self.coverage),
            "mean_abs_error": float(self.mean_abs_error),
            "max_abs_error": float(self.max_abs_error),
            "verdict": self.verdict,
            "alpha": float(self.alpha),
            "n": int(self.n),
        }

    def to_markdown(self) -> str:
        """Compact markdown table plus a one-line summary."""
        lines = [
            "| task | pred | upper | bound | measured | error | covered | verdict |",
            "|---:|---:|---:|---:|---:|---:|:---:|:---|",
        ]
        for t in self.tasks:
            lines.append(
                f"| {t.task_id} | {t.pred:.6g} | {t.upper:.6g} | {t.bound:.6g} | "
                f"{t.measured:.6g} | {t.error:+.3g} | {'yes' if t.covered else 'NO'} | {t.verdict} |"
            )
        lines.append("")
        lines.append(
            f"**Coverage {self.coverage:.3f}** (target {1.0 - self.alpha:.3f}) over n={self.n} "
            f"· mean |error| {self.mean_abs_error:.3g} · max |error| {self.max_abs_error:.3g} "
            f"· **verdict {self.verdict}**"
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Verdict logic
# --------------------------------------------------------------------------------------
def _task_verdict(covered: bool, abs_error: float, budget: float) -> str:
    if not covered:
        return "FAIL"
    if abs_error <= PASS_TOLERANCE_FRAC * max(float(budget), _EPS):
        return "PASS"
    return "WARN"


def _aggregate_verdict(coverage: float, max_abs_error: float, mean_budget: float, alpha: float, n: int) -> str:
    if n <= 0:
        return "WARN"
    if coverage >= 1.0 - alpha - 1e-12 and max_abs_error <= PASS_TOLERANCE_FRAC * max(mean_budget, _EPS):
        return "PASS"
    if coverage >= 1.0 - alpha - WARN_COVERAGE_SLACK - 1e-12:
        return "WARN"
    return "FAIL"


def _audit_one(task_id: int, pred: float, upper: float, bound: float, measured: float, budget: float) -> TaskAudit:
    measured = float(measured)
    bound = float(bound)
    tol = 1e-9 * max(abs(bound), abs(measured), 1.0)
    covered = bool(measured <= bound + tol)
    error = float(bound - measured)
    abs_error = float(abs(error))
    floor = max(1e-3 * max(float(budget), _EPS), _EPS)
    rel_error = float(abs_error / max(abs(measured), floor))
    return TaskAudit(
        task_id=int(task_id),
        pred=float(pred),
        upper=float(upper),
        bound=bound,
        measured=measured,
        error=error,
        abs_error=abs_error,
        rel_error=rel_error,
        covered=covered,
        verdict=_task_verdict(covered, abs_error, budget),
    )


def _assemble(audits: List[TaskAudit], budgets: List[float], alpha: float) -> AuditResult:
    n = len(audits)
    if n == 0:
        return AuditResult(
            tasks=[],
            coverage=1.0,
            mean_abs_error=0.0,
            max_abs_error=0.0,
            verdict="WARN",
            alpha=alpha,
            n=0,
        )
    coverage = float(np.mean([a.covered for a in audits]))
    abs_errors = np.asarray([a.abs_error for a in audits], dtype=np.float64)
    mean_abs = float(np.mean(abs_errors))
    max_abs = float(np.max(abs_errors))
    mean_budget = float(np.mean(budgets)) if budgets else 1.0
    verdict = _aggregate_verdict(coverage, max_abs, mean_budget, alpha, n)
    return AuditResult(
        tasks=audits,
        coverage=coverage,
        mean_abs_error=mean_abs,
        max_abs_error=max_abs,
        verdict=verdict,
        alpha=alpha,
        n=n,
    )


# --------------------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------------------
def audit_certificate(
    cert: Certificate,
    weights: Mapping[str, np.ndarray],
    measured: Mapping[int, float],
    alpha: Optional[float] = None,
) -> AuditResult:
    """Audit ``cert`` for candidate effective head weights against measured loss changes.

    ``weights`` maps layer -> ``W = W_base + D`` (``(m, d)``, the same candidate for
    every task); ``measured`` maps task_id -> measured ``L_t(W) - L_t(W_ref_t)``.
    Tasks whose layer is absent from ``weights`` or which are missing from
    ``measured`` are not audited (``n`` counts only audited pairs).
    """
    if not isinstance(cert, Certificate):
        raise TypeError("cert must be a Certificate")
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping layer -> W")
    if not isinstance(measured, Mapping):
        raise ValueError("measured must be a mapping task_id -> float")
    target_alpha = cert.alpha if alpha is None else float(alpha)
    if not 0.0 < target_alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    audits: List[TaskAudit] = []
    budgets: List[float] = []
    for tcert in cert.tasks:
        task_id = int(tcert.task_id)
        if task_id not in measured:
            continue
        if tcert.stats.layer not in weights:
            continue
        value = float(measured[task_id])
        if not math.isfinite(value):
            raise ValueError(f"measured value for task {task_id} is not finite")
        bound = cert.bound_of(task_id, weights)
        audits.append(
            _audit_one(task_id, bound.pred, bound.upper, bound.bound, value, bound.budget)
        )
        budgets.append(bound.budget)
    return _assemble(audits, budgets, target_alpha)


class CertificateAuditor:
    """Accumulate ``(task, measured)`` observations across episodes and audit them.

    The candidate ``weights`` are fixed at construction: the auditor answers "how did
    *this* candidate's certificate behave over the measurements collected so far?".
    One audit row is produced per observation (a task observed in several episodes
    appears several times), which keeps the empirical coverage estimate honest
    instead of collapsing repeated measurements into one row.
    """

    def __init__(
        self,
        cert: Certificate,
        weights: Mapping[str, np.ndarray],
        alpha: Optional[float] = None,
    ) -> None:
        if not isinstance(cert, Certificate):
            raise TypeError("cert must be a Certificate")
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping layer -> W")
        self.cert = cert
        self.weights = dict(weights)
        self.alpha = cert.alpha if alpha is None else float(alpha)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self._observations: List[tuple[int, float]] = []
        self._bounds: Dict[int, object] = {}

    @property
    def n_observations(self) -> int:
        return len(self._observations)

    @property
    def observed_tasks(self) -> List[int]:
        return sorted({int(t) for t, _ in self._observations})

    def bound_for(self, task_id: int):
        """Cached certificate bound for ``task_id`` under the fixed candidate."""
        task_id = int(task_id)
        if task_id not in self._bounds:
            self._bounds[task_id] = self.cert.bound_of(task_id, self.weights)
        return self._bounds[task_id]

    def observe(self, task_id: int, measured_delta_loss: float) -> None:
        """Record one measured ``L_t(W) - L_t(W_ref_t)`` for ``task_id``."""
        value = float(measured_delta_loss)
        if not math.isfinite(value):
            raise ValueError("measured_delta_loss must be finite")
        self.bound_for(int(task_id))  # fail fast on an unknown task / missing layer
        self._observations.append((int(task_id), value))

    def reset(self) -> None:
        self._observations = []

    def result(self) -> AuditResult:
        """Audit every observation collected so far."""
        audits: List[TaskAudit] = []
        budgets: List[float] = []
        for task_id, measured in self._observations:
            bound = self.bound_for(task_id)
            audits.append(
                _audit_one(task_id, bound.pred, bound.upper, bound.bound, measured, bound.budget)
            )
            budgets.append(bound.budget)
        return _assemble(audits, budgets, self.alpha)
