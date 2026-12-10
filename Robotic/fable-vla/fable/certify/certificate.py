"""Immutable, auditable forgetting certificate for a deployed task stream.

A certificate freezes, for every previous task, the deployment summary that the
admission gate reasons about (:class:`~fable.certify.predictor.TaskStats`), the
declared per-task budget, the conformal calibration, and the last drift verdict.  It
is built once at a task boundary, never mutated afterwards, and its ``with_*``
methods publish a *new* version (new ``certificate_id``) so that every adapter
version in the field can be traced back to the exact summary it was admitted under.

Candidate convention
-------------------
``decide``/``bound_of`` take the **candidate effective head weights**
``weights: Mapping[str, np.ndarray]`` with ``weights[layer] = W_base + D`` ``(m, d)``
-- the matrix that would actually be applied, the *same* candidate for every task.
Per task the deviation is formed internally as ``D_t = weights[layer] - W_ref_t``
(reference weights, residual correlation and sketch are stored per task), so one
candidate can be checked against ``T`` different reference points.  A layer missing
from ``weights`` contributes nothing for the tasks registered on it, and those tasks
are skipped from the utilisation maximum (they are not silently treated as certified).

Gate modes
----------
``gate_mode`` selects what "the bound" means for one admission decision:

``"analytic"``   bound = ``pred`` = ``tr(D_t Sigma_hat_t D_t^T) + 2 tr(D_t G_t^T)``
                 -- the signed Theorem-1 value for the registered/sketched
                 distribution.
``"bound"``      bound = ``upper`` = ``pred`` with the tail mass and the cross term
                 charged by absolute value -- valid for any ``D``, conservative.
``"conformal"``  bound = ``pred + q_effective`` (``+ trace_ratio inflation`` if the
                 last drift report is an alarm).  ``q_effective`` is the ACI quantile
                 of the measured residuals; this is the only mode that can claim
                 deployment coverage, and only under the conformal assumptions
                 documented in :mod:`fable.certify.conformal`.

In every mode ``utilisation = max_t bound_t / budget_t`` (clamped at zero) and the
step is admitted iff ``utilisation <= 1`` **and** the certificate status at
``now_ns`` is usable.  ``"invalid"`` and ``"stale"`` statuses always refuse; so does
``"conformal"`` mode while the conformal state is still ``"uncalibrated"`` (a zero
quantile would silently over-claim).

What is guaranteed
------------------
* The certificate is a *content-addressed, tamper-evident* record: a sha256 digest
  over the task statistics is stored in ``audit`` and re-verified by ``from_dict`` /
  ``verify``; ``save``/``load`` round-trip the whole object losslessly (float64
  preserved through JSON).
* Every admission decision is a pure function of ``(certificate, weights, rank,
  step_scale, now_ns)``: no hidden state, no RNG, no I/O, so a stored decision can be
  replayed exactly.
* In ``"analytic"``/``"bound"`` mode the per-task bound is the bound of
  :mod:`fable.certify.predictor`; in ``"conformal"`` mode it is additionally
  calibrated on measured residuals.

Assumptions
-----------
* The identity guarded per task/layer is the linear-head identity (frozen inputs,
  same layer input distribution as at registration); ``W_ref_t``, ``G_t`` and the
  sketch are the frozen summaries of task ``t``.
* The gate's candidate is a *committed* weight matrix ``W``; the caller forms it
  before asking, so no optimiser state is part of the decision.
* ``budget_frac`` and the per-task budgets are declared by the caller and are the
  stability/plasticity trade-off, not something the certificate can verify.
* In ``"conformal"`` mode the conformal state's assumptions hold (see
  :mod:`fable.certify.conformal`) and labels arrive often enough to keep it
  non-stale.

What is explicitly NOT claimed
------------------------------
* The certificate does **not** bound closed-loop task success, only the regression
  loss of the adapted linear layer on the registered feature distribution.
* It does not bound the *deployment* distribution: the registered summary is stale
  the moment features drift.  Drift raises a flag and the conformal tier is what
  provides deployment coverage (under its own assumptions).  A ``"warn"`` drift level
  is recorded but (by design, see :class:`~fable.deploy.config.DriftConfig`) does not
  inflate the bound; only ``"alarm"`` does.
* A certificate is not a proof of safety: the gate constrains a scalar regression
  loss, and refusal is always available.  Nothing here certifies the robot's
  closed-loop behaviour.
* Budgets are *declared* by the caller (``budget_frac`` times the reference loss by
  convention); the certificate does not choose them and an over-large budget
  certifies less, not more.
* The ``status_at`` staleness rule is time-based; it does not know whether the robot
  was actually running.  A clock jump can both hide and invent staleness.

Immutability and performance
----------------------------
The dataclass is frozen; ``with_*`` return copies built with :func:`dataclasses.replace`.
All math is float64; ``decide`` is O(tasks * m * d * k) and reports its own
``latency_ms`` (measured with ``perf_counter``), never a configured estimate.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from .conformal import ConformalState
from .drift import DriftReport
from .predictor import TaskStats

__all__ = [
    "TaskCertificate",
    "TaskBound",
    "AdmissionDecision",
    "Certificate",
    "STALENESS_MS_DEFAULT",
]

#: Default certificate-level staleness horizon (``ConformalConfig.staleness_ms``).
STALENESS_MS_DEFAULT = 60000.0
_EPS = 1e-12
_GATE_MODES = ("analytic", "bound", "conformal")


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------
def _certificate_invalid(message: str) -> Exception:
    """Build the deployment ``CertificateInvalid`` error without a hard import cycle."""
    try:  # pragma: no cover - exercised through the public path in tests
        from ..deploy.api import CertificateInvalid

        return CertificateInvalid(message)
    except Exception:  # pragma: no cover - deploy.api is always importable in-tree
        return ValueError(message)


# --------------------------------------------------------------------------------------
# Ids and integrity
# --------------------------------------------------------------------------------------
def _derive_id(*parts: object) -> str:
    """Short deterministic id from JSON-serialisable parts."""
    h = hashlib.sha256()
    for part in parts:
        h.update(json.dumps(part, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def _tasks_digest(tasks: Sequence["TaskCertificate"]) -> str:
    """sha256 over the canonical task statistics (the certificate's integrity anchor)."""
    h = hashlib.sha256()
    h.update(b"fable.certify.Certificate.tasks/1")
    for tcert in sorted(tasks, key=lambda t: (int(t.task_id), str(t.stats.layer))):
        payload = json.dumps(tcert.to_dict(), sort_keys=True, separators=(",", ":"))
        h.update(payload.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Task-level records
# --------------------------------------------------------------------------------------
@dataclass
class TaskCertificate:
    """One registered task inside a certificate.

    ``stats`` is the frozen ``(task, layer)`` summary; ``budget`` is the *declared*
    absolute budget in loss units (the certificate's ``budget_frac`` scales it), and
    ``last_drift`` the drift verdict recorded when the task was registered.
    """

    task_id: int
    instruction: str
    ref_loss: float
    budget: float
    stats: TaskStats
    created_ns: int
    n_samples: int = 0
    last_drift: Optional[DriftReport] = None

    def __post_init__(self) -> None:
        if not isinstance(self.stats, TaskStats):
            raise TypeError("TaskCertificate.stats must be a TaskStats")
        if int(self.stats.task_id) != int(self.task_id):
            raise ValueError(
                f"TaskCertificate task_id {self.task_id} != stats.task_id {self.stats.task_id}"
            )
        ref_loss = float(self.ref_loss)
        if not np.isfinite(ref_loss) or ref_loss < 0.0:
            raise ValueError("ref_loss must be finite and >= 0")
        budget = float(self.budget)
        if not np.isfinite(budget):
            raise ValueError("budget must be finite")
        if self.last_drift is not None and not isinstance(self.last_drift, DriftReport):
            raise TypeError("last_drift must be a DriftReport or None")
        object.__setattr__(self, "task_id", int(self.task_id))
        object.__setattr__(self, "instruction", str(self.instruction))
        object.__setattr__(self, "ref_loss", ref_loss)
        object.__setattr__(self, "budget", budget)
        object.__setattr__(self, "created_ns", int(self.created_ns))
        object.__setattr__(self, "n_samples", int(self.n_samples))

    def nbytes(self) -> int:
        return int(self.stats.nbytes() + 256)

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": int(self.task_id),
            "instruction": self.instruction,
            "ref_loss": float(self.ref_loss),
            "budget": float(self.budget),
            "stats": self.stats.to_dict(),
            "created_ns": int(self.created_ns),
            "n_samples": int(self.n_samples),
            "last_drift": None if self.last_drift is None else self.last_drift.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "TaskCertificate":
        if not isinstance(raw, Mapping):
            raise ValueError("TaskCertificate.from_dict expects a mapping")
        try:
            drift_raw = raw.get("last_drift")
            return cls(
                task_id=int(raw["task_id"]),
                instruction=str(raw.get("instruction", "")),
                ref_loss=float(raw["ref_loss"]),
                budget=float(raw["budget"]),
                stats=TaskStats.from_dict(raw["stats"]),  # type: ignore[arg-type]
                created_ns=int(raw.get("created_ns", 0)),
                n_samples=int(raw.get("n_samples", 0)),
                last_drift=None if drift_raw is None else DriftReport.from_dict(drift_raw),  # type: ignore[arg-type]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed TaskCertificate payload: {exc}") from exc


# --------------------------------------------------------------------------------------
# Decision records
# --------------------------------------------------------------------------------------
@dataclass
class TaskBound:
    """The certified bound of one task at one decision, plus its budget ratio.

    ``quantile`` is the staleness-inflated conformal quantile used (0 in
    ``analytic``/``bound`` mode).  ``drift_inflated`` records that the drift alarm
    path multiplied the analytic prediction by ``trace_ratio``.
    """

    task_id: int
    pred: float
    upper: float
    quantile: float
    bound: float
    budget: float
    utilisation: float
    drift_inflated: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": int(self.task_id),
            "pred": float(self.pred),
            "upper": float(self.upper),
            "quantile": float(self.quantile),
            "bound": float(self.bound),
            "budget": float(self.budget),
            "utilisation": float(self.utilisation),
            "drift_inflated": bool(self.drift_inflated),
        }


@dataclass
class AdmissionDecision:
    """Outcome of one admission query against a certificate."""

    accepted: bool
    utilisation: float
    worst_task: int
    per_task: Dict[int, TaskBound]
    rank: int = 0
    step_scale: float = 1.0
    reason: str = "ok"
    latency_ms: float = 0.0
    certificate_id: str = ""
    status: str = ""

    @property
    def utilisation_excess(self) -> float:
        return max(float(self.utilisation) - 1.0, 0.0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "accepted": bool(self.accepted),
            "utilisation": float(self.utilisation),
            "worst_task": int(self.worst_task),
            "per_task": {int(k): v.to_dict() for k, v in sorted(self.per_task.items())},
            "rank": int(self.rank),
            "step_scale": float(self.step_scale),
            "reason": self.reason,
            "latency_ms": float(self.latency_ms),
            "certificate_id": self.certificate_id,
            "status": self.status,
        }


# --------------------------------------------------------------------------------------
# Certificate
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Certificate:
    """Immutable deployment certificate (see the module docstring for semantics)."""

    certificate_id: str
    version: int
    created_ns: int
    alpha: float
    budget_frac: float
    gate_mode: str
    tasks: List[TaskCertificate]
    conformal: ConformalState
    last_drift: Optional[DriftReport]
    status: str
    audit: Dict[str, object]
    # Extra deployment knobs (trailing defaults; part of the frozen content so that a
    # deserialised certificate decides exactly like the one that was built).
    staleness_ms: float = STALENESS_MS_DEFAULT
    inflate_per_stale: float = 0.0

    def __post_init__(self) -> None:
        mode = str(self.gate_mode)
        if mode not in _GATE_MODES:
            raise ValueError(f"unknown gate_mode {mode!r}; expected one of {_GATE_MODES}")
        alpha = float(self.alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        budget_frac = float(self.budget_frac)
        if not np.isfinite(budget_frac) or budget_frac <= 0.0:
            raise ValueError("budget_frac must be finite and > 0")
        if not isinstance(self.conformal, ConformalState):
            raise TypeError("conformal must be a ConformalState")
        if abs(float(self.conformal.alpha) - alpha) > 1e-12:
            raise ValueError("conformal state alpha does not match the certificate alpha")
        tasks = list(self.tasks)
        seen = set()
        for tcert in tasks:
            if not isinstance(tcert, TaskCertificate):
                raise TypeError("tasks must contain TaskCertificate objects")
            if tcert.task_id in seen:
                raise ValueError(f"duplicate task_id {tcert.task_id} in certificate")
            seen.add(tcert.task_id)
        if self.last_drift is not None and not isinstance(self.last_drift, DriftReport):
            raise TypeError("last_drift must be a DriftReport or None")
        staleness_ms = float(self.staleness_ms)
        if staleness_ms < 0.0 or not np.isfinite(staleness_ms):
            raise ValueError("staleness_ms must be finite and >= 0")
        inflate = float(self.inflate_per_stale)
        if inflate < 0.0 or not np.isfinite(inflate):
            raise ValueError("inflate_per_stale must be finite and >= 0")
        object.__setattr__(self, "certificate_id", str(self.certificate_id))
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "created_ns", int(self.created_ns))
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "budget_frac", budget_frac)
        object.__setattr__(self, "gate_mode", mode)
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(self, "audit", dict(self.audit))
        object.__setattr__(self, "staleness_ms", staleness_ms)
        object.__setattr__(self, "inflate_per_stale", inflate)

    # -- construction ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        tasks: Sequence[TaskCertificate],
        alpha: float = 0.1,
        budget_frac: float = 1.0,
        gate_mode: str = "analytic",
        conformal: Optional[ConformalState] = None,
        now_ns: int = 0,
    ) -> "Certificate":
        """Freeze a task set into a certificate (version 1)."""
        mode = str(gate_mode)
        if mode not in _GATE_MODES:
            raise ValueError(f"unknown gate_mode {mode!r}; expected one of {_GATE_MODES}")
        alpha = float(alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        budget_frac = float(budget_frac)
        if not np.isfinite(budget_frac) or budget_frac <= 0.0:
            raise ValueError("budget_frac must be finite and > 0")
        task_list = list(tasks or [])
        for tcert in task_list:
            if not isinstance(tcert, TaskCertificate):
                raise TypeError("tasks must contain TaskCertificate objects")
        if conformal is None:
            conformal = ConformalState(
                alpha=alpha,
                gamma=0.0,
                q=0.0,
                n=0,
                coverage=0.0,
                residuals=[],
                updated_ns=int(now_ns),
                status="uncalibrated",
            )
        elif not isinstance(conformal, ConformalState):
            raise TypeError("conformal must be a ConformalState or None")
        elif abs(float(conformal.alpha) - alpha) > 1e-12:
            raise ValueError("conformal state alpha does not match the certificate alpha")
        digest = _tasks_digest(task_list)
        audit: Dict[str, object] = {
            "digest": digest,
            "n_tasks": len(task_list),
            "gate_mode": mode,
            "budget_frac": budget_frac,
            "revisions": 0,
            "created_ns": int(now_ns),
        }
        cert_id = _derive_id(
            "fable.certify.Certificate/1",
            1,
            digest,
            alpha,
            budget_frac,
            mode,
            conformal.to_dict(),
            None,
            "active",
        )
        return cls(
            certificate_id=cert_id,
            version=1,
            created_ns=int(now_ns),
            alpha=alpha,
            budget_frac=budget_frac,
            gate_mode=mode,
            tasks=task_list,
            conformal=conformal,
            last_drift=None,
            status="active",
            audit=audit,
        )

    # -- introspection -----------------------------------------------------------------
    @property
    def task_ids(self) -> List[int]:
        return sorted(t.task_id for t in self.tasks)

    def task(self, task_id: int) -> TaskCertificate:
        for tcert in self.tasks:
            if tcert.task_id == int(task_id):
                return tcert
        raise KeyError(f"task {task_id!r} is not registered in certificate {self.certificate_id}")

    def budget_of(self, task_id: int) -> float:
        """Effective budget ``budget_frac * max(declared budget, ref_loss, eps)``."""
        return self._budget_of(self.task(task_id))

    def _budget_of(self, tcert: TaskCertificate) -> float:
        raw = float(tcert.budget)
        if raw <= 0.0:
            raw = max(float(tcert.ref_loss), _EPS)
        return float(max(self.budget_frac * raw, _EPS))

    def _quantile(self, now_ns: int) -> float:
        return float(
            self.conformal.q_effective(
                staleness_ms=self.staleness_ms,
                now_ns=int(now_ns),
                inflate_per_stale=self.inflate_per_stale,
            )
        )

    def _drift_factor(self) -> float:
        if self.last_drift is None or self.last_drift.level != "alarm":
            return 1.0
        ratio = float(self.last_drift.trace_ratio)
        if np.isfinite(ratio):
            return float(max(1.0, ratio))
        return 1.0

    def _predict_one(self, tcert: TaskCertificate, weight: np.ndarray):
        """Per-task prediction for candidate head weights ``W`` (= ``W_base + D``)."""
        W = np.asarray(weight, dtype=np.float64)
        W_ref = tcert.stats.W_ref
        if W.shape != W_ref.shape:
            raise ValueError(
                f"candidate weight for layer {tcert.stats.layer!r} has shape {W.shape}, "
                f"expected {W_ref.shape}"
            )
        if not np.all(np.isfinite(W)):
            raise ValueError(f"candidate weight for layer {tcert.stats.layer!r} is not finite")
        D = W - W_ref
        return tcert.stats.sketch.predict(D, tcert.stats.G)

    def _bound_from(self, tcert: TaskCertificate, pred, now_ns: int) -> TaskBound:
        budget = self._budget_of(tcert)
        if self.gate_mode == "analytic":
            bound = float(pred.pred)
            quantile = 0.0
            inflated = False
        elif self.gate_mode == "bound":
            bound = float(pred.upper)
            quantile = 0.0
            inflated = False
        else:  # conformal
            quantile = self._quantile(now_ns)
            factor = self._drift_factor()
            base = float(pred.pred)
            # Drift inflation is *additive* on the non-negative part of the analytic
            # prediction: a covariance trace that grew by ``trace_ratio`` scales the
            # quadratic term, which can only increase forgetting.  A negative signed
            # prediction is left alone (making it more negative would weaken the
            # upper bound, not strengthen it).
            inflation = max(base, 0.0) * (factor - 1.0)
            inflated = bool(inflation > 0.0)
            bound = base + inflation + quantile
        ratio = float(bound) / budget
        return TaskBound(
            task_id=int(tcert.task_id),
            pred=float(pred.pred),
            upper=float(pred.upper),
            quantile=float(quantile),
            bound=float(bound),
            budget=float(budget),
            utilisation=float(ratio),
            drift_inflated=bool(inflated),
        )

    def _bounds(self, weights: Mapping[str, np.ndarray], now_ns: int) -> Dict[int, TaskBound]:
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping layer -> W")
        bounds: Dict[int, TaskBound] = {}
        for tcert in self.tasks:
            layer = tcert.stats.layer
            if layer not in weights:
                # The candidate does not touch this task's layer: it cannot forget
                # through it, and it must not enter the utilisation maximum.
                continue
            pred = self._predict_one(tcert, weights[layer])
            bounds[tcert.task_id] = self._bound_from(tcert, pred, now_ns)
        return bounds

    def status_at(self, now_ns: int) -> str:
        """``"active"``, ``"invalid"`` or ``"stale"``.

        ``invalid`` is sticky (set by :meth:`invalidate`).  ``stale`` covers a
        conformal state explicitly marked stale and a state whose ``updated_ns`` is
        older than the certificate's ``staleness_ms`` horizon.
        """
        if self.status == "invalid":
            return "invalid"
        if self.status == "stale":
            return "stale"
        if self.conformal.status == "stale":
            return "stale"
        now_ns = int(now_ns)
        if now_ns > 0 and self.conformal.updated_ns > 0 and self.staleness_ms > 0.0:
            age_ms = float(now_ns - self.conformal.updated_ns) / 1e6
            if age_ms > self.staleness_ms:
                return "stale"
        return "active"

    # -- decisions ---------------------------------------------------------------------
    def bound_of(self, task_id: int, weights: Mapping[str, np.ndarray]) -> TaskBound:
        """Certified bound of one task for candidate head weights ``W = W_base + D``."""
        tcert = self.task(task_id)
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping layer -> W")
        layer = tcert.stats.layer
        if layer not in weights:
            raise KeyError(
                f"candidate weights do not contain layer {layer!r} of task {task_id!r}"
            )
        return self._bound_from(tcert, self._predict_one(tcert, weights[layer]), 0)

    def decide(
        self,
        weights: Mapping[str, np.ndarray],
        *,
        rank: int = 0,
        step_scale: float = 1.0,
        now_ns: int = 0,
    ) -> AdmissionDecision:
        """Admission decision for one candidate set of effective head weights.

        ``weights`` maps layer -> ``W = W_base + D`` (``(m, d)``), the *same* candidate
        for every task; per task ``D_t = weights[layer] - W_ref_t``.  The decision is a
        pure function of its arguments; ``latency_ms`` is measured, not estimated.
        """
        t0 = time.perf_counter()
        status = self.status_at(now_ns)
        bounds = self._bounds(weights, now_ns)
        utilisation = 0.0
        worst_task = -1
        worst_ratio = -np.inf
        for tid in sorted(bounds):
            ratio = float(bounds[tid].utilisation)
            if ratio > worst_ratio:
                worst_ratio, worst_task = ratio, int(tid)
            if ratio > utilisation:
                utilisation = ratio
        utilisation = float(max(utilisation, 0.0))
        accepted = True
        reason = "ok"
        if status in ("invalid", "stale"):
            accepted = False
            reason = status
        elif self.gate_mode == "conformal" and self.conformal.status == "uncalibrated":
            accepted = False
            reason = "conformal_uncalibrated"
        elif not self.tasks:
            accepted = True
            reason = "empty"
        elif utilisation > 1.0:
            accepted = False
            reason = "budget"
        latency_ms = (time.perf_counter() - t0) * 1e3
        return AdmissionDecision(
            accepted=bool(accepted),
            utilisation=float(utilisation),
            worst_task=int(worst_task),
            per_task=bounds,
            rank=int(rank),
            step_scale=float(step_scale),
            reason=reason,
            latency_ms=float(latency_ms),
            certificate_id=self.certificate_id,
            status=str(status),
        )

    # -- immutable revisions -----------------------------------------------------------
    def _revised(self, **changes: object) -> "Certificate":
        audit = dict(self.audit)
        audit["revisions"] = int(audit.get("revisions", 0)) + 1
        version = int(self.version) + 1
        status = str(changes.get("status", self.status))
        conformal = changes.get("conformal", self.conformal)
        last_drift = changes.get("last_drift", self.last_drift)
        digest = str(audit.get("digest", _tasks_digest(self.tasks)))
        cert_id = _derive_id(
            "fable.certify.Certificate/1",
            version,
            digest,
            self.alpha,
            self.budget_frac,
            self.gate_mode,
            conformal.to_dict(),  # type: ignore[union-attr]
            None if last_drift is None else last_drift.to_dict(),  # type: ignore[union-attr]
            status,
            self.staleness_ms,
            self.inflate_per_stale,
        )
        return replace(
            self,
            certificate_id=cert_id,
            version=version,
            audit=audit,
            **changes,
        )

    def with_conformal(self, state: ConformalState, now_ns: int = 0) -> "Certificate":
        """Publish a new certificate version carrying a refreshed conformal state."""
        if not isinstance(state, ConformalState):
            raise TypeError("state must be a ConformalState")
        if abs(float(state.alpha) - self.alpha) > 1e-12:
            raise ValueError("conformal state alpha does not match the certificate alpha")
        return self._revised(conformal=state)

    def with_drift(self, report: DriftReport, now_ns: int = 0) -> "Certificate":
        """Publish a new certificate version carrying the latest drift verdict."""
        if not isinstance(report, DriftReport):
            raise TypeError("report must be a DriftReport")
        return self._revised(last_drift=report)

    def invalidate(self, reason: str) -> "Certificate":
        """Publish a new certificate version marked invalid (sticky, refuses everything)."""
        reason = str(reason or "invalid")
        audit = dict(self.audit)
        audit["invalid_reason"] = reason
        new = self._revised(status="invalid")
        audit_new = dict(new.audit)
        audit_new["invalid_reason"] = reason
        return replace(new, audit=audit_new)

    # -- integrity and serialisation ---------------------------------------------------
    def digest(self) -> str:
        """sha256 over the canonical task statistics."""
        return _tasks_digest(self.tasks)

    def verify(self) -> bool:
        """Verify the stored task-statistics digest; raise ``CertificateInvalid`` on tamper."""
        stored = self.audit.get("digest") if isinstance(self.audit, Mapping) else None
        if not stored:
            raise _certificate_invalid("certificate has no integrity digest")
        actual = self.digest()
        if str(stored) != actual:
            raise _certificate_invalid(
                "certificate integrity check failed: task statistics do not match the digest"
            )
        return True

    def to_dict(self) -> Dict[str, object]:
        return {
            "format": "fable.certify.Certificate/1",
            "certificate_id": self.certificate_id,
            "version": int(self.version),
            "created_ns": int(self.created_ns),
            "alpha": float(self.alpha),
            "budget_frac": float(self.budget_frac),
            "gate_mode": self.gate_mode,
            "tasks": [t.to_dict() for t in self.tasks],
            "conformal": self.conformal.to_dict(),
            "last_drift": None if self.last_drift is None else self.last_drift.to_dict(),
            "status": self.status,
            "audit": dict(self.audit),
            "staleness_ms": float(self.staleness_ms),
            "inflate_per_stale": float(self.inflate_per_stale),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "Certificate":
        """Rebuild a certificate and verify its integrity digest."""
        if not isinstance(raw, Mapping):
            raise ValueError("Certificate.from_dict expects a mapping")
        try:
            tasks = [TaskCertificate.from_dict(t) for t in raw.get("tasks", [])]  # type: ignore[union-attr]
            drift_raw = raw.get("last_drift")
            cert = cls(
                certificate_id=str(raw["certificate_id"]),
                version=int(raw["version"]),
                created_ns=int(raw.get("created_ns", 0)),
                alpha=float(raw["alpha"]),
                budget_frac=float(raw["budget_frac"]),
                gate_mode=str(raw["gate_mode"]),
                tasks=tasks,
                conformal=ConformalState.from_dict(raw["conformal"]),  # type: ignore[arg-type]
                last_drift=None if drift_raw is None else DriftReport.from_dict(drift_raw),  # type: ignore[arg-type]
                status=str(raw.get("status", "active")),
                audit=dict(raw.get("audit", {})),  # type: ignore[arg-type]
                staleness_ms=float(raw.get("staleness_ms", STALENESS_MS_DEFAULT)),
                inflate_per_stale=float(raw.get("inflate_per_stale", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed Certificate payload: {exc}") from exc
        cert.verify()
        return cert

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    def save(self, path: str | Path) -> Path:
        """Write the certificate as canonical JSON (creates parent directories)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Certificate":
        """Read and verify a certificate written by :meth:`save`."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"certificate not found: {source}")
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))

    # -- reporting ---------------------------------------------------------------------
    def storage_report(self) -> Dict[str, object]:
        """Per-task and total certificate storage versus the dense-covariance baseline.

        The baseline is the ``d x d`` float64 covariance (``8 d^2`` bytes) that the
        theory implementation needs per (task, layer).  ``ratio`` is
        ``dense_bytes / stored_bytes`` for the sketch; ``aux_bytes`` (``W_ref`` and
        ``G``) is reported separately because it does not scale with ``d^2`` but does
        scale with the action dimension.
        """
        per_task: List[Dict[str, object]] = []
        sketch_bytes = 0
        aux_bytes = 0
        dense_bytes = 0
        total_rows = 0
        for tcert in self.tasks:
            sk = tcert.stats.sketch
            d = int(sk.dim)
            row_sketch = int(sk.nbytes())
            row_aux = int(tcert.stats.W_ref.nbytes + tcert.stats.G.nbytes)
            row_dense = int(8 * d * d)
            total_rows += 1
            sketch_bytes += row_sketch
            aux_bytes += row_aux
            dense_bytes += row_dense
            per_task.append(
                {
                    "task_id": int(tcert.task_id),
                    "layer": tcert.stats.layer,
                    "dim": d,
                    "rank": int(sk.rank),
                    "storage_dtype": sk.storage_dtype,
                    "sketch_bytes": row_sketch,
                    "aux_bytes": row_aux,
                    "total_bytes": int(row_sketch + row_aux),
                    "dense_covariance_bytes": row_dense,
                    "ratio": float(row_dense / max(row_sketch, 1)),
                }
            )
        stored = int(sketch_bytes + aux_bytes)
        return {
            "n_tasks": total_rows,
            "per_task": per_task,
            "sketch_bytes": int(sketch_bytes),
            "aux_bytes": int(aux_bytes),
            "total_bytes": stored,
            "dense_covariance_bytes": int(dense_bytes),
            "compression_ratio": float(dense_bytes / max(sketch_bytes, 1)),
            "total_compression_ratio": float(dense_bytes / max(stored, 1)),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Certificate(id={self.certificate_id!r}, v{self.version}, mode={self.gate_mode!r}, "
            f"tasks={len(self.tasks)}, status={self.status!r}, "
            f"conformal={self.conformal.status!r})"
        )
