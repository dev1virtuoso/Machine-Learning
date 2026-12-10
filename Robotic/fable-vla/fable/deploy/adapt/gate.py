"""The production admission gate: decide whether an adapter update may land.

This is the only place where a candidate update is allowed or refused.  It is a
pure function of (candidate deltas, current certificate, latency budget) plus an
optional governor, which makes it testable and replayable.

The search order is deliberate and is the same one the research core uses,
because the *reason* the gate throttles is geometric:

1. **Project** the candidate onto the complement of the previous tasks' principal
   subspaces (Theorem 2: interference of an update is proportional to the mass of
   the old covariance it overlaps).  Projection is cheap and usually turns a
   rejected update into an accepted one without spending the forgetting budget.
2. **Truncate rank** along the configured ladder.  A rank-``r`` update's
   interference scales with ``sigma_max(D)^2 * (sum_{i<=r} lambda_i)``, so lower
   rank is a *targeted* way to shrink the predicted forgetting.
3. **Scale the step** down.  Forgetting is quadratic in the step, so this is the
   last resort before giving up: halving the step quarters the predicted damage.
4. **Skip** — a no-op step.  Nothing moves, including the Adam state, so a run
   full of skips is a run that has been *held* at its current skill level, not one
   that silently traded old skills for new ones.

The gate never decides on a heuristic score: every accept/reject carries the
per-task certificate bounds that justified it, written to ``decisions.jsonl``.

Latency
-------
This module runs inside the *background adaptation worker*, not inside the servo
tick.  ``AdmissionGate`` therefore measures its own latency and reports it, but it
does not try to be real-time.  For the synchronous research mode (``sync_gate`` in
``RuntimeConfig``) the measured cost is exactly what you need to argue about
whether synchronous gating would be feasible at a given control rate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..config import GateConfig
from ...utils import get_logger

__all__ = ["GateOutcome", "AdmissionGate", "GateAttempt"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _truncate_rank(delta: np.ndarray, rank: int) -> np.ndarray:
    """Best rank-``rank`` approximation of a dense delta (Eckart-Young, float64)."""
    d = np.asarray(delta, dtype=np.float64)
    if rank <= 0:
        return np.zeros_like(d)
    if rank >= min(d.shape):
        return d
    # An m x d matrix with a small m: economy SVD is cheap even at d = 4096.
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vt[:rank]


def _spectral_norm(delta: np.ndarray) -> float:
    d = np.asarray(delta, dtype=np.float64)
    if d.size == 0:
        return 0.0
    return float(np.linalg.svd(d, compute_uv=False, full_matrices=False)[0])


@dataclass
class GateAttempt:
    """One (rank, step_scale) point of the ladder search."""

    rank: int
    step_scale: float
    accepted: bool
    utilisation: float
    worst_task: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "step_scale": float(self.step_scale),
            "accepted": bool(self.accepted),
            "utilisation": round(float(self.utilisation), 6),
            "worst_task": int(self.worst_task),
            "reason": self.reason,
        }


@dataclass
class GateOutcome:
    """The gate's verdict on one candidate update."""

    accepted: bool
    applied: Dict[str, np.ndarray]
    rank: int = 0
    step_scale: float = 1.0
    utilisation: float = 0.0
    worst_task: int = -1
    reason: str = "ok"
    elapsed_ms: float = 0.0
    attempts: List[GateAttempt] = field(default_factory=list)
    decision: Any = None            # certify.certificate.AdmissionDecision
    certificate_id: str = ""
    status: str = ""

    @property
    def n_trials(self) -> int:
        return len(self.attempts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "rank": int(self.rank),
            "step_scale": float(self.step_scale),
            "utilisation": round(float(self.utilisation), 6),
            "worst_task": int(self.worst_task),
            "reason": self.reason,
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "certificate_id": self.certificate_id,
            "status": self.status,
            "attempts": [a.to_dict() for a in self.attempts],
        }


# --------------------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------------------
class AdmissionGate:
    """Rank/step-size admission control over a certificate.

    Parameters
    ----------
    cfg:
        The gate configuration (ladder, scales, budget, projection settings).
    clock:
        Object with ``now_ns()``.  Injected so tests and replays are deterministic.
    governor:
        Optional :class:`fable.deploy.runtime.budget.LatencyGovernor`.  When given,
        the effective ladder is clipped to what the latency budget allows, and the
        observed gate latency is fed back into it.
    """

    def __init__(
        self,
        cfg: GateConfig,
        *,
        clock=None,
        governor=None,
        logger=None,
    ) -> None:
        self.cfg = cfg
        self.clock = clock
        self.governor = governor
        self.logger = logger or get_logger("fable.gate")
        self._certificate = None
        self._base_weights: Dict[str, np.ndarray] = {}
        self._basis_cache: Dict[str, np.ndarray] = {}
        self._basis_key: str = ""
        self._proposals = 0
        self._accepted = 0
        self._skipped = 0
        self._throttled = 0
        self._projected = 0
        self._last: Optional[GateOutcome] = None

    # -- certificate -------------------------------------------------------------------
    def set_certificate(self, certificate) -> None:
        """Install a new certificate (a :class:`fable.certify.certificate.Certificate`)."""
        self._certificate = certificate
        self._basis_cache = {}
        self._basis_key = ""

    def set_base_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        """Install the frozen base weights ``W_base`` of each adapted layer.

        The certificate is stated on *effective* weights (``W = W_base + D``), while
        the trainer proposes adapter deltas; the gate needs ``W_base`` to convert
        one into the other.  Call this once, before the first ``decide``.
        """
        self._base_weights = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    @property
    def certificate(self):
        return self._certificate

    @property
    def armed(self) -> bool:
        """True when a certificate exists and the ladder is non-degenerate."""
        return self._certificate is not None and bool(self.cfg.rank_ladder)

    # -- main entry point ---------------------------------------------------------------
    def decide(
        self,
        proposal: Mapping[str, np.ndarray],
        *,
        current: Mapping[str, np.ndarray] | None = None,
        now_ns: int | None = None,
    ) -> GateOutcome:
        """Decide on the *candidate adapter deltas* ``proposal``.

        ``current`` is the live adapter state (same keys).  Throttling acts on the
        **increment** ``proposal - current`` — shrinking the increment is a smaller
        learning step; scaling the absolute delta would jump the adapter back toward
        ``W_base``, which is not what "take a smaller step" means.  The certificate is
        then evaluated at the resulting *effective* weights ``W_base + candidate``.
        """
        t0 = time.perf_counter_ns()
        now = int(now_ns if now_ns is not None else self._now())
        cand = {k: np.asarray(v, dtype=np.float64) for k, v in proposal.items() if v is not None}
        cand = {k: v for k, v in cand.items() if v.size > 0}
        base_cur = (
            {k: np.asarray(v, dtype=np.float64) for k, v in current.items()}
            if current is not None
            else {k: np.zeros_like(v) for k, v in cand.items()}
        )

        if not cand:
            return self._finish(
                GateOutcome(accepted=False, applied={}, reason="empty_proposal", status="no_certificate"),
                t0,
            )

        # -- mode "off": unconditional (used by the plain-LoRA baseline) ----------------
        if not self.cfg.enabled or self.cfg.mode == "off" or self._certificate is None:
            outcome = GateOutcome(
                accepted=True,
                applied=dict(cand),
                rank=int(self.cfg.rank_ladder[0]) if self.cfg.rank_ladder else 0,
                step_scale=1.0,
                utilisation=0.0,
                reason="ungated" if self.cfg.mode == "off" or not self.cfg.enabled else "no_certificate",
                status="uncalibrated",
                certificate_id="",
            )
            self._proposals += 1
            self._accepted += 1
            return self._finish(outcome, t0)

        ladder = self._effective_ladder()
        scales = list(self.cfg.step_scales)
        increment = {k: cand[k] - base_cur.get(k, 0.0) for k in cand}

        attempts: List[GateAttempt] = []
        projected = increment
        if self.cfg.safe_projection and len(getattr(self._certificate, "tasks", ())) > 0:
            projected = self._project(increment)
            if any(not np.allclose(cand[k], projected[k]) for k in cand):
                self._projected += 1
                attempts.append(
                    GateAttempt(
                        rank=int(ladder[0]),
                        step_scale=1.0,
                        accepted=False,
                        utilisation=float("nan"),
                        worst_task=-1,
                        reason="projected",
                    )
                )
                if self.cfg.record_decisions and self.logger is not None:
                    self.logger.debug("projected update onto complement of old principal subspaces")

        rank_caps = [min(int(r), max(_max_rank(projected), 1)) for r in ladder]
        rank_caps = [r for r in rank_caps if r > 0]

        for rank in rank_caps:
            ranked = {k: _truncate_rank(v, rank) for k, v in projected.items()}
            for scale in scales:
                step = {k: ranked[k] * float(scale) for k in ranked}
                applied = {k: base_cur.get(k, 0.0) + step[k] for k in step}
                weights = self._effective_weights(applied)
                decision = self._certificate.decide(
                    weights, rank=rank, step_scale=float(scale), now_ns=now
                )
                attempts.append(
                    GateAttempt(
                        rank=rank,
                        step_scale=float(scale),
                        accepted=bool(decision.accepted),
                        utilisation=float(decision.utilisation),
                        worst_task=int(decision.worst_task),
                        reason=str(decision.reason),
                    )
                )
                if decision.accepted:
                    self._proposals += 1
                    self._accepted += 1
                    if rank < rank_caps[0] or scale < 1.0:
                        self._throttled += 1
                    return self._finish(
                        GateOutcome(
                            accepted=True,
                            applied=applied,
                            rank=int(rank),
                            step_scale=float(scale),
                            utilisation=float(decision.utilisation),
                            worst_task=int(decision.worst_task),
                            reason="accepted",
                            attempts=attempts,
                            decision=decision,
                            certificate_id=str(getattr(decision, "certificate_id", "")),
                            status=str(getattr(decision, "status", "")),
                        ),
                        t0,
                    )

        # -- nothing fits: skip ---------------------------------------------------------
        self._proposals += 1
        self._skipped += 1
        last = attempts[-1] if attempts else None
        return self._finish(
            GateOutcome(
                accepted=False,
                applied={k: base_cur.get(k, np.zeros_like(v)) for k, v in cand.items()},
                rank=0,
                step_scale=0.0,
                utilisation=float(last.utilisation) if last else 0.0,
                worst_task=int(last.worst_task) if last else -1,
                reason=str(last.reason) if last else "no_budget",
                attempts=attempts,
                certificate_id="",
                status=str(getattr(self._certificate, "status", "")),
            ),
            t0,
        )

    # -- internals ---------------------------------------------------------------------
    def _finish(self, outcome: GateOutcome, t0_ns: int) -> GateOutcome:
        outcome.elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1e6
        self._last = outcome
        if self.governor is not None:
            try:
                self.governor.observe(outcome.elapsed_ms)
            except Exception:  # pragma: no cover - governor is advisory
                pass
        return outcome

    def _now(self) -> int:
        if self.clock is not None and hasattr(self.clock, "now_ns"):
            return int(self.clock.now_ns())
        return time.monotonic_ns()

    def _effective_ladder(self) -> Sequence[int]:
        ladder = list(self.cfg.rank_ladder)
        if self.governor is not None:
            try:
                plan = self.governor.plan()
                if plan.rank_ladder:
                    ladder = [r for r in ladder if r in plan.rank_ladder] or ladder
            except Exception:  # pragma: no cover
                pass
        return ladder

    def _project(self, cand: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Project each layer's delta onto the complement of the old principal subspaces."""
        cert = self._certificate
        if cert is None:
            return dict(cand)
        key = str(getattr(cert, "certificate_id", ""))
        if self._basis_key != key:
            self._basis_cache = self._build_basis(cert)
            self._basis_key = key
        out: Dict[str, np.ndarray] = {}
        for name, delta in cand.items():
            basis = self._basis_cache.get(name)
            if basis is None or basis.size == 0:
                out[name] = delta
                continue
            out[name] = delta - (delta @ basis) @ basis.T
        return out

    def _effective_weights(self, deltas: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """``W_base + delta`` per layer, or the deltas themselves if no base is known."""
        out: Dict[str, np.ndarray] = {}
        for name, delta in deltas.items():
            base = self._base_weights.get(name)
            out[name] = delta if base is None else base + delta
        return out

    def _build_basis(self, cert) -> Dict[str, np.ndarray]:
        """Orthonormal basis of the union of the previous tasks' top subspaces."""
        per_layer: Dict[str, List[np.ndarray]] = {}
        for task in getattr(cert, "tasks", ()):  # TaskCertificate
            stats = getattr(task, "stats", None)
            sketch = getattr(stats, "sketch", None) if stats is not None else None
            if sketch is None:
                continue
            k = min(int(self.cfg.safe_dims), int(getattr(sketch, "rank", 0)))
            if k <= 0:
                continue
            per_layer.setdefault(str(getattr(stats, "layer", "")), []).append(np.asarray(sketch.U)[:, :k])
        out: Dict[str, np.ndarray] = {}
        for layer, blocks in per_layer.items():
            stacked = np.concatenate(blocks, axis=1)
            q, _ = np.linalg.qr(stacked)
            keep = np.linalg.norm(q, axis=0) > 1e-8
            out[layer] = q[:, keep]
        return out

    # -- statistics --------------------------------------------------------------------
    @property
    def stats(self) -> Dict[str, float]:
        total = max(self._proposals, 1)
        return {
            "proposals": self._proposals,
            "accepted": self._accepted,
            "skipped": self._skipped,
            "throttled": self._throttled,
            "projected": int(self._projected),
            "accept_rate": round(self._accepted / total, 4),
            "skip_rate": round(self._skipped / total, 4),
            "throttle_rate": round(self._throttled / total, 4),
            "last_elapsed_ms": round(float(self._last.elapsed_ms), 4) if self._last else 0.0,
        }

    @property
    def last_outcome(self) -> Optional[GateOutcome]:
        return self._last


def _max_rank(deltas: Mapping[str, np.ndarray]) -> int:
    return max((min(np.asarray(v).shape) for v in deltas.values()), default=0)
