"""Latency governor: choose a gate plan that fits the time budget.

Context
-------
The admission gate is a *training-time* decision, but different deployments can afford
different amounts of it.  A workstation can run the full spectral sketch, the whole
rank ladder and every step scale inside a background worker; an 8 GB edge box with a
10 Hz policy on a 100 Hz servo may have tens of milliseconds, not hundreds.  The
governor answers one question at every gate query: **which gate plan fits in the
available time, right now, without oscillating between plans?**

Timing contract
---------------
The governor reads a *pair* of clocks:

* ``runtime.control_hz`` defines the **control period** (``1000 / control_hz`` ms).
  In synchronous research mode the gate is allowed to consume at most one control
  period (minus nothing — see "what is not guaranteed").
* ``gate.max_gate_ms`` defines the **asynchronous budget** — the wall-clock time the
  background adaptation worker is willing to spend per gate query before its result
  would be too stale to certify the update.

Cost model
----------
The governor never times the gate itself for a single candidate; it cannot afford to
run each candidate to find out.  Instead it keeps a one-parameter **linear work
model**: every plan has a dimensionless "work units" score

    units(rank, ladder, scales) = rank + 8 * len(ladder) + 4 * len(scales)

and the governor tracks ``unit_cost_ms = EWMA(observed_gate_ms / units(active plan))``.
The cost of an arbitrary candidate is then ``unit_cost_ms * units(candidate)``.  The
coefficients (8 per ladder rung, 4 per step scale) are a documented modelling choice:
the sketch/rank term dominates at 64, each extra ladder rung costs another eigen
decomposition worth roughly 8 units, and each step scale an additional solve worth
roughly 4.  Calibration is per deployment: call ``observe(gate_ms)`` after every real
gate query and the model adapts to the actual kernel/hardware.

Degradation order (documented, tested)
--------------------------------------
Starting from the full configuration, the governor walks this sequence and returns the
first candidate whose estimated cost fits the budget:

1. **shrink the rank ladder** — drop the *lowest* rungs first (``[16,8,4,2,1]`` ->
   ``[16,8,4]`` ... -> ``[16]``).  The most valuable rung is kept longest, and losing a
   rung degrades which ranks the gate can consider, not whether an update can be
   admitted at all.
2. **shrink the step scales** — keep fewer candidate step sizes (``[1,.5,.25,.125]`` ->
   ``[1,.5]`` ... -> ``[1]``).  The gate can still admit an update, just with a coarser
   choice of magnitude.
3. **shrink the sketch rank** — halve the spectral sketch (64 -> 32 -> ... -> 1).
   Cheapest to compute, but it weakens the bound; this is the last quality sacrifice
   before falling off the synchronous path.
4. **go asynchronous** — if synchronous gating cannot fit in the control period, the
   governor returns an asynchronous plan (``sync=False``) and re-runs the same
   shrinkage under the async budget.  The control loop never calls the gate on the
   servo path regardless; this flag only tells the engine whether the gate result is
   consumed inline (research measurement) or later.

Hysteresis
----------
Downgrades are immediate (safety: never overrun a deadline to keep a nicer plan).
Upgrades are deliberately slow: a richer plan is adopted only when
(i) its estimated cost is at most ``recover_frac`` (default 0.75) of the budget and
(ii) that condition has held for ``hysteresis_plans`` (default 3) consecutive plans.
This prevents flapping when the observed cost sits right at the budget boundary.

What this module guarantees
---------------------------
* ``plan()`` never returns a plan whose *estimated* cost exceeds the mode's budget
  (unless even the minimal plan does not fit — then the minimal plan is returned with
  ``reason="over_budget"`` and ``sync=False``; the caller sees the truth rather than a
  silently over-budget plan).
* Plans are immutable snapshots; the loop may copy them freely.
* ``observe`` and ``plan`` are not internally locked: they are called from the
  adaptation worker thread only.  The control loop must not call the governor.

What this module does NOT guarantee
-----------------------------------
* The linear work model is a heuristic, not a measurement.  A kernel whose cost is
  dominated by a fixed overhead (e.g. one BLAS call) will be over-estimated at small
  plans.  Observe real gate timings to recalibrate.
* The governor does not enforce the budget in wall-clock terms; it only *chooses*.  The
  actual gate can still overrun (thermal throttling, another process, GC pause) — the
  certificate path must treat a late gate result as unavailable, not as valid.
* In synchronous mode the control period is compared **without** subtracting the servo
  tick overhead.  The governor is therefore optimistic by one tick's worth of
  microseconds; :attr:`LatencyGovernor.headroom_ms` exposes the remaining margin so the
  engine can be stricter if it wants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from ..config import GateConfig, RuntimeConfig

__all__ = ["GatePlan", "LatencyGovernor", "plan_units"]


def plan_units(sketch_rank: int, rank_ladder: Sequence[int], step_scales: Sequence[float]) -> float:
    """Dimensionless work score of a gate plan (documented linear model)."""
    return float(int(sketch_rank) + 8 * len(rank_ladder) + 4 * len(step_scales))


@dataclass(frozen=True)
class GatePlan:
    """One immutable gate configuration chosen for the next query.

    Attributes
    ----------
    sync:
        ``True`` only for the measured research mode where the gate runs inline at a
        policy boundary.  ``False`` is the recommended deployment mode: the gate runs
        in the adaptation worker and the control path never waits for it.
    sketch_rank:
        Spectral sketch rank the certificate should use.
    rank_ladder:
        Candidate adapter ranks the gate may admit, richest first.
    step_scales:
        Candidate step scales the gate may admit, largest first.
    budget_ms:
        Wall-clock budget the plan was chosen against (control period for sync plans,
        ``gate.max_gate_ms`` for async plans).
    reason:
        Human-readable explanation, suitable for the decision log.
    """

    sync: bool
    sketch_rank: int
    rank_ladder: List[int] = field(default_factory=list)
    step_scales: List[float] = field(default_factory=list)
    budget_ms: float = 0.0
    reason: str = ""

    @property
    def units(self) -> float:
        return plan_units(self.sketch_rank, self.rank_ladder, self.step_scales)

    def to_dict(self) -> dict:
        return {
            "sync": bool(self.sync),
            "sketch_rank": int(self.sketch_rank),
            "rank_ladder": [int(r) for r in self.rank_ladder],
            "step_scales": [float(s) for s in self.step_scales],
            "budget_ms": float(self.budget_ms),
            "reason": self.reason,
            "units": self.units,
        }


@dataclass(frozen=True)
class _Candidate:
    sync: bool
    sketch_rank: int
    rank_ladder: tuple
    step_scales: tuple
    budget_ms: float
    reason: str
    units: float


class LatencyGovernor:
    """Chooses a :class:`GatePlan` from observed gate latency with hysteresis.

    Parameters
    ----------
    cfg:
        The deployment's :class:`~fable.deploy.config.GateConfig` (``max_gate_ms``,
        ``rank_ladder``, ``step_scales``).
    runtime:
        :class:`~fable.deploy.config.RuntimeConfig`; only ``control_hz`` and
        ``sync_gate`` are read.
    clock:
        Optional clock (kept for symmetry/telemetry; the governor is not timed).
    alpha:
        EWMA coefficient for the unit-cost estimate (``0 < alpha <= 1``).
    recover_frac:
        A richer plan must cost at most this fraction of the budget to be considered
        for an upgrade (default 0.75 — 25 % margin prevents flapping).
    hysteresis_plans:
        Consecutive plans satisfying the recovery condition before upgrading.
    full_sketch_rank:
        Sketch rank of the un-degraded plan (``CertificateConfig.sketch_rank``; the
        governor only receives ``GateConfig`` so the engine passes it here).
    """

    def __init__(
        self,
        cfg: GateConfig,
        runtime: RuntimeConfig,
        clock=None,
        *,
        alpha: float = 0.25,
        recover_frac: float = 0.75,
        hysteresis_plans: int = 3,
        full_sketch_rank: int = 64,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 < recover_frac < 1.0:
            raise ValueError("recover_frac must be in (0, 1)")
        if hysteresis_plans < 1:
            raise ValueError("hysteresis_plans must be >= 1")
        if full_sketch_rank < 1:
            raise ValueError("full_sketch_rank must be >= 1")
        if runtime.control_hz <= 0:
            raise ValueError("runtime.control_hz must be positive")

        self._cfg = cfg
        self._runtime = runtime
        self._clock = clock
        self.alpha = float(alpha)
        self.recover_frac = float(recover_frac)
        self.hysteresis_plans = int(hysteresis_plans)
        self.full_sketch_rank = int(full_sketch_rank)

        self._full_ladder: List[int] = [int(v) for v in cfg.rank_ladder] or [16]
        self._full_scales: List[float] = [float(v) for v in cfg.step_scales] or [1.0]
        self._unit_cost_ms: Optional[float] = None
        self._ewma_gate_ms: Optional[float] = None
        self._full_cost_ms: Optional[float] = None
        self._last_plan: Optional[GatePlan] = None
        self._last_level: int = 0
        self._recover_streak: int = 0
        self._plans: int = 0
        self._observations: int = 0
        self._candidates: List[_Candidate] = self._build_candidates()

    # -- budgets ---------------------------------------------------------------------
    @property
    def control_period_ms(self) -> float:
        """Servo-side control period in milliseconds (``1000 / control_hz``)."""
        return 1000.0 / float(self._runtime.control_hz)

    @property
    def sync_budget_ms(self) -> float:
        """Budget for a synchronous plan: the control period, capped by max_gate_ms."""
        return float(min(self.control_period_ms, self._cfg.max_gate_ms))

    @property
    def async_budget_ms(self) -> float:
        """Budget for an asynchronous plan: ``gate.max_gate_ms``."""
        return float(self._cfg.max_gate_ms)

    @property
    def headroom_ms(self) -> float:
        """Control period minus the current EWMA gate cost (negative = over budget)."""
        observed = self._ewma_gate_ms or 0.0
        return self.control_period_ms - observed

    @property
    def ewma_gate_ms(self) -> Optional[float]:
        """Exponentially weighted mean of observed gate cost, or ``None``."""
        return self._ewma_gate_ms

    @property
    def unit_cost_ms(self) -> Optional[float]:
        return self._unit_cost_ms

    @property
    def full_cost_ms(self) -> Optional[float]:
        """Estimated cost of the full (un-degraded) plan, or ``None`` before calibration."""
        return self._full_cost_ms

    @property
    def last_plan(self) -> Optional[GatePlan]:
        return self._last_plan

    @property
    def level(self) -> int:
        """Current degradation level (0 = richest plan in the candidate list)."""
        return self._last_level

    # -- candidate construction ------------------------------------------------------
    def _build_candidates(self) -> List[_Candidate]:
        ladder = self._full_ladder
        scales = self._full_scales
        rank = self.full_sketch_rank
        ladder_seq: List[tuple] = [tuple(ladder[:k]) for k in range(len(ladder), 0, -1)]
        scale_seq: List[tuple] = [tuple(scales[:k]) for k in range(len(scales), 0, -1)]
        rank_seq: List[int] = [rank]
        while rank_seq[-1] > 1:
            rank_seq.append(max(1, rank_seq[-1] // 2))

        body: List[tuple] = []  # (rank, ladder, scales, tag)
        for lad in ladder_seq:
            body.append((rank, lad, tuple(scales), "ladder"))
        for scale in scale_seq[1:]:  # scale_seq[0] duplicates the last ladder entry
            body.append((rank, tuple(ladder[:1]), scale, "scales"))
        for shrunk in rank_seq[1:]:
            body.append((shrunk, tuple(ladder[:1]), tuple(scales[:1]), "sketch_rank"))

        # De-duplicate identical (rank, ladder, scales) plans while keeping order.
        seen = set()
        unique: List[tuple] = []
        for entry in body:
            key = (entry[0], entry[1], entry[2])
            if key in seen:
                continue
            seen.add(key)
            unique.append(entry)

        def reason_for(index: int, tag: str, lad: tuple, scale: tuple, rank_i: int, prefix: str = "") -> str:
            if index == 0:
                return f"{prefix}full"
            if tag == "ladder":
                count = len(lad)
            elif tag == "scales":
                count = len(scale)
            else:
                count = rank_i
            return f"{prefix}degraded:{tag}={count}"

        candidates: List[_Candidate] = []

        def add(sync: bool, budget: float, prefix: str = "") -> None:
            for index, (rank_i, lad, scale, tag) in enumerate(unique):
                candidates.append(
                    _Candidate(
                        sync=sync,
                        sketch_rank=rank_i,
                        rank_ladder=lad,
                        step_scales=scale,
                        budget_ms=budget,
                        reason=reason_for(index, tag, lad, scale, rank_i, prefix),
                        units=plan_units(rank_i, lad, scale),
                    )
                )

        if self._runtime.sync_gate:
            add(True, self.sync_budget_ms)
            add(False, self.async_budget_ms, prefix="async:")
        else:
            add(False, self.async_budget_ms)
        return candidates

    # -- cost estimate ---------------------------------------------------------------
    def _full_units(self) -> float:
        return plan_units(self.full_sketch_rank, self._full_ladder, self._full_scales)

    def _estimate_full_cost(self, gate_cost_estimate_ms: Optional[float]) -> Optional[float]:
        """Estimated cost of the full plan, or ``None`` when nothing is known yet."""
        if gate_cost_estimate_ms is not None:
            value = float(gate_cost_estimate_ms)
            if value < 0:
                raise ValueError("gate_cost_estimate_ms must be >= 0")
            # A direct estimate is interpreted as the *full* plan's cost; derive the
            # unit cost so that subsequent candidate estimates stay consistent.
            self._unit_cost_ms = value / max(1e-12, self._full_units())
            self._full_cost_ms = value
            return value
        if self._full_cost_ms is not None:
            return self._full_cost_ms
        if self._unit_cost_ms is not None:
            self._full_cost_ms = self._unit_cost_ms * self._full_units()
            return self._full_cost_ms
        return None

    def _candidate_cost(self, candidate: _Candidate) -> float:
        unit = self._unit_cost_ms
        if unit is None:
            return 0.0  # optimistic before calibration (documented)
        return unit * candidate.units

    # -- the decision ----------------------------------------------------------------
    def plan(self, gate_cost_estimate_ms: Optional[float] = None) -> GatePlan:
        """Choose the richest plan that fits the budget, with hysteresis on upgrades.

        ``gate_cost_estimate_ms`` overrides the EWMA-based estimate and is interpreted
        as the cost of the **full** plan (useful for offline what-if analysis and for
        the first query, when nothing has been observed yet).
        """
        full_cost = self._estimate_full_cost(gate_cost_estimate_ms)

        # Desired (un-hysteresised) level: first candidate whose estimated cost fits.
        desired_level = len(self._candidates) - 1
        desired_reason = "over_budget"
        for index, candidate in enumerate(self._candidates):
            cost = self._candidate_cost(candidate)
            if cost <= candidate.budget_ms + 1e-9:
                desired_level = index
                desired_reason = candidate.reason
                break

        if self._last_plan is None or desired_level > self._last_level:
            # First plan, or a downgrade (safety: adopt immediately).
            self._adopt(desired_level, desired_reason, gate_cost_estimate_ms)
            return self._last_plan  # type: ignore[return-value]

        if desired_level == self._last_level:
            self._recover_streak = 0
            # Keep the same level but refresh the reason/budget snapshot (e.g. the
            # explicit estimate changed without changing the level).
            self._adopt(desired_level, desired_reason, gate_cost_estimate_ms)
            return self._last_plan  # type: ignore[return-value]

        # Upgrade requested: apply the recovery margin + sustained-condition gate.
        candidate = self._candidates[desired_level]
        candidate_cost = self._candidate_cost(candidate)
        margin_ok = candidate_cost <= self.recover_frac * candidate.budget_ms + 1e-9
        if margin_ok:
            self._recover_streak += 1
        else:
            self._recover_streak = 0
        if margin_ok and self._recover_streak >= self.hysteresis_plans:
            self._adopt(desired_level, desired_reason, gate_cost_estimate_ms)
            self._recover_streak = 0
            return self._last_plan  # type: ignore[return-value]
        # Stay degraded: return a copy of the current plan with an explanatory reason.
        assert self._last_plan is not None
        hold = GatePlan(
            sync=self._last_plan.sync,
            sketch_rank=self._last_plan.sketch_rank,
            rank_ladder=list(self._last_plan.rank_ladder),
            step_scales=list(self._last_plan.step_scales),
            budget_ms=self._last_plan.budget_ms,
            reason=f"hold:hysteresis({self._recover_streak}/{self.hysteresis_plans})",
        )
        self._last_plan = hold
        self._plans += 1
        return hold

    def _adopt(self, level: int, reason: str, estimate: Optional[float]) -> None:
        candidate = self._candidates[level]
        plan = GatePlan(
            sync=candidate.sync,
            sketch_rank=int(candidate.sketch_rank),
            rank_ladder=[int(v) for v in candidate.rank_ladder],
            step_scales=[float(v) for v in candidate.step_scales],
            budget_ms=float(candidate.budget_ms),
            reason=reason,
        )
        self._last_plan = plan
        self._last_level = level
        self._recover_streak = 0
        self._plans += 1

    # -- calibration -----------------------------------------------------------------
    def observe(self, gate_ms: float) -> float:
        """Feed one real gate measurement into the EWMA cost model.

        The measurement is attributed to the plan that was active for it
        (:attr:`last_plan`).  Returns the updated EWMA of the observed cost.
        """
        value = float(gate_ms)
        if value < 0:
            value = 0.0
        self._observations += 1
        if self._ewma_gate_ms is None:
            self._ewma_gate_ms = value
        else:
            self._ewma_gate_ms = (1.0 - self.alpha) * self._ewma_gate_ms + self.alpha * value
        units = self._last_plan.units if self._last_plan is not None else self._full_units()
        if units <= 0:
            units = 1.0
        sample_unit = value / units
        if self._unit_cost_ms is None:
            self._unit_cost_ms = sample_unit
        else:
            self._unit_cost_ms = (1.0 - self.alpha) * self._unit_cost_ms + self.alpha * sample_unit
        self._full_cost_ms = self._unit_cost_ms * self._full_units()
        return self._ewma_gate_ms

    # -- diagnostics -----------------------------------------------------------------
    def stats(self) -> dict:
        plan = self._last_plan
        return {
            "plans": self._plans,
            "observations": self._observations,
            "level": self._last_level,
            "level_max": len(self._candidates) - 1,
            "ewma_gate_ms": self._ewma_gate_ms,
            "unit_cost_ms": self._unit_cost_ms,
            "full_cost_ms": self._full_cost_ms,
            "control_period_ms": self.control_period_ms,
            "headroom_ms": self.headroom_ms,
            "sync": bool(plan.sync) if plan is not None else None,
            "reason": plan.reason if plan is not None else "",
        }

    def reset(self) -> None:
        """Forget the cost model and hysteresis state (test/teardown helper)."""
        self._unit_cost_ms = None
        self._ewma_gate_ms = None
        self._full_cost_ms = None
        self._last_plan = None
        self._last_level = 0
        self._recover_streak = 0
        self._plans = 0
        self._observations = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        plan = self._last_plan
        return (
            f"LatencyGovernor(level={self._last_level}, plans={self._plans}, "
            f"plan={plan.to_dict() if plan else None})"
        )
