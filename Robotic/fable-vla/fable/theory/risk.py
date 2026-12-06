"""The forgetting ledger: a data-free, exactly evaluable register of task skills.

At the end of task ``t`` the trainer hands the ledger three small summaries per
adapted layer:

* ``W_ref`` -- the effective weight matrix that implements skill ``t``,
* ``Sigma_t`` -- (a sketch of) the input covariance of task ``t`` at that layer,
* ``G_t``     -- the residual correlation ``W_ref Sigma_t - E[y x^T]``.

With those, :func:`fable.theory.linear_regression.exact_forgetting` evaluates the
*task-``t`` loss of any future weight matrix* -- exactly, and without a single
stored sample.  The ledger turns that identity into a budgeted admission control:
an optimiser step is allowed only if, for every previous task, the predicted loss
increase stays below that task's budget ``eps_t = budget_frac * L_t(W_ref)``.

The budget is therefore a *certificate*, not a heuristic: at the end of the stream,
``L_t(W_final) <= L_t(W_ref_t) + eps_t`` holds for every ``t`` that the gate admitted
(up to floating point), and the experiment script verifies it on held-out data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .linear_regression import TaskLossMoments, exact_forgetting, sketch_upper_bound

__all__ = ["TaskRecord", "GateDecision", "RiskLedger"]


@dataclass
class TaskRecord:
    """Per-task summaries for every adapted layer."""

    task_id: int
    layers: Dict[str, TaskLossMoments]
    weights_ref: Dict[str, np.ndarray]
    ref_loss: float
    budget: float
    steps_spent: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": self.task_id,
            "ref_loss": float(self.ref_loss),
            "budget": float(self.budget),
            "steps_spent": int(self.steps_spent),
            "layers": {name: m.to_dict() for name, m in self.layers.items()},
            "weights_ref": {name: w.tolist() for name, w in self.weights_ref.items()},
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "TaskRecord":
        return cls(
            task_id=int(raw["task_id"]),
            layers={k: TaskLossMoments.from_dict(v) for k, v in raw["layers"].items()},
            weights_ref={k: np.asarray(v, dtype=np.float64) for k, v in raw["weights_ref"].items()},
            ref_loss=float(raw["ref_loss"]),
            budget=float(raw["budget"]),
            steps_spent=int(raw.get("steps_spent", 0)),
        )


@dataclass
class GateDecision:
    """Outcome of one admission-control query."""

    accepted: bool
    rank: int
    estimates: Dict[int, float]
    utilisation: float
    worst_task: int
    anchor: bool = False
    reason: str = "ok"

    @property
    def utilisation_excess(self) -> float:
        return max(self.utilisation - 1.0, 0.0)


class RiskLedger:
    """Budgeted register of previous tasks (the "forgetting certificate").

    Parameters
    ----------
    mode:
        ``"exact"``  -- signed Theorem 1 identity (tight, default).
        ``"bound"``  -- strict upper bound (``+ |cross term|``), for conservative runs.
    budget_frac:
        ``eps_t = budget_frac * max(L_t(W_ref), budget_floor)``.
    residual:
        Whether the discarded spectral mass of a truncated sketch is charged to the
        bound (disable only for tests that use exact sketches).
    """

    def __init__(
        self,
        mode: str = "exact",
        budget_frac: float = 1.0,
        budget_floor: float = 1e-5,
        residual: bool = True,
        budget_adapt: bool = False,
        adapt_rate: float = 0.02,
        adapt_cap: float = 4.0,
    ) -> None:
        if mode not in {"exact", "bound"}:
            raise ValueError(f"unknown risk mode {mode!r}")
        self.mode = mode
        self.budget_frac = float(budget_frac)
        self.budget_floor = float(budget_floor)
        self.residual = bool(residual)
        self.records: Dict[int, TaskRecord] = {}
        # Optional budget relaxation used only by the ablation study; it *voids* the
        # certificate and is therefore off by default.
        self.budget_adapt = bool(budget_adapt)
        self.adapt_rate = float(adapt_rate)
        self.adapt_cap = float(adapt_cap)
        self._scale: Dict[int, float] = {}

    # -- construction --------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    @property
    def task_ids(self) -> List[int]:
        return sorted(self.records)

    def register_task(
        self,
        task_id: int,
        moments: Dict[str, TaskLossMoments],
        weights_ref: Dict[str, np.ndarray],
        ref_loss: float,
    ) -> TaskRecord:
        """Freeze a task's summaries and open its forgetting budget."""
        ref = max(float(ref_loss), self.budget_floor)
        budget = self.budget_frac * ref
        rec = TaskRecord(
            task_id=int(task_id),
            layers=dict(moments),
            weights_ref={k: np.asarray(v, dtype=np.float64).copy() for k, v in weights_ref.items()},
            ref_loss=ref,
            budget=float(budget),
        )
        self.records[int(task_id)] = rec
        self._scale[int(task_id)] = 1.0
        return rec

    # -- evaluation ----------------------------------------------------------------------
    def evaluate(self, weights: Dict[str, np.ndarray]) -> Dict[int, float]:
        """Predicted ``L_t(W) - L_t(W_ref)`` for every registered task."""
        out: Dict[int, float] = {}
        for task_id, rec in self.records.items():
            total = 0.0
            for layer, moments in rec.layers.items():
                if layer not in weights:
                    continue
                W = np.asarray(weights[layer], dtype=np.float64)
                W_ref = rec.weights_ref[layer]
                if self.mode == "exact":
                    total += exact_forgetting(W, W_ref, moments.sigma, moments.residual_corr)
                else:
                    D = W - W_ref
                    total += sketch_upper_bound(D, moments.sigma, moments.residual_corr)
            out[task_id] = total
        return out

    def evaluate_delta(
        self, weights: Dict[str, np.ndarray], deltas: Dict[str, np.ndarray]
    ) -> Dict[int, float]:
        """Evaluation after a hypothetical update ``weights + deltas`` (fused projection)."""
        cand = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        for k, delta in deltas.items():
            cand[k] = cand[k] + np.asarray(delta, dtype=np.float64)
        return self.evaluate(cand)

    def budget_of(self, task_id: int) -> float:
        return self.records[task_id].budget * self._scale.get(task_id, 1.0)

    def utilisation(self, estimates: Dict[int, float]) -> Tuple[float, int]:
        """Return ``(max_t estimate_t / budget_t, argmax t)``; ``-inf`` when empty."""
        if not estimates:
            return 0.0, -1
        worst_task, worst = -1, -np.inf
        for task_id, value in estimates.items():
            util = float(value) / max(self.budget_of(task_id), 1e-30)
            if util > worst:
                worst, worst_task = util, task_id
        return float(max(worst, 0.0)), int(worst_task)

    def admits(self, estimates: Dict[int, float], tolerance: float = 1.0) -> bool:
        """True iff every task stays inside its budget."""
        for task_id, value in estimates.items():
            if float(value) > tolerance * self.budget_of(task_id):
                return False
        return True

    # -- safe-direction projection -------------------------------------------------------
    def safe_basis(self, k_per_task: int = 8) -> Dict[str, np.ndarray]:
        """Orthonormal basis of the union of the previous tasks' principal subspaces.

        An update whose rows lie in the orthogonal complement of this basis has, by
        Theorem 2, interference bounded by the *tail* mass of every previous task's
        covariance -- i.e. it forgets almost nothing.  Pruning the update onto that
        complement is how FABLE buys plasticity without spending the forgetting budget.
        """
        per_layer: Dict[str, List[np.ndarray]] = {}
        for task_id in self.task_ids:
            rec = self.records[task_id]
            for layer, moments in rec.layers.items():
                k = min(int(k_per_task), moments.sigma.rank)
                if k <= 0:
                    continue
                per_layer.setdefault(layer, []).append(moments.sigma.U[:, :k])
        out: Dict[str, np.ndarray] = {}
        for layer, blocks in per_layer.items():
            stacked = np.concatenate(blocks, axis=1)
            q, _ = np.linalg.qr(stacked)
            # drop numerically empty directions
            norms = np.linalg.norm(q, axis=0)
            out[layer] = q[:, norms > 1e-8]
        return out

    # -- anchor support ------------------------------------------------------------------
    def anchor_gradient(self, weights: Dict[str, np.ndarray], lam: float = 1.0) -> Dict[str, np.ndarray]:
        """Gradient of ``sum_t F_t(W)`` -- i.e. of the bound's numerator -- w.r.t. ``W``.

        This is the *exact* descent direction for the quantity the gate protects, and it
        costs two matmuls per (task, layer): no data, no replay, no full Fisher matrix.
        """
        grads: Dict[str, np.ndarray] = {}
        for task_id, rec in self.records.items():
            for layer, moments in rec.layers.items():
                if layer not in weights:
                    continue
                W = np.asarray(weights[layer], dtype=np.float64)
                D = W - rec.weights_ref[layer]
                # d/dW tr(D Sigma D^T) = 2 D Sigma ;  d/dW 2 tr(D G^T) = 2 G
                g = 2.0 * (D @ moments.sigma_dense()) + 2.0 * moments.residual_corr
                grads[layer] = grads.get(layer, 0.0) + lam * g
        return grads

    # -- reporting -----------------------------------------------------------------------
    def summary(self, estimates: Optional[Dict[int, float]] = None) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for task_id in self.task_ids:
            rec = self.records[task_id]
            row = {
                "task_id": task_id,
                "ref_loss": rec.ref_loss,
                "budget": self.budget_of(task_id),
            }
            if estimates is not None:
                value = float(estimates.get(task_id, 0.0))
                row["estimate"] = value
                row["utilisation"] = value / max(self.budget_of(task_id), 1e-30)
            rows.append(row)
        return rows

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "budget_frac": self.budget_frac,
            "budget_floor": self.budget_floor,
            "records": [self.records[t].to_dict() for t in self.task_ids],
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "RiskLedger":
        ledger = cls(
            mode=str(raw.get("mode", "exact")),
            budget_frac=float(raw.get("budget_frac", 1.0)),
            budget_floor=float(raw.get("budget_floor", 1e-5)),
        )
        for rec_raw in raw.get("records", []):
            rec = TaskRecord.from_dict(rec_raw)
            ledger.records[rec.task_id] = rec
            ledger._scale[rec.task_id] = 1.0
        return ledger

    # -- optional (ablations only) -------------------------------------------------------
    def relax_budget(self, task_id: int) -> None:
        """Widen a task budget (voids the certificate; used by the ``budget_adapt`` ablation)."""
        if not self.budget_adapt:
            return
        scale = min(self._scale.get(task_id, 1.0) * (1.0 + self.adapt_rate), self.adapt_cap)
        self._scale[task_id] = scale
