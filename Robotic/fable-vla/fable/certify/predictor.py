"""Per-task, multi-layer deployment predictor over sketched forgetting summaries.

This is the deployment version of :func:`fable.theory.linear_regression.exact_forgetting`.
A task is registered as a :class:`TaskStats` record -- the reference weight ``W_ref``,
the residual correlation ``G``, a :class:`~fable.certify.sketch.SpectralSketch` of the
frozen layer's input covariance and the reference loss.  Once registered, the
predicted loss change of any candidate deviation ``D = W - W_ref`` is available from
``O(d k)`` parameters, with no data and no ``d^2`` matrix.

What is guaranteed
------------------
For each layer, with the identity of Theorem 1 and the sketch of
:mod:`fable.certify.sketch`:

    pred    = tr(D Sigma_hat D^T) + 2 tr(D G^T)      (signed, model-relative)
    upper   = quad + residual_mass * ||D||_2^2 + |2 tr(D G^T)|
    gap     = upper - pred >= 0

``upper`` is a true upper bound on the model-relative forgetting for *any* ``D`` and
``G`` (the cross term is charged by its absolute value, so the bound does not assume
stationarity).  When the sketch is exact (``rank == dim``), ``Sigma_hat`` is the
empirical covariance and ``upper`` upper-bounds the empirical forgetting of the
registered task.  ``predict`` is numerically identical (to float64 round-off) to
dense evaluation on an exact sketch; tasks that share a layer are evaluated with one
batched matmul against a concatenated sketch basis.

For multiple adapted layers of the same task the per-layer bounds are **summed**.
That sum is exact only when the task loss decomposes additively over the adapted
layers (true for the default ``adapter_scope="last"`` single-head deployment); for
several coupled layers it is an additive surrogate, not a theorem.

Assumptions
-----------
* The guard is the linear-head identity of :mod:`fable.theory.linear_regression`:
  one linear layer per task with **frozen inputs**, so the task loss is exactly
  ``L_t(W) = E||W h - y||^2`` and ``D = W - W_ref`` is the only variable.
* ``G`` and the sketch are the registration-time summaries of the *registered*
  distribution; they are treated as exact for that distribution.
* The budget (``ref_loss``-derived) is declared by the caller.
* For several adapted layers per task, the task loss is assumed to decompose
  additively over those layers (exact for the default single-head deployment).

What is explicitly NOT claimed
------------------------------
* The registered task's *deployment* distribution is not bounded.  ``Sigma_hat`` is
  the registration-time summary; feature drift invalidates it (see
  :mod:`fable.certify.drift` and the conformal tier in
  :mod:`fable.certify.conformal`, which is what supplies deployment coverage, and
  only under its own assumptions).
* ``growth_bound`` is a per-step *arrival* bound: it bounds one increment
  ``Delta`` against ``trace * ||Delta||_2^2 + 2 ||Delta||_F ||G||_F``.  It is not a
  bound on the accumulated stream (use the per-step values in the risk ledger /
  Theorem 3 for that), and it uses ``||Delta||_2^2 <= ||Delta||_F^2`` overload
  (the caller supplies both norms explicitly).
* Closed-loop task success is not bounded; the certificate constrains the
  regression loss of the adapted linear layer on the registered feature
  distribution.
* The missing-layer convention is a deployment convenience: a layer absent from
  ``deltas`` contributes zero, i.e. the query is made about the candidate adapter
  actually being considered.  It is the caller's job to pass the *complete* applied
  deviation ``D = W_candidate - W_ref`` per layer, not an optimiser step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .sketch import SpectralSketch

__all__ = ["TaskStats", "DeltaPrediction", "Decision", "DeltaPredictor"]


def _spectral_norm_sq(D: np.ndarray) -> float:
    """``||D||_2^2`` (largest squared singular value), 0 for an empty matrix."""
    if D.size == 0:
        return 0.0
    s = np.linalg.svd(D, compute_uv=False)
    return float(s[0] ** 2) if s.size else 0.0


# --------------------------------------------------------------------------------------
# Task registration record
# --------------------------------------------------------------------------------------
@dataclass
class TaskStats:
    """Frozen deployment summary of one (task, adapted layer) pair.

    ``W_ref`` is the reference weight ``(m, d)`` that implements the skill, ``G`` the
    residual correlation ``W_ref Sigma - E[h y^T]`` (same shape), and ``sketch`` the
    rank-``k`` summary of ``Sigma = E[h h^T]``.  ``ref_loss`` is the measured
    ``L_t(W_ref)``; the certificate's budget is derived from it.
    """

    task_id: int
    layer: str
    W_ref: np.ndarray
    G: np.ndarray
    sketch: SpectralSketch
    ref_loss: float
    n: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.sketch, SpectralSketch):
            raise TypeError("TaskStats.sketch must be a SpectralSketch")
        W_ref = np.asarray(self.W_ref, dtype=np.float64)
        G = np.asarray(self.G, dtype=np.float64)
        if W_ref.ndim != 2:
            raise ValueError(f"W_ref must be (m, d), got {W_ref.shape}")
        if G.shape != W_ref.shape:
            raise ValueError(f"G has shape {G.shape}, W_ref has shape {W_ref.shape}")
        if W_ref.shape[1] != self.sketch.dim:
            raise ValueError(
                f"W_ref has {W_ref.shape[1]} columns but the sketch dim is {self.sketch.dim}"
            )
        if not np.all(np.isfinite(W_ref)) or not np.all(np.isfinite(G)):
            raise ValueError("TaskStats contains non-finite weights")
        ref_loss = float(self.ref_loss)
        if not np.isfinite(ref_loss):
            raise ValueError("ref_loss must be finite")
        object.__setattr__(self, "task_id", int(self.task_id))
        object.__setattr__(self, "layer", str(self.layer))
        object.__setattr__(self, "W_ref", np.ascontiguousarray(W_ref))
        object.__setattr__(self, "G", np.ascontiguousarray(G))
        object.__setattr__(self, "ref_loss", ref_loss)
        object.__setattr__(self, "n", int(self.n))

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.W_ref.shape[0]), int(self.W_ref.shape[1])

    def nbytes(self) -> int:
        """Certificate storage for this task summary (sketch + ``W_ref`` + ``G``)."""
        return int(self.sketch.nbytes() + self.W_ref.nbytes + self.G.nbytes + 128)

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": int(self.task_id),
            "layer": str(self.layer),
            "W_ref": [[float(v) for v in row] for row in self.W_ref.tolist()],
            "G": [[float(v) for v in row] for row in self.G.tolist()],
            "sketch": self.sketch.to_dict(),
            "ref_loss": float(self.ref_loss),
            "n": int(self.n),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "TaskStats":
        if not isinstance(raw, Mapping):
            raise ValueError("TaskStats.from_dict expects a mapping")
        try:
            return cls(
                task_id=int(raw["task_id"]),
                layer=str(raw["layer"]),
                W_ref=np.asarray(raw["W_ref"], dtype=np.float64),
                G=np.asarray(raw["G"], dtype=np.float64),
                sketch=SpectralSketch.from_dict(raw["sketch"]),  # type: ignore[arg-type]
                ref_loss=float(raw["ref_loss"]),
                n=int(raw.get("n", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed TaskStats payload: {exc}") from exc


# --------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------
@dataclass
class DeltaPrediction:
    """Predicted loss change of one registered task for a candidate deviation."""

    task_id: int
    pred: float
    upper: float
    gap: float
    cross: float
    residual: float
    layer: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": int(self.task_id),
            "pred": float(self.pred),
            "upper": float(self.upper),
            "gap": float(self.gap),
            "cross": float(self.cross),
            "residual": float(self.residual),
            "layer": self.layer,
        }


@dataclass
class Decision:
    """Outcome of one admission query against per-task budgets.

    ``accepted`` uses the conservative ``upper`` (never the signed ``pred``), so a
    negative cross term cannot buy admission.  ``utilisation`` is the largest
    ``upper / budget`` ratio, clamped at zero.
    """

    accepted: bool
    utilisation: float
    worst_task: int
    per_task: Dict[int, DeltaPrediction]
    rank: int = 0
    step_scale: float = 1.0
    reason: str = "ok"
    latency_ms: float = 0.0

    @property
    def utilisation_excess(self) -> float:
        return max(self.utilisation - 1.0, 0.0)


# --------------------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------------------
class DeltaPredictor:
    """Evaluate candidate weight deviations against a set of registered tasks.

    Grouping
    --------
    Tasks are grouped by ``layer``; for each layer one batched product
    ``D @ [U_1 | U_2 | ... | U_t]`` produces the coordinates of every task's sketch
    basis, so the per-task cost is ``O(m d k)`` shared across tasks rather than
    repeated.  A task may appear on several layers; its per-layer contributions are
    summed (see the module docstring for the exact scope of that statement).

    The predictor stores no data, performs no I/O and is deterministic.
    """

    def __init__(self, tasks: Sequence[TaskStats]) -> None:
        if tasks is None:
            raise ValueError("tasks must be a sequence of TaskStats")
        self.tasks: List[TaskStats] = [self._validate(t) for t in tasks]
        self._by_task: Dict[int, List[TaskStats]] = {}
        self._by_layer: Dict[str, List[TaskStats]] = {}
        for stats in self.tasks:
            self._by_task.setdefault(stats.task_id, []).append(stats)
            self._by_layer.setdefault(stats.layer, []).append(stats)
        # Cached concatenated bases: one matmul per layer and candidate.
        self._basis: Dict[str, np.ndarray] = {}
        self._lam: Dict[str, np.ndarray] = {}
        self._offsets: Dict[str, np.ndarray] = {}
        self._gstack: Dict[str, np.ndarray] = {}
        for layer, group in self._by_layer.items():
            self._basis[layer] = np.concatenate([g.sketch.U for g in group], axis=1)
            self._lam[layer] = np.concatenate([g.sketch.lam for g in group], axis=0)
            if not group:
                self._offsets[layer] = np.zeros(0, dtype=np.int64)
                self._gstack[layer] = np.zeros((0, 0, 0))
                continue
            self._offsets[layer] = np.cumsum([0] + [g.sketch.rank for g in group])
            self._gstack[layer] = np.stack([g.G for g in group], axis=0)

    # -- construction helpers ----------------------------------------------------------
    @staticmethod
    def _validate(stats: TaskStats) -> TaskStats:
        if not isinstance(stats, TaskStats):
            raise TypeError(f"expected TaskStats, got {type(stats).__name__}")
        return stats

    @property
    def task_ids(self) -> List[int]:
        return sorted(self._by_task)

    @property
    def layers(self) -> List[str]:
        return sorted(self._by_layer)

    def __len__(self) -> int:
        return len(self.tasks)

    # -- prediction --------------------------------------------------------------------
    def predict(self, deltas: Mapping[str, np.ndarray]) -> Dict[int, DeltaPrediction]:
        """Predicted loss change for every registered task.

        ``deltas`` maps *layer name* to the applied deviation ``D = W_candidate -
        W_ref`` of shape ``(m, d)``.  Missing layers contribute zero.  An empty task
        set returns an empty dict.
        """
        if not isinstance(deltas, Mapping):
            raise ValueError("deltas must be a mapping layer -> D")
        quad_sum: Dict[int, float] = {tid: 0.0 for tid in self._by_task}
        cross_sum: Dict[int, float] = {tid: 0.0 for tid in self._by_task}
        resid_sum: Dict[int, float] = {tid: 0.0 for tid in self._by_task}
        for layer, group in self._by_layer.items():
            if not group or layer not in deltas:
                continue
            D = self._check_delta(layer, group, deltas[layer])
            sigma_max_sq = _spectral_norm_sq(D)
            z_all = D @ self._basis[layer]                      # (m, sum_j k_j)
            lam_all = self._lam[layer]
            offsets = self._offsets[layer]
            # One shared matmul; the per-task quadratic is a block sum over the rows
            # of the coordinate matrix (sum_i sum_j lam_j z_ij^2).
            contrib = (z_all * z_all) * lam_all[None, :]
            cross_all = 2.0 * np.einsum("tmd,md->t", self._gstack[layer], D)
            for idx, stats in enumerate(group):
                tid = stats.task_id
                k = stats.sketch.rank
                off = int(offsets[idx])
                if k > 0:
                    quad_sum[tid] += float(np.sum(contrib[:, off : off + k]))
                cross_sum[tid] += float(cross_all[idx])
                resid_sum[tid] += float(stats.sketch.residual_mass * sigma_max_sq)
        out: Dict[int, DeltaPrediction] = {}
        for tid, stats_list in self._by_task.items():
            quad = quad_sum[tid]
            cross = cross_sum[tid]
            residual = resid_sum[tid]
            pred = quad + cross
            upper = quad + residual + abs(cross)
            out[tid] = DeltaPrediction(
                task_id=int(tid),
                pred=float(pred),
                upper=float(upper),
                gap=float(upper - pred),
                cross=float(cross),
                residual=float(residual),
                layer=self._layer_label(stats_list),
            )
        return out

    def decide(
        self,
        deltas: Mapping[str, np.ndarray],
        budgets: Mapping[int, float],
        rank: int = 0,
        step_scale: float = 1.0,
    ) -> Decision:
        """Conservative admission decision: accept iff every ``upper <= budget``."""
        t0 = time.perf_counter()
        preds = self.predict(deltas)
        missing = [tid for tid in preds if tid not in budgets]
        if missing:
            raise ValueError(f"budgets missing for task ids {sorted(missing)}")
        utilisation = 0.0
        worst_task = -1
        accepted = True
        reason = "ok"
        for tid in sorted(preds):
            budget = float(budgets[tid])
            if not np.isfinite(budget) or budget <= 0.0:
                raise ValueError(f"budget for task {tid} must be finite and > 0")
            ratio = float(preds[tid].upper) / budget
            if ratio > utilisation:
                utilisation, worst_task = ratio, int(tid)
        utilisation = float(max(utilisation, 0.0))
        if preds and utilisation > 1.0:
            accepted = False
            reason = "budget"
        latency_ms = (time.perf_counter() - t0) * 1e3
        return Decision(
            accepted=bool(accepted),
            utilisation=utilisation,
            worst_task=int(worst_task),
            per_task=preds,
            rank=int(rank),
            step_scale=float(step_scale),
            reason=reason,
            latency_ms=float(latency_ms),
        )

    def growth_bound(self, task_id: int, delta_norm_2: float, delta_norm_fro: float) -> float:
        """Per-step arrival bound ``trace * ||d||_2^2 + 2 ||d||_F ||G||_F``.

        A valid one-step bound on ``upper`` for any single increment ``d``:
        ``tr(d Sigma d^T) <= trace * ||d||_2^2`` and
        ``|2 tr(d G^T)| <= 2 ||d||_F ||G||_F``.  For a task with several layers the
        per-layer terms are summed, using the supplied ``d`` norms for every layer
        (pass the *layer-local* norms and call once per layer if you need
        per-layer attribution).
        """
        if task_id not in self._by_task:
            raise KeyError(f"unknown task_id {task_id!r}")
        n2 = float(delta_norm_2)
        nf = float(delta_norm_fro)
        if not np.isfinite(n2) or not np.isfinite(nf) or n2 < 0.0 or nf < 0.0:
            raise ValueError("delta norms must be finite and non-negative")
        total = 0.0
        for stats in self._by_task[task_id]:
            g_norm = float(np.linalg.norm(stats.G, ord="fro"))
            total += float(stats.sketch.trace) * n2 * n2 + 2.0 * nf * g_norm
        return float(total)

    # -- internals ---------------------------------------------------------------------
    @staticmethod
    def _layer_label(stats_list: Sequence[TaskStats]) -> str:
        names = sorted({s.layer for s in stats_list})
        return names[0] if len(names) == 1 else "+".join(names)

    @staticmethod
    def _check_delta(layer: str, group: Sequence[TaskStats], delta: np.ndarray) -> np.ndarray:
        arr = np.asarray(delta, dtype=np.float64)
        expected = group[0].shape
        if arr.ndim != 2 or arr.shape != expected:
            raise ValueError(
                f"delta for layer {layer!r} has shape {arr.shape}, expected {expected}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"delta for layer {layer!r} contains non-finite values")
        return arr
