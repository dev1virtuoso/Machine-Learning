"""The FABLE scheduler: forgetting-aware admission control over LoRA updates.

Three loops run at different time scales.

* **Per step** -- admission control.  The optimiser proposes an exact dense update
  ``dW``; the ledger evaluates the resulting loss of *every previous task* exactly
  (Theorem 1).  If the worst task would leave its budget, the update is retried at a
  lower rank; if no rank fits, the step is skipped.  This is the "should I update,
  and at which rank?" decision.
* **Per step** -- cheap anchoring.  When a task's budget utilisation climbs past a
  trigger, the scheduler injects the exact gradient of the bounded quantity
  ``sum_t F_t`` into the update.  That gradient is ``2 (D_t Sigma_t + G_t)`` per task
  and costs two matmuls: no replay buffer, no Fisher matrix, no extra forward pass.
* **Per window** -- rank control.  A proportional controller on the moving-average
  budget utilisation grows the rank cap when the gate is idle and shrinks it when the
  gate is saturated (or when the memory guard trips).

Everything the scheduler decides is written to a trace so that a run can be audited
step by step.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from ..config import SchedulerConfig
from ..models.minivla import MiniVLA
from ..theory.risk import RiskLedger
from .gated_optim import GateDecision, StepOutcome

__all__ = ["FABLEScheduler", "SchedulerStats"]


class SchedulerStats:
    """Running counters exposed to the report."""

    def __init__(self) -> None:
        self.steps = 0
        self.accepted = 0
        self.skipped = 0
        self.throttled = 0
        self.anchor_steps = 0
        self.rank_changes = 0

    def as_dict(self) -> Dict[str, float]:
        total = max(self.steps, 1)
        return {
            "steps": self.steps,
            "accepted": self.accepted,
            "skipped": self.skipped,
            "throttled": self.throttled,
            "anchor_steps": self.anchor_steps,
            "rank_changes": self.rank_changes,
            "skip_rate": round(self.skipped / total, 4),
            "throttle_rate": round(self.throttled / total, 4),
        }


class FABLEScheduler:
    def __init__(
        self,
        cfg: SchedulerConfig,
        ledger: RiskLedger,
        model: MiniVLA,
        memory=None,
        logger=None,
    ) -> None:
        self.cfg = cfg
        self.ledger = ledger
        self.model = model
        self.memory = memory
        self.logger = logger
        self.stats = SchedulerStats()
        self.rank_cap = int(cfg.rank_controller.max_rank)
        self.model.adapters.set_rank_caps(self.rank_cap, apply_now=True)

        self.util_window: Deque[float] = deque(maxlen=max(int(cfg.rank_controller.window), 1))
        self.trace: List[Dict[str, object]] = []
        self.anchor_remaining = 0
        self.anchor_cooldown = 0
        self._steps_since_rank_change = 0
        self._current_task: int = -1
        self._global_step: int = 0
        self._basis_cache: Optional[Dict[str, torch.Tensor]] = None

    # ----------------------------------------------------------------------------------
    # Admission control
    # ----------------------------------------------------------------------------------
    def gate(self, deltas: Dict[str, np.ndarray]) -> GateDecision:
        """Called by the optimiser for every candidate rank, before committing."""
        if not self.cfg.enabled or len(self.ledger) == 0:
            return GateDecision(accepted=True, reason="no_ledger")

        current = self.model.adapters.effective_weights()
        candidate = {name: current[name] + np.asarray(d, dtype=np.float64) for name, d in deltas.items()}
        estimates = self.ledger.evaluate(candidate)
        util, worst = self.ledger.utilisation(estimates)
        accepted = self.ledger.admits(estimates)
        return GateDecision(
            accepted=accepted,
            utilisation=float(util),
            worst_task=int(worst),
            reason="ok" if accepted else f"budget_task_{worst}",
            estimates=estimates,
        )

    # ----------------------------------------------------------------------------------
    # Safe-direction projection
    # ----------------------------------------------------------------------------------
    def invalidate_basis(self) -> None:
        """Call after a new task is registered: the safe subspace only grows."""
        self._basis_cache = None

    def safe_project(self, deltas: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Project an update onto the complement of the old tasks' principal subspaces."""
        if not self.cfg.safe_projection or len(self.ledger) == 0 or not deltas:
            return deltas
        if self._basis_cache is None:
            basis = self.ledger.safe_basis(int(self.cfg.safe_dims))
            device = next(iter(deltas.values())).device
            self._basis_cache = {
                name: torch.as_tensor(mat, dtype=torch.float32, device=device) for name, mat in basis.items()
            }
        out: Dict[str, torch.Tensor] = {}
        for name, delta in deltas.items():
            basis = self._basis_cache.get(name)
            if basis is None or basis.numel() == 0:
                out[name] = delta
                continue
            out[name] = delta - (delta @ basis) @ basis.T
        return out

    # ----------------------------------------------------------------------------------
    # Per-step bookkeeping
    # ----------------------------------------------------------------------------------
    def observe(
        self,
        outcome: StepOutcome,
        loss: float = 0.0,
        step: int = 0,
        task: int = -1,
    ) -> None:
        self._current_task = task
        self.stats.steps += 1
        if outcome.accepted:
            self.stats.accepted += 1
            if outcome.rank > 0 and outcome.rank < self.rank_cap:
                self.stats.throttled += 1
        else:
            self.stats.skipped += 1
            if self.ledger.budget_adapt:
                # ablations only: widen the worst task's budget so training can continue
                for tid in self.ledger.task_ids:
                    self.ledger.relax_budget(tid)

        self.util_window.append(float(outcome.utilisation))

        # -- anchoring -------------------------------------------------------------
        if outcome.accepted:
            if self.anchor_remaining > 0:
                self.anchor_remaining -= 1
                self.stats.anchor_steps += 1
            if self.anchor_cooldown > 0:
                self.anchor_cooldown -= 1
            if (
                self.cfg.anchor.enabled
                and self.anchor_remaining == 0
                and self.anchor_cooldown == 0
                and outcome.utilisation > self.cfg.anchor.trigger
            ):
                self.anchor_remaining = int(self.cfg.anchor.steps)
                self.anchor_cooldown = int(self.cfg.anchor.steps) + int(self.cfg.anchor.cooldown)
            elif self.anchor_remaining > 0 and outcome.utilisation < self.cfg.anchor.release:
                self.anchor_remaining = 0

        # -- global rank control ---------------------------------------------------
        self._steps_since_rank_change += 1
        if self.cfg.rank_controller.enabled:
            self._maybe_adjust_rank()

        self._global_step += 1
        if self.cfg.record_trace:
            self.trace.append(
                {
                    "task": int(task),
                    "step": int(self._global_step),
                    "task_step": int(step),
                    "accepted": bool(outcome.accepted),
                    "rank": int(outcome.rank),
                    "rank_cap": int(self.rank_cap),
                    "utilisation": round(float(outcome.utilisation), 5),
                    "anchor": bool(self.anchor_remaining > 0),
                    "loss": round(float(loss), 6),
                    "grad_norm": round(float(outcome.grad_norm), 6),
                    "scale": round(float(outcome.scale), 3),
                    "skipped": int(outcome.skipped),
                }
            )

    # ----------------------------------------------------------------------------------
    # Rank controller
    # ----------------------------------------------------------------------------------
    def _maybe_adjust_rank(self) -> None:
        rc = self.cfg.rank_controller
        if self._steps_since_rank_change < max(int(rc.cooldown), 1):
            return
        if len(self.util_window) < max(int(rc.window) // 2, 2):
            return
        mean_util = float(np.mean(self.util_window))
        new_cap = self.rank_cap
        memory_pressure = bool(
            self.memory is not None
            and self.memory.budget_mb > 0
            and self.memory.utilisation() > rc.memory_trigger
        )
        if memory_pressure or mean_util > rc.hi:
            new_cap = max(int(rc.min_rank), self.rank_cap - int(rc.step))
        elif mean_util < rc.lo:
            new_cap = min(int(rc.max_rank), self.rank_cap + int(rc.step))
        if new_cap != self.rank_cap:
            self.rank_cap = int(new_cap)
            # The cap is enforced by the optimiser on the next gated step, so the
            # projection itself stays inside the certificate.
            self.model.adapters.set_rank_caps(self.rank_cap, apply_now=False)
            self.stats.rank_changes += 1
            self._steps_since_rank_change = 0
            if self.logger is not None:
                self.logger.info(
                    "rank cap -> %d (mean utilisation %.3f, memory %.2f)",
                    self.rank_cap,
                    mean_util,
                    self.memory.utilisation() if self.memory is not None else 0.0,
                )

    # ----------------------------------------------------------------------------------
    # Anchoring gradient
    # ----------------------------------------------------------------------------------
    def anchor_gradient(self) -> Optional[Dict[str, torch.Tensor]]:
        """Relative-normalised gradient of ``sum_t F_t`` w.r.t. each adapter delta."""
        if not self.cfg.anchor.enabled or self.anchor_remaining <= 0 or len(self.ledger) == 0:
            return None
        weights = self.model.adapters.effective_weights()
        anchor_grads = self.ledger.anchor_gradient(weights, lam=1.0)
        out: Dict[str, torch.Tensor] = {}
        for name, layer in self.model.adapters.items():
            g_anchor = anchor_grads.get(name)
            if g_anchor is None or layer.delta.grad is None:
                continue
            task_grad = layer.delta.grad.detach()
            anchor_norm = float(np.linalg.norm(g_anchor))
            task_norm = float(task_grad.norm())
            if anchor_norm <= 0:
                continue
            scale = self.cfg.anchor.lam * task_norm / (anchor_norm + 1e-12)
            out[name] = torch.as_tensor(
                g_anchor * scale, dtype=task_grad.dtype, device=task_grad.device
            )
        return out or None

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        trail = self.trace[-200:]
        return {
            "enabled": bool(self.cfg.enabled),
            "stats": self.stats.as_dict(),
            "final_rank_cap": int(self.rank_cap),
            "mean_utilisation": round(float(np.mean(self.util_window)), 4) if self.util_window else 0.0,
            "trace_tail": trail,
            "budget_frac": self.cfg.budget_frac,
            "sketch_rank": self.cfg.sketch_rank,
        }

    def save_trace(self, path: str) -> None:
        from ..utils import save_jsonl

        save_jsonl(self.trace, path)
