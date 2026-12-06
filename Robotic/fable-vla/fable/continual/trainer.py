"""Per-task training loop with the FABLE scheduler in the loop.

The loop is deliberately thin: forward, loss, backward, *optionally* add the anchor
gradient, then hand control to :class:`~fable.continual.gated_optim.GatedAdam`,
which decides -- with the forgetting ledger -- whether and at which rank the update
is allowed to land.

At the end of a task the trainer freezes the three summaries the certificate needs
(input covariance, residual correlation, reference weights) and returns them to the
stream, which registers the task with the ledger.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..data.tasks import TaskDataset
from ..models.minivla import MiniVLA
from ..theory.linear_regression import TaskLossMoments
from ..theory.subspace import StreamingMoments
from ..utils import RunningMeter, get_logger
from .ewc import OnlineEWC
from .gated_optim import GatedAdam
from .scheduler import FABLEScheduler

__all__ = ["TaskTrainResult", "Trainer"]


@dataclass
class TaskTrainResult:
    task_index: int
    name: str
    steps: int
    accepted: int
    skipped: int
    first_loss: float
    final_loss: float
    ref_loss: float
    loss_curve: List[float]
    moments: Dict[str, TaskLossMoments]
    weights_ref: Dict[str, np.ndarray]
    rank_cap_start: int
    rank_cap_end: int
    elapsed_s: float
    grad_norm_mean: float
    anchor_loss_gain: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_index": self.task_index,
            "name": self.name,
            "steps": self.steps,
            "accepted": self.accepted,
            "skipped": self.skipped,
            "first_loss": round(self.first_loss, 6),
            "final_loss": round(self.final_loss, 6),
            "ref_loss": round(self.ref_loss, 6),
            "loss_curve": [round(v, 6) for v in self.loss_curve],
            "rank_cap_start": self.rank_cap_start,
            "rank_cap_end": self.rank_cap_end,
            "elapsed_s": round(self.elapsed_s, 3),
            "grad_norm_mean": round(self.grad_norm_mean, 6),
            "n_moments": len(self.moments),
        }


class Trainer:
    def __init__(
        self,
        model: MiniVLA,
        cfg: ExperimentConfig,
        optimizer: GatedAdam,
        scheduler: FABLEScheduler,
        memory=None,
        device: Optional[torch.device] = None,
        ewc: Optional[OnlineEWC] = None,
        logger=None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.memory = memory
        self.device = device or torch.device("cpu")
        self.ewc = ewc
        self.logger = logger or get_logger("fable.trainer")

    # -- helpers -------------------------------------------------------------------------
    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    @torch.no_grad()
    def _task_loss(self, dataset: TaskDataset, batch_size: int = 64) -> float:
        self.model.eval()
        meter = RunningMeter()
        for images, actions, slots in dataset.batches(batch_size, shuffle=False):
            pred, _ = self.model(self._tensor(images), self._tensor(slots))
            loss = F.mse_loss(pred, self._tensor(actions), reduction="none")
            meter.update(float(loss.mean()), n=len(images))
        self.model.train()
        return meter.mean

    # -- training ------------------------------------------------------------------------
    def train_task(self, task_index: int, dataset: TaskDataset) -> TaskTrainResult:
        cfg = self.cfg
        self.model.train()
        bs = int(cfg.data.batch_size)
        epochs = int(cfg.train.epochs)
        rng = np.random.default_rng(cfg.seed * 1000 + task_index)
        rank_start = int(self.scheduler.rank_cap)

        moments: Optional[StreamingMoments] = None  # filled on the last epoch
        loss_curve: List[float] = []
        step = 0
        accepted = skipped = 0
        grad_norms: List[float] = []
        t0 = time.time()

        for epoch in range(epochs):
            meter = RunningMeter()
            collect = epoch == epochs - 1
            for images, actions, slots in dataset.batches(bs, shuffle=True, rng=rng):
                x = self._tensor(images)
                y = self._tensor(actions)
                s = self._tensor(slots)

                pred, h = self.model(x, s, return_features=True)
                loss = F.mse_loss(pred, y)
                if self.ewc is not None and self.ewc.active:
                    loss = loss + self.ewc.penalty(self.model)

                self.optimizer.zero_grad()
                loss.backward()

                anchor = self.scheduler.anchor_gradient()
                if anchor:
                    for name, g in anchor.items():
                        layer = self.model.adapters[name]
                        if layer.delta.grad is not None:
                            layer.delta.grad.add_(g)

                if collect:
                    if moments is None:
                        moments = StreamingMoments(int(h.shape[1]), int(y.shape[1] * y.shape[2]))
                    moments.update(
                        h.detach().float().cpu().numpy(),
                        y.reshape(y.shape[0], -1).detach().float().cpu().numpy(),
                    )

                outcome = self.optimizer.step()
                self.scheduler.observe(outcome, loss=float(loss.detach()), step=step, task=task_index)
                if outcome.accepted:
                    accepted += 1
                else:
                    skipped += 1
                grad_norms.append(outcome.grad_norm)
                meter.update(float(loss.detach()), n=len(images))
                step += 1
                if self.memory is not None:
                    self.memory.sample()

            loss_curve.append(meter.mean)
            if self.logger and (epoch % max(epochs // 3, 1) == 0 or epoch == epochs - 1):
                self.logger.info(
                    "task %d/%d epoch %d/%d  loss=%.5f  accepted=%d skipped=%d rank_cap=%d",
                    task_index + 1,
                    cfg.data.n_tasks,
                    epoch + 1,
                    epochs,
                    meter.mean,
                    accepted,
                    skipped,
                    self.scheduler.rank_cap,
                )

        # -- on-policy relabelling (DAgger) ----------------------------------------------
        # Behaviour cloning on expert states leaves the policy fragile once it drifts off
        # the expert's trajectory; one DAgger round inside the task makes the learned
        # skill closed-loop competent, so the success metric measures retention rather
        # than control fragility.
        if int(cfg.train.dagger_rounds) > 0:
            from .pretrain import collect_dagger

            extra = collect_dagger(
                self.model,
                dataset.spec,
                int(cfg.train.dagger_episodes),
                self.device,
                image_size=self.cfg.data.image_size,
                horizon=self.cfg.model.chunk_size,
                seed=cfg.seed + 13 * task_index,
            )
            combined = TaskDataset(
                dataset.spec,
                np.concatenate([dataset.images, extra.images], 0),
                np.concatenate([dataset.slots, extra.slots], 0),
                np.concatenate([dataset.actions, extra.actions], 0),
            )
            for epoch in range(int(cfg.train.dagger_epochs)):
                meter = RunningMeter()
                for images, actions, slots in combined.batches(bs, shuffle=True, rng=rng):
                    x = self._tensor(images)
                    y = self._tensor(actions)
                    s_ = self._tensor(slots)
                    pred, _ = self.model(x, s_)
                    loss = F.mse_loss(pred, y)
                    if self.ewc is not None and self.ewc.active:
                        loss = loss + self.ewc.penalty(self.model)
                    self.optimizer.zero_grad()
                    loss.backward()
                    anchor = self.scheduler.anchor_gradient()
                    if anchor:
                        for name, g in anchor.items():
                            if self.model.adapters[name].delta.grad is not None:
                                self.model.adapters[name].delta.grad.add_(g)
                    outcome = self.optimizer.step()
                    self.scheduler.observe(outcome, loss=float(loss.detach()), step=step, task=task_index)
                    accepted += int(outcome.accepted)
                    skipped += int(not outcome.accepted)
                    grad_norms.append(outcome.grad_norm)
                    meter.update(float(loss.detach()), n=len(images))
                    step += 1
                    if self.memory is not None:
                        self.memory.sample()
            loss_curve.append(meter.mean)
            self.logger.info(
                "task %d dagger epoch %d/%d  loss=%.5f",
                task_index + 1,
                epoch + 1,
                cfg.train.dagger_epochs,
                meter.mean,
            )

        # -- freeze the task summary -----------------------------------------------------
        if moments is None:
            raise RuntimeError("no training step ran: cannot build the task summary")
        weights_ref = self.model.adapters.effective_weights()
        # Theorem 1 is stated for the *sum* over outputs; the trainer reports the mean
        # loss, so both the covariance and the cross moment are divided by m.  All
        # downstream quantities (bounds, budgets, anchors) then live in mean-loss units,
        # i.e. the same units as the logged training loss.
        sigma_full = moments.sigma / moments.m
        cross_full = moments.cross / moments.m
        sketch = moments.sketch(int(cfg.scheduler.sketch_rank)).scaled(1.0 / moments.m)
        layer_moments: Dict[str, TaskLossMoments] = {}
        for name, layer in self.model.adapters.items():
            W_ref = weights_ref[name]
            residual_corr = W_ref @ sigma_full - cross_full
            ref_loss = _quadratic_loss(W_ref, sigma_full, cross_full, moments)
            layer_moments[name] = TaskLossMoments(
                sigma=sketch,
                residual_corr=residual_corr,
                n=moments.n,
                mean_loss=float(ref_loss),
            )
        ref_loss = float(np.mean([m.mean_loss for m in layer_moments.values()]))

        if self.ewc is not None:
            self.ewc.update(self.model, dataset, batch_size=bs, seed=cfg.seed + task_index)

        result = TaskTrainResult(
            task_index=task_index,
            name=dataset.spec.name,
            steps=step,
            accepted=accepted,
            skipped=skipped,
            first_loss=float(loss_curve[0]) if loss_curve else float("nan"),
            final_loss=float(loss_curve[-1]) if loss_curve else float("nan"),
            ref_loss=ref_loss,
            loss_curve=loss_curve,
            moments=layer_moments,
            weights_ref=weights_ref,
            rank_cap_start=rank_start,
            rank_cap_end=int(self.scheduler.rank_cap),
            elapsed_s=time.time() - t0,
            grad_norm_mean=float(np.mean(grad_norms)) if grad_norms else 0.0,
        )
        self.logger.info(
            "task %-22s done: ref_loss=%.5f  steps=%d  skip_rate=%.2f  rank %d->%d  %.1fs",
            result.name,
            result.ref_loss,
            result.steps,
            result.skipped / max(result.steps, 1),
            result.rank_cap_start,
            result.rank_cap_end,
            result.elapsed_s,
        )
        return result


def _quadratic_loss(
    W: np.ndarray, sigma: np.ndarray, cross: np.ndarray, moments: StreamingMoments
) -> float:
    """Exact ``E||W h - y||^2`` from the accumulated moments (no extra data pass)."""
    mean_yy = float(np.trace(moments.sum_yy) / max(moments.n, 1)) / max(moments.m, 1)
    value = float(np.trace(W @ sigma @ W.T)) - 2.0 * float(np.sum(W * cross)) + mean_yy
    return max(value, 0.0)
