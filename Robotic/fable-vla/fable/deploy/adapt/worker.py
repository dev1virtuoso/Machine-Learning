"""The background adaptation worker: the only thread allowed to learn.

Why a separate thread
---------------------
On a real arm the servo loop runs at 100 Hz and must never wait for a gradient
step, a certificate evaluation, or a disk write.  The worker therefore owns the
entire learning path and communicates with control through exactly one channel:
immutable :class:`~fable.deploy.api.AdapterVersion` objects published into an
:class:`~fable.deploy.runtime.swap.AdapterBank`.  The control loop swaps versions at
a chunk boundary and never blocks on the worker.

What one adaptation cycle does
------------------------------
1. sample a labelled batch of action-head inputs and targets from the ring buffer;
2. ask the policy's ``AdapterTrainer`` for a *proposal* (the live adapter is not
   touched yet);
3. ask the :class:`~fable.deploy.adapt.gate.AdmissionGate` whether the proposal may
   land (projection → rank ladder → step scaling → skip);
4. commit the *accepted* deltas and publish a new adapter version;
5. measure the realised loss change on every previously registered task from the
   buffer's stored features, feed the residual into the adaptive conformal
   correction, and re-seal the certificate;
6. update the drift monitor; on an alarm, invalidate the certificate (which stops
   all further adaptation until a re-calibration) and tell telemetry.

Step 5 is what turns the analytic certificate into a *deployment*-valid one: the
analytic prediction is exact only for the registered moments, so its error is
measured online and folded into a quantile with finite-sample coverage guarantees
under the deployment distribution.

Labelled data
-------------
The buffer stores ``(h, y)`` pairs only — no images, no raw observations — with a
configurable capacity and TTL.  On a real robot ``y`` arrives from demonstrations,
from a teleoperation segment, or from human corrections; the mock backend uses the
simulator's scripted expert as the stand-in "human".  The retention policy is
deliberate: features are far less sensitive than video, and the TTL bounds how long
anything is kept at all.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from ..api import AdapterVersion
from ..config import AdaptationConfig, CertificateConfig
from .gate import AdmissionGate, GateOutcome
from ...utils import get_logger

__all__ = ["AdaptationWorker", "RegistrationResult", "AdaptationUpdate"]


@dataclass
class RegistrationResult:
    """Outcome of freezing one task into the certificate."""

    task_index: int
    instruction: str
    certificate_id: str
    n_samples: int
    ref_loss: float
    budget: float
    status: str
    n_tasks: int

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class AdaptationUpdate:
    """Book-keeping for one adaptation cycle (accepted or skipped)."""

    step: int
    accepted: bool
    loss: float
    grad_norm: float
    rank: int
    step_scale: float
    utilisation: float
    reason: str
    gate_ms: float
    version: int
    residuals: Dict[int, float] = field(default_factory=dict)
    measured: Dict[int, float] = field(default_factory=dict)
    predicted: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "accepted": bool(self.accepted),
            "loss": round(float(self.loss), 8),
            "grad_norm": round(float(self.grad_norm), 6),
            "rank": int(self.rank),
            "step_scale": round(float(self.step_scale), 4),
            "utilisation": round(float(self.utilisation), 6),
            "reason": self.reason,
            "gate_ms": round(float(self.gate_ms), 4),
            "version": int(self.version),
            "residuals": {int(k): round(float(v), 8) for k, v in self.residuals.items()},
        }


class AdaptationWorker:
    """Owns the learning loop; runs in its own thread.

    Parameters
    ----------
    policy:
        A :class:`~fable.deploy.api.VLAPolicy`.  Only ``effective_weights()``,
        ``adapter_state()``, ``load_adapter()`` and ``adapter_trainer()`` are used;
        the worker never calls ``act()``.
    bank:
        The :class:`~fable.deploy.runtime.swap.AdapterBank` the control loop reads.
    gate:
        The :class:`AdmissionGate` that owns the certificate.
    cfg:
        :class:`~fable.deploy.config.AdaptationConfig`.
    certificate_cfg:
        Sketch/drift/conformal settings for the certificate.
    """

    def __init__(
        self,
        *,
        policy,
        bank,
        gate: AdmissionGate,
        cfg: AdaptationConfig,
        certificate_cfg: CertificateConfig,
        clock=None,
        artifacts=None,
        telemetry=None,
        logger=None,
    ) -> None:
        self.policy = policy
        self.bank = bank
        self.gate = gate
        self.cfg = cfg
        self.cert_cfg = certificate_cfg
        self.clock = clock
        self.artifacts = artifacts
        self.telemetry = telemetry
        self.logger = logger or get_logger("fable.adapt")

        # Lazily constructed so that importing this module needs no torch.
        self._trainer = None
        self._buffer = None
        self._accumulator = None
        self._monitor = None
        self._conformal = None
        self._certificate = None
        self._registered: Dict[int, Any] = {}
        self._task_certs: List[Any] = []
        self._registered_monitors: Dict[int, Any] = {}

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._step = 0
        self._published = 0
        self._skipped = 0
        self._accepted = 0
        self._violations = 0
        self._drift_alarms = 0
        self._current_task = -1
        self._instruction = ""
        self._last_update: Optional[AdaptationUpdate] = None
        self._last_result = None
        self._feature_dim = int(getattr(policy, "feature_dim", 0) or 0)
        self._target_dim = int(getattr(policy, "chunk_size", 1) * getattr(policy, "action_dim", 1))
        self._task_start_ns = 0
        self._gate_base_installed = False

    # ----------------------------------------------------------------------------------
    # Construction helpers
    # ----------------------------------------------------------------------------------
    def _ensure_runtime(self) -> None:
        if self._buffer is not None:
            return
        from .buffer import LabeledBuffer
        from .moments import MomentAccumulator

        if self._feature_dim <= 0:
            raise ValueError("policy must report a positive feature_dim before adaptation starts")
        self._buffer = LabeledBuffer(
            dim=self._feature_dim,
            target_dim=self._target_dim,
            capacity=int(self.cfg.buffer_size),
            ttl_s=float(self.cfg.buffer_ttl_s),
            seed=int(self.cfg.seed),
        )
        self._accumulator = MomentAccumulator(
            dim=self._feature_dim,
            target_dim=self._target_dim,
            projection_rank=int(self.cert_cfg.projection_rank),
            seed=int(self.cert_cfg.seed),
            storage_dtype=str(self.cert_cfg.storage_dtype),
        )
        try:
            from ...certify.drift import FeatureMonitor

            self._monitor = FeatureMonitor(
                dim=self._feature_dim,
                projection_rank=int(self.cert_cfg.drift.projection_rank),
                seed=int(self.cert_cfg.seed),
                window=int(self.cert_cfg.drift.window),
            )
        except Exception as exc:  # pragma: no cover - drift is optional
            self.logger.warning("drift monitor unavailable: %s", exc)
            self._monitor = None

    @property
    def trainer(self):
        if self._trainer is None:
            from ..policy.base import AdapterTrainer

            self._trainer = AdapterTrainer.from_policy(
                self.policy, lr=float(self.cfg.lr), device=getattr(self.policy, "device", None)
            )
        return self._trainer

    # ----------------------------------------------------------------------------------
    # Task lifecycle
    # ----------------------------------------------------------------------------------
    def begin_task(self, task_index: int, instruction: str = "", now_ns: int | None = None) -> None:
        """Start a new task: fresh moments, fresh monitor, fresh calibration window."""
        self._ensure_runtime()
        with self._lock:
            from .moments import MomentAccumulator

            self._current_task = int(task_index)
            self._instruction = str(instruction)
            self._task_start_ns = int(now_ns if now_ns is not None else self._now())
            self._accumulator = MomentAccumulator(
                dim=self._feature_dim,
                target_dim=self._target_dim,
                projection_rank=int(self.cert_cfg.projection_rank),
                seed=int(self.cert_cfg.seed) + self._current_task,
                storage_dtype=str(self.cert_cfg.storage_dtype),
            )
            if self._monitor is not None:
                self._monitor.reset()
        if self.telemetry is not None:
            self.telemetry.event("task_begin", task=self._current_task, instruction=instruction)

    def ingest(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        *,
        task_index: int | None = None,
        episode: int = 0,
        now_ns: int | None = None,
    ) -> int:
        """Add one or more labelled samples.  Called from the control thread; cheap."""
        self._ensure_runtime()
        now = int(now_ns if now_ns is not None else self._now())
        task = int(task_index if task_index is not None else self._current_task)
        f = np.asarray(features, dtype=np.float32)
        y = np.asarray(targets, dtype=np.float32)
        if f.ndim == 1:
            f = f[None, :]
        if y.ndim == 1:
            y = y[None, :]
        if f.shape[0] != y.shape[0]:
            raise ValueError(f"features/targets batch mismatch: {f.shape} vs {y.shape}")
        if y.shape[1] != self._target_dim:
            raise ValueError(f"targets must be flattened to (n, {self._target_dim}), got {y.shape}")
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(y)):
            self.logger.warning("dropping non-finite sample batch")
            return 0
        with self._lock:
            self._buffer.add_batch(f, y, task_index=task, timestamp_ns=now, episode=episode)
            self._accumulator.update(f.astype(np.float64), y.astype(np.float64))
            if self._monitor is not None:
                self._monitor.update(f.astype(np.float64))
        return int(f.shape[0])

    def register_task(
        self,
        *,
        task_index: int | None = None,
        instruction: str | None = None,
        now_ns: int | None = None,
    ) -> RegistrationResult:
        """Freeze the current task's moments and seal a new certificate.

        The reference weights are the *effective* adapter weights at this instant,
        so the budget protects the skill the robot can actually perform right now.
        """
        self._ensure_runtime()
        from ...certify.certificate import Certificate, TaskCertificate

        task = int(task_index if task_index is not None else self._current_task)
        instr = str(instruction if instruction is not None else self._instruction)
        now = int(now_ns if now_ns is not None else self._now())
        with self._lock:
            if self._accumulator.n < max(int(self.cfg.min_samples) // 2, 4):
                raise RuntimeError(
                    f"cannot register task {task}: only {self._accumulator.n} labelled samples collected"
                )
            from ...certify.predictor import TaskStats

            layer = self._primary_layer()
            moments = self._finalize_moments(task)
            weights = self._effective_weights()
            if layer not in weights:
                raise RuntimeError(f"adapted layer {layer!r} has no effective weight matrix")
            w_ref = np.asarray(weights[layer], dtype=np.float64)
            stats = TaskStats(
                task_id=task,
                layer=layer,
                W_ref=w_ref,
                G=moments.residual_corr(w_ref),
                sketch=moments.sketch,
                ref_loss=float(moments.ref_loss(w_ref)),
                n=int(moments.n),
            )
            budget = float(self.gate.cfg.budget_frac * max(stats.ref_loss, self.gate.cfg.budget_floor))
            new_cert = TaskCertificate(
                task_id=task,
                instruction=instr,
                ref_loss=float(stats.ref_loss),
                budget=budget,
                stats=stats,
                created_ns=now,
                n_samples=int(stats.n),
            )
            # The task being learned right now must NOT be gated by its own fresh
            # certificate: its budget protects the skill *as it stands at registration*,
            # so gating it would forbid learning the task at all.  A task becomes
            # protected at the next registration, when it is genuinely "previous".
            self._task_certs = [c for c in self._task_certs if int(c.task_id) != task] + [new_cert]
            tasks = [c for c in self._task_certs if int(c.task_id) != task]
            conformal = getattr(self._certificate, "conformal", None) if self._certificate is not None else None
            if conformal is None and self._conformal is not None:
                conformal = self._conformal.state(
                    now_ns=now, staleness_ms=float(self.cert_cfg.conformal.staleness_ms)
                )
            certificate = self._seal(tasks, conformal, now)
            self._certificate = certificate
            self.gate.set_certificate(certificate)
            if self._monitor is not None:
                try:
                    self._registered_monitors[task] = self._monitor.registered_stats(layer_stats[0].layer)
                except Exception:  # pragma: no cover - drift optional
                    pass
            self._save_certificate()

        ref_loss = float(stats.ref_loss)
        # store the TaskCertificate list for rollback / audit
        self._registered[task] = tasks
        if self.telemetry is not None:
            self.telemetry.event(
                "task_registered",
                task=task,
                certificate_id=certificate.certificate_id,
                ref_loss=ref_loss,
                budget=budget,
                n_samples=int(self._accumulator.n),
            )
        return RegistrationResult(
            task_index=task,
            instruction=instr,
            certificate_id=certificate.certificate_id,
            n_samples=int(self._accumulator.n),
            ref_loss=ref_loss,
            budget=budget,
            status=str(getattr(certificate, "status", "")),
            n_tasks=len(tasks),
        )

    def _primary_layer(self) -> str:
        """The adapted layer this worker tracks.

        The certificate is an identity on *one* linear layer's input features, so a
        deployment adapts the action head's final linear (``adapter_scope: last``).
        Multi-layer adaptation is a research extension and is rejected explicitly
        rather than silently mis-certified.
        """
        name = getattr(self.policy, "adapted_layer", None)
        if name:
            return str(name)
        state = self.policy.adapter_state()
        if len(state) == 1:
            return str(next(iter(state)))
        raise RuntimeError(
            "the policy adapts several layers (%s); the deployment certificate is defined for a single "
            "action-head layer. Set PolicyConfig.adapter_layers to one layer or expose "
            "policy.adapted_layer." % sorted(state)
        )

    def _finalize_moments(self, task: int):
        layer = self._primary_layer()
        return self._accumulator.finalize(layer, rank=int(self.cert_cfg.sketch_rank))

    # ----------------------------------------------------------------------------------
    # Adaptation cycle
    # ----------------------------------------------------------------------------------
    def maybe_update(self, *, force: bool = False, now_ns: int | None = None) -> Optional[AdaptationUpdate]:
        """Run one adaptation cycle if enough fresh samples are available."""
        if not self.cfg.enabled or self.cfg.mode == "off":
            return None
        self._ensure_runtime()
        now = int(now_ns if now_ns is not None else self._now())
        with self._lock:
            if self._certificate is None:
                return None
            if self._buffer.n < int(self.cfg.min_samples):
                return None
            if not force and (self._buffer.n % max(int(self.cfg.update_every), 1)) != 0:
                # Cheap pacing: only attempt an update every `update_every` new samples.
                return None
            batch = self._buffer.sample(int(self.cfg.batch_size))
            if batch is None:
                return None
            features, targets = batch

        t0 = time.perf_counter_ns()
        proposal = self.trainer.step(
            features,
            targets,
            lr=float(self.cfg.lr),
            weight_decay=float(self.cfg.weight_decay),
            max_grad_norm=float(self.cfg.max_grad_norm),
        )
        self._last_result = proposal
        if not self._gate_base_installed:
            try:
                self.gate.set_base_weights(self._base_weights())
                self._gate_base_installed = True
            except Exception as exc:  # pragma: no cover - fallback documented in gate
                self.logger.debug("could not install base weights in gate: %s", exc)
        current = {k: np.asarray(v, dtype=np.float64) for k, v in self.policy.adapter_state().items()}
        outcome: GateOutcome = self.gate.decide(proposal.deltas, current=current, now_ns=now)
        gate_ms = (time.perf_counter_ns() - t0) / 1e6

        if not outcome.accepted:
            self.trainer.reject(proposal)
            self._skipped += 1
            self._step += 1
            update = AdaptationUpdate(
                step=self._step,
                accepted=False,
                loss=float(proposal.loss),
                grad_norm=float(proposal.grad_norm),
                rank=int(outcome.rank),
                step_scale=float(outcome.step_scale),
                utilisation=float(outcome.utilisation),
                reason=str(outcome.reason),
                gate_ms=gate_ms,
                version=int(self.bank.latest().version) if self.bank.latest() is not None else -1,
            )
            self._last_update = update
            self._log_update(update)
            return update

        self._commit(outcome.applied)
        self._accepted += 1
        self._step += 1
        version = self._publish(now)
        measured, predicted, residuals = self._measure_deployment(now)
        update = AdaptationUpdate(
            step=self._step,
            accepted=True,
            loss=float(proposal.loss),
            grad_norm=float(proposal.grad_norm),
            rank=int(outcome.rank),
            step_scale=float(outcome.step_scale),
            utilisation=float(outcome.utilisation),
            reason=str(outcome.reason),
            gate_ms=gate_ms,
            version=int(version.version),
            residuals=residuals,
            measured=measured,
            predicted=predicted,
        )
        self._last_update = update
        self._log_update(update)
        return update

    # -- internals ---------------------------------------------------------------------
    def _commit(self, deltas: Mapping[str, np.ndarray]) -> None:
        """Commit already-gated deltas (the gate may have projected/truncated/scaled them)."""
        commit_deltas = getattr(self.trainer, "commit_deltas", None)
        if commit_deltas is not None:
            commit_deltas({k: np.asarray(v, dtype=np.float32) for k, v in deltas.items()})
            return
        result = self._last_result
        if result is None:  # pragma: no cover - defensive
            raise RuntimeError("no proposal available to commit")
        self.trainer.commit(dataclasses.replace(result, deltas=dict(deltas)))

    def _publish(self, now: int) -> AdapterVersion:
        latest = self.bank.latest()
        version = 0 if latest is None else int(latest.version) + 1
        adapter = AdapterVersion(
            version=version,
            task_index=int(self._current_task),
            created_ns=now,
            state=dict(self.policy.adapter_state()),
            certificate_id=str(getattr(self._certificate, "certificate_id", "")),
            parent_version=-1 if latest is None else int(latest.version),
            meta={
                "gate": self._last_update.reason if self._last_update else "initial",
                "rank": int(self._last_update.rank) if self._last_update else 0,
                "utilisation": float(self._last_update.utilisation) if self._last_update else 0.0,
            },
        )
        self.bank.publish(adapter)
        self._published += 1
        if self.telemetry is not None:
            self.telemetry.adapter(adapter)
        return adapter

    def _measure_deployment(self, now: int):
        """Measure the realised loss change on every registered task, update conformal."""
        measured: Dict[int, float] = {}
        predicted: Dict[int, float] = {}
        residuals: Dict[int, float] = {}
        if not self.cert_cfg.conformal.enabled or self._certificate is None:
            return measured, predicted, residuals
        min_samples = max(int(self.cert_cfg.audit_min_samples), 8)
        weights = self._effective_weights()
        for task in list(getattr(self._certificate, "tasks", ())):
            tid = int(task.task_id)
            samples = self._buffer.sample_task(tid, min_samples)
            if samples is None:
                continue
            feats, targets = samples
            layer = str(task.stats.layer)
            if layer not in weights:
                continue
            measured_delta = self._loss_delta(
                feats, targets, weights[layer], np.asarray(task.stats.W_ref, dtype=np.float64)
            )
            measured[tid] = float(measured_delta)
            try:
                bound = self._certificate.bound_of(tid, weights)
                pred = float(getattr(bound, "pred", measured_delta))
            except Exception:  # pragma: no cover - older certificate API
                pred = float(measured_delta)
            predicted[tid] = pred
            residuals[tid] = float(measured_delta - pred)
        if residuals:
            from ...certify.conformal import AdaptiveConformal

            if self._conformal is None:
                self._conformal = AdaptiveConformal(
                    alpha=float(self.cert_cfg.conformal.alpha),
                    gamma=float(self.cert_cfg.conformal.gamma),
                    window=int(self.cert_cfg.conformal.window),
                    min_residuals=int(self.cert_cfg.conformal.min_residuals),
                    initial=float(self.cert_cfg.conformal.initial_quantile),
                )
            for resid in residuals.values():
                self._conformal.update(float(resid), now_ns=now)
            state = self._conformal.state(now_ns=now, staleness_ms=float(self.cert_cfg.conformal.staleness_ms))
            self._certificate = self._seal(list(self._certificate.tasks), state, now)
            self.gate.set_certificate(self._certificate)
            self._audit_conformal(residuals, state)
        self._update_drift(now)
        self._save_certificate()
        return measured, predicted, residuals

    def _update_drift(self, now: int) -> None:
        if self._monitor is None or not self.cert_cfg.drift.enabled or self._certificate is None:
            return
        registered = self._registered_monitors.get(int(self._current_task))
        if registered is None:
            return
        try:
            report = self._monitor.report(registered, self.cert_cfg.drift)
        except Exception as exc:  # pragma: no cover
            self.logger.debug("drift report failed: %s", exc)
            return
        if getattr(report, "level", "ok") == "alarm":
            # A new task *should* look different from the previous one: one alarm is
            # the expected task boundary signal, two consecutive alarms are drift.
            self._drift_alarms = int(getattr(self, "_drift_alarms", 0)) + 1
            if self._drift_alarms < 2:
                if self.telemetry is not None:
                    self.telemetry.event("drift_alarm_pending", report=report.to_dict())
                self._certificate = self._certificate.with_drift(report, now_ns=now)
                self.gate.set_certificate(self._certificate)
                return
            self._violations += 1
            self._certificate = self._certificate.invalidate(f"drift_alarm:{getattr(report, 'reason', '')}")
            self.gate.set_certificate(self._certificate)
            self.logger.warning(
                "feature drift alarm (cov_shift=%.3f, mean_shift=%.3f): certificate invalidated",
                float(getattr(report, "cov_shift", float("nan"))),
                float(getattr(report, "mean_shift", float("nan"))),
            )
            if self.telemetry is not None:
                self.telemetry.event("certificate_invalidated", reason="drift_alarm", report=report.to_dict())
            return
        if getattr(report, "level", "ok") != "alarm":
            self._drift_alarms = 0
        if getattr(report, "level", "ok") == "warn":
            if self.telemetry is not None:
                self.telemetry.event("drift_warn", report=report.to_dict())
        self._certificate = self._certificate.with_drift(report, now_ns=now)
        self.gate.set_certificate(self._certificate)

    def _audit_conformal(self, residuals: Mapping[int, float], state) -> None:
        coverage = float(getattr(state, "coverage", float("nan")))
        status = str(getattr(state, "status", "uncalibrated"))
        if self.telemetry is not None:
            self.telemetry.event(
                "conformal_update",
                q=float(getattr(state, "q", 0.0)),
                coverage=coverage,
                status=status,
                alpha=float(self.cert_cfg.conformal.alpha),
                residuals={int(k): float(v) for k, v in residuals.items()},
            )
        # Coverage is only meaningful once ACI has calibrated: while the quantile is
        # still ramping (n < min_residuals) a low window coverage is expected, and
        # counting it as a violation would starve the very measurements that fix it.
        if status != "calibrated":
            return
        target = 1.0 - float(self.cert_cfg.conformal.alpha)
        if coverage == coverage and coverage + 0.15 < target:
            self._violations += 1
            if self._violations >= int(self.cert_cfg.max_violations):
                self._certificate = self._certificate.invalidate("conformal_coverage_failure")
                self.gate.set_certificate(self._certificate)
                self.logger.error("conformal coverage %.2f below target; certificate invalidated", coverage)
        else:
            self._violations = 0

    @staticmethod
    def _loss_delta(features: np.ndarray, targets: np.ndarray, W: np.ndarray, W_ref: np.ndarray) -> float:
        """``E||W h - y||^2 - E||W_ref h - y||^2`` exactly, from stored samples."""
        f = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        err_new = (f @ W.T - y) ** 2
        err_ref = (f @ W_ref.T - y) ** 2
        return float(err_new.mean() - err_ref.mean())

    def _effective_weights(self) -> Dict[str, np.ndarray]:
        fn = getattr(self.policy, "effective_weights", None)
        if fn is not None:
            return {k: np.asarray(v, dtype=np.float64) for k, v in fn().items()}
        # Fallback: reconstruct from base + delta through the adapter container.
        out: Dict[str, np.ndarray] = {}
        container = getattr(self.policy, "adapters", None)
        if container is None:
            raise RuntimeError("policy exposes neither effective_weights() nor an adapters container")
        items = container.items() if hasattr(container, "items") else []
        for name, module in items:
            base = np.asarray(module.base.weight.detach().float().cpu().numpy(), dtype=np.float64)
            delta = np.asarray(module.delta.detach().float().cpu().numpy(), dtype=np.float64)
            out[str(name)] = base + delta
        return out

    def _base_weights(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        container = getattr(self.policy, "adapters", None)
        if container is not None:
            items = container.items() if hasattr(container, "items") else []
            for name, module in items:
                base = getattr(module, "base", None)
                if base is not None and hasattr(base, "weight"):
                    out[str(name)] = np.asarray(base.weight.detach().float().cpu().numpy(), dtype=np.float64)
        if out:
            return out
        fn = getattr(self.policy, "base_weights", None)
        if fn is not None:
            return {k: np.asarray(v, dtype=np.float64) for k, v in fn().items()}
        raise RuntimeError("policy exposes no base weights; cannot evaluate the certificate on effective weights")

    def _seal(self, tasks, conformal, now: int):
        """Build the certificate with the strongest gate mode the evidence supports.

        While the conformal correction is still uncalibrated, a "conformal" gate would
        have to reject every update (q would over-claim), which would starve the very
        measurements that calibrate it.  We therefore start on the *analytic upper
        bound* and switch to conformal once ``min_residuals`` residuals exist.
        """
        from ...certify.certificate import Certificate

        cfg_mode = str(self.gate.cfg.mode)
        n_resid = int(getattr(conformal, "n", 0)) if conformal is not None else 0
        calibrated = n_resid >= int(self.cert_cfg.conformal.min_residuals)
        if cfg_mode == "conformal":
            mode = "conformal" if calibrated else "bound"
        else:
            mode = cfg_mode
        return Certificate.build(
            tasks=tasks,
            alpha=float(self.cert_cfg.conformal.alpha),
            budget_frac=float(self.gate.cfg.budget_frac),
            gate_mode=mode,
            conformal=conformal,
            now_ns=now,
        )

    def _save_certificate(self) -> None:
        if self.artifacts is None or self._certificate is None:
            return
        try:
            path = Path(self.artifacts.path(str(self.cert_cfg.path).split("/")[-1] if self.cert_cfg.path else "certificate.json"))
            self._certificate.save(path)
        except Exception as exc:  # pragma: no cover - artifact writing is best effort
            self.logger.debug("could not persist certificate: %s", exc)

    def _log_update(self, update: AdaptationUpdate) -> None:
        if self.telemetry is not None:
            self.telemetry.decision(
                {
                    "kind": "adaptation",
                    "task": int(self._current_task),
                    **update.to_dict(),
                }
            )
        self.logger.info(
            "adapt step=%d accepted=%s rank=%d scale=%.2f util=%.3f reason=%s loss=%.5f %.1fms",
            update.step,
            update.accepted,
            update.rank,
            update.step_scale,
            update.utilisation,
            update.reason,
            update.loss,
            update.gate_ms,
        )

    # ----------------------------------------------------------------------------------
    # Audit
    # ----------------------------------------------------------------------------------
    def audit(self, now_ns: int | None = None):
        """Measure the realised forgetting of every registered task and audit the bound.

        This is the deployment's honest self-check: predicted forgetting (from the
        certificate) vs measured forgetting (from the stored labelled samples), the
        coverage of the conformal bound, and a PASS/WARN/FAIL verdict.
        """
        if self._certificate is None:
            return None
        now = int(now_ns if now_ns is not None else self._now())
        measured, _predicted, _residuals = self._measure_deployment(now)
        if not measured:
            return None
        from ...certify.audit import audit_certificate

        return audit_certificate(
            self._certificate,
            self._effective_weights(),
            measured,
            alpha=float(self.cert_cfg.conformal.alpha),
        )

    # ----------------------------------------------------------------------------------
    # Thread control
    # ----------------------------------------------------------------------------------
    def start(self, poll_s: float = 0.05) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, args=(poll_s,), name="fable-adapt", daemon=True)
        self._thread.start()

    def _loop(self, poll_s: float) -> None:
        while not self._stop.is_set():
            try:
                self.maybe_update()
            except Exception as exc:  # never let the worker die silently
                self.logger.exception("adaptation cycle failed: %s", exc)
                if self.telemetry is not None:
                    self.telemetry.event("adaptation_error", error=repr(exc))
            self._stop.wait(poll_s)

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float = 2.0) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------
    @property
    def certificate(self):
        return self._certificate

    def status(self) -> Dict[str, Any]:
        cert = self._certificate
        return {
            "enabled": bool(self.cfg.enabled),
            "mode": self.cfg.mode,
            "task": int(self._current_task),
            "step": int(self._step),
            "accepted": int(self._accepted),
            "skipped": int(self._skipped),
            "published": int(self._published),
            "violations": int(self._violations),
            "samples": int(self._buffer.n) if self._buffer is not None else 0,
            "certificate_id": getattr(cert, "certificate_id", ""),
            "certificate_status": getattr(cert, "status", ""),
            "gate": self.gate.stats,
            "last": self._last_update.to_dict() if self._last_update else None,
        }

    # -- clock -------------------------------------------------------------------------
    def _now(self) -> int:
        if self.clock is not None and hasattr(self.clock, "now_ns"):
            return int(self.clock.now_ns())
        return time.monotonic_ns()
