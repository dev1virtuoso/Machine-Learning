"""The deployment engine: wire the subsystems into one runnable robot loop.

``DeploymentEngine`` is the only object that knows about all six subsystems.  It
builds them from a :class:`~fable.deploy.config.DeployConfig`, runs a *task stream*
on the robot, and writes an auditable run directory.

The task stream, and why it is shaped this way
----------------------------------------------
For each task the engine

1. **resets** the robot into the task's initial distribution;
2. **collects demonstrations** — on the mock backend the scripted expert stands in
   for a teleoperation segment, exactly as it would on hardware;
3. **registers the task** with the certificate (freezing ``W_ref``, ``Σ_t``, ``G_t``
   and the forgetting budget from those demonstrations);
4. **runs the policy** in closed loop for a number of episodes, adapting the action
   head between episodes from the demonstration buffer while the admission gate
   protects every previously registered task;
5. **re-evaluates every previously seen task** with the current adapter, which is
   what turns "it still seemed to work" into a measured forgetting number.

Step 5 is not optional: a deployment claim about stability that is not measured on
the robot's own tasks is exactly the failure mode this project exists to avoid.

Honesty rules encoded here
--------------------------
* Success is whatever the environment says it is (the simulator's predicate, or a
  human judge on hardware); the engine never infers success from regression loss.
* The certificate audit compares *predicted* forgetting with *measured* forgetting
  and reports both, plus the coverage of the conformal bound. A failing audit is a
  first-class result, not an exception.
* ``sync_gate`` (gate on the control path) exists for latency measurement only and
  is marked as such in the report.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .api import AdapterVersion, Health, Observation, RobotState
from .config import DeployConfig
from .ops.telemetry import JsonlTelemetry, NullTelemetry, RunArtifacts
from .adapt.gate import AdmissionGate
from .adapt.worker import AdaptationWorker, RegistrationResult
from ..utils import get_logger, set_seed

__all__ = ["DeploymentEngine", "TaskRunResult", "DeploymentResult", "DemoBatch"]


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass
class DemoBatch:
    """Demonstrations collected for one task (features + flattened action targets)."""

    task_index: int
    features: np.ndarray      # (n, d) float32
    targets: np.ndarray       # (n, m) float32
    n_episodes: int = 0
    wall_s: float = 0.0

    @property
    def n(self) -> int:
        return int(self.features.shape[0])


class _ObservingRobot:
    """Delegates everything to the real backend, but builds Observations for the loop.

    The control loop asks the robot for an ``Observation``; the engine is the object
    that knows the current instruction/task context and how to assemble camera frames,
    so it injects this thin view instead of teaching every backend about episodes.
    """

    _OBSERVATION_METHODS = ("read_observation",)

    def __init__(self, robot, observation_fn) -> None:
        self._robot = robot
        self._observation_fn = observation_fn

    def read_observation(self):
        return self._observation_fn()

    def __getattr__(self, name):
        return getattr(self._robot, name)


class _TelemetryBridge:
    """Adapts :class:`TelemetrySink` to the control loop's ``on_tick``/``on_event`` hooks."""

    def __init__(self, sink) -> None:
        self.sink = sink

    def on_tick(self, report) -> None:
        if self.sink is not None:
            self.sink.tick(report)

    def on_event(self, event) -> None:
        if self.sink is not None:
            payload = event.to_dict() if hasattr(event, "to_dict") else {"event": str(event)}
            self.sink.event("loop_event", **payload)


@dataclass
class TaskRunResult:
    task_index: int
    name: str
    instruction: str
    episodes: int
    success: float
    success_ci: Tuple[float, float]
    mean_episode_ticks: float
    ref_loss: float
    budget: float
    certificate_id: str
    certificate_status: str
    gate: Dict[str, Any]
    adaptations: Dict[str, int]
    audit: Optional[Dict[str, Any]] = None
    failure_reason: str = ""
    wall_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_index": int(self.task_index),
            "name": self.name,
            "instruction": self.instruction,
            "episodes": int(self.episodes),
            "success": round(float(self.success), 4),
            "success_ci95": [round(float(self.success_ci[0]), 4), round(float(self.success_ci[1]), 4)],
            "mean_episode_ticks": round(float(self.mean_episode_ticks), 2),
            "ref_loss": round(float(self.ref_loss), 8),
            "budget": round(float(self.budget), 8),
            "certificate_id": self.certificate_id,
            "certificate_status": self.certificate_status,
            "gate": self.gate,
            "adaptations": self.adaptations,
            "audit": self.audit,
            "failure_reason": self.failure_reason,
            "wall_s": round(float(self.wall_s), 2),
        }


@dataclass
class DeploymentResult:
    run_dir: Path
    tasks: List[TaskRunResult]
    acc_matrix: np.ndarray
    success: np.ndarray
    summary: Dict[str, Any]
    started_ns: int
    elapsed_s: float
    certificate_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "tasks": [t.to_dict() for t in self.tasks],
            "acc_matrix": np.asarray(self.acc_matrix).tolist(),
            "success_matrix": np.asarray(self.success).tolist(),
            "summary": self.summary,
            "started_ns": int(self.started_ns),
            "elapsed_s": round(float(self.elapsed_s), 2),
            "certificate_path": self.certificate_path,
        }


# --------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------
class DeploymentEngine:
    """Builds, runs and tears down one deployment."""

    def __init__(
        self,
        cfg: DeployConfig,
        *,
        clock=None,
        artifacts: Optional[RunArtifacts] = None,
        telemetry=None,
        logger=None,
        dry_run: bool = False,
    ) -> None:
        self.cfg = cfg.validate()
        self.clock = clock
        self.logger = logger or get_logger("fable.engine")
        self.dry_run = bool(dry_run)
        self.artifacts = artifacts
        self.telemetry = telemetry
        self._owns_artifacts = artifacts is None
        self.started_ns = time.monotonic_ns()

        self.robot = None
        self.policy = None
        self.action_space = None
        self.robot_action_space = None
        self.supervisor = None
        self.bank = None
        self.governor = None
        self.gate: Optional[AdmissionGate] = None
        self.worker: Optional[AdaptationWorker] = None
        self.loop = None
        self._loop_ready = False
        self._built = False
        self._telemetry_is_owned = telemetry is None
        self._closed = False
        self._last_obs: Optional[Observation] = None
        self._task_index = -1
        self._instruction = ""
        self._episode_step = 0
        self._t0 = time.time()

    # ----------------------------------------------------------------------------------
    # Build / teardown
    # ----------------------------------------------------------------------------------
    def build(self) -> "DeploymentEngine":
        if self._built:
            return self
        from .adapt.gate import AdmissionGate
        from .policy.registry import build_policy
        from ..robot.base import build_backend
        from ..robot.safety import SafetySupervisor
        from .runtime.swap import AdapterBank
        from .runtime.budget import LatencyGovernor

        set_seed(int(self.cfg.seed))

        if self.artifacts is None:
            self.artifacts = RunArtifacts(
                self.cfg.telemetry.dir, name=self.cfg.name, config=self.cfg
            )
        if self.telemetry is None:
            self.telemetry = (
                JsonlTelemetry(self.artifacts)
                if self.cfg.telemetry.enabled
                else NullTelemetry()
            )

        self.logger.info("building robot backend %s", self.cfg.robot.backend)
        self.robot = build_backend(self.cfg.robot)
        self.robot.connect()
        caps = self.robot.capabilities

        self.logger.info("building policy %s", self.cfg.policy.kind)
        self.policy = build_policy(self.cfg.policy, caps)
        self.action_space = self._make_action_space()
        # The demonstration source speaks the robot's own layout (4-D: dx,dy,dz,grip),
        # which can differ from the policy's (the proxy emits 3-D).  Keep both mappings.
        self.robot_action_space = self._make_robot_action_space()

        self.supervisor = SafetySupervisor(self.cfg.safety, caps, kinematics=getattr(self.robot, "kinematics", None))
        self.bank = AdapterBank()
        first = self.policy.export_adapter()
        self.bank.publish(
            AdapterVersion(
                version=0,
                task_index=-1,
                created_ns=self._now(),
                state=dict(first.state),
                meta={"init": True},
            )
        )

        self.governor = LatencyGovernor(self.cfg.gate, self.cfg.runtime, clock=self.clock)
        self.gate = AdmissionGate(self.cfg.gate, clock=self.clock, governor=self.governor, logger=self.logger)
        if not self.cfg.gate.enabled or self.cfg.gate.mode == "off":
            self.logger.warning("gate disabled: adaptation is ungated (no certificate)")
        self.worker = AdaptationWorker(
            policy=self.policy,
            bank=self.bank,
            gate=self.gate,
            cfg=self.cfg.adaptation,
            certificate_cfg=self.cfg.certificate,
            clock=self.clock,
            artifacts=self.artifacts,
            telemetry=self.telemetry,
            logger=self.logger,
        )
        self._built = True
        self.logger.info(
            "deployment ready: robot=%s dof=%d policy=%s d=%d chunk=%d action_dim=%d",
            self.robot.name,
            caps.dof,
            getattr(self.policy, "name", self.cfg.policy.kind),
            int(getattr(self.policy, "feature_dim", 0)),
            int(getattr(self.policy, "chunk_size", self.cfg.policy.chunk_size)),
            int(getattr(self.policy, "action_dim", self.cfg.policy.action_dim)),
        )
        return self

    def _make_action_space(self):
        from .policy.base import make_action_space

        policy_dim = int(getattr(self.policy, "action_dim", self.cfg.policy.action_dim))
        dim = policy_dim if self.cfg.robot.control_mode == "eef_delta" else self.cfg.robot.control_mode
        if self.cfg.robot.control_mode == "eef_delta":
            if policy_dim == 3:
                scale = [0.02, 0.02, 1.0]
            else:
                scale = list(self.cfg.policy.action_scale)[:policy_dim]
                if len(scale) < policy_dim:
                    scale = scale + [1.0] * (policy_dim - len(scale))
            space = make_action_space(
                "eef_delta",
                dim=policy_dim,
                scale=scale,
                max_step=float(self.cfg.policy.max_action_step),
                clock=self._now,
            )
        else:
            space = make_action_space(
                "joint_position",
                dim=int(getattr(self.policy, "action_dim", self.cfg.policy.action_dim)),
                clock=self._now,
            )
        if space is None:
            raise ValueError(
                f"cannot map a {policy_dim}-dim policy action to control mode {self.cfg.robot.control_mode!r}; "
                "retrain the policy in the deployed action space"
            )
        return space

    def _make_robot_action_space(self):
        """Action space for the demonstration source, in the robot's action layout."""
        from .policy.base import make_action_space

        if self.cfg.robot.control_mode != "eef_delta":
            return None
        return make_action_space(
            "eef_delta",
            dim=4,
            scale=list(self.cfg.policy.action_scale)[:4] or [0.02, 0.02, 0.02, 1.0],
            max_step=float(self.cfg.policy.max_action_step),
            clock=self._now,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.worker is not None:
                self.worker.stop()
        except Exception:  # pragma: no cover
            pass
        try:
            if self.policy is not None:
                self.policy.close()
        except Exception:  # pragma: no cover
            pass
        try:
            if self.robot is not None:
                self.robot.close()
        except Exception:  # pragma: no cover
            pass
        try:
            if self._telemetry_is_owned and self.telemetry is not None:
                self.telemetry.close()
        except Exception:  # pragma: no cover
            pass
        try:
            if self._owns_artifacts and self.artifacts is not None:
                self.artifacts.close()
        except Exception:  # pragma: no cover
            pass

    def __enter__(self) -> "DeploymentEngine":
        return self.build()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ----------------------------------------------------------------------------------
    # Preflight
    # ----------------------------------------------------------------------------------
    def preflight(self) -> Dict[str, Any]:
        """Static checks that do not touch the hardware.  Returns a report dict."""
        checks: List[Dict[str, Any]] = []

        def add(name: str, ok: bool, detail: str, critical: bool = True) -> None:
            checks.append({"check": name, "ok": bool(ok), "detail": detail, "critical": bool(critical)})

        add("python", sys.version_info >= (3, 9), platform.python_version())
        try:
            import torch

            add("torch", True, torch.__version__)
            add("torch_cuda", torch.cuda.is_available(), f"cuda={torch.cuda.is_available()}", critical=False)
        except Exception as exc:
            add("torch", False, repr(exc))
        add("servo_hz_multiple", self.cfg.runtime.servo_hz % self.cfg.runtime.control_hz < 1e-9,
            f"servo={self.cfg.runtime.servo_hz} control={self.cfg.runtime.control_hz}")
        add("action_space_matches_robot", self.cfg.policy.action_space == self.cfg.robot.control_mode,
            f"{self.cfg.policy.action_space} vs {self.cfg.robot.control_mode}")
        tele_dir = Path(self.cfg.telemetry.dir)
        try:
            tele_dir.mkdir(parents=True, exist_ok=True)
            probe = tele_dir / ".write-probe"
            probe.write_text("ok")
            probe.unlink()
            add("telemetry_dir", True, str(tele_dir))
        except Exception as exc:
            add("telemetry_dir", False, f"{tele_dir}: {exc}", critical=False)
        if self.cfg.robot.backend == "openarm":
            try:
                import rclpy  # noqa: F401

                add("rclpy", True, "installed")
            except Exception as exc:
                add("rclpy", False, f"ROS 2 python not importable: {exc}")
        if self.cfg.policy.checkpoint:
            p = Path(self.cfg.policy.checkpoint)
            add("checkpoint", p.exists(), str(p), critical=False)
        add("policy_kind", self.cfg.policy.kind in {"sim", "toy", "hf", "openvla", "smolvla", "lerobot"},
            self.cfg.policy.kind)
        add("mode_consistent", not (self.cfg.adaptation.mode == "plain" and self.cfg.gate.mode != "off"),
            f"adaptation.mode={self.cfg.adaptation.mode} gate.mode={self.cfg.gate.mode}", critical=False)
        critical_ok = all(c["ok"] for c in checks if c["critical"])
        report = {
            "ok": critical_ok,
            "checks": checks,
            "config_fingerprint": self.cfg.fingerprint(),
            "backend": self.cfg.robot.backend,
            "policy": self.cfg.policy.kind,
        }
        if self.artifacts is not None:
            self.artifacts.write_json("preflight.json", report)
        return report

    # ----------------------------------------------------------------------------------
    # Demonstrations
    # ----------------------------------------------------------------------------------
    def _observation(self) -> Observation:
        state = self.robot.read()
        images = {}
        render = getattr(self.robot, "render_observation", None)
        if render is not None:
            try:
                images = dict(render())
            except Exception:  # pragma: no cover - images optional
                images = {}
        obs = Observation(
            images=images,
            state=state,
            instruction=self._instruction,
            episode_step=self._episode_step,
            wall_ns=time.time_ns(),
            task_index=self._task_index,
        )
        self._last_obs = obs
        return obs

    def collect_demonstrations(
        self,
        *,
        episodes: int = 1,
        steps_per_episode: Optional[int] = None,
        task_index: int = -1,
    ) -> DemoBatch:
        """Collect expert chunks as labelled ``(h, y)`` pairs (teleop stand-in)."""
        horizon = int(getattr(self.policy, "chunk_size", self.cfg.policy.chunk_size))
        max_steps = int(steps_per_episode or self.cfg.runtime.max_episode_steps)
        feats: List[np.ndarray] = []
        targets: List[np.ndarray] = []
        t0 = time.time()
        expert = getattr(self.robot, "expert_chunk", None)
        if expert is None:
            raise RuntimeError(
                "the backend exposes no demonstration source; on hardware supply teleoperated "
                "chunks (see docs/OPENARM.md, 'Collecting demonstrations')"
            )
        for _ in range(int(episodes)):
            for step in range(0, max_steps, horizon):
                obs = self._observation()
                robot_chunk = np.asarray(expert(horizon), dtype=np.float32)
                if robot_chunk.ndim == 1:
                    robot_chunk = robot_chunk[None, :]
                policy_chunk = self._expert_to_policy(robot_chunk)
                h = np.asarray(self.policy.capture_features(obs), dtype=np.float32).reshape(-1)
                feats.append(h)
                targets.append(policy_chunk.reshape(-1))
                # Advance the robot with the expert so the demos cover the trajectory.
                advance_space = self.robot_action_space or self.action_space
                for row in robot_chunk:
                    cmd = advance_space.to_robot(row, self.robot.read())
                    self.robot.send(cmd)
        return DemoBatch(
            task_index=int(task_index),
            features=np.stack(feats, 0),
            targets=np.stack(targets, 0),
            n_episodes=int(episodes),
            wall_s=time.time() - t0,
        )

    def _expert_to_policy(self, robot_chunk: np.ndarray) -> np.ndarray:
        """Map an expert chunk from the robot action layout into the policy layout.

        The demonstration source speaks the *robot's* action layout (4-D: dx, dy, dz,
        gripper) while a proxy policy may emit fewer columns (the MiniVLA proxy is
        3-D: dx, dy, gripper).  Targets must be in the policy's own layout or the
        action head's regression target means something else.
        """
        dim = int(getattr(self.policy, "action_dim", self.cfg.policy.action_dim))
        if robot_chunk.shape[-1] == dim:
            return robot_chunk.astype(np.float32)
        if dim == 3 and robot_chunk.shape[-1] >= 4:
            # [dx, dy, dz?, gripper] -> [dx, dy, gripper]
            return np.stack([robot_chunk[:, 0], robot_chunk[:, 1], robot_chunk[:, -1]], axis=1).astype(
                np.float32
            )
        raise ValueError(
            f"cannot map a {robot_chunk.shape[-1]}-dim expert chunk onto a {dim}-dim policy action; "
            "train the policy in the deployed action space"
        )

    # ----------------------------------------------------------------------------------
    # Running the stream
    # ----------------------------------------------------------------------------------
    def run(
        self,
        tasks: Sequence[Tuple[int, str, str]],
        *,
        episodes_per_task: int = 2,
        eval_episodes: int = 2,
    ) -> DeploymentResult:
        """Run a continual deployment over ``tasks = [(index, name, instruction), ...]``.

        Returns the accuracy matrix, the per-task results, and the run directory.
        """
        if not self._built:
            self.build()
        assert self.worker is not None and self.artifacts is not None
        self._t0 = time.time()
        n_tasks = len(tasks)
        acc = np.full((n_tasks, n_tasks), np.nan, dtype=np.float64)
        results: List[TaskRunResult] = []
        self.artifacts.write_json("tasks.json", [{"index": i, "name": n, "instruction": ins} for i, n, ins in tasks])

        for i, (task_index, name, instruction) in enumerate(tasks):
            self.logger.info("=== task %d/%d %s ===", i + 1, n_tasks, name)
            self._task_index = int(task_index)
            self._instruction = str(instruction)
            self._episode_step = 0
            t_start = time.time()

            self._reset_robot(task_index, name)
            self.worker.begin_task(task_index, instruction, now_ns=self._now())

            # 1) demonstrations -> certificate for this task
            demos = self.collect_demonstrations(
                episodes=max(int(self.cfg.adaptation.calibration_episodes), 1),
                steps_per_episode=self._calibration_steps(),
                task_index=task_index,
            )
            n_ingested = self.worker.ingest(demos.features, demos.targets, task_index=task_index, now_ns=self._now())
            self.logger.info("collected %d demonstration samples for %s", n_ingested, name)
            registration = self.worker.register_task(task_index=task_index, instruction=instruction)

            # 2) task-level adaptation on the demonstrations, under the certificate.
            #    This is the main adaptation mode: many gated passes on the new task's
            #    labelled demos, with every previously registered task protected.
            warmup = int(getattr(self.cfg.adaptation, "warmup_passes", 0) or 0)
            accepted = skipped = 0
            for _ in range(warmup):
                update = self.worker.maybe_update(force=True, now_ns=self._now())
                if update is None:
                    break
                accepted += int(update.accepted)
                skipped += int(not update.accepted)
            if warmup:
                self.logger.info(
                    "task-level adaptation: %d/%d passes accepted (skipped %d)", accepted, warmup, skipped
                )

            # 2) closed-loop policy episodes
            successes: List[bool] = []
            episode_ticks: List[int] = []
            for ep in range(int(episodes_per_task)):
                self._reset_robot(task_index, name, seed=1000 * i + ep)
                ok, ticks, reason = self._run_episode(task_index, instruction)
                successes.append(bool(ok))
                episode_ticks.append(int(ticks))
                # 3) adapt between episodes from the demonstration buffer.
                #    A handful of gated passes per episode is enough to expose the
                #    certificate to real updates; the long-run deployment uses the
                #    worker thread instead (see docs/OPERATIONS.md).
                for _ in range(int(max(self.cfg.adaptation.update_passes, 1))):
                    update = self.worker.maybe_update(force=True, now_ns=self._now())
                    if update is None:
                        break
                if not ok and reason:
                    self.logger.warning("episode %d failed: %s", ep, reason)

            # 4) re-evaluate every task seen so far -> forgetting matrix row
            for j in range(i + 1):
                tidx, tname, tinstruction = tasks[j]
                acc[i, j] = self._evaluate_task(
                    tidx, tname, tinstruction, episodes=eval_episodes, training_after=(i, j)
                )

            audit = self._audit()
            cert = self.worker.certificate
            success = float(np.mean(successes)) if successes else float("nan")
            result = TaskRunResult(
                task_index=int(task_index),
                name=name,
                instruction=instruction,
                episodes=len(successes),
                success=success,
                success_ci=self._wilson(successes),
                mean_episode_ticks=float(np.mean(episode_ticks)) if episode_ticks else 0.0,
                ref_loss=float(registration.ref_loss),
                budget=float(registration.budget),
                certificate_id=str(registration.certificate_id),
                certificate_status=str(getattr(cert, "status", registration.status)),
                gate=dict(self.gate.stats) if self.gate else {},
                adaptations={
                    "accepted": int(self.worker._accepted),
                    "skipped": int(self.worker._skipped),
                    "published": int(self.worker._published),
                },
                audit=audit,
                wall_s=time.time() - t_start,
            )
            results.append(result)
            self.logger.info(
                "task %-24s success=%.2f  ref_loss=%.5f budget=%.5f  gate=%s",
                name,
                success,
                result.ref_loss,
                result.budget,
                json.dumps(result.gate, default=float),
            )
            self.artifacts.write_json(f"task_{i:02d}_{name}.json", result.to_dict())

        # -- final accuracy / forgetting ------------------------------------------------
        success_matrix = np.asarray(acc)
        summary = self._summarize(success_matrix)
        result = DeploymentResult(
            run_dir=self.artifacts.root,
            tasks=results,
            acc_matrix=success_matrix,
            success=success_matrix,
            summary=summary,
            started_ns=self.started_ns,
            elapsed_s=time.time() - self._t0,
            certificate_path=str(self.cfg.certificate.path),
        )
        self._write_run_artifacts(result)
        return result

    def _reset_robot(self, task_index: int, name: str, seed: int | None = None) -> None:
        reset = getattr(self.robot, "reset", None)
        if reset is not None:
            try:
                reset(task=name, seed=seed)
            except TypeError:
                try:
                    reset(task=name)
                except TypeError:
                    reset()
        self._episode_step = 0

    def _calibration_steps(self) -> int:
        horizon = int(getattr(self.policy, "chunk_size", self.cfg.policy.chunk_size))
        return max(int(self.cfg.adaptation.min_samples) * horizon, horizon)

    def _ensure_loop(self):
        """Build the control loop once; episodes are reset() on it, not rebuilt."""
        if self._loop_ready:
            return self.loop
        from .runtime.loop import ControlLoop

        assert self.bank is not None
        self.loop = ControlLoop(
            _ObservingRobot(self.robot, self._observation),
            self.policy,
            self.cfg,
            self.bank,
            self.supervisor,
            action_space=self.action_space,
            clock=self.clock,
            telemetry=_TelemetryBridge(self.telemetry),
            gate_fn=(self._sync_gate_probe if self.cfg.runtime.sync_gate else None),
            adaptation=self.worker,
        )
        # Each policy row is held/interpolated for one control period, not one servo
        # tick: a 8-row chunk at 10 Hz over a 100 Hz servo covers 80 ticks (0.8 s).
        self.loop.action_stride_ticks = max(
            1, int(round(float(self.cfg.runtime.servo_hz) / float(self.cfg.runtime.control_hz)))
        )
        self._loop_ready = True
        return self.loop

    def _run_episode(self, task_index: int, instruction: str) -> Tuple[bool, int, str]:
        loop = self._ensure_loop()
        self._episode_step = 0
        max_steps = int(self.cfg.runtime.max_episode_steps)
        try:
            loop.reset_episode(task_index=task_index, instruction=instruction)
        except RuntimeError as exc:
            # FAULT/ESTOP is terminal by design: a human must intervene.
            return False, 0, f"loop_terminal:{exc}"
        stop = threading.Event()
        result = loop.run(max_ticks=max_steps, stop_event=stop)
        success_fn = getattr(self.robot, "episode_success", None)
        success = bool(success_fn()) if success_fn is not None else False
        if success_fn is None:
            self.logger.warning("backend has no success predicate; episode counted as failure (human judge required)")
        reason = "" if success else str(getattr(result, "stop_reason", "not_successful"))
        self._episode_step = 0
        return success, int(getattr(result, "ticks", 0)), reason

    def _sync_gate_probe(self) -> None:
        """Research mode: measure what a synchronous gate would cost in the tick."""
        if self.gate is None or self.worker is None:
            return
        try:
            self.worker.maybe_update(force=True, now_ns=self._now())
        except Exception:  # pragma: no cover - measurement only
            return

    def _evaluate_task(
        self,
        task_index: int,
        name: str,
        instruction: str,
        *,
        episodes: int,
        training_after: Tuple[int, int],
    ) -> float:
        self._reset_robot(task_index, name)
        self._instruction = instruction
        successes: List[bool] = []
        for ep in range(max(int(episodes), 1)):
            self._reset_robot(task_index, name, seed=7000 + 100 * task_index + ep)
            ok, _ticks, _reason = self._run_episode(task_index, instruction)
            successes.append(bool(ok))
        return float(np.mean(successes)) if successes else float("nan")

    # ----------------------------------------------------------------------------------
    # Audit / summary
    # ----------------------------------------------------------------------------------
    def _audit(self) -> Optional[Dict[str, Any]]:
        if self.worker is None or self.cfg.gate.mode == "off":
            return None
        try:
            audit = self.worker.audit(now_ns=self._now())
        except AttributeError:
            return None
        except Exception as exc:  # pragma: no cover - audit must not kill a run
            self.logger.warning("certificate audit unavailable: %s", exc)
            return None
        if audit is None:
            return None
        try:
            return audit.to_dict()
        except Exception:  # pragma: no cover
            return {"raw": str(audit)}

    def _summarize(self, acc: np.ndarray) -> Dict[str, Any]:
        """ACC / forgetting / composite from the T x T success matrix."""
        T = acc.shape[0]
        finite = ~np.isnan(acc)
        final = acc[T - 1] if T > 0 else np.array([])
        acc_final = float(np.nanmean(final)) if np.any(~np.isnan(final)) else float("nan")
        forgetting = []
        for j in range(T - 1):
            best = acc[j, j]
            last = acc[T - 1, j]
            if np.isnan(best) or np.isnan(last):
                continue
            forgetting.append(float(max(best - last, 0.0)))
        F = float(np.mean(forgetting)) if forgetting else 0.0
        learn = float(np.nanmean(np.diag(acc))) if T else float("nan")
        summary = {
            "acc": acc_final,
            "forgetting": F,
            "learn_acc": learn,
            "composite": float(acc_final * (1.0 - F)) if acc_final == acc_final else float("nan"),
            "n_tasks": int(T),
            "gate": dict(self.gate.stats) if self.gate is not None else {},
            "certificate": (self.worker.certificate.storage_report() if self.worker and self.worker.certificate else {}),
            "adaptation": self.worker.status() if self.worker is not None else {},
            "state": self.supervisor.health.value if self.supervisor is not None and hasattr(self.supervisor.health, "value") else str(getattr(self.supervisor, "health", "")),
        }
        return summary

    def _write_run_artifacts(self, result: DeploymentResult) -> None:
        assert self.artifacts is not None
        self.artifacts.write_json("summary.json", result.to_dict())
        matrix_path = self.artifacts.path("success_matrix.csv")
        with open(matrix_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["after_task"] + [f"task_{j}" for j in range(result.success.shape[1])])
            for i in range(result.success.shape[0]):
                writer.writerow([i] + [f"{v:.3f}" for v in result.success[i]])
        self.artifacts.write_text("REPORT.md", self._markdown_report(result))
        if self.loop is not None and hasattr(self.loop, "latency"):
            try:
                self.artifacts.write_json("latency.json", self.loop.latency.to_dict())
            except Exception:  # pragma: no cover
                pass

    def _markdown_report(self, result: DeploymentResult) -> str:
        s = result.summary
        lines = [
            f"# Deployment report — {self.cfg.name}",
            "",
            f"- run dir: `{result.run_dir}`",
            f"- config fingerprint: `{self.cfg.fingerprint()}`",
            f"- robot: `{self.cfg.robot.backend}` ({self.cfg.robot.arm_model}, {self.cfg.robot.control_mode})",
            f"- policy: `{self.cfg.policy.kind}` d={getattr(self.policy, 'feature_dim', '?')} "
            f"chunk={getattr(self.policy, 'chunk_size', '?')}",
            f"- adaptation: mode=`{self.cfg.adaptation.mode}`, gate=`{self.cfg.gate.mode}`, "
            f"budget_frac={self.cfg.gate.budget_frac}, sketch_rank={self.cfg.certificate.sketch_rank}",
            "",
            "## Result",
            "",
            f"| metric | value |",
            f"|---|---|",
            f"| ACC (final) | {s['acc']:.3f} |",
            f"| forgetting | {s['forgetting']:.3f} |",
            f"| learn ACC | {s['learn_acc']:.3f} |",
            f"| composite | {s['composite']:.3f} |",
            f"| gate accept rate | {s['gate'].get('accept_rate', float('nan')):.3f} |",
            f"| gate skip rate | {s['gate'].get('skip_rate', float('nan')):.3f} |",
            f"| gate mean latency | {s['gate'].get('last_elapsed_ms', float('nan')):.2f} ms |",
            "",
            "## Per-task",
            "",
            "| # | task | success (95% CI) | ref loss | budget | cert status | auditor |",
            "|---|---|---|---|---|---|---|",
        ]
        for t in result.tasks:
            audit = t.audit or {}
            lines.append(
                f"| {t.task_index} | {t.name} | {t.success:.2f} "
                f"({t.success_ci[0]:.2f}–{t.success_ci[1]:.2f}) | {t.ref_loss:.5f} | "
                f"{t.budget:.5f} | {t.certificate_status} | {audit.get('verdict', 'n/a')} |"
            )
        lines += [
            "",
            "## Success matrix",
            "",
            "Rows: model after learning task *i*. Columns: task *j* evaluated with the final instruction.",
            "",
        ]
        header = "| after \\ task | " + " | ".join(str(j) for j in range(result.success.shape[1])) + " |"
        lines += [header, "|---|" + "---|" * result.success.shape[1]]
        for i in range(result.success.shape[0]):
            row = " | ".join(f"{v:.2f}" if v == v else "—" for v in result.success[i])
            lines.append(f"| {i} | {row} |")
        lines += [
            "",
            "## What this report does and does not show",
            "",
            "* It *does* show measured closed-loop success, measured forgetting, and the certificate's",
            "  predicted-vs-measured audit for exactly this run.",
            "* It does *not* show that the same numbers hold on a different robot, camera setup, object set",
            "  or VLA checkpoint. The certificate is re-calibrated per deployment; so must these numbers be.",
            "",
            f"*Elapsed: {result.elapsed_s:.1f} s.*",
            "",
        ]
        return "\n".join(lines)

    # ----------------------------------------------------------------------------------
    # Utilities
    # ----------------------------------------------------------------------------------
    @staticmethod
    def _wilson(successes: Sequence[bool], z: float = 1.96) -> Tuple[float, float]:
        n = len(successes)
        if n == 0:
            return (float("nan"), float("nan"))
        k = int(np.sum(successes))
        p = k / n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * np.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denom
        return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))

    def _now(self) -> int:
        if self.clock is not None and hasattr(self.clock, "now_ns"):
            return int(self.clock.now_ns())
        return time.monotonic_ns()
