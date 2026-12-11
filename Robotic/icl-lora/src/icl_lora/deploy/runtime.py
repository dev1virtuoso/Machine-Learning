"""Fixed-rate control runtime that drives one backend from adapter checkpoints.

One :meth:`ControlRuntime.run` call is one deployment episode:

    read state -> reference sample at t -> policy joint velocity -> integrator
    -> command (position setpoint, velocity, or PD torque with gravity
    compensation) -> SafetySupervisor -> backend.write -> log

The loop is deliberately boring.  All the interesting safety behaviour lives in
:class:`~icl_lora.hardware.safety.SafetySupervisor`; the runtime only decides
*when* to keep going and how to stop:

* a fixed-rate deadline schedule (``real_time: true``) or a free-running loop
  (``real_time: false``, for CI and dry runs), with jitter and overrun
  statistics,
* a settle phase that moves the arm to the reference start before the policy is
  engaged,
* a graceful stop on ``SIGINT``/``SIGTERM`` that latches the request, writes a
  hold command, disconnects, and finalizes the log,
* an abort on watchdog, invalid state, or over-current that writes a hold and
  never resumes driving.

Torque mode uses :class:`~icl_lora.openarm.controller.JointPDController`, whose
soft-start ramp raises the controller authority from zero over
``controller.soft_start_time`` seconds.  Position mode sends the integrated
setpoint straight to the vendor loop, so the soft start does not apply to it (the
vendor's position loop is active from the first cycle); the jump guard and rate
limits still do.
"""

from __future__ import annotations

import dataclasses
import enum
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..hardware.base import RobotBackend
from ..hardware.safety import SafetyLevel, SafetySupervisor
from ..hardware.types import CommandMode, JointCommand, RobotState
from ..openarm.controller import ControllerConfig, JointPDController, VelocityIntegrator
from ..openarm.spec import ArmSpec
from . import log as episode_log
from .config import ConfigError, DeployConfig
from .policy import LinearAdapterPolicy, ReferenceProvider, ReferenceSample

#: Safety levels that must abort the run and hold the arm.
ABORT_LEVELS = frozenset(
    {
        SafetyLevel.ESTOP,
        SafetyLevel.OVERCURRENT,
        SafetyLevel.WATCHDOG,
        SafetyLevel.INVALID_STATE,
    }
)


class RunStatus(str, enum.Enum):
    """Terminal status of one deployment run."""

    OK = "ok"
    ESTOP = "estop"
    WATCHDOG = "watchdog"
    INVALID_STATE = "invalid_state"
    INTERRUPTED = "interrupted"
    ERROR = "error"

    @property
    def ok(self) -> bool:
        return self is RunStatus.OK


_ABORT_STATUS = {
    SafetyLevel.ESTOP: RunStatus.ESTOP,
    SafetyLevel.OVERCURRENT: RunStatus.ESTOP,
    SafetyLevel.WATCHDOG: RunStatus.WATCHDOG,
    SafetyLevel.INVALID_STATE: RunStatus.INVALID_STATE,
}


@dataclass
class RunResult:
    """Everything a caller (CLI, notebook, CI) needs to know about one run."""

    status: str
    reason: str = ""
    cycles: int = 0
    duration_s: float = 0.0
    mean_jitter_ms: float = 0.0
    max_jitter_ms: float = 0.0
    overruns: int = 0
    safety: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    log_dir: str | None = None
    log_path: str | None = None
    backend: str = ""
    command_mode: str = ""
    real_time: bool = False
    rate_hz: float = 0.0
    settle_cycles: int = 0

    @property
    def ok(self) -> bool:
        return self.status == RunStatus.OK.value

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1

    def to_dict(self) -> dict:
        payload = dataclasses.asdict(self)
        payload["ok"] = self.ok
        return payload

    def summary_lines(self) -> list[str]:
        """Compact human-readable summary for the CLI."""
        state = "OK" if self.ok else f"FAILED ({self.status})"
        lines = [
            f"status        : {state}" + (f"  reason: {self.reason}" if self.reason else ""),
            f"backend/mode  : {self.backend} / {self.command_mode}",
            f"cycles        : {self.cycles}  at {self.rate_hz:.1f} Hz"
            f"  ({self.duration_s:.3f} s wall)",
            f"jitter        : mean {self.mean_jitter_ms:.3f} ms  max {self.max_jitter_ms:.3f} ms"
            f"  overruns {self.overruns}",
            f"joint rmse    : {self.metrics.get('joint_rmse', float('nan')):.5f} rad"
            f"   ade {self.metrics.get('joint_ade', float('nan')):.5f} rad"
            f"   final {self.metrics.get('joint_final_error', float('nan')):.5f} rad",
        ]
        if np.isfinite(self.metrics.get("ee_ade", float("nan"))):
            lines.append(
                f"ee ade        : {self.metrics['ee_ade'] * 1e3:.3f} mm"
                f"   final {self.metrics.get('ee_final_error', float('nan')) * 1e3:.3f} mm"
            )
        safety = self.safety or {}
        lines.append(
            f"safety        : estop={safety.get('estop_latched', False)}"
            f"  clipped={safety.get('clipped_cycles', 0)}"
            f"  watchdog={safety.get('watchdog_cycles', 0)}"
        )
        if self.log_dir:
            lines.append(f"log           : {self.log_dir}")
        return lines


class ControlRuntime:
    """One fixed-rate, safety-gated deployment loop."""

    def __init__(
        self,
        config: DeployConfig,
        spec: ArmSpec,
        backend: RobotBackend,
        policy: LinearAdapterPolicy,
        reference: ReferenceProvider,
    ):
        self.config = config
        self.spec = spec
        self.backend = backend
        self.policy = policy
        self.reference = reference
        self.mode = config.runtime.command_mode_enum()
        self.rate_hz = float(config.runtime.rate_hz)
        self.dt = 1.0 / self.rate_hz
        self.real_time = bool(config.runtime.real_time)
        self._stop_requested = False
        self._stop_reason = ""
        self._previous_handlers: dict[int, object] = {}
        self.last_result: RunResult | None = None

    # ------------------------------------------------------------------
    # Clock and stop latch
    # ------------------------------------------------------------------

    def _clock(self) -> float:
        """Backend clock if it has one, else the monotonic wall clock.

        The supervisor compares ``state.timestamp`` against this value, so the
        two must share a time base.  Mock and ros2 backends use monotonic time
        (or the ROS clock); the MuJoCo backend uses simulation time.  Either
        way, the runtime never mixes the two clocks.
        """
        clock = getattr(self.backend, "time", None)
        if callable(clock):
            try:
                return float(clock())
            except Exception:  # pragma: no cover - defensive
                pass
        return time.monotonic()

    def request_stop(self, reason: str = "stop requested") -> None:
        """Latch a graceful-stop request (idempotent, signal-handler safe)."""
        if not self._stop_requested:
            self._stop_requested = True
            self._stop_reason = reason

    def _handle_signal(self, signum: int, _frame) -> None:
        name = signal.Signals(signum).name if signum in signal.valid_signals() else str(signum)
        self.request_stop(f"received {name}")

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)
            except (ValueError, OSError):  # pragma: no cover - platform dependent
                pass

    def _restore_signal_handlers(self) -> None:
        for sig, handler in self._previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover
                pass
        self._previous_handlers.clear()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        duration_s: float | None = None,
        logger: episode_log.EpisodeLogger | None = None,
        run_name: str = "",
    ) -> RunResult:
        """Run one episode and return its :class:`RunResult`."""
        runtime = self.config.runtime
        duration = float(runtime.duration_s if duration_s is None else duration_s)
        if not np.isfinite(duration) or duration <= 0:
            raise ConfigError(f"duration_s must be positive, got {duration!r}")
        total_cycles = max(1, int(round(duration * self.rate_hz)))
        settle_cycles = int(round(float(runtime.settle_s) * self.rate_hz))
        settle_cycles = min(settle_cycles, total_cycles)

        source = self.config.source_dir
        logger = logger or episode_log.EpisodeLogger.create(
            self.config.runtime.log_dir,
            spec=self.spec,
            config=self.config.to_dict(),
            checkpoint=self.config.checkpoint_info(),
            metadata={
                "backend": self.backend.name,
                "command_mode": self.mode.value,
                "rate_hz": self.rate_hz,
                "real_time": self.real_time,
                "duration_s": duration,
                "settle_s": float(runtime.settle_s),
                "source_dir": str(source),
                "policy": self.policy.describe(),
            },
            run_name=run_name or None,
        )
        run_dir = logger.run_dir

        supervisor = SafetySupervisor(self.spec, self.config.safety)
        controller = (
            JointPDController(self.spec, self.config.controller.build(self.spec))
            if self.mode is CommandMode.TORQUE
            else None
        )
        integrator = VelocityIntegrator(
            self.spec,
            dt=self.dt,
            limit_margin=float(self.config.safety.limit_margin),
            max_velocity_scale=float(self.config.safety.velocity_scale),
        )

        status = RunStatus.OK
        reason = ""
        cycles = 0
        overruns = 0
        jitters: list[float] = []
        state: RobotState | None = None
        controller_config = self.config.controller.build(self.spec)
        settle_time = float(runtime.settle_s)
        settled = False
        start_wall = time.monotonic()

        try:
            self.backend.connect()
            state = self.backend.read()
            if state.n_joints != self.spec.n_joints:
                raise ConfigError(
                    f"backend returned {state.n_joints} joints, the arm has {self.spec.n_joints}"
                )
            integrator.reset(state.q)
            if controller is not None:
                controller.reset()
            self._install_signal_handlers()

            start_wall = time.monotonic()
            for cycle in range(total_cycles):
                target = start_wall + cycle * self.dt
                if self.real_time:
                    sleep_for = target - time.monotonic()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                cycle_start = time.monotonic()
                lateness = (cycle_start - target) if self.real_time else 0.0

                if self._stop_requested:
                    status = RunStatus.INTERRUPTED
                    reason = self._stop_reason or "stop requested by operator"
                    break

                try:
                    state = self.backend.read()
                except Exception as exc:  # pragma: no cover - backend-specific
                    status = RunStatus.ERROR
                    reason = f"backend read failed at cycle {cycle}: {exc}"
                    break

                now = self._clock()
                t = cycle * self.dt
                if not settled and t >= settle_time:
                    # Clean handover: start integration at the measured
                    # configuration so the policy does not inherit a stale
                    # integrator state from a different pose.
                    integrator.reset(state.q)
                    settled = True
                sampling = self._sample(t, state, integrator, controller)
                command = sampling["command"]
                if not np.all(np.isfinite(command.values)):
                    status = RunStatus.ERROR
                    reason = f"non-finite command at cycle {cycle} (policy divergence?)"
                    break
                try:
                    report = supervisor.filter(state, command, now)
                except Exception as exc:  # pragma: no cover - defensive
                    status = RunStatus.ERROR
                    reason = f"safety filter failed at cycle {cycle}: {exc}"
                    break

                written = report.command
                if report.level in ABORT_LEVELS:
                    # Translate the supervisor's hold into the runtime's command
                    # mode (the supervisor's estop hold is a position command).
                    written = supervisor.hold_command(state, self.mode)
                try:
                    self.backend.write(written)
                except Exception as exc:  # pragma: no cover - backend-specific
                    status = RunStatus.ERROR
                    reason = f"backend write failed at cycle {cycle}: {exc}"
                    break

                ref = sampling["reference"]
                tau_cmd = (
                    np.asarray(written.values, dtype=float)
                    + (0.0 if written.feedforward is None else written.feedforward)
                    if self.mode is CommandMode.TORQUE
                    else np.full(self.spec.n_joints, np.nan)
                )
                logger.record(
                    t=t,
                    q=state.q,
                    qd=state.qd,
                    tau=state.tau,
                    q_cmd=written.values,
                    qd_cmd=sampling["qd_cmd"],
                    tau_cmd=tau_cmd,
                    ref_q=ref.q,
                    ref_qd=ref.qd,
                    ref_p=ref.p,
                    safety_level=report.level,
                    flags=report.flags,
                )
                cycles += 1

                if report.level in ABORT_LEVELS:
                    status = _ABORT_STATUS.get(report.level, RunStatus.ERROR)
                    reason = report.message or report.level.value
                    break

                compute = time.monotonic() - cycle_start
                jitter = (lateness * 1e3) if self.real_time else compute * 1e3
                jitters.append(float(jitter))
                if (lateness + compute if self.real_time else compute) > self.dt:
                    overruns += 1

        except Exception as exc:
            status = RunStatus.ERROR
            reason = f"{type(exc).__name__}: {exc}"
        finally:
            # Always leave the arm in a hold, then disconnect, then finalize.
            if state is not None:
                self._write_hold(supervisor, state)
            else:
                try:
                    self._write_hold(supervisor, self.backend.read())
                except Exception:
                    pass
            try:
                self.backend.disconnect()
            except Exception:  # pragma: no cover - backend-specific
                pass
            self._restore_signal_handlers()

        duration_wall = time.monotonic() - start_wall
        if not jitters:
            mean_jitter = max_jitter = 0.0
        else:
            mean_jitter = float(np.mean(jitters))
            max_jitter = float(np.max(jitters))
        timing = {
            "rate_hz": self.rate_hz,
            "real_time": self.real_time,
            "cycles": cycles,
            "target_cycles": total_cycles,
            "settle_cycles": settle_cycles,
            "duration_s": float(duration_wall),
            "mean_jitter_ms": mean_jitter,
            "max_jitter_ms": max_jitter,
            "overruns": overruns,
        }
        safety_stats = supervisor.statistics()
        controller_info = controller_config.as_dict()

        try:
            run_dir = logger.close(
                status=status.value,
                reason=reason,
                timing=timing,
                safety=safety_stats,
                extra={"backend": self.backend.name, "command_mode": self.mode.value},
            )
        except Exception as exc:  # pragma: no cover - disk failure
            return RunResult(
                status=RunStatus.ERROR.value,
                reason=f"{reason}; could not write log: {exc}".strip("; "),
                cycles=cycles,
                duration_s=float(duration_wall),
                mean_jitter_ms=mean_jitter,
                max_jitter_ms=max_jitter,
                overruns=overruns,
                safety=safety_stats,
                backend=self.backend.name,
                command_mode=self.mode.value,
                real_time=self.real_time,
                rate_hz=self.rate_hz,
                settle_cycles=settle_cycles,
            )

        meta = episode_log.load_run_metadata(run_dir)
        metrics = dict(meta.get("metrics") or {})
        result = RunResult(
            status=status.value,
            reason=reason,
            cycles=cycles,
            duration_s=float(duration_wall),
            mean_jitter_ms=mean_jitter,
            max_jitter_ms=max_jitter,
            overruns=overruns,
            safety=dict(safety_stats, **{"flags": metrics.get("safety", {}).get("flags", {})}),
            metrics=metrics,
            log_dir=str(run_dir),
            log_path=str(Path(run_dir) / episode_log.EPISODE_FILE),
            backend=self.backend.name,
            command_mode=self.mode.value,
            real_time=self.real_time,
            rate_hz=self.rate_hz,
            settle_cycles=settle_cycles,
        )
        # The measured tau is part of the controller story even in position
        # mode; keep the resolved controller gains in the result metadata.
        result.metrics.setdefault("controller", controller_info)
        self.last_result = result
        return result

    # ------------------------------------------------------------------
    # Per-cycle sampling
    # ------------------------------------------------------------------

    def _sample(
        self,
        t: float,
        state: RobotState,
        integrator: VelocityIntegrator,
        controller: JointPDController | None,
    ) -> dict:
        """Build one command from the current state and reference."""
        settle_time = float(self.config.runtime.settle_s)
        if t < settle_time:
            ref = self.reference.at(0.0)
            command, qd_cmd = self._settle_command(state, ref, controller)
            return {"command": command, "reference": ref, "qd_cmd": qd_cmd}

        ref = self.reference.at(max(0.0, t - settle_time))
        joint_velocity = np.asarray(self.policy.joint_velocity(state.q, ref), dtype=float).reshape(-1)
        if joint_velocity.size != self.spec.n_joints:
            raise ValueError(
                f"policy returned {joint_velocity.size} joint velocities, expected {self.spec.n_joints}"
            )
        q_des = integrator.step(joint_velocity, dt=self.dt)
        if self.mode is CommandMode.POSITION:
            command = JointCommand(
                mode=CommandMode.POSITION, values=q_des, timestamp=self._clock(), source="policy"
            )
            qd_cmd = integrator.qd_des.copy()
        elif self.mode is CommandMode.VELOCITY:
            command = JointCommand(
                mode=CommandMode.VELOCITY, values=joint_velocity, timestamp=self._clock(), source="policy"
            )
            qd_cmd = joint_velocity.copy()
        else:
            assert controller is not None
            control = controller.compute(
                state.q, state.qd, q_des, integrator.qd_des, dt=self.dt
            )
            command = JointCommand(
                mode=CommandMode.TORQUE, values=control.torque, timestamp=self._clock(), source="policy"
            )
            qd_cmd = integrator.qd_des.copy()
        return {"command": command, "reference": ref, "qd_cmd": qd_cmd}

    def _settle_command(
        self,
        state: RobotState,
        ref: ReferenceSample,
        controller: JointPDController | None,
    ) -> tuple[JointCommand, np.ndarray]:
        """Move to the reference start without engaging the policy."""
        now = self._clock()
        if self.mode is CommandMode.POSITION:
            return (
                JointCommand(CommandMode.POSITION, ref.q, timestamp=now, source="settle"),
                np.zeros(self.spec.n_joints),
            )
        if self.mode is CommandMode.VELOCITY:
            error = np.asarray(ref.q, dtype=float) - np.asarray(state.q, dtype=float)
            velocity = np.clip(
                error / max(self.dt, 1e-9),
                -self.config.safety.velocity_scale * self.spec.velocity_limits,
                self.config.safety.velocity_scale * self.spec.velocity_limits,
            )
            return JointCommand(CommandMode.VELOCITY, velocity, timestamp=now, source="settle"), velocity
        assert controller is not None
        control = controller.compute(
            state.q, state.qd, ref.q, np.zeros(self.spec.n_joints), dt=self.dt
        )
        return (
            JointCommand(CommandMode.TORQUE, control.torque, timestamp=now, source="settle"),
            np.zeros(self.spec.n_joints),
        )

    # ------------------------------------------------------------------
    # Holds
    # ------------------------------------------------------------------

    def _write_hold(self, supervisor: SafetySupervisor, state: RobotState) -> None:
        """Write the runtime-mode hold command, never raising into the caller."""
        try:
            hold = supervisor.hold_command(state, self.mode)
        except Exception:  # pragma: no cover - defensive
            zero = np.zeros(self.spec.n_joints)
            try:
                hold = supervisor.hold_command(state, CommandMode.POSITION)
            except Exception:
                hold = JointCommand(self.mode, zero, timestamp=self._clock(), source="hold")
        try:
            self.backend.write(hold)
        except Exception:  # pragma: no cover - backend-specific
            pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_runtime(
    config: DeployConfig,
    *,
    checkpoint: str | Path | None = None,
) -> ControlRuntime:
    """Build the backend, policy, reference, and runtime from a config."""
    if checkpoint is not None:
        config = dataclasses.replace(config, checkpoint=str(checkpoint))
    spec = config.build_spec()
    config.validate(spec)
    backend = config.build_backend(spec)
    policy = config.build_policy(spec)
    reference = config.build_reference(spec)
    return ControlRuntime(config, spec, backend, policy, reference)


__all__ = [
    "ABORT_LEVELS",
    "ControlRuntime",
    "RunResult",
    "RunStatus",
    "create_runtime",
]
