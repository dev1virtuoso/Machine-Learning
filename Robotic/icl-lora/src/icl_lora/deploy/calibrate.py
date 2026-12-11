"""Commissioning procedures for the OpenArm deployment.

Four checks, usable today on the mock and MuJoCo backends and tomorrow on the
real arm through the ros2 backend:

``check_joint_mapping``
    The state stream carries exactly the expected joint names, in the expected
    order, with finite values.

``check_gravity_model``
    Move to a set of static poses, wait for steady state, and compare the
    measured joint effort against the gravity torque predicted by the backend
    (``mj_rne`` for MuJoCo) or the host rigid-body model.  The per-joint RMS
    residual is scored as a fraction of the joint torque limit: PASS below
    20 %, WARN below 40 %, FAIL above.

``check_joint_signs``
    Command a small positive offset on each joint in turn and verify the
    measured position moves in the commanded direction.  A joint with inverted
    sign is a wiring/configuration error that no amount of controller tuning can
    fix.

``estimate_home_offset``
    Average the measured configuration in the declared home pose and report the
    offset from ``spec.home_q`` (a WARN above 0.10 rad).

Every command goes through :class:`~icl_lora.hardware.safety.SafetySupervisor`
and therefore respects the joint, velocity, torque, jump, and watchdog limits.
A safety abort, a failed check, or a motion timeout stops the remaining
procedures and leaves the arm in a hold command.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..hardware.base import RobotBackend
from ..hardware.safety import SafetyConfig, SafetyLevel, SafetySupervisor
from ..hardware.types import CommandMode, JointCommand, RobotState
from ..openarm.controller import ControllerConfig, JointPDController
from ..openarm.dynamics import effective_inertia
from ..openarm.dynamics import gravity_torque as host_gravity_torque
from ..openarm.spec import ArmSpec
from .log import write_json

CALIBRATION_SCHEMA_VERSION = 1

#: Safety levels that abort a commissioning procedure immediately.
_ABORT_LEVELS = frozenset(
    {
        SafetyLevel.ESTOP,
        SafetyLevel.OVERCURRENT,
        SafetyLevel.WATCHDOG,
        SafetyLevel.INVALID_STATE,
    }
)


class CalibrationAbort(RuntimeError):
    """A commissioning procedure was stopped by safety or by a motion timeout."""

    def __init__(self, reason: str, level: SafetyLevel | None = None):
        super().__init__(reason)
        self.reason = reason
        self.level = level


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class CalibrationThresholds:
    """Documented pass/warn thresholds for the commissioning checks.

    Attributes:
        gravity_residual_pass: max per-joint RMS residual as a fraction of the
            joint torque limit for a PASS (default 20 %).
        gravity_residual_warn: same for a WARN (default 40 %); above is FAIL.
        sign_fraction: minimum ratio of measured to commanded motion for a
            joint-sign PASS (default 30 %; the vendor position loop needs a
            few cycles to build up motion).
        coupling_warn: a joint-sign WARN is raised when a non-commanded joint
            moves more than this fraction of the commanded offset.
        home_offset_warn: home-offset magnitude (rad) above which WARN.
        settle_timeout_s: maximum time a single move may take (s).
        arrival_tolerance: position tolerance for a completed move (rad).  The
            vendor position loop has a static gravity offset of roughly
            ``g / position_kp`` (up to ~0.02 rad on the shoulder), so the
            default is deliberately looser than a servo tolerance.
        steady_velocity: ``max |qd|`` (rad/s) that counts as steady state.
        dwell_cycles: hold cycles before averaging the steady-state measurement.
        average_cycles: cycles averaged for the steady-state measurement.
        move_cycles: hold cycles used to move during the joint-sign check.
    """

    gravity_residual_pass: float = 0.20
    gravity_residual_warn: float = 0.40
    sign_fraction: float = 0.30
    coupling_warn: float = 0.50
    home_offset_warn: float = 0.10
    settle_timeout_s: float = 4.0
    arrival_tolerance: float = 0.05
    steady_velocity: float = 0.20
    dwell_cycles: int = 60
    average_cycles: int = 20
    move_cycles: int = 40

    def __post_init__(self) -> None:
        if not 0.0 < self.gravity_residual_warn:
            raise ValueError("gravity thresholds must be positive")
        if self.gravity_residual_pass >= self.gravity_residual_warn:
            raise ValueError("gravity_residual_pass must be below gravity_residual_warn")
        if self.dwell_cycles <= 0 or self.average_cycles <= 0 or self.move_cycles <= 0:
            raise ValueError("cycle counts must be positive")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class CalibrationConfig:
    """Everything the commissioning procedures need besides the backend.

    Attributes:
        safety: safety supervisor configuration (limits, watchdog, over-current).
        controller: PD controller configuration for torque/velocity modes.
        rate_hz: control rate of the procedure loops.
        real_time: sleep between cycles (set for a real robot; never for the
            mock/MuJoCo, which advance simulation time per write).
        thresholds: pass/warn thresholds.
    """

    safety: SafetyConfig = field(default_factory=SafetyConfig)
    controller: ControllerConfig | None = None
    rate_hz: float = 100.0
    real_time: bool | None = None
    thresholds: CalibrationThresholds = field(default_factory=CalibrationThresholds)

    @property
    def dt(self) -> float:
        return 1.0 / float(self.rate_hz)


def conservative_controller_config(
    spec: ArmSpec, dt: float, *, kp_margin: float = 0.5, kd_margin: float = 0.5
) -> ControllerConfig:
    """PD gains capped for discrete-time stability at control period ``dt``.

    A digital PD loop on a joint with effective inertia ``J`` is stable while
    ``kp * dt**2 / J`` and ``kd * dt / J`` stay below roughly 2.  The wrist
    joints of the OpenArm have ``J`` of only a few ``1e-3 kg m^2`` (including
    rotor armature), so the specification's ``kd = 0.03 * kp`` is too stiff for
    a 100 Hz *torque* loop on those joints: a saturated torque command can
    reverse the wrist velocity every cycle.  Commissioning moves are therefore
    run with gains capped at ``kp_margin * J / dt**2`` and ``kd_margin * J / dt``
    (0.5 of the stability bound) unless the caller supplies an explicit
    controller configuration.  Position/velocity interfaces are unaffected:
    there the vendor drive closes the fast loop.
    """
    import numpy as np

    inertia = np.asarray(effective_inertia(spec, spec.home_q), dtype=float) + np.asarray(
        spec.armature, dtype=float
    )
    suggested_kp, suggested_kd = spec.suggested_gains()
    dt = float(dt)
    kp = np.minimum(np.asarray(suggested_kp, dtype=float), kp_margin * inertia / dt**2)
    kd = np.minimum(np.asarray(suggested_kd, dtype=float), kd_margin * inertia / dt)
    return ControllerConfig(kp=kp, kd=kd, soft_start_time=0.0)


# ---------------------------------------------------------------------------
# Motion helper (all motion goes through the safety supervisor)
# ---------------------------------------------------------------------------


class MotionRunner:
    """Small, safety-gated motion helper shared by the calibration checks."""

    def __init__(
        self,
        backend: RobotBackend,
        spec: ArmSpec,
        config: CalibrationConfig,
        *,
        mode: CommandMode | None = None,
    ):
        self.backend = backend
        self.spec = spec
        self.config = config
        self.thresholds = config.thresholds
        self.mode = mode or backend.command_mode
        if self.mode not in backend.supported_modes:
            raise ValueError(
                f"backend {backend.name!r} does not support command mode {self.mode.value!r}"
            )
        self.dt = config.dt
        self.real_time = (
            bool(config.real_time) if config.real_time is not None else backend.name == "ros2"
        )
        self.supervisor = SafetySupervisor(spec, config.safety)
        self.controller = None
        if self.mode is CommandMode.TORQUE:
            controller_config = config.controller or conservative_controller_config(spec, self.dt)
            self.controller = JointPDController(spec, controller_config)
            self.controller_config = controller_config
        if self.controller is not None:
            self.controller.reset()
        self.cycles = 0

    # ------------------------------------------------------------------

    def _clock(self) -> float:
        clock = getattr(self.backend, "time", None)
        if callable(clock):
            try:
                return float(clock())
            except Exception:  # pragma: no cover - defensive
                pass
        return time.monotonic()

    def read(self) -> RobotState:
        return self.backend.read()

    def _command_for(self, target: np.ndarray, state: RobotState) -> JointCommand:
        target = np.asarray(target, dtype=float).reshape(-1)
        now = self._clock()
        if self.mode is CommandMode.POSITION:
            return JointCommand(CommandMode.POSITION, target, timestamp=now, source="calibration")
        if self.mode is CommandMode.VELOCITY:
            cap = np.asarray(self.spec.velocity_limits, dtype=float) * float(
                self.config.safety.velocity_scale
            )
            velocity = np.clip((target - state.q) / max(self.dt, 1e-9), -cap, cap)
            return JointCommand(CommandMode.VELOCITY, velocity, timestamp=now, source="calibration")
        assert self.controller is not None
        control = self.controller.compute(
            state.q, state.qd, target, np.zeros(self.spec.n_joints), dt=self.dt
        )
        return JointCommand(CommandMode.TORQUE, control.torque, timestamp=now, source="calibration")

    def step(self, target: np.ndarray) -> RobotState:
        """One supervision cycle toward ``target``; raises on a safety abort."""
        state = self.backend.read()
        command = self._command_for(target, state)
        report = self.supervisor.filter(state, command, self._clock())
        if report.level in _ABORT_LEVELS:
            self._write_hold(state)
            raise CalibrationAbort(report.message or report.level.value, report.level)
        self.backend.write(report.command)
        self.cycles += 1
        if self.real_time:
            time.sleep(self.dt)
        return self.backend.read()

    def _write_hold(self, state: RobotState) -> None:
        try:
            self.backend.write(self.supervisor.hold_command(state, self.mode))
        except Exception:  # pragma: no cover - backend-specific
            pass

    def hold_current(self) -> None:
        """Best-effort hold command at the measured state."""
        try:
            self._write_hold(self.backend.read())
        except Exception:  # pragma: no cover - backend-specific
            pass

    # ------------------------------------------------------------------

    def drive_to(self, target: np.ndarray, *, timeout_s: float | None = None) -> RobotState:
        """Drive to ``target`` and wait until it is reached or the timeout fires."""
        target = self.spec.clamp_joints(np.asarray(target, dtype=float).reshape(-1))
        timeout_s = self.thresholds.settle_timeout_s if timeout_s is None else float(timeout_s)
        max_cycles = max(1, int(round(timeout_s * self.config.rate_hz)))
        state = self.read()
        for _ in range(max_cycles):
            state = self.step(target)
            error = float(np.max(np.abs(target - state.q)))
            speed = float(np.max(np.abs(state.qd)))
            if error <= self.thresholds.arrival_tolerance and speed <= self.thresholds.steady_velocity:
                return state
        raise CalibrationAbort(
            f"did not reach the target pose within {timeout_s:.1f} s "
            f"(remaining error {np.max(np.abs(target - state.q)):.3f} rad)"
        )

    def settle_measure(self, target: np.ndarray) -> dict:
        """Hold ``target``, then average the steady-state measurement."""
        self.drive_to(target)
        for _ in range(self.thresholds.dwell_cycles):
            _state = self.step(target)
        samples = [self.step(target) for _ in range(self.thresholds.average_cycles)]
        q = np.mean([s.q for s in samples], axis=0)
        qd = np.mean([s.qd for s in samples], axis=0)
        tau_samples = [s.tau for s in samples if s.tau is not None]
        tau = np.mean(tau_samples, axis=0) if tau_samples else None
        return {"q": q, "qd": qd, "tau": tau, "speed": float(np.max(np.abs(qd)))}


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def _check(name: str, verdict: str, message: str, **details: Any) -> dict:
    return {"check": name, "verdict": verdict, "message": message, **details}


def check_joint_mapping(backend: RobotBackend, spec: ArmSpec) -> dict:
    """Verify the state stream carries the arm's joints, in the right order.

    The message names are read from ``RobotState.extra["joint_names"]`` when
    the backend exposes them (the ros2 backend does), otherwise the backend's
    configured ``joint_names`` attribute is compared.  Joint values must be
    finite and the vector length must match the specification.
    """
    expected = list(spec.joint_names)
    state = backend.read()
    details: dict[str, Any] = {"expected": expected}
    if state.n_joints != spec.n_joints:
        return _check(
            "joint_mapping",
            "fail",
            f"state has {state.n_joints} joints, the arm has {spec.n_joints}",
            **details,
        )
    if not np.all(np.isfinite(state.q)):
        return _check("joint_mapping", "fail", "state contains non-finite joint positions", **details)

    actual = None
    extra = state.extra if isinstance(state.extra, dict) else {}
    if extra.get("joint_names") is not None:
        actual = list(extra["joint_names"])
    elif getattr(backend, "joint_names", None) is not None:
        actual = list(backend.joint_names)
    details["actual"] = actual
    if actual is None:
        return _check(
            "joint_mapping",
            "warn",
            "backend does not expose joint names; length and finiteness only were checked",
            **details,
        )
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        return _check(
            "joint_mapping",
            "fail",
            f"joint names do not match: missing={missing} unexpected={unexpected}",
            **details,
        )
    if actual == expected:
        return _check("joint_mapping", "pass", "joint names and order match the specification", **details)
    return _check(
        "joint_mapping",
        "pass",
        "all expected joints present; the state message order differs and is reordered by name",
        **details,
    )


def _default_poses(spec: ArmSpec) -> list[np.ndarray]:
    home = np.asarray(spec.home_q, dtype=float)
    offsets = (
        np.array([0.25, -0.20, 0.15, 0.10, 0.20, -0.15, 0.20]),
        np.array([-0.20, 0.10, -0.15, 0.25, -0.15, 0.15, -0.20]),
    )
    poses = [home]
    for offset in offsets:
        poses.append(spec.clamp_joints(home + offset))
    return poses


def check_gravity_model(
    backend: RobotBackend,
    spec: ArmSpec,
    poses: Sequence[np.ndarray] | None = None,
    *,
    runner: MotionRunner | None = None,
) -> dict:
    """Compare measured static effort with the gravity model at several poses.

    The residual is scored per joint: ``RMS(tau_meas - g(q)) / torque_limit``,
    then the worst joint across all poses determines the verdict.  Thresholds
    are :class:`CalibrationThresholds` (20 % PASS / 40 % WARN by default).
    """
    config = CalibrationConfig(safety=_default_safety(), real_time=False)
    runner = runner or MotionRunner(backend, spec, config)
    thresholds = runner.thresholds
    poses = list(poses) if poses is not None else _default_poses(spec)
    if not poses:
        raise ValueError("at least one pose is required")

    per_pose: list[dict] = []
    residuals: list[np.ndarray] = []
    for index, pose in enumerate(poses):
        pose = spec.clamp_joints(np.asarray(pose, dtype=float).reshape(-1))
        measurement = runner.settle_measure(pose)
        if measurement["tau"] is None:
            return _check(
                "gravity_model",
                "fail",
                "backend does not report measured joint effort; publish effort on /joint_states "
                "or use the MuJoCo/torque backend",
                poses=per_pose,
                thresholds=thresholds.to_dict(),
            )
        tau_measured = np.asarray(measurement["tau"], dtype=float)
        if not np.all(np.isfinite(tau_measured)):
            return _check(
                "gravity_model",
                "fail",
                f"measured effort contains NaN/Inf at pose {index}",
                poses=per_pose,
                thresholds=thresholds.to_dict(),
            )
        q = np.asarray(measurement["q"], dtype=float)
        backend_model = backend.gravity_torque(q)
        if backend_model is None:
            model = host_gravity_torque(spec, q)
            source = "host model"
        else:
            model = np.asarray(backend_model, dtype=float)
            source = f"backend model ({backend.name})"
        residual = tau_measured - model
        residuals.append(residual)
        per_pose.append(
            {
                "index": index,
                "target": pose.tolist(),
                "q": q.tolist(),
                "max_abs_qd": measurement["speed"],
                "measured_tau": tau_measured.tolist(),
                "model_tau": model.tolist(),
                "residual": residual.tolist(),
                "source": source,
            }
        )

    stacked = np.stack(residuals)  # (poses, n)
    per_joint_rms = np.sqrt(np.mean(stacked**2, axis=0))
    limits = np.asarray(spec.torque_limits, dtype=float)
    ratios = per_joint_rms / limits
    worst_joint = int(np.argmax(ratios))
    worst = float(ratios[worst_joint])
    if worst < thresholds.gravity_residual_pass:
        verdict = "pass"
    elif worst < thresholds.gravity_residual_warn:
        verdict = "warn"
    else:
        verdict = "fail"
    message = (
        f"max per-joint residual {worst * 100:.2f}% of the torque limit "
        f"({spec.joint_names[worst_joint]}, {per_joint_rms[worst_joint]:.3f} N m); "
        f"thresholds pass<{thresholds.gravity_residual_pass:.0%} warn<{thresholds.gravity_residual_warn:.0%}"
    )
    return _check(
        "gravity_model",
        verdict,
        message,
        per_joint_rms=per_joint_rms.tolist(),
        per_joint_ratio=ratios.tolist(),
        worst_joint=spec.joint_names[worst_joint],
        worst_ratio=worst,
        poses=per_pose,
        thresholds=thresholds.to_dict(),
    )


def check_joint_signs(
    backend: RobotBackend,
    spec: ArmSpec,
    amplitude: float = 0.05,
    *,
    runner: MotionRunner | None = None,
) -> dict:
    """Command a small offset per joint and check the motion direction."""
    if amplitude <= 0:
        raise ValueError("amplitude must be positive")
    config = CalibrationConfig(safety=_default_safety(), real_time=False)
    runner = runner or MotionRunner(backend, spec, config)
    thresholds = runner.thresholds
    home = np.asarray(spec.home_q, dtype=float)
    runner.drive_to(home)
    results: list[dict] = []
    failures: list[str] = []
    warnings: list[str] = []
    for index, name in enumerate(spec.joint_names):
        start = runner.settle_measure(home)
        q_start = np.asarray(start["q"], dtype=float)
        direction = 1.0
        target = q_start.copy()
        target[index] += amplitude
        if not np.all(spec.within_limits(target)):
            direction = -1.0
            target = q_start.copy()
            target[index] -= amplitude
        target = spec.clamp_joints(target)
        for _ in range(thresholds.move_cycles):
            runner.step(target)
        moved = runner.read()
        delta = np.asarray(moved.q, dtype=float) - q_start
        expected = direction * amplitude
        measured = float(delta[index])
        ratio = measured / expected if expected != 0 else 0.0
        sign_ok = bool(ratio >= thresholds.sign_fraction)
        coupling = np.delete(delta, index)
        coupling_ratio = float(np.max(np.abs(coupling)) / amplitude) if coupling.size else 0.0
        if not sign_ok:
            failures.append(
                f"{name}: commanded {expected:+.3f} rad, measured {measured:+.3f} rad (ratio {ratio:.2f})"
            )
        elif coupling_ratio > thresholds.coupling_warn:
            warnings.append(f"{name}: {coupling_ratio * 100:.0f}% coupling into other joints")
        results.append(
            {
                "joint": name,
                "direction": direction,
                "commanded_delta": expected,
                "measured_delta": measured,
                "ratio": ratio,
                "sign_ok": sign_ok,
                "coupling_ratio": coupling_ratio,
                "delta": delta.tolist(),
            }
        )
        runner.drive_to(home)
    if failures:
        verdict = "fail"
        message = "joint sign failure(s): " + "; ".join(failures)
    elif warnings:
        verdict = "warn"
        message = "all joint signs correct; " + "; ".join(warnings)
    else:
        verdict = "pass"
        message = f"all {spec.n_joints} joints move in the commanded direction (amplitude {amplitude} rad)"
    return _check(
        "joint_signs",
        verdict,
        message,
        amplitude=amplitude,
        joints=results,
        thresholds=thresholds.to_dict(),
    )


def estimate_home_offset(
    backend: RobotBackend,
    spec: ArmSpec,
    *,
    runner: MotionRunner | None = None,
) -> dict:
    """Average the measured configuration in the declared home pose."""
    config = CalibrationConfig(safety=_default_safety(), real_time=False)
    runner = runner or MotionRunner(backend, spec, config)
    home = np.asarray(spec.home_q, dtype=float)
    measurement = runner.settle_measure(home)
    q_mean = np.asarray(measurement["q"], dtype=float)
    offset = q_mean - home
    worst = float(np.max(np.abs(offset)))
    verdict = "pass" if worst < runner.thresholds.home_offset_warn else "warn"
    return {
        "check": "home_offset",
        "verdict": verdict,
        "message": (
            f"max |offset| from spec.home_q is {worst:.4f} rad "
            f"(warn at {runner.thresholds.home_offset_warn:.2f} rad)"
        ),
        "home_q": home.tolist(),
        "measured_q": q_mean.tolist(),
        "offset": offset.tolist(),
        "max_abs_offset": worst,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _default_safety() -> SafetyConfig:
    return SafetyConfig()


PROCEDURES = ("mapping", "gravity", "signs", "home_offset")


def run_calibration(
    backend: RobotBackend,
    spec: ArmSpec,
    *,
    config: CalibrationConfig | None = None,
    poses: Sequence[np.ndarray] | None = None,
    amplitude: float = 0.05,
    procedures: Sequence[str] = PROCEDURES,
    output_path: str | Path | None = None,
) -> dict:
    """Run the commissioning procedures and return the ``calibration.json`` dict.

    The procedures run in order.  A FAIL verdict (or a safety/timeout abort)
    stops the remaining procedures; the arm is always left holding.  If
    ``output_path`` is given the result is written as JSON there (a directory
    receives ``calibration.json``).

    Note: passing this procedure on a simulator does **not** make it a hardware
    validation.  The ``verification`` block records that distinction honestly.
    """
    unknown = sorted(set(procedures) - set(PROCEDURES))
    if unknown:
        raise ValueError(f"unknown calibration procedure(s) {unknown}; choose from {PROCEDURES}")
    config = config or CalibrationConfig()
    owns_connection = not backend.connected
    result: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "robot": {**spec.as_dict(), "spec_key": spec.key},
        "backend": backend.name,
        "command_mode": backend.command_mode.value,
        "verification": {
            "on_hardware": False,
            "note": (
                "These procedures are software checks.  Running them on the mock or MuJoCo "
                "backend validates the code path; only a run on the real arm validates the "
                "hardware calibration."
            ),
        },
        "thresholds": config.thresholds.to_dict(),
        "checks": [],
        "verdict": "pass",
    }
    runner: MotionRunner | None = None
    try:
        if owns_connection:
            backend.connect()
        runner = MotionRunner(backend, spec, config)
        for name in procedures:
            if name == "mapping":
                check = check_joint_mapping(backend, spec)
            elif name == "gravity":
                check = check_gravity_model(backend, spec, poses, runner=runner)
            elif name == "signs":
                check = check_joint_signs(backend, spec, amplitude, runner=runner)
            else:
                check = estimate_home_offset(backend, spec, runner=runner)
            result["checks"].append(check)
            if check["verdict"] == "fail":
                result["aborted_after"] = name
                break
    except CalibrationAbort as exc:
        result["checks"].append(
            {
                "check": "abort",
                "verdict": "fail",
                "message": str(exc),
                "safety_level": None if exc.level is None else exc.level.value,
            }
        )
        result["aborted_after"] = "safety abort"
    finally:
        if runner is not None:
            runner.hold_current()
        if owns_connection:
            try:
                backend.disconnect()
            except Exception:  # pragma: no cover - backend-specific
                pass
    checks = result["checks"]
    if any(check["verdict"] == "fail" for check in checks):
        result["verdict"] = "fail"
    elif any(check["verdict"] == "warn" for check in checks):
        result["verdict"] = "warn"
    else:
        result["verdict"] = "pass"
    result["cycles"] = 0 if runner is None else runner.cycles
    if output_path is not None:
        path = Path(output_path)
        if path.suffix.lower() != ".json":
            path = path / "calibration.json"
        result["path"] = str(write_json(path, result))
    return result


def format_calibration(result: dict) -> str:
    """Compact human-readable summary of a calibration result."""
    lines = [f"calibration verdict: {result.get('verdict', '?').upper()}"]
    for check in result.get("checks", []):
        lines.append(f"  [{check['verdict'].upper():4s}] {check['check']:13s} {check['message']}")
    if result.get("path"):
        lines.append(f"  report: {result['path']}")
    return "\n".join(lines)


__all__ = [
    "CALIBRATION_SCHEMA_VERSION",
    "CalibrationAbort",
    "CalibrationConfig",
    "CalibrationThresholds",
    "PROCEDURES",
    "check_gravity_model",
    "check_joint_mapping",
    "check_joint_signs",
    "estimate_home_offset",
    "format_calibration",
    "run_calibration",
]
