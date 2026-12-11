"""Preflight checks for an OpenArm deployment ("deploy doctor").

``deploy doctor`` answers the question an operator should ask *before* enabling
the drives: is the configuration sane, is the checkpoint the right one for this
arm, are the gains finite, does the backend connect, and does a gravity model
exist for the mode we are about to command?

Checks are classified PASS / WARN / FAIL.  Any FAIL means "do not run": the CLI
exits non-zero.  WARN is a known, documented caveat (for example a missing
device-side gravity model, or a torque-mode gain with little discrete-time
stability margin) that the operator should read but that does not block a
supervised dry run.  ``--dry-run`` performs the config/file checks and skips all
network/hardware I/O.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..hardware.base import RobotBackend
from ..hardware.types import CommandMode
from ..openarm.dynamics import effective_inertia, gravity_torque
from ..openarm.spec import ArmSpec
from .checkpoint import AdapterCheckpoint, check_compatibility
from .config import ConfigError, DeployConfig
from .policy import HoldReference, LinearAdapterPolicy

PASS = "pass"
WARN = "warn"
FAIL = "fail"


@dataclass
class Check:
    """One preflight check result."""

    name: str
    status: str
    detail: str

    def to_dict(self) -> dict:
        return {"check": self.name, "status": self.status, "detail": self.detail}


@dataclass
class DoctorReport:
    """The complete set of preflight results."""

    checks: list[Check] = field(default_factory=list)
    backend: str = ""
    command_mode: str = ""
    dry_run: bool = False

    @property
    def has_fail(self) -> bool:
        return any(check.status == FAIL for check in self.checks)

    @property
    def has_warn(self) -> bool:
        return any(check.status == WARN for check in self.checks)

    @property
    def ok(self) -> bool:
        return not self.has_fail

    @property
    def exit_code(self) -> int:
        return 1 if self.has_fail else 0

    def counts(self) -> dict[str, int]:
        counts = {PASS: 0, WARN: 0, FAIL: 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        return counts

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "exit_code": self.exit_code,
            "dry_run": self.dry_run,
            "backend": self.backend,
            "command_mode": self.command_mode,
            "counts": self.counts(),
            "checks": [check.to_dict() for check in self.checks],
        }

    def format(self) -> str:
        counts = self.counts()
        lines = [
            f"deploy doctor: {'PASS' if self.ok else 'FAIL'}"
            f"  ({counts[PASS]} pass, {counts[WARN]} warn, {counts[FAIL]} fail)"
            + ("  [dry run]" if self.dry_run else ""),
        ]
        for check in self.checks:
            lines.append(f"  [{check.status.upper():4s}] {check.name:16s} {check.detail}")
        return "\n".join(lines)


def _add(report: DoctorReport, name: str, status: str, detail: str) -> None:
    report.checks.append(Check(name=name, status=status, detail=detail))


def _check_config(config: DeployConfig, spec: ArmSpec, report: DoctorReport) -> None:
    problems = config.check(spec)
    if problems:
        _add(report, "configuration", FAIL, " | ".join(problems))
        return
    runtime = config.runtime
    log_dir = Path(runtime.log_dir).expanduser()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        writable = os.access(log_dir, os.W_OK)
    except OSError as exc:
        _add(report, "configuration", FAIL, f"log directory {log_dir} is not usable: {exc}")
        return
    if not writable:
        _add(report, "configuration", FAIL, f"log directory {log_dir} is not writable")
        return
    _add(
        report,
        "configuration",
        PASS,
        f"{runtime.rate_hz:g} Hz, {runtime.duration_s:g} s, settle {runtime.settle_s:g} s, "
        f"mode {runtime.command_mode}, log dir {log_dir}",
    )


def _check_robot(spec: ArmSpec, report: DoctorReport) -> None:
    names = list(spec.joint_names)
    expected = [f"openarm_{spec.side}_joint{i}" for i in range(1, 8)]
    if names != expected:
        _add(
            report,
            "robot_spec",
            WARN,
            f"joint names do not follow the vendor pattern: {names} (expected {expected})",
        )
    else:
        _add(
            report,
            "robot_spec",
            PASS,
            f"{spec.key}: 7 joints, {spec.mass_total:.2f} kg, "
            f"torque limits {np.round(spec.torque_limits, 1).tolist()} N m",
        )


def _check_joint_names(spec: ArmSpec, backend: RobotBackend | None, report: DoctorReport) -> None:
    if backend is None:
        _add(
            report,
            "joint_names",
            PASS,
            f"spec order: {list(spec.joint_names)}",
        )
        return
    names = getattr(backend, "joint_names", None)
    if names is None:
        _add(report, "joint_names", WARN, "backend does not expose joint names; cannot verify order")
        return
    if tuple(names) == tuple(spec.joint_names):
        _add(report, "joint_names", PASS, "backend joint order matches the arm specification")
    else:
        _add(
            report,
            "joint_names",
            FAIL,
            f"backend joint order {list(names)} does not match spec {list(spec.joint_names)}",
        )


def _check_gains(config: DeployConfig, spec: ArmSpec, report: DoctorReport) -> None:
    try:
        controller = config.controller.build(spec)
    except ConfigError as exc:
        _add(report, "controller_gains", FAIL, str(exc))
        return
    if not (np.all(np.isfinite(controller.kp)) and np.all(np.isfinite(controller.kd))):
        _add(report, "controller_gains", FAIL, "gains are not finite")
        return
    if np.any(controller.kp <= 0) or np.any(controller.kd < 0):
        _add(report, "controller_gains", FAIL, "kp must be positive and kd non-negative")
        return
    detail = (
        f"kp {np.round(controller.kp, 1).tolist()} kd {np.round(controller.kd, 2).tolist()}, "
        f"torque_scale {controller.torque_scale:g}, soft start {controller.soft_start_time:g} s"
    )
    mode = config.runtime.command_mode_enum()
    if mode is not CommandMode.TORQUE:
        _add(
            report,
            "controller_gains",
            PASS,
            detail + " (gains apply to the torque path; the vendor loop runs in position mode)",
        )
        return
    dt = config.runtime.control_dt
    inertia = np.asarray(effective_inertia(spec, spec.home_q), dtype=float) + np.asarray(
        spec.armature, dtype=float
    )
    p_ratio = float(np.max(controller.kp * dt**2 / inertia))
    d_ratio = float(np.max(controller.kd * dt / inertia))
    if p_ratio > 2.0 or d_ratio > 2.0:
        _add(
            report,
            "controller_gains",
            WARN,
            detail
            + f"; torque-mode discrete stability margin is tight at {1.0 / dt:g} Hz "
            f"(kp*dt^2/J up to {p_ratio:.2f}, kd*dt/J up to {d_ratio:.2f}; "
            "both should stay below ~2). The wrist inertia including armature is small; "
            "reduce kd or the rate if the wrist buzzes.",
        )
    else:
        _add(report, "controller_gains", PASS, detail + f" (discrete margins {p_ratio:.2f}/{d_ratio:.2f})")


def _check_checkpoint(config: DeployConfig, spec: ArmSpec, report: DoctorReport) -> None:
    path = config.checkpoint_path()
    if path is None:
        _add(
            report,
            "checkpoint",
            FAIL,
            "no checkpoint configured; set 'checkpoint:' or pass --checkpoint",
        )
        return
    if not path.exists():
        _add(
            report,
            "checkpoint",
            FAIL,
            f"{path} does not exist; transfer the adapter checkpoint to the controller "
            "or generate a synthetic one with 'deploy checkpoint'",
        )
        return
    try:
        checkpoint = AdapterCheckpoint.load(path)
    except (ValueError, OSError) as exc:
        _add(report, "checkpoint", FAIL, f"{path}: {exc}")
        return
    ok, message = check_compatibility(checkpoint, spec)
    if not ok:
        _add(report, "checkpoint", FAIL, message)
        return
    if checkpoint.feature.kind == "joint":
        expected_actions = spec.n_joints
    else:
        expected_actions = 3
    if checkpoint.n_actions != expected_actions:
        _add(
            report,
            "checkpoint",
            FAIL,
            f"checkpoint produces {checkpoint.n_actions} actions but a "
            f"{checkpoint.feature.kind!r} task on this arm needs {expected_actions}",
        )
        return
    try:
        policy = LinearAdapterPolicy(checkpoint, spec)
        policy.action(np.asarray(spec.home_q), HoldReference(spec, spec.home_q).at(0.0))
    except (ValueError, RuntimeError) as exc:
        _add(report, "checkpoint", FAIL, f"policy could not be constructed: {exc}")
        return
    from .config import file_digest

    _add(
        report,
        "checkpoint",
        PASS,
        f"{path.name} sha256 {file_digest(path)[:16]}..., {checkpoint.n_actions} actions, "
        f"rank {checkpoint.rank}, feature {checkpoint.feature.kind}, "
        f"joint order verified against {spec.key}",
    )


def _check_reference(config: DeployConfig, spec: ArmSpec, report: DoctorReport) -> None:
    try:
        reference = config.build_reference(spec)
        sample = reference.at(0.0)
    except (ConfigError, ValueError, OSError) as exc:
        _add(report, "reference", FAIL, str(exc))
        return
    duration = reference.duration()
    detail = f"type {config.reference.type}"
    if duration is not None:
        detail += f", duration {duration:.2f} s"
    if sample.q.shape != (spec.n_joints,):
        _add(report, "reference", FAIL, f"reference sample has shape {sample.q.shape}")
        return
    if not np.all(spec.within_limits(sample.q)):
        _add(report, "reference", FAIL, "reference start pose is outside the joint limits")
        return
    _add(report, "reference", PASS, detail + f", start q {np.round(sample.q, 3).tolist()}")


def _check_gravity(
    config: DeployConfig, spec: ArmSpec, backend: RobotBackend | None, report: DoctorReport
) -> None:
    home = np.asarray(spec.home_q, dtype=float)
    host = gravity_torque(spec, home)
    if not np.all(np.isfinite(host)):
        _add(report, "gravity_model", FAIL, "host gravity model returned non-finite values")
        return
    device: np.ndarray | None = None
    if backend is not None:
        try:
            candidate = backend.gravity_torque(home)
        except Exception as exc:  # pragma: no cover - backend-specific
            _add(report, "gravity_model", WARN, f"backend gravity model raised: {exc}")
            candidate = None
        if candidate is not None:
            device = np.asarray(candidate, dtype=float)
    compensation = bool(config.controller.gravity_compensation)
    if device is not None:
        difference = float(np.max(np.abs(device - host)))
        if difference > 0.01:
            _add(
                report,
                "gravity_model",
                WARN,
                f"device and host gravity models differ by {difference:.4f} N m at home; "
                "the model and the hardware description may not match",
            )
        else:
            _add(
                report,
                "gravity_model",
                PASS,
                f"device-side model available ({backend.name}); matches host model to "
                f"{difference:.2e} N m",
            )
    elif compensation:
        _add(
            report,
            "gravity_model",
            PASS,
            "no device-side gravity model; the runtime controller supplies the host "
            f"rigid-body feed-forward (|g(home)| max {np.max(np.abs(host)):.2f} N m)",
        )
    else:
        _add(
            report,
            "gravity_model",
            WARN,
            "no device-side gravity model and controller.gravity_compensation is disabled; "
            "in torque mode the arm will sag",
        )


def _check_backend_mode(backend: RobotBackend, mode: CommandMode, report: DoctorReport) -> None:
    if mode in backend.supported_modes:
        _add(
            report,
            "backend_mode",
            PASS,
            f"backend {backend.name} supports {[m.value for m in backend.supported_modes]}",
        )
    else:
        _add(
            report,
            "backend_mode",
            FAIL,
            f"backend {backend.name} supports {[m.value for m in backend.supported_modes]} "
            f"but runtime.command_mode is {mode.value}",
        )


def _connect(
    backend: RobotBackend, spec: ArmSpec, report: DoctorReport
) -> bool:
    """Connect and validate the first state; returns whether we are connected."""
    try:
        backend.connect()
    except Exception as exc:
        _add(report, "backend_connectivity", FAIL, f"{type(exc).__name__}: {exc}")
        return False
    try:
        state = backend.read()
    except Exception as exc:  # pragma: no cover - backend-specific
        _add(report, "backend_connectivity", FAIL, f"read failed: {type(exc).__name__}: {exc}")
        return True
    if state.n_joints != spec.n_joints:
        _add(
            report,
            "backend_connectivity",
            FAIL,
            f"state has {state.n_joints} joints, expected {spec.n_joints}",
        )
        return True
    if not state.valid:
        _add(report, "backend_connectivity", FAIL, "first state is invalid (driver not ready?)")
        return True
    if not np.all(np.isfinite(state.q)) or not np.all(np.isfinite(state.qd)):
        _add(report, "backend_connectivity", FAIL, "state contains NaN/Inf")
        return True
    outside = np.where(~spec.within_limits(state.q))[0]
    if outside.size:
        _add(
            report,
            "backend_connectivity",
            FAIL,
            f"measured joints outside limits: {[int(i) + 1 for i in outside]}; "
            "check the encoder signs/offsets before enabling",
        )
        return True
    status = backend.status
    _add(
        report,
        "backend_connectivity",
        PASS,
        f"connected to {backend.name} ({status.message}); q = {np.round(state.q, 3).tolist()}",
    )
    return True


def run_doctor(
    config: DeployConfig,
    *,
    spec: ArmSpec | None = None,
    dry_run: bool = False,
    backend: RobotBackend | None = None,
) -> DoctorReport:
    """Run every preflight check and return the report.

    ``backend`` lets a caller inject an already-built backend (used by tests and
    by ``deploy run --dry-run``); otherwise the backend is built from the
    configuration and only connected when ``dry_run`` is false.
    """
    report = DoctorReport(dry_run=bool(dry_run))
    try:
        spec = spec or config.build_spec()
    except Exception as exc:
        _add(report, "robot_spec", FAIL, f"could not load the arm specification: {exc}")
        return report

    _check_robot(spec, report)
    _check_config(config, spec, report)
    _check_gains(config, spec, report)
    _check_checkpoint(config, spec, report)
    _check_reference(config, spec, report)

    mode: CommandMode | None = None
    try:
        mode = config.runtime.command_mode_enum()
        report.command_mode = mode.value
    except ConfigError as exc:
        _add(report, "backend_mode", FAIL, str(exc))

    backend = backend
    if backend is None:
        try:
            backend = config.build_backend(spec)
        except Exception as exc:
            _add(report, "backend_mode", FAIL, f"could not build the backend: {exc}")
    if backend is not None:
        report.backend = backend.name
        if mode is not None:
            _check_backend_mode(backend, mode, report)
        _check_joint_names(spec, backend, report)
        connected = False
        if dry_run:
            _add(report, "backend_connectivity", WARN, "skipped (dry run)")
        else:
            connected = _connect(backend, spec, report)
        try:
            # Query the gravity model while the backend is live (MuJoCo's
            # mj_rne needs the model loaded; ros2 returns None by design).
            _check_gravity(config, spec, backend, report)
        finally:
            if connected:
                try:
                    backend.disconnect()
                except Exception:  # pragma: no cover - backend-specific
                    pass
    else:
        _check_joint_names(spec, None, report)
        _check_gravity(config, spec, None, report)
        _add(report, "backend_connectivity", FAIL, "no backend could be constructed")
    return report


__all__ = ["Check", "FAIL", "PASS", "WARN", "DoctorReport", "run_doctor"]
