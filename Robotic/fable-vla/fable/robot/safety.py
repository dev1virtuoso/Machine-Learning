"""Safety envelope, watchdog and latched emergency stop for the FABLE robot layer.

This module is the only place where a *desired* :class:`RobotCommand` is turned
into an *allowed* one.  Everything downstream (mock twin, OpenArm backend) also
clamps defensively, but the supervisor is the contract: a backend must never see a
command outside the envelope declared in :class:`~fable.deploy.config.SafetyConfig`.

Frames and units
----------------
* Joint positions ``q``: radians, ordered like ``RobotCapabilities.joint_names``.
* Cartesian quantities: metres in the **world/base frame** (+X forward, +Y left,
  +Z up, ROS REP-103); rotations are ``3x3`` world-from-tool matrices.
* Time: monotonic nanoseconds.  ``now_ns`` is injected (or read from the
  supervisor's clock) so watchdog behaviour is testable without sleeping.
* Speeds are converted to a per-tick step with the nominal servo period
  ``1 / capabilities.update_rate_hz`` (100 Hz on OpenArm).  Using the nominal
  period (rather than the measured inter-arrival time) is the conservative
  choice: a late tick may not buy the arm a larger jump.
* The Cartesian envelope applies to *Cartesian commands* (``EEF_POSE`` /
  ``EEF_DELTA``).  Joint-space commands are bounded by the joint limits, the
  per-tick joint step and the joint-velocity scale; the shipped
  ``configs/robots/*.yaml`` envelope is a policy-command envelope and does not
  contain every joint-space-reachable tool pose (e.g. the nominal posture is
  below ``workspace.min[2]``), so rejecting joint commands on it would freeze the
  arm.  See ``docs/dev/notes-robot.md``.

Checks, in order (each a projection, never a silent pass)
---------------------------------------------------------
1. latched e-stop                    -> hold (``velocity_scale = 0``)
2. state age (Watchdog)              -> hold
3. NaN / shape validation            -> hold
4. joint limits (+ ``joint_margin_rad``)          -> per-joint clamp
5. Cartesian workspace AABB (+ ``table_z``)       -> target clamp
6. per-tick step (``max_joint_step`` / ``max_eef_step``) -> delta clamp
7. speed (``max_joint_velocity_scale`` / ``max_eef_speed``) -> delta clamp
8. gripper range + rate (``max_gripper_rate``)    -> value clamp

Every call returns ``(command, SafetyEvent)``.  ``SafetyEvent.clamped`` is True
whenever the desired command was modified; ``severity`` is ``"info"`` for a clean
pass, ``"warn"`` for a projected clamp and ``"violation"`` for a refusal
(NaN, stale state, e-stop, internal exception).

Fail-closed behaviour
---------------------
* Any exception inside :meth:`SafetySupervisor.step` returns a *hold* command
  built from the last valid state, records a ``violation`` event, and marks health
  ``DEGRADED`` (1--2 consecutive failures) or ``FAULT`` (>= 3).
* A latched e-stop keeps returning hold commands until :meth:`reset` is called
  explicitly.  Nothing in this module resumes motion on its own.
* No exception escapes :meth:`step` except ``TypeError`` for a non-``RobotState``
  state, because that is a programming error, not a runtime condition.

Verification status: unit-tested against simulated states and the mock twin only;
none of this has been exercised on a physical OpenArm.  Hardware acceptance is
``scripts/openarm_smoke.py --execute``.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..deploy.api import ControlMode, Health, RobotCapabilities, RobotCommand, RobotState
from ..deploy.config import SafetyConfig
from ..utils import get_logger
from .kinematics import ArmKinematics

__all__ = ["SEVERITY_ORDER", "SafetyEvent", "SafetyEventLog", "Watchdog", "SafetySupervisor", "severity_at_least"]

log = get_logger("fable.robot.safety")

SEVERITY_ORDER: Dict[str, int] = {"info": 0, "warn": 1, "violation": 2}
#: Nominal age at which the watchdog asks for a hold / a stop, as a multiple of
#: ``SafetyConfig.state_freshness_ms``.
_STOP_FACTOR = 3.0


def severity_at_least(severity: str, threshold: str) -> bool:
    """True when ``severity`` is at least as severe as ``threshold``."""
    return SEVERITY_ORDER.get(severity, 0) >= SEVERITY_ORDER.get(threshold, 0)


def _worst(severities: Sequence[str]) -> str:
    if not severities:
        return "info"
    return max(severities, key=lambda s: SEVERITY_ORDER.get(s, 0))


# --------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyEvent:
    """One supervisor decision, one per control tick."""

    tick: int
    timestamp_ns: int
    clamped: bool
    reason: str
    severity: str = "info"
    reasons: Tuple[str, ...] = ()
    details: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "details", dict(self.details))
        if self.severity not in SEVERITY_ORDER:
            raise ValueError(f"unknown severity {self.severity!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tick": int(self.tick),
            "timestamp_ns": int(self.timestamp_ns),
            "clamped": bool(self.clamped),
            "reason": self.reason,
            "severity": self.severity,
            "reasons": list(self.reasons),
            "details": {k: float(v) for k, v in self.details.items() if math.isfinite(float(v))},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)


class SafetyEventLog:
    """Bounded ring buffer of :class:`SafetyEvent` objects (no memory growth)."""

    def __init__(self, capacity: int = 1024) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._events: Deque[SafetyEvent] = deque(maxlen=self.capacity)
        self.total = 0

    def append(self, event: SafetyEvent) -> SafetyEvent:
        if not isinstance(event, SafetyEvent):
            raise TypeError("SafetyEventLog only stores SafetyEvent objects")
        self._events.append(event)
        self.total += 1
        return event

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(tuple(self._events))

    def events(self) -> Tuple[SafetyEvent, ...]:
        return tuple(self._events)

    def tail(self, n: int = 10) -> Tuple[SafetyEvent, ...]:
        if n <= 0:
            return ()
        return tuple(list(self._events)[-n:])

    def to_jsonl(self, path: Optional[str] = None) -> str:
        """Render the buffer as JSON Lines, optionally writing it to ``path``."""
        text = "".join(event.to_json() + "\n" for event in self._events)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    def clear(self) -> None:
        self._events.clear()


# --------------------------------------------------------------------------------------
# Watchdog
# --------------------------------------------------------------------------------------
class Watchdog:
    """State-freshness monitor with a monotonic, injectable clock.

    ``status(now_ns)`` is:

    * ``"ok"``    -- a state arrived within ``state_freshness_ms`` (hold threshold),
    * ``"hold"``  -- no fresh state; the supervisor should command a hold,
    * ``"stop"``  -- no fresh state for >= ``_STOP_FACTOR`` x the freshness window;
      the caller should latch the e-stop.

    ``status`` before the first :meth:`feed` is ``"stop"`` (fail-closed: never
    assume a fresh state that was never observed).
    """

    def __init__(
        self,
        cfg: SafetyConfig,
        clock: Optional[Callable[[], int]] = None,
        *,
        hold_ms: Optional[float] = None,
        stop_ms: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self._clock = clock or time.monotonic_ns
        freshness = float(getattr(cfg, "state_freshness_ms", 300.0))
        self.hold_ms = float(hold_ms) if hold_ms is not None else freshness
        self.stop_ms = float(stop_ms) if stop_ms is not None else max(_STOP_FACTOR * freshness, freshness + 1.0)
        if self.hold_ms <= 0.0:
            raise ValueError("hold_ms must be positive")
        if self.stop_ms < self.hold_ms:
            raise ValueError("stop_ms must be >= hold_ms")
        self._last_ns: Optional[int] = None
        self._last_status = "stop"

    # -- feeding -----------------------------------------------------------------------
    def feed(self, state_ns: int) -> None:
        """Record the timestamp of a freshly received state."""
        ns = int(state_ns)
        if ns < 0:
            raise ValueError("state timestamp must be non-negative")
        # timestamps are monotonic; ignore a measurement that went backwards
        if self._last_ns is None or ns >= self._last_ns:
            self._last_ns = ns

    def reset(self) -> None:
        self._last_ns = None
        self._last_status = "stop"

    # -- queries -----------------------------------------------------------------------
    @property
    def last_state_ns(self) -> Optional[int]:
        return self._last_ns

    def age_ms(self, now_ns: Optional[int] = None) -> float:
        now = int(self._clock() if now_ns is None else now_ns)
        if self._last_ns is None:
            return float("inf")
        return max(0.0, (now - self._last_ns) / 1e6)

    def status(self, now_ns: Optional[int] = None) -> str:
        now = int(self._clock() if now_ns is None else now_ns)
        age = self.age_ms(now)
        if age > self.stop_ms:
            self._last_status = "stop"
        elif age > self.hold_ms:
            self._last_status = "hold"
        else:
            self._last_status = "ok"
        return self._last_status

    @property
    def lasted_status(self) -> str:
        """Last status returned by :meth:`status` (for telemetry)."""
        return self._last_status


# --------------------------------------------------------------------------------------
# Supervisor
# --------------------------------------------------------------------------------------
class SafetySupervisor:
    """Project every desired command into the declared safe set.

    Parameters
    ----------
    safety_cfg:
        Declared envelope (see :class:`~fable.deploy.config.SafetyConfig`).
    capabilities:
        Static limits of the robot whose commands this supervisor guards.
    kinematics:
        Optional :class:`~fable.robot.kinematics.ArmKinematics`.  When given it is
        used for a *diagnostic* FK-vs-state consistency check (a mismatch between
        ``state.eef_position`` and ``FK(state.joints)`` usually means the URDF /
        TF in use differs from the model); it never clamps.
    clock:
        Injectable monotonic clock in nanoseconds.
    event_log:
        Optional pre-built :class:`SafetyEventLog` (e.g. to share one across
        supervisors); a fresh one is created otherwise.

    Notes
    -----
    ``safety_cfg.enabled = False`` is a bench-only switch: it skips every check
    except the latched e-stop (which is always honoured).  It is not a tuning
    knob for deployment.
    """

    def __init__(
        self,
        safety_cfg: SafetyConfig,
        capabilities: RobotCapabilities,
        kinematics: Optional[ArmKinematics] = None,
        *,
        clock: Optional[Callable[[], int]] = None,
        event_log: Optional[SafetyEventLog] = None,
        log_capacity: int = 1024,
    ) -> None:
        self.safety_cfg = safety_cfg
        self.capabilities = capabilities
        self.kinematics = kinematics
        self._clock = clock or time.monotonic_ns
        self._log = event_log if event_log is not None else SafetyEventLog(log_capacity)
        self.watchdog = Watchdog(safety_cfg, clock=self._clock)

        self._tick = 0
        self._estop_latched = False
        self._estop_reason = ""
        self._consecutive_failures = 0
        self._last_state: Optional[RobotState] = None
        self._last_command: Optional[RobotCommand] = None
        self._last_watchdog_status = "stop"
        self.counters: Dict[str, int] = {
            "steps": 0,
            "clamped": 0,
            "violations": 0,
            "estop": 0,
            "stale_hold": 0,
            "nan_rejected": 0,
            "joint_limit": 0,
            "workspace": 0,
            "joint_step": 0,
            "eef_step": 0,
            "joint_velocity": 0,
            "eef_speed": 0,
            "gripper": 0,
            "exceptions": 0,
            "inconsistent_state": 0,
        }
        self._period_s = 1.0 / max(float(capabilities.update_rate_hz), 1e-6)
        self._lower = np.asarray(capabilities.joint_lower, dtype=np.float64).copy()
        self._upper = np.asarray(capabilities.joint_upper, dtype=np.float64).copy()
        self._vel = np.asarray(capabilities.joint_velocity_limit, dtype=np.float64).copy()
        self._dof = int(capabilities.dof)
        cfg = safety_cfg
        self._workspace_lo = np.array(
            [cfg.workspace_min[0], cfg.workspace_min[1], max(cfg.workspace_min[2], cfg.table_z)],
            dtype=np.float64,
        )
        self._workspace_hi = np.asarray(cfg.workspace_max, dtype=np.float64).copy()
        self._margin = float(getattr(cfg, "joint_margin_rad", 0.0))
        if self._margin < 0.0:
            raise ValueError("joint_margin_rad must be non-negative")
        if np.any(self._upper - self._lower <= 2.0 * self._margin):
            raise ValueError("joint_margin_rad leaves no usable range for some joint")
        self.event_log = self._log

    # -- properties --------------------------------------------------------------------
    @property
    def tick(self) -> int:
        return self._tick

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def health(self) -> Health:
        if self._estop_latched:
            return Health.ESTOP
        if self._consecutive_failures >= 3:
            return Health.FAULT
        if self._consecutive_failures > 0:
            return Health.DEGRADED
        if self._last_watchdog_status == "stop":
            return Health.SAFE_HOLD
        if self._last_watchdog_status == "hold":
            return Health.DEGRADED
        return Health.OK

    @property
    def period_s(self) -> float:
        return self._period_s

    # -- e-stop ------------------------------------------------------------------------
    def estop(self, reason: str = "") -> None:
        """Latch the emergency stop; :meth:`step` keeps returning holds until reset."""
        self._estop_latched = True
        self._estop_reason = str(reason or "operator")
        self.counters["estop"] += 1
        event = SafetyEvent(
            tick=self._tick,
            timestamp_ns=int(self._clock()),
            clamped=True,
            reason=f"estop_latched:{self._estop_reason}",
            severity="violation",
            reasons=("estop_latched",),
            details={"estop_reason": 1.0},
        )
        self._log.append(event)
        log.error("SAFETY E-STOP latched: %s", self._estop_reason)

    def reset(self) -> None:
        """Clear the latched e-stop (explicit operator action) and fault counters.

        Counters and the event log are kept for audit; only the latch and the
        consecutive-failure counter are cleared.
        """
        was_latched = self._estop_latched
        self._estop_latched = False
        self._estop_reason = ""
        self._consecutive_failures = 0
        self.watchdog.reset()
        self._last_watchdog_status = "stop"
        if was_latched:
            log.warning("SAFETY E-STOP reset by operator")

    # -- main entry point --------------------------------------------------------------
    def step(
        self,
        state: RobotState,
        desired: RobotCommand,
        now_ns: Optional[int] = None,
    ) -> Tuple[RobotCommand, SafetyEvent]:
        """Project ``desired`` into the safe set and return ``(command, event)``.

        Never raises for runtime conditions: internal errors produce a hold
        command plus a ``violation`` event and degrade health.
        """
        if not isinstance(state, RobotState):
            raise TypeError(f"state must be a RobotState, got {type(state).__name__}")
        now = int(self._clock() if now_ns is None else now_ns)
        self._tick += 1
        self.counters["steps"] += 1
        try:
            command, event = self._step_inner(state, desired, now)
            self._consecutive_failures = 0
        except Exception as exc:  # pragma: no cover - defensive, exercised by a test
            self._consecutive_failures += 1
            self.counters["exceptions"] += 1
            log.exception("safety supervisor failed closed: %s", exc)
            event = SafetyEvent(
                tick=self._tick,
                timestamp_ns=now,
                clamped=True,
                reason=f"exception:{type(exc).__name__}:{exc}",
                severity="violation",
                reasons=("exception",),
            )
            command = self._hold_command(now, reason="fail_closed", state=self._safe_state())
            self._log.append(event)
            self._last_command = command
            return command, event
        self._log.append(event)
        if event.clamped:
            self.counters["clamped"] += 1
        if event.severity == "violation":
            self.counters["violations"] += 1
        if event.severity != "info" or command is not desired:
            self._last_command = command
        else:
            self._last_command = command
        return command, event

    # -- internals ---------------------------------------------------------------------
    def _step_inner(self, state: RobotState, desired: RobotCommand, now: int) -> Tuple[RobotCommand, SafetyEvent]:
        reasons: List[str] = []
        severities: List[str] = []
        clamp_flags: List[bool] = []
        details: Dict[str, float] = {}

        def flag(reason: str, severity: str, clamp: bool = True, **extra: float) -> None:
            reasons.append(reason)
            severities.append(severity)
            clamp_flags.append(bool(clamp))
            for key, value in extra.items():
                details[key] = float(value)

        # -- 1. latched e-stop (also when the envelope is disabled) --------------------
        self.watchdog.feed(state.timestamp_ns)
        status = self.watchdog.status(now)
        self._last_watchdog_status = status
        if self._estop_latched:
            self.counters["estop"] += 0  # counter is bumped by estop(); keep step idempotent
            return self._finish(
                self._hold_command(now, reason="estop_latched", state=state),
                now,
                ["estop_latched"],
                ["violation"],
                {"estop_latched": 1.0},
                clamped=True,
            )

        if not bool(getattr(self.safety_cfg, "enabled", True)):
            return self._finish(desired, now, [], [], {}, clamped=False)

        # -- 2. state freshness ---------------------------------------------------------
        age_ms = self.watchdog.age_ms(now)
        details["state_age_ms"] = age_ms if math.isfinite(age_ms) else 1e12
        if status != "ok":
            self.counters["stale_hold"] += 1
            return self._finish(
                self._hold_command(now, reason="stale_state", state=state),
                now,
                [f"stale_state:{status}"],
                ["violation" if status == "stop" else "warn"],
                details,
                clamped=True,
            )

        # -- 3. NaN / shape validation --------------------------------------------------
        invalid = self._validate_state(state)
        if invalid:
            self.counters["nan_rejected"] += 1
            return self._finish(
                self._hold_command(now, reason=f"invalid_state:{invalid}", state=self._safe_state() or state),
                now,
                [f"invalid_state:{invalid}"],
                ["violation"],
                details,
                clamped=True,
            )
        self._last_state = state

        if self.kinematics is not None:
            self._check_kinematic_consistency(state, flag)

        mode = desired.mode
        if mode not in (ControlMode.JOINT_POSITION, ControlMode.EEF_POSE, ControlMode.EEF_DELTA, ControlMode.VELOCITY):
            return self._finish(
                self._hold_command(now, reason="unknown_mode", state=state),
                now,
                [f"unknown_mode:{mode}"],
                ["violation"],
                details,
                clamped=True,
            )

        # -- 4..8 projections -----------------------------------------------------------
        if mode in (ControlMode.JOINT_POSITION, ControlMode.VELOCITY):
            projected = self._project_joint_command(state, desired, now, flag)
        else:
            projected = self._project_cartesian_command(state, desired, now, flag)

        # -- gripper (all modes) --------------------------------------------------------
        projected = self._project_gripper(state, projected, now, flag)

        if not reasons:
            return self._finish(projected, now, [], [], details, clamped=False)
        severity = _worst(severities)
        log.debug("safety clamp tick=%d reasons=%s", self._tick, reasons)
        return self._finish(projected, now, reasons, severities, details, clamped=any(clamp_flags))

    # -- joint-space checks ------------------------------------------------------------
    def _project_joint_command(
        self,
        state: RobotState,
        desired: RobotCommand,
        now: int,
        flag: Callable[..., None],
    ) -> RobotCommand:
        cfg = self.safety_cfg
        q_state = np.asarray(state.joints, dtype=np.float64)

        if desired.mode == ControlMode.VELOCITY:
            velocities = self._as_vector(desired.velocities, self._dof, "velocities")
            if velocities is None:
                flag("invalid_command:velocities", "violation")
                return self._hold_command(now, reason="invalid_command", state=state)
            limit = self._vel * float(cfg.max_joint_velocity_scale)
            clipped = np.clip(velocities, -limit, limit)
            if np.any(clipped != velocities):
                flag("joint_velocity", "warn")
            return replace(desired, timestamp_ns=now, velocities=clipped)

        joints = self._as_vector(desired.joints, self._dof, "joints")
        if joints is None:
            self.counters["nan_rejected"] += 1
            flag("invalid_command:joints", "violation")
            return self._hold_command(now, reason="invalid_command", state=state)

        lower = self._lower + self._margin
        upper = self._upper - self._margin
        limited = np.clip(joints, lower, upper)
        if np.any(limited != joints):
            self.counters["joint_limit"] += 1
            flag("joint_limit", "warn", joint_limit_excess=float(np.max(np.abs(joints - limited))))

        delta = limited - q_state
        # per-tick joint step
        step = float(cfg.max_joint_step)
        step_clipped = np.clip(delta, -step, step)
        if np.any(step_clipped != delta):
            self.counters["joint_step"] += 1
            flag("joint_step", "warn", joint_step_excess=float(np.max(np.abs(delta - step_clipped))))
        delta = step_clipped
        # joint velocity scale
        vlimit = self._vel * float(cfg.max_joint_velocity_scale) * self._period_s
        vel_clipped = np.clip(delta, -vlimit, vlimit)
        if np.any(vel_clipped != delta):
            self.counters["joint_velocity"] += 1
            flag("joint_velocity", "warn")
        delta = vel_clipped

        target = q_state + delta
        commanded_scale = float(np.clip(getattr(desired, "velocity_scale", 1.0), 0.0, 1.0))
        if commanded_scale <= 0.0:
            target = q_state.copy()
            flag("zero_velocity_scale", "info")
        return replace(
            desired,
            timestamp_ns=now,
            mode=ControlMode.JOINT_POSITION,
            joints=target,
            velocities=np.zeros(self._dof, dtype=np.float64),
            velocity_scale=commanded_scale,
        )

    # -- Cartesian checks --------------------------------------------------------------
    def _project_cartesian_command(
        self,
        state: RobotState,
        desired: RobotCommand,
        now: int,
        flag: Callable[..., None],
    ) -> RobotCommand:
        cfg = self.safety_cfg
        current = np.asarray(state.eef_position, dtype=np.float64)
        scale = float(np.clip(getattr(desired, "velocity_scale", 1.0), 0.0, 1.0))

        if desired.mode == ControlMode.EEF_DELTA:
            delta = self._as_vector(desired.eef_delta, 3, "eef_delta")
            if delta is None:
                self.counters["nan_rejected"] += 1
                flag("invalid_command:eef_delta", "violation")
                return self._hold_command(now, reason="invalid_command", state=state)
            target = current + delta
        else:  # EEF_POSE
            target = self._as_vector(desired.eef_position, 3, "eef_position")
            if target is None:
                self.counters["nan_rejected"] += 1
                flag("invalid_command:eef_position", "violation")
                return self._hold_command(now, reason="invalid_command", state=state)
            rot = np.asarray(desired.eef_rotation, dtype=np.float64) if desired.eef_rotation is not None else None
            if rot is None or rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
                self.counters["nan_rejected"] += 1
                flag("invalid_command:eef_rotation", "violation")
                return self._hold_command(now, reason="invalid_command", state=state)
            if abs(float(np.linalg.det(rot))) < 0.5 or not np.allclose(rot @ rot.T, np.eye(3), atol=0.15):
                flag("invalid_rotation", "violation")
                return self._hold_command(now, reason="invalid_rotation", state=state)

        if scale <= 0.0:
            target = current.copy()
            flag("zero_velocity_scale", "info")

        # 5. workspace AABB (+ table plane)
        if bool(getattr(cfg, "require_eef_inside_workspace", True)):
            clamped = np.clip(target, self._workspace_lo, self._workspace_hi)
            if np.any(clamped != target):
                self.counters["workspace"] += 1
                flag("workspace", "warn", workspace_excess=float(np.max(np.abs(target - clamped))))
            target = clamped

        # 6. per-tick Cartesian step
        delta = target - current
        step = float(cfg.max_eef_step)
        norm = float(np.linalg.norm(delta))
        if norm > step:
            delta = delta * (step / norm)
            self.counters["eef_step"] += 1
            flag("eef_step", "warn", eef_step_excess=norm - step)
        # 7. Cartesian speed (max_eef_speed * nominal period)
        speed_step = float(cfg.max_eef_speed) * self._period_s
        norm = float(np.linalg.norm(delta))
        if norm > speed_step:
            delta = delta * (speed_step / norm)
            self.counters["eef_speed"] += 1
            flag("eef_speed", "warn", eef_speed_excess=norm - speed_step)
        target = current + delta

        if desired.mode == ControlMode.EEF_DELTA:
            return replace(desired, timestamp_ns=now, eef_delta=delta, velocity_scale=scale)
        return replace(desired, timestamp_ns=now, eef_position=target, velocity_scale=scale)

    # -- gripper ----------------------------------------------------------------------
    def _project_gripper(
        self,
        state: RobotState,
        desired: RobotCommand,
        now: int,
        flag: Callable[..., None],
    ) -> RobotCommand:
        cfg = self.safety_cfg
        current = float(np.clip(state.gripper, 0.0, 1.0))
        raw = desired.gripper
        if raw is None:
            return replace(desired, gripper=current)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            flag("invalid_command:gripper", "violation")
            return replace(desired, gripper=current)
        if not math.isfinite(value):
            self.counters["nan_rejected"] += 1
            flag("invalid_command:gripper", "violation")
            return replace(desired, gripper=current)
        in_range = float(np.clip(value, 0.0, 1.0))
        if in_range != value:
            self.counters["gripper"] += 1
            flag("gripper_range", "warn")
        rate_step = float(cfg.max_gripper_rate) * self._period_s
        projected = float(np.clip(in_range, current - rate_step, current + rate_step))
        if projected != in_range:
            self.counters["gripper"] += 1
            flag("gripper_rate", "warn")
        if not bool(getattr(cfg, "allow_gripper_while_moving", True)):
            moving = False
            if desired.mode == ControlMode.JOINT_POSITION and desired.joints is not None:
                moving = bool(np.max(np.abs(np.asarray(desired.joints) - state.joints)) > 1e-6)
            elif desired.mode == ControlMode.EEF_DELTA and desired.eef_delta is not None:
                moving = bool(np.linalg.norm(np.asarray(desired.eef_delta)) > 1e-9)
            if moving:
                self.counters["gripper"] += 1
                flag("gripper_while_moving", "warn")
                projected = current
        return replace(desired, gripper=projected)

    # -- validation helpers ------------------------------------------------------------
    def _validate_state(self, state: RobotState) -> str:
        """Return an empty string when the state is usable, else a short reason."""
        joints = np.asarray(state.joints, dtype=np.float64)
        if joints.shape != (self._dof,):
            return f"joints_shape:{joints.shape}"
        if not np.all(np.isfinite(joints)):
            return "joints_nonfinite"
        vel = np.asarray(state.joint_velocity, dtype=np.float64)
        if vel.shape != (self._dof,) or not np.all(np.isfinite(vel)):
            return "joint_velocity_invalid"
        eef = np.asarray(state.eef_position, dtype=np.float64)
        if eef.shape != (3,) or not np.all(np.isfinite(eef)):
            return "eef_position_invalid"
        rot = np.asarray(state.eef_rotation, dtype=np.float64)
        if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
            return "eef_rotation_invalid"
        if not math.isfinite(float(state.timestamp_ns)):
            return "timestamp_invalid"
        return ""

    def _check_kinematic_consistency(self, state: RobotState, flag: Callable[..., None]) -> None:
        assert self.kinematics is not None
        try:
            pos, _ = self.kinematics.forward(state.joints)
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("kinematic consistency check skipped: %s", exc)
            return
        error = float(np.linalg.norm(pos - np.asarray(state.eef_position, dtype=np.float64)))
        if error > 1e-3:
            self.counters["inconsistent_state"] += 1
            flag("kinematic_inconsistency", "warn", clamp=False, fk_state_error_m=error)

    def _as_vector(self, value: Any, size: int, what: str) -> Optional[np.ndarray]:
        if value is None:
            return None
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if arr.size != size or not np.all(np.isfinite(arr)):
            return None
        return arr

    def _safe_state(self) -> Optional[RobotState]:
        return self._last_state

    # -- hold / bookkeeping ------------------------------------------------------------
    def _hold_command(self, now: int, *, reason: str, state: Optional[RobotState]) -> RobotCommand:
        """A fail-closed hold: current joints, zero speed scale, no gripper motion."""
        q = None
        gripper = 0.0
        if state is not None:
            try:
                candidate = np.asarray(state.joints, dtype=np.float64).reshape(-1)
                if candidate.size == self._dof and np.all(np.isfinite(candidate)):
                    q = np.clip(candidate, self._lower, self._upper)
                    gripper = float(np.clip(state.gripper, 0.0, 1.0))
            except (TypeError, ValueError):  # pragma: no cover - defensive
                q = None
        if q is None:
            q = np.clip(np.zeros(self._dof, dtype=np.float64), self._lower, self._upper)
        return RobotCommand(
            timestamp_ns=int(now),
            mode=ControlMode.JOINT_POSITION,
            joints=q.copy(),
            velocities=np.zeros(self._dof, dtype=np.float64),
            gripper=gripper,
            velocity_scale=0.0,
            source=f"hold:{reason}",
        )

    def _finish(
        self,
        command: RobotCommand,
        now: int,
        reasons: Sequence[str],
        severities: Sequence[str],
        details: Mapping[str, float],
        *,
        clamped: bool,
    ) -> Tuple[RobotCommand, SafetyEvent]:
        severity = _worst(list(severities)) if reasons else "info"
        event = SafetyEvent(
            tick=self._tick,
            timestamp_ns=int(now),
            clamped=bool(clamped),
            reason="|".join(reasons),
            severity=severity,
            reasons=tuple(reasons),
            details=dict(details),
        )
        return command, event

    # -- telemetry ---------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """JSON-safe summary for the telemetry writer."""
        return {
            "tick": int(self._tick),
            "health": self.health.value,
            "estop_latched": bool(self._estop_latched),
            "estop_reason": self._estop_reason,
            "watchdog_status": self._last_watchdog_status,
            "counters": {k: int(v) for k, v in self.counters.items()},
            "last_command_source": "" if self._last_command is None else self._last_command.source,
            "event_log_len": len(self._log),
            "event_log_total": int(self._log.total),
        }

    def to_jsonl(self, path: Optional[str] = None) -> str:
        """Serialise the retained events (delegates to :class:`SafetyEventLog`)."""
        return self._log.to_jsonl(path)
