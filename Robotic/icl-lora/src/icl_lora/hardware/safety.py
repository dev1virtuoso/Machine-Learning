"""Software safety supervisor.

Hardware safety is layered; this module is the *software* layer.  It sits
between the policy and the backend and enforces, on every cycle:

* freshness of the measured state (watchdog),
* joint position, velocity, and torque limits with a configurable margin,
* a command-jump guard, so a numerically broken policy cannot step the arm,
* a latched emergency stop with an explicit operator reset,
* an over-current trip based on measured motor effort.

It is deliberately dependency-free and exhaustively unit tested with the mock
backend: the runtime that runs on hardware is the same runtime that CI tests.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np

from ..openarm.dynamics import gravity_torque
from ..openarm.spec import ArmSpec
from .types import CommandMode, JointCommand, JointLimits, RobotState


class SafetyLevel(str, enum.Enum):
    """Severity of the most serious condition seen this cycle."""

    OK = "ok"
    CLIPPED = "clipped"
    WATCHDOG = "watchdog"
    OVERCURRENT = "overcurrent"
    ESTOP = "estop"
    INVALID_STATE = "invalid_state"


@dataclass(frozen=True)
class SafetyConfig:
    """Thresholds for the software safety layer.

    Attributes:
        watchdog_timeout: maximum age (s) of the measured state before the
            arm is held and the run is aborted.
        command_timeout: unused by the supervisor itself; the runtime uses it
            to abort when the policy produces no command.
        limit_margin: joint-limit margin in rad kept between the commanded
            position and the mechanical stop.
        max_command_velocity: absolute velocity cap for a velocity command
            (rad/s).  ``None`` uses the specification's limit times
            ``velocity_scale``.
        velocity_scale: fraction of the joint velocity limit the software
            allows the policy to command.
        max_command_delta: maximum position change per cycle (rad) for a
            position command.  Protects against discontinuous policies.
        torque_scale: fraction of the torque limit the runtime may command.
        overcurrent_ratio: measured |tau| / limit ratio that counts as an
            over-current event.
        overcurrent_cycles: consecutive cycles above ``overcurrent_ratio``
            before the supervisor trips.
        estop_on_overcurrent: latch an emergency stop when the over-current
            trip fires.
        hold_mode: mode used for the hold command.  ``None`` keeps the mode of
            the last command.
        grace_cycles: number of cycles after reset during which clipping is
            reported but does not abort the run.
    """

    watchdog_timeout: float = 0.25
    limit_margin: float = 0.05
    max_command_velocity: float | None = None
    velocity_scale: float = 0.5
    max_command_delta: float = 0.20
    torque_scale: float = 0.95
    overcurrent_ratio: float = 1.10
    overcurrent_cycles: int = 10
    estop_on_overcurrent: bool = True
    grace_cycles: int = 0

    def __post_init__(self) -> None:
        if self.watchdog_timeout <= 0:
            raise ValueError("watchdog_timeout must be positive")
        if not 0.0 < self.velocity_scale <= 1.0:
            raise ValueError("velocity_scale must be in (0, 1]")
        if not 0.0 < self.torque_scale <= 1.0:
            raise ValueError("torque_scale must be in (0, 1]")
        if self.max_command_delta <= 0:
            raise ValueError("max_command_delta must be positive")


@dataclass
class SafetyReport:
    """Result of one supervision cycle."""

    level: SafetyLevel
    command: JointCommand
    flags: tuple[str, ...] = ()
    state_age: float = 0.0
    clipped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    message: str = ""
    estop_latched: bool = False
    overcurrent_count: int = 0

    @property
    def ok(self) -> bool:
        return self.level in (SafetyLevel.OK, SafetyLevel.CLIPPED)


class SafetySupervisor:
    """Stateful safety filter around a backend."""

    def __init__(
        self,
        spec: ArmSpec,
        config: SafetyConfig | None = None,
        *,
        limits: JointLimits | None = None,
    ):
        self.spec = spec
        self.config = config or SafetyConfig()
        self.limits = limits or JointLimits.from_spec(spec)
        if self.limits.n_joints != spec.n_joints:
            raise ValueError("limits do not match the arm specification")
        self._estop_latched = False
        self._estop_reason = ""
        self._last_command: JointCommand | None = None
        self._overcurrent = 0
        self._cycles = 0
        self.velocity_cap = (
            np.full(spec.n_joints, float(self.config.max_command_velocity))
            if self.config.max_command_velocity is not None
            else self.limits.velocity * self.config.velocity_scale
        )
        self.torque_cap = self.limits.torque * self.config.torque_scale
        self.lower = self.limits.lower + self.config.limit_margin
        self.upper = self.limits.upper - self.config.limit_margin
        self.cycle_count = 0
        self.clip_count = 0
        self.watchdog_count = 0

    # ------------------------------------------------------------------
    # Emergency stop
    # ------------------------------------------------------------------

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def estop_reason(self) -> str:
        return self._estop_reason

    def trigger_estop(self, reason: str) -> None:
        """Latch the software emergency stop.  Idempotent."""
        self._estop_latched = True
        self._estop_reason = reason
        self._last_command = None

    def clear_estop(self, *, acknowledge: bool = False) -> None:
        """Clear a latched emergency stop.

        Requires an explicit ``acknowledge=True`` so an automatic recovery
        cannot silently re-enable a robot after an operator intervention.
        """
        if not acknowledge:
            raise PermissionError("clearing the emergency stop requires acknowledge=True")
        self._estop_latched = False
        self._estop_reason = ""
        self._overcurrent = 0

    # ------------------------------------------------------------------
    # Hold command
    # ------------------------------------------------------------------

    def hold_command(self, state: RobotState, mode: CommandMode | None = None) -> JointCommand:
        """A command that keeps the arm where it is.

        In velocity mode this is simply zero velocity.  In position mode it is
        the measured configuration.  In torque mode the only sane hold is the
        gravity feed-forward torque, otherwise the arm drops.
        """
        mode = mode or (self._last_command.mode if self._last_command else CommandMode.POSITION)
        q = np.asarray(state.q, dtype=float)
        if mode is CommandMode.VELOCITY:
            values = np.zeros_like(q)
            ff = None
        elif mode is CommandMode.TORQUE:
            values = np.zeros_like(q)
            ff = gravity_torque(self.spec, q)
        else:
            values = np.clip(q, self.lower, self.upper)
            ff = None
        return JointCommand(mode=mode, values=values, timestamp=state.timestamp, feedforward=ff, source="safety_hold")

    # ------------------------------------------------------------------
    # Supervision
    # ------------------------------------------------------------------

    def filter(
        self,
        state: RobotState,
        command: JointCommand | None,
        now: float,
    ) -> SafetyReport:
        """Validate, clamp, and if necessary replace one command.

        Args:
            state: latest measurement (may be stale or invalid).
            command: proposed command; ``None`` requests a hold.
            now: current monotonic time in the backend clock's units.
        """
        self.cycle_count += 1
        flags: list[str] = []
        age = state.age(now)
        clipped = np.zeros(self.spec.n_joints, dtype=bool)

        # 1. Latched emergency stop dominates everything.
        if self._estop_latched:
            return SafetyReport(
                level=SafetyLevel.ESTOP,
                command=self.hold_command(state, CommandMode.POSITION),
                flags=("estop",),
                state_age=age,
                message=self._estop_reason,
                estop_latched=True,
            )

        # 2. State validity and watchdog.
        if not state.valid:
            self.watchdog_count += 1
            return SafetyReport(
                level=SafetyLevel.INVALID_STATE,
                command=self.hold_command(state),
                flags=("invalid_state",),
                state_age=age,
                message="backend reported an invalid state",
            )
        if age > self.config.watchdog_timeout:
            self.watchdog_count += 1
            return SafetyReport(
                level=SafetyLevel.WATCHDOG,
                command=self.hold_command(state),
                flags=("watchdog",),
                state_age=age,
                message=f"state is {age * 1000:.1f} ms old (limit {self.config.watchdog_timeout * 1000:.1f} ms)",
            )

        # 3. Over-current trip from measured effort.
        if state.tau is not None and state.tau.size == self.spec.n_joints:
            ratio = np.abs(state.tau) / np.maximum(self.limits.torque, 1e-9)
            if float(np.max(ratio)) > self.config.overcurrent_ratio:
                self._overcurrent += 1
            else:
                self._overcurrent = 0
            if self._overcurrent >= self.config.overcurrent_cycles:
                flags.append("overcurrent")
                if self.config.estop_on_overcurrent:
                    self.trigger_estop("over-current trip on measured joint effort")
                    return SafetyReport(
                        level=SafetyLevel.ESTOP,
                        command=self.hold_command(state),
                        flags=("estop", "overcurrent"),
                        state_age=age,
                        message=f"measured torque {np.max(np.abs(state.tau)):.2f} N m exceeded "
                        f"{self.config.overcurrent_ratio:.2f} x limit for "
                        f"{self.config.overcurrent_cycles} cycles",
                        estop_latched=True,
                        overcurrent_count=self._overcurrent,
                    )

        if command is None:
            return SafetyReport(
                level=SafetyLevel.CLIPPED if flags else SafetyLevel.OK,
                command=self.hold_command(state),
                flags=tuple(flags) + ("hold_requested",),
                state_age=age,
                message="no command; holding",
            )

        if command.n_joints != self.spec.n_joints:
            return SafetyReport(
                level=SafetyLevel.INVALID_STATE,
                command=self.hold_command(state, command.mode),
                flags=("bad_command_size",),
                state_age=age,
                message=f"command has {command.n_joints} joints, expected {self.spec.n_joints}",
            )

        values = command.values.astype(float).copy()
        feedforward = None if command.feedforward is None else command.feedforward.astype(float).copy()

        # 4. Mode-specific clamping.
        if command.mode is CommandMode.POSITION:
            values_clipped = np.clip(values, self.lower, self.upper)
            clipped |= np.abs(values_clipped - values) > 1e-12
            values = values_clipped
            reference = self._last_command.values if self._last_command is not None else state.q
            delta = values - reference
            if np.max(np.abs(delta)) > self.config.max_command_delta:
                scale = self.config.max_command_delta / float(np.max(np.abs(delta)))
                values = reference + delta * scale
                flags.append("jump_guard")
                clipped |= np.abs(delta) > self.config.max_command_delta
        elif command.mode is CommandMode.VELOCITY:
            values_clipped = np.clip(values, -self.velocity_cap, self.velocity_cap)
            clipped |= np.abs(values_clipped - values) > 1e-12
            values = values_clipped
        elif command.mode is CommandMode.TORQUE:
            clipped |= np.abs(values) > self.torque_cap
            values = np.clip(values, -self.torque_cap, self.torque_cap)
            if feedforward is not None:
                feedforward = np.clip(feedforward, -self.limits.torque, self.limits.torque)
        else:  # pragma: no cover - enum is exhaustive
            raise ValueError(f"unsupported command mode {command.mode!r}")

        # 5. Measured state must be inside the limits (a hard stop violation is
        #    an operator-visible event even if the command was legal).
        if not self.limits.contains(state.q):
            flags.append("state_out_of_limits")
            if self.config.estop_on_overcurrent and self.cycle_count > self.config.grace_cycles:
                self.trigger_estop("measured joint position outside the limit range")
                return SafetyReport(
                    level=SafetyLevel.ESTOP,
                    command=self.hold_command(state, command.mode),
                    flags=tuple(flags) + ("estop",),
                    state_age=age,
                    clipped=clipped,
                    message="joint position outside limits; check the calibration and the limits file",
                    estop_latched=True,
                )

        sanitized = JointCommand(
            mode=command.mode,
            values=values,
            timestamp=command.timestamp,
            feedforward=feedforward,
            source=command.source,
        )
        level = SafetyLevel.CLIPPED if (np.any(clipped) or flags) else SafetyLevel.OK
        if np.any(clipped):
            self.clip_count += 1
            flags.append("clipped")
        self._last_command = sanitized
        return SafetyReport(
            level=level,
            command=sanitized,
            flags=tuple(dict.fromkeys(flags)),
            state_age=age,
            clipped=clipped,
            message="; ".join(sorted(set(flags))),
            overcurrent_count=self._overcurrent,
        )

    def statistics(self) -> dict:
        return {
            "cycles": self.cycle_count,
            "clipped_cycles": self.clip_count,
            "watchdog_cycles": self.watchdog_count,
            "estop_latched": self._estop_latched,
            "estop_reason": self._estop_reason,
            "overcurrent_count": self._overcurrent,
        }
