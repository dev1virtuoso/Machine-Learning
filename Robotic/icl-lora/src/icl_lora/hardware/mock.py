"""Deterministic kinematic mock of a position-controlled 7-DOF arm.

The mock is the workhorse of the deployment test suite: it is NumPy-only,
seeded, and has no notion of wall-clock physics, yet it exercises the exact
same backend interface as ros2_control and MuJoCo.  Three command modes are
emulated:

``POSITION``
    A first-order servo closes on the commanded setpoint with a configurable
    time constant, subject to the joint velocity and acceleration limits.  The
    measured effort is the analytic gravity torque plus the residual spring
    effort ``position_torque_gain * (q_des - q)``, which mirrors the effort a
    vendor position loop reports at steady state.  This makes it possible to
    exercise the gravity-model commissioning check without MuJoCo.

``VELOCITY``
    A velocity interface with acceleration slewing and limit clamping.  The
    measured effort is gravity plus the viscous/Coulomb friction the motor has
    to overcome.

``TORQUE``
    A simple rigid-body plant: ``qdd = (tau - g(q) - d*qd - f*sign(qd)) / J``
    with a constant per-joint inertia estimated from the mass matrix at the
    home configuration.  Gravity sag, damping, and Coulomb friction are all
    modelled, so gravity-compensation code can be exercised end to end.

Fault injection
---------------
Real deployments fail in boring, repetitive ways, so the mock can reproduce
the ones the safety layer is supposed to catch:

* :attr:`freeze_states` -- return the same (frozen) state with a frozen
  timestamp; the watchdog must fire.
* :attr:`duplicate_last_state` -- return an exact copy of the previous state
  with a fresh timestamp and do not advance physics (a stuck sensor that still
  looks fresh).
* :attr:`invalid_state` -- report ``RobotState.valid = False``.
* :attr:`overcurrent_scale` -- report a measured effort of
  ``torque_limit * scale``; a value above ``SafetyConfig.overcurrent_ratio``
  must trip the over-current latch.

All timestamps come from :func:`time.monotonic`; the physics advances by
exactly one control period per :meth:`write`, so the mock behaves like a
backend whose command applies instantaneously at the end of the cycle.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..openarm.dynamics import effective_inertia
from ..openarm.dynamics import gravity_torque as model_gravity_torque
from ..openarm.spec import ArmSpec
from .base import RobotBackend
from .types import BackendStatus, CommandMode, JointCommand, JointLimits, RobotState


@dataclass
class MockConfig:
    """Configuration of the kinematic mock plant.

    Attributes:
        control_dt: control period (s) advanced by every :meth:`write`.
        tracking_time_constant: first-order position-servo time constant (s).
        position_torque_gain: per-joint spring gain reported as measured effort
            in position mode ``(n,)``; defaults to the vendor ``position_kp``.
        plant_inertia: per-joint inertia used by the torque plant ``(n,)``;
            defaults to the diagonal of ``M(q)`` at the home configuration plus
            the rotor armature from the specification.
        torque_substeps: physics sub-steps per control period for the torque
            plant.  The wrist joints have a very small inertia, so the explicit
            P term needs sub-stepping to be stable at a 100 Hz control rate
            (the same reason MuJoCo runs at 1 kHz under a 100 Hz controller).
        gravity: include the analytic gravity torque in the plant and in the
            measured effort.  Disable to emulate a perfectly balanced arm.
        state_noise: standard deviation (rad) of white noise added to ``q``.
        velocity_noise: standard deviation (rad/s) of white noise on ``qd``.
    """

    control_dt: float = 0.01
    tracking_time_constant: float = 0.05
    position_torque_gain: np.ndarray | None = None
    plant_inertia: np.ndarray | None = None
    torque_substeps: int = 10
    gravity: bool = True
    state_noise: float = 0.0
    velocity_noise: float = 0.0

    def __post_init__(self) -> None:
        if self.control_dt <= 0:
            raise ValueError("control_dt must be positive")
        if self.tracking_time_constant <= 0:
            raise ValueError("tracking_time_constant must be positive")
        if self.state_noise < 0 or self.velocity_noise < 0:
            raise ValueError("noise levels must be non-negative")
        if int(self.torque_substeps) < 1:
            raise ValueError("torque_substeps must be at least 1")


class MockBackend(RobotBackend):
    """A deterministic kinematic emulation of the OpenArm arm."""

    name = "mock"

    def __init__(
        self,
        spec: ArmSpec,
        *,
        config: MockConfig | None = None,
        control_dt: float = 0.01,
        mode: CommandMode = CommandMode.POSITION,
        tracking_time_constant: float = 0.05,
        position_torque_gain: np.ndarray | float | None = None,
        plant_inertia: np.ndarray | float | None = None,
        torque_substeps: int = 10,
        gravity: bool = True,
        seed: int = 0,
        initial_q: np.ndarray | None = None,
        state_noise: float = 0.0,
        velocity_noise: float = 0.0,
        freeze_states: bool = False,
        invalid_state: bool = False,
        duplicate_last_state: bool = False,
        overcurrent_scale: float = 0.0,
    ):
        super().__init__(spec)
        if mode not in self.supported_modes:
            raise ValueError(f"unsupported mock command mode {mode!r}")
        self.config = config or MockConfig(
            control_dt=control_dt,
            tracking_time_constant=tracking_time_constant,
            gravity=gravity,
            state_noise=state_noise,
            velocity_noise=velocity_noise,
            torque_substeps=torque_substeps,
        )
        self.control_dt = float(self.config.control_dt)
        self._mode = mode
        self._rng = np.random.default_rng(seed)
        self._initial_q = None if initial_q is None else np.asarray(initial_q, dtype=float).reshape(-1)

        n = spec.n_joints
        if position_torque_gain is None:
            gain = np.asarray(spec.position_kp, dtype=float).copy()
        else:
            gain = np.broadcast_to(np.asarray(position_torque_gain, dtype=float), (n,)).copy()
        if np.any(gain < 0):
            raise ValueError("position_torque_gain must be non-negative")
        self.position_torque_gain = gain

        if plant_inertia is None:
            inertia = effective_inertia(spec, spec.home_q) + np.asarray(spec.armature, dtype=float)
        else:
            inertia = np.broadcast_to(np.asarray(plant_inertia, dtype=float), (n,)).copy()
        self.plant_inertia = np.maximum(inertia, 1e-3)

        # Fault-injection switches (public: tests flip them at runtime).
        self.freeze_states = bool(freeze_states)
        self.invalid_state = bool(invalid_state)
        self.duplicate_last_state = bool(duplicate_last_state)
        self.overcurrent_scale = float(overcurrent_scale)

        self._q = np.array(spec.home_q, dtype=float)
        self._qd = np.zeros(n)
        self._q_des = self._q.copy()
        self._qd_cmd = np.zeros(n)
        self._tau_cmd = np.zeros(n)
        self._tau_measured = np.zeros(n)
        self._last_state: RobotState | None = None
        self._frozen_state: RobotState | None = None
        self._read_count = 0
        self._write_count = 0
        self._hold_seed = int(seed)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._connected:
            return
        q0 = self.spec.home_q if self._initial_q is None else self._initial_q
        if q0.size != self.spec.n_joints:
            raise ValueError(f"initial_q must have {self.spec.n_joints} entries")
        self._q = self.spec.clamp_joints(q0).astype(float)
        self._qd = np.zeros(self.spec.n_joints)
        self._q_des = self._q.copy()
        self._qd_cmd = np.zeros(self.spec.n_joints)
        self._tau_cmd = np.zeros(self.spec.n_joints)
        self._tau_measured = self._gravity(self._q)
        self._last_state = None
        self._frozen_state = None
        self._connected = True
        self._status = BackendStatus(connected=True, healthy=True, message="mock connected")

    def disconnect(self) -> None:
        self._connected = False
        self._status = BackendStatus(connected=False, healthy=False, message="disconnected")

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def read(self) -> RobotState:
        self._read_count += 1
        now = time.monotonic()
        if self.freeze_states:
            if self._frozen_state is None:
                self._frozen_state = self._build_state(now)
            return self._copy_state(self._frozen_state, valid=not self.invalid_state)

        self._frozen_state = None
        if self.duplicate_last_state and self._last_state is not None:
            state = self._copy_state(self._last_state, valid=not self.invalid_state)
            state.timestamp = now
        else:
            state = self._build_state(now)
        self._last_state = state
        return state

    def write(self, command: JointCommand) -> None:
        if not self._connected:
            raise RuntimeError("mock backend is not connected")
        if command.mode not in self.supported_modes:
            raise ValueError(f"mock backend does not support mode {command.mode!r}")
        if command.n_joints != self.spec.n_joints:
            raise ValueError(
                f"command has {command.n_joints} joints, expected {self.spec.n_joints}"
            )
        values = np.asarray(command.values, dtype=float).reshape(-1).copy()
        if command.feedforward is not None:
            if command.mode is not CommandMode.TORQUE:
                raise ValueError("feed-forward is only meaningful in torque mode")
            values = values + np.asarray(command.feedforward, dtype=float).reshape(-1)
        self._mode = command.mode
        self._write_count += 1
        if command.mode is CommandMode.POSITION:
            self._q_des = self.spec.clamp_joints(values)
        elif command.mode is CommandMode.VELOCITY:
            self._qd_cmd = values.copy()
        else:
            self._tau_cmd = np.clip(values, -self.spec.torque_limits, self.spec.torque_limits)
        if not self.duplicate_last_state:
            self._advance(self.control_dt)
        if self.freeze_states:
            # A frozen sensor does not observe the new plant state.
            pass

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    @property
    def supported_modes(self) -> tuple[CommandMode, ...]:
        return (CommandMode.POSITION, CommandMode.VELOCITY, CommandMode.TORQUE)

    @property
    def command_mode(self) -> CommandMode:
        return self._mode

    @property
    def joint_names(self) -> tuple[str, ...]:
        """The joint order the mock's state vectors are expressed in."""
        return tuple(self.spec.joint_names)

    def gravity_torque(self, q: np.ndarray) -> np.ndarray | None:
        """The analytic gravity model the mock plant uses (mocked ``mj_rne``)."""
        return self._gravity(np.asarray(q, dtype=float))

    def time(self) -> float:
        """The mock's clock: wall-clock monotonic seconds."""
        return time.monotonic()

    def describe(self) -> dict:
        info = super().describe()
        info.update(
            {
                "control_dt": self.control_dt,
                "tracking_time_constant": self.config.tracking_time_constant,
                "torque_substeps": self.config.torque_substeps,
                "gravity": self.config.gravity,
                "faults": {
                    "freeze_states": self.freeze_states,
                    "invalid_state": self.invalid_state,
                    "duplicate_last_state": self.duplicate_last_state,
                    "overcurrent_scale": self.overcurrent_scale,
                },
                "reads": self._read_count,
                "writes": self._write_count,
            }
        )
        return info

    # ------------------------------------------------------------------
    # Plant
    # ------------------------------------------------------------------

    def _gravity(self, q: np.ndarray) -> np.ndarray:
        if not self.config.gravity:
            return np.zeros(self.spec.n_joints)
        return model_gravity_torque(self.spec, q)

    def _advance(self, dt: float) -> None:
        """Advance the plant by one control period (semi-implicit Euler)."""
        limits = JointLimits.from_spec(self.spec)
        mode = self._mode
        if mode is CommandMode.POSITION:
            tau_g = self._gravity(self._q)
            qd_target = (self._q_des - self._q) / self.config.tracking_time_constant
            qd_target = np.clip(qd_target, -limits.velocity, limits.velocity)
            qd_next = np.clip(
                qd_target,
                self._qd - limits.acceleration * dt,
                self._qd + limits.acceleration * dt,
            )
            q_next = self._q + qd_next * dt
            q_next = np.clip(q_next, limits.lower, limits.upper)
            # Hitting a mechanical stop stops the joint.
            blocked = (q_next <= limits.lower) & (qd_next < 0) | (q_next >= limits.upper) & (qd_next > 0)
            qd_next[blocked] = 0.0
            self._tau_measured = tau_g + self.position_torque_gain * (self._q_des - q_next)
        elif mode is CommandMode.VELOCITY:
            qd_next = np.clip(self._qd_cmd, -limits.velocity, limits.velocity)
            qd_next = np.clip(
                qd_next,
                self._qd - limits.acceleration * dt,
                self._qd + limits.acceleration * dt,
            )
            q_next = np.clip(self._q + qd_next * dt, limits.lower, limits.upper)
            blocked = (q_next <= limits.lower) & (qd_next < 0) | (q_next >= limits.upper) & (qd_next > 0)
            qd_next[blocked] = 0.0
            friction = self.spec.damping * qd_next + self.spec.frictionloss * np.sign(qd_next)
            self._tau_measured = self._gravity(q_next) + friction
        else:  # TORQUE
            tau_g = self._gravity(self._q)
            substeps = max(1, int(self.config.torque_substeps))
            h = dt / substeps
            q = self._q.copy()
            qd = self._qd.copy()
            for _ in range(substeps):
                # Semi-implicit damping and a bounded Coulomb-friction
                # impulse: unconditionally stable for the tiny wrist inertia
                # and free of explicit `sign(qd)` chatter.
                drive = self._tau_cmd - tau_g
                qd = (qd + (drive / self.plant_inertia) * h) / (
                    1.0 + self.spec.damping * h / self.plant_inertia
                )
                friction_impulse = self.spec.frictionloss * h / self.plant_inertia
                qd = qd - np.sign(qd) * np.minimum(np.abs(qd), friction_impulse)
                qd = np.clip(qd, -limits.velocity, limits.velocity)
                q = np.clip(q + qd * h, limits.lower, limits.upper)
                blocked = (q <= limits.lower) & (qd < 0) | (q >= limits.upper) & (qd > 0)
                qd[blocked] = 0.0
            q_next = q
            qd_next = qd
            self._tau_measured = np.clip(self._tau_cmd, -limits.torque, limits.torque)
        self._q = np.asarray(q_next, dtype=float)
        self._qd = np.asarray(qd_next, dtype=float)

    def _build_state(self, now: float) -> RobotState:
        q = self._q + self._rng.normal(0.0, self.config.state_noise, size=self.spec.n_joints)
        qd = self._qd + self._rng.normal(
            0.0, self.config.velocity_noise, size=self.spec.n_joints
        )
        tau = self._measured_effort()
        return RobotState(
            q=q,
            qd=qd,
            tau=tau,
            timestamp=now,
            valid=not self.invalid_state,
            extra={"mock": True},
        )

    def _measured_effort(self) -> np.ndarray:
        # A real drive current-limits at the motor torque rating, so the
        # reported effort never exceeds it; that is why the safety layer's
        # over-current ratio is > 1.0 rather than a plain limit check.
        tau = np.clip(
            np.asarray(self._tau_measured, dtype=float),
            -self.spec.torque_limits,
            self.spec.torque_limits,
        )
        if self.overcurrent_scale > 0.0:
            sign = np.where(tau < 0.0, -1.0, 1.0)
            tau = sign * self.spec.torque_limits * self.overcurrent_scale
        return tau

    @staticmethod
    def _copy_state(state: RobotState, *, valid: bool | None = None) -> RobotState:
        return RobotState(
            q=state.q.copy(),
            qd=state.qd.copy(),
            tau=None if state.tau is None else state.tau.copy(),
            timestamp=state.timestamp,
            valid=state.valid if valid is None else valid,
            extra=dict(state.extra),
        )
