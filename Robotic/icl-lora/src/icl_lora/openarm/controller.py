"""Joint-space control primitives shared by simulation and the real robot.

The policy (the ICL/LoRA action head) does not output torques.  It outputs a
*normalised joint-velocity command*, exactly as in the planar reference
experiment.  Between that command and the plant sits this module:

``velocity command`` -> :class:`VelocityIntegrator` -> ``q_des``
-> :class:`JointPDController` -> ``tau`` (simulation / torque interface)
or -> ``q_des`` (ros2_control position interface, where the vendor closes the loop)

The gravity-compensation term is the reason this layer exists at all.  Without
it the arm sags under its own weight, the joint error includes a constant bias,
and any measurement of "how good is the adapted policy" is polluted.  The
feed-forward torque is computed with the NumPy rigid-body dynamics
(:mod:`icl_lora.openarm.dynamics`), which is validated against MuJoCo's
``mj_rne`` to machine precision, so the same model can be used on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamics import gravity_torque, inverse_dynamics
from .spec import ArmSpec


@dataclass
class ControllerConfig:
    """Gains and compensation terms for joint-space control.

    Attributes:
        kp: proportional gains, N m / rad.
        kd: derivative gains, N m s / rad.
        gravity_compensation: add the exact gravity feed-forward torque.
        inertia_compensation: add ``M(q) qdd_des`` feed-forward (rarely needed
            at the tracking bandwidth used here, and noisy on real joint
            velocity estimates).
        coriolis_compensation: add ``C(q, qd) qd`` feed-forward.
        friction_compensation: add the identified viscous/Coulomb friction.
        torque_scale: fraction of the actuator torque limit the controller may
            use (a hard cap on command authority).
        soft_start_time: seconds over which the torque authority ramps from 0
            to 100 % after :meth:`JointPDController.reset`.
    """

    kp: np.ndarray
    kd: np.ndarray
    gravity_compensation: bool = True
    inertia_compensation: bool = False
    coriolis_compensation: bool = False
    friction_compensation: bool = False
    torque_scale: float = 0.95
    soft_start_time: float = 2.0

    def __post_init__(self) -> None:
        self.kp = np.asarray(self.kp, dtype=float)
        self.kd = np.asarray(self.kd, dtype=float)
        if self.kp.shape != self.kd.shape:
            raise ValueError("kp and kd must have the same shape")
        if np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("gains must be non-negative")
        if not 0.0 < self.torque_scale <= 1.0:
            raise ValueError("torque_scale must be in (0, 1]")

    @classmethod
    def default(cls, spec: ArmSpec, **overrides) -> "ControllerConfig":
        kp, kd = spec.suggested_gains()
        values = dict(kp=kp, kd=kd)
        values.update(overrides)
        return cls(**values)

    def as_dict(self) -> dict:
        return {
            "kp": self.kp.tolist(),
            "kd": self.kd.tolist(),
            "gravity_compensation": self.gravity_compensation,
            "inertia_compensation": self.inertia_compensation,
            "coriolis_compensation": self.coriolis_compensation,
            "friction_compensation": self.friction_compensation,
            "torque_scale": self.torque_scale,
            "soft_start_time": self.soft_start_time,
        }


@dataclass
class ControlStatus:
    """Per-cycle diagnostics returned by :meth:`JointPDController.compute`."""

    torque: np.ndarray
    torque_saturated: int = 0
    soft_start_scale: float = 1.0
    position_error: float = 0.0
    velocity_error: float = 0.0
    limit_clipped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


class JointPDController:
    """Proportional-derivative torque controller with gravity compensation.

    The controller is stateless apart from the soft-start timer, which makes it
    trivial to reason about in tests and in the real-time loop.
    """

    def __init__(self, spec: ArmSpec, config: ControllerConfig | None = None):
        self.spec = spec
        self.config = config or ControllerConfig.default(spec)
        if self.config.kp.shape != (spec.n_joints,):
            raise ValueError("gain shape does not match the arm")
        self._soft_start_elapsed = 0.0
        self._soft_start_done = self.config.soft_start_time <= 0.0

    @property
    def torque_limits(self) -> np.ndarray:
        return self.spec.torque_limits * self.config.torque_scale

    def reset(self) -> None:
        """Restart the soft-start ramp (call after enabling the drives)."""
        self._soft_start_elapsed = 0.0
        self._soft_start_done = self.config.soft_start_time <= 0.0

    def soft_start_scale(self) -> float:
        if self._soft_start_done:
            return 1.0
        return float(np.clip(self._soft_start_elapsed / self.config.soft_start_time, 0.0, 1.0))

    def advance(self, dt: float) -> None:
        if not self._soft_start_done:
            self._soft_start_elapsed += max(0.0, float(dt))
            if self._soft_start_elapsed >= self.config.soft_start_time:
                self._soft_start_done = True

    def compute(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_des: np.ndarray,
        qd_des: np.ndarray | None = None,
        *,
        dt: float | None = None,
        qdd_des: np.ndarray | None = None,
    ) -> ControlStatus:
        """Return the torque command for one control cycle.

        Args:
            q: measured joint positions (rad).
            qd: measured joint velocities (rad/s).
            q_des: desired joint positions (rad).
            qd_des: desired joint velocities; defaults to zero.
            dt: if given, advances the soft-start ramp by this amount.
            qdd_des: desired acceleration, only used if inertia compensation is on.
        """
        q = np.asarray(q, dtype=float).reshape(-1)
        qd = np.asarray(qd, dtype=float).reshape(-1)
        q_des = np.asarray(q_des, dtype=float).reshape(-1)
        qd_des = np.zeros_like(q) if qd_des is None else np.asarray(qd_des, dtype=float).reshape(-1)
        if q.shape != (self.spec.n_joints,) or qd.shape != q.shape or q_des.shape != q.shape:
            raise ValueError("all state vectors must match the arm's joint count")
        if dt is not None:
            self.advance(dt)

        cfg = self.config
        position_error = q_des - q
        velocity_error = qd_des - qd
        tau = cfg.kp * position_error + cfg.kd * velocity_error

        if cfg.gravity_compensation:
            tau += gravity_torque(self.spec, q)
        if cfg.coriolis_compensation:
            tau += inverse_dynamics(self.spec, q, qd, np.zeros_like(q)) - gravity_torque(self.spec, q)
        if cfg.friction_compensation:
            tau += self.spec.damping * qd + self.spec.frictionloss * np.sign(qd)
        if cfg.inertia_compensation and qdd_des is not None:
            from .dynamics import mass_matrix

            tau += mass_matrix(self.spec, q) @ qdd_des

        tau *= self.soft_start_scale()
        limits = self.torque_limits
        saturated = int(np.count_nonzero(np.abs(tau) > limits))
        tau = np.clip(tau, -limits, limits)
        return ControlStatus(
            torque=tau,
            torque_saturated=saturated,
            soft_start_scale=self.soft_start_scale(),
            position_error=float(np.linalg.norm(position_error)),
            velocity_error=float(np.linalg.norm(velocity_error)),
        )


class VelocityIntegrator:
    """Turn a normalised joint-velocity command into a position setpoint.

    This is the bridge between the action head and both control interfaces:

    * in the MuJoCo torque scene the setpoint feeds the PD controller;
    * through ros2_control's position interface the setpoint is sent directly
      (the vendor closes a fast position loop), which makes the two paths
      behaviourally equivalent to first order.

    The integrator enforces joint-limit margins, velocity limits, and an
    acceleration (slew) limit.  It intentionally reports saturation so the
    caller can stop adapting when the command authority is compromised.
    """

    def __init__(
        self,
        spec: ArmSpec,
        *,
        dt: float = 0.005,
        command_scale: np.ndarray | float = 1.0,
        limit_margin: float = 0.05,
        max_velocity_scale: float = 0.5,
        max_accel_scale: float = 0.5,
    ):
        self.spec = spec
        self.dt = float(dt)
        self.command_scale = np.broadcast_to(
            np.asarray(command_scale, dtype=float), (spec.n_joints,)
        ).copy()
        self.lower = spec.lower_limits + limit_margin
        self.upper = spec.upper_limits - limit_margin
        self.max_velocity = spec.velocity_limits * max_velocity_scale
        self.max_accel = spec.accel_limits * max_accel_scale
        self.q_des: np.ndarray | None = None
        self.qd_des: np.ndarray = np.zeros(spec.n_joints)
        self.saturated = np.zeros(spec.n_joints, dtype=bool)

    def reset(self, q: np.ndarray) -> np.ndarray:
        """Start integration at the measured configuration."""
        self.q_des = self.spec.clamp_joints(np.asarray(q, dtype=float).reshape(-1))
        self.qd_des = np.zeros(self.spec.n_joints)
        self.saturated = np.zeros(self.spec.n_joints, dtype=bool)
        return self.q_des.copy()

    def step(self, command: np.ndarray, *, dt: float | None = None) -> np.ndarray:
        """Advance one control cycle and return the new position setpoint."""
        if self.q_des is None:
            raise RuntimeError("call reset(q) before step()")
        dt = self.dt if dt is None else float(dt)
        qd_raw = np.asarray(command, dtype=float).reshape(-1) * self.command_scale
        if qd_raw.size != self.spec.n_joints:
            raise ValueError("velocity command has the wrong size")
        qd = np.clip(qd_raw, -self.max_velocity, self.max_velocity)
        # Slew-limit the velocity setpoint (acceleration limit).
        delta = qd - self.qd_des
        max_delta = self.max_accel * dt
        qd = self.qd_des + np.clip(delta, -max_delta, max_delta)
        candidate = self.q_des + qd * dt
        clipped = (candidate < self.lower) | (candidate > self.upper)
        self.saturated = clipped
        q_new = np.clip(candidate, self.lower, self.upper)
        if np.any(clipped):
            # Anti-windup: do not keep integrating into a joint limit.
            qd[clipped] = 0.0
        self.qd_des = qd
        self.q_des = q_new
        return q_new.copy()

    def command(self, q: np.ndarray, *, dt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper returning ``(q_des, qd_des)``."""
        q_new = self.step(q, dt=dt)
        return q_new, self.qd_des.copy()
