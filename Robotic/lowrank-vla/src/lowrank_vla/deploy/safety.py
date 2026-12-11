"""Hardware safety layer, independent of the policy and of the CAN driver.

Four checks run on every command, in this order:

1. **joint limits** -- the target is clipped into the arm's mechanical range with
   a small margin;
2. **per-step delta** -- no single command may jump more than ``max_delta``;
3. **velocity** -- the implied velocity ``delta / control_dt`` is capped;
4. **workspace + temperature** -- a tool point outside the configured box or a
   motor above the temperature limit is a *force stop* (the arm holds its last
   target and the caller must recover).

Every adjustment is reported so the deployment log shows exactly when and why a
command was altered.  The limiter is pure NumPy and is unit-tested without
hardware (``tests/test_deploy.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SafetyLimits", "SafetyResult", "SafetyLimiter"]


@dataclass
class SafetyLimits:
    lower: np.ndarray
    upper: np.ndarray
    control_dt: float = 1.0 / 30.0
    max_delta: float = 0.05
    max_velocity: float = 2.5
    joint_margin: float = 0.02
    workspace: dict | None = None
    max_tracking_error: float = 0.35
    max_motor_temp_c: float = 70.0

    def __post_init__(self) -> None:
        self.lower = np.asarray(self.lower, dtype=np.float64)
        self.upper = np.asarray(self.upper, dtype=np.float64)
        assert self.lower.shape == self.upper.shape
        assert np.all(self.upper > self.lower)
        self.control_dt = float(self.control_dt)


@dataclass
class SafetyResult:
    q_target: np.ndarray
    adjusted: bool = False
    reason: str | None = None
    force_stop: bool = False
    details: dict = field(default_factory=dict)


class SafetyLimiter:
    def __init__(self, limits: SafetyLimits):
        self.limits = limits
        self.last_force_stop: str | None = None
        self._velocity_strikes = 0

    def check(
        self,
        q_current: np.ndarray,
        q_target: np.ndarray,
        *,
        qvel: np.ndarray | None = None,
        temperatures: np.ndarray | None = None,
        tool_pos: np.ndarray | None = None,
    ) -> SafetyResult:
        lim = self.limits
        q_current = np.asarray(q_current, dtype=np.float64).reshape(-1)
        q_target = np.asarray(q_target, dtype=np.float64).reshape(-1)
        if q_current.shape != q_target.shape or q_current.shape != lim.lower.shape:
            raise ValueError(
                f"shape mismatch: q_current={q_current.shape}, q_target={q_target.shape}, "
                f"limits={lim.lower.shape}"
            )
        details: dict = {}
        if not np.all(np.isfinite(q_target)):
            return SafetyResult(q_current.copy(), adjusted=True, reason="non_finite_target",
                                force_stop=True, details={"force_stop": True})

        # 1. joint limits ---------------------------------------------------
        lo = lim.lower + lim.joint_margin
        hi = lim.upper - lim.joint_margin
        clipped = np.clip(q_target, lo, hi)
        if not np.allclose(clipped, q_target):
            details["joint_clipped"] = int(np.sum(clipped != q_target))
            q_target = clipped

        # 2. per-step delta -------------------------------------------------
        delta = q_target - q_current
        max_d = float(np.max(np.abs(delta)))
        details["max_delta"] = max_d
        if max_d > lim.max_delta:
            scale = lim.max_delta / max_d
            q_target = q_current + delta * scale
            delta = q_target - q_current
            details["delta_limited"] = True

        # 3. velocity -------------------------------------------------------
        velocities = delta / lim.control_dt
        if qvel is not None:
            velocities = np.maximum(np.abs(velocities), np.abs(np.asarray(qvel, dtype=np.float64)))
        max_v = float(np.max(np.abs(delta / lim.control_dt)))
        details["max_velocity"] = max_v
        if max_v > lim.max_velocity:
            scale = lim.max_velocity * lim.control_dt / max(max_d, 1e-12)
            q_target = q_current + delta * scale
            details["velocity_limited"] = True
        if qvel is not None:
            worst = float(np.max(np.abs(np.asarray(qvel, dtype=np.float64))))
            details["measured_velocity"] = worst
            if worst > lim.max_velocity * 1.5:
                # Require a few consecutive samples so a single noisy derivative
                # cannot latch a force stop; a real overspeed persists.
                self._velocity_strikes += 1
                details["velocity_strikes"] = self._velocity_strikes
                if self._velocity_strikes >= 3:
                    return SafetyResult(q_target, adjusted=True, reason="measured_velocity_exceeded",
                                        force_stop=True, details={"force_stop": True, **details})
            else:
                self._velocity_strikes = 0

        # 4a. workspace -----------------------------------------------------
        if tool_pos is not None and lim.workspace:
            p = np.asarray(tool_pos, dtype=np.float64).reshape(3)
            ws = lim.workspace
            inside = all(
                float(ws[axis][0]) <= p[i] <= float(ws[axis][1])
                for i, axis in enumerate(("x", "y", "z"))
                if axis in ws
            )
            details["tool_pos"] = p.tolist()
            if not inside:
                return SafetyResult(q_current.copy(), adjusted=True, reason="workspace_exceeded",
                                    force_stop=True, details={"force_stop": True, **details})

        # 4b. temperature ---------------------------------------------------
        if temperatures is not None:
            tmax = float(np.max(np.asarray(temperatures, dtype=np.float64)))
            details["max_temperature_c"] = tmax
            if tmax > lim.max_motor_temp_c:
                return SafetyResult(q_current.copy(), adjusted=True, reason="motor_overtemperature",
                                    force_stop=True, details={"force_stop": True, **details})

        adjusted = bool(details.get("joint_clipped") or details.get("delta_limited")
                        or details.get("velocity_limited"))
        reason = None
        if details.get("joint_clipped"):
            reason = "joint_limit_clip"
        elif details.get("delta_limited"):
            reason = "delta_limit"
        elif details.get("velocity_limited"):
            reason = "velocity_limit"
        result = SafetyResult(q_target, adjusted=adjusted, reason=reason, details=details)
        if result.force_stop:
            self.last_force_stop = result.reason
        return result
