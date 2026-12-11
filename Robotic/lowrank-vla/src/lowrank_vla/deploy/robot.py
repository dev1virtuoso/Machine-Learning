"""Robot backends: a mock arm for CI and the real OpenArm CAN driver.

The interface is intentionally tiny (``connect`` / ``read_state`` / ``command`` /
``estop`` / ``close``) so that the deployment loop can be tested end-to-end
without hardware and so that a different transport (ROS 2, EtherCAT) can be
added without touching the policy code.

The real backend wraps ``openarm_driver.SingleArmDriver`` from the official
Enactic driver.  It is imported lazily: importing this module never touches CAN
and never requires the hardware package to be installed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

__all__ = [
    "RobotState",
    "RobotBackend",
    "MockOpenArm",
    "OpenArmCAN",
    "make_robot",
]


@dataclass
class RobotState:
    q: np.ndarray
    qvel: np.ndarray
    gripper: float
    temperatures: np.ndarray | None
    timestamp: float
    extra: dict | None = None


class RobotBackend(Protocol):
    def connect(self) -> None: ...
    def read_state(self) -> RobotState: ...
    def command(self, q_target: np.ndarray, gripper_target: float) -> bool: ...
    def estop(self) -> None: ...
    def close(self) -> None: ...


class MockOpenArm:
    """First-order mock of a 7-DoF OpenArm used by ``deploy-selftest``."""

    def __init__(
        self,
        home: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        response: float = 20.0,
        seed: int = 0,
        dt: float = 1.0 / 30.0,
    ) -> None:
        self.home = np.asarray(home, dtype=np.float64)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.q = self.home.copy()
        self.qvel = np.zeros_like(self.q)
        self.gripper = 0.0
        self.response = float(response)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.connected = False
        self.last_target = self.q.copy()
        self.last_time = time.monotonic()
        self.estop_latched = False
        self._prev_q = self.q.copy()

    def connect(self) -> None:
        self.connected = True
        self.last_time = time.monotonic()

    def read_state(self) -> RobotState:
        now = time.monotonic()
        self.last_time = now
        dt = self.dt
        alpha = 1.0 - np.exp(-self.response * dt)
        target = self.last_target
        self._prev_q = self.q.copy()
        self.q = np.clip(self.q + alpha * (target - self.q), self.lower, self.upper)
        self.q += self.rng.normal(0.0, 2e-4, size=self.q.shape)
        # First-order actuator model: velocity is proportional to the position
        # error, which is what a velocity-limited MIT controller produces.
        self.qvel = np.clip(self.response * (target - self.q), -2.4, 2.4)
        temps = np.full(7, 38.0, dtype=np.float64)
        return RobotState(self.q.copy(), self.qvel.copy(), self.gripper, temps, now)

    def command(self, q_target: np.ndarray, gripper_target: float) -> bool:
        if self.estop_latched:
            return False
        self.last_target = np.clip(np.asarray(q_target, dtype=np.float64), self.lower, self.upper)
        self.gripper = float(gripper_target)
        return True

    def estop(self) -> None:
        self.estop_latched = True
        self.last_target = self.q.copy()

    def close(self) -> None:
        self.connected = False


class OpenArmCAN:
    """Real OpenArm backend built on the official ``openarm_driver`` package.

    The driver already performs joint-limit, command-delta and command-velocity
    checking; this class adds nothing to those checks, it only adapts the
    driver's 8-value (7 joints + gripper) state/command convention.
    """

    def __init__(
        self,
        arm_side: str = "right",
        config_name: str = "openarm_cell",
        can_interface: str | None = None,
        *,
        kps: np.ndarray | None = None,
        kds: np.ndarray | None = None,
    ) -> None:
        self.arm_side = "right_arm" if arm_side.lower().startswith("right") else "left_arm"
        self.config_name = config_name
        self.can_interface = can_interface
        self.kps = None if kps is None else np.asarray(kps, dtype=np.float64)
        self.kds = None if kds is None else np.asarray(kds, dtype=np.float64)
        self.driver = None

    def connect(self) -> None:
        try:
            import openarm_driver  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - hardware path
            raise SystemExit(
                "the real-arm backend needs the official Enactic driver: "
                "pip install -e '.[deploy]'  (or `pip install openarm-driver`). "
                "Use `--backend mock` / `deploy-selftest` to test without hardware."
            ) from exc
        config = openarm_driver.Config(self.config_name)
        kwargs = {}
        if self.can_interface:
            kwargs["can_interface"] = self.can_interface
        self.driver = openarm_driver.SingleArmDriver(
            self.arm_side, config, kps=self.kps, kds=self.kds, **kwargs,
        )
        if not self.driver.start():
            raise RuntimeError(f"OpenArm start rejected: {self.driver.safety_stop_reason}")

    def read_state(self) -> RobotState:
        assert self.driver is not None
        state = self.driver.fetch_state()
        qpos = np.asarray(state["qpos"], dtype=np.float64)
        qvel = np.asarray(state["qvel"], dtype=np.float64)
        temps = np.maximum(
            np.asarray(state.get("tmos", np.zeros(len(qpos))), dtype=np.float64),
            np.asarray(state.get("trotor", np.zeros(len(qpos))), dtype=np.float64),
        )
        return RobotState(
            q=qpos[:7].copy(),
            qvel=qvel[:7].copy(),
            gripper=float(qpos[7]) if len(qpos) > 7 else 0.0,
            temperatures=temps[:7].copy(),
            timestamp=time.monotonic(),
            extra={"safety_stop_reason": self.driver.safety_stop_reason},
        )

    def command(self, q_target: np.ndarray, gripper_target: float) -> bool:
        assert self.driver is not None
        q_target = np.asarray(q_target, dtype=np.float64).reshape(7)
        positions = np.concatenate([q_target, [float(gripper_target)]])
        ok = self.driver.send_position(positions)
        if ok is False:
            reason = self.driver.safety_stop_reason
            if reason:
                raise RuntimeError(f"OpenArm safety stop: {reason}")
        return bool(ok)

    def estop(self) -> None:
        if self.driver is not None:
            try:
                self.driver.stop()
            except Exception:
                pass

    def close(self) -> None:
        if self.driver is not None:
            try:
                self.driver.stop()
            except Exception:
                pass
            self.driver = None


def make_robot(
    backend: str,
    manifest: dict,
    *,
    can_interface: str | None = None,
    config_name: str = "openarm_cell",
) -> RobotBackend:
    limits = manifest["joint_limits"]
    home = np.asarray(limits["home"], dtype=np.float64)
    lower = np.asarray(limits["lower"], dtype=np.float64)
    upper = np.asarray(limits["upper"], dtype=np.float64)
    if backend == "mock":
        return MockOpenArm(home, lower, upper)
    if backend in ("openarm_can", "real", "can"):
        return OpenArmCAN(
            arm_side=manifest.get("arm_side", "right"),
            config_name=config_name,
            can_interface=can_interface,
        )
    raise SystemExit(f"unknown robot backend {backend!r}; expected mock|openarm_can")
