"""The robot backend interface.

A backend owns all hardware-specific knowledge: how to connect, how to read a
joint state, and how to write a command.  Everything above this layer -- the
policy, the safety supervisor, the control runtime, the adapter checkpoint --
sees only the interface below, which is why the same code path is exercised in
simulation, in CI, and on the real arm.
"""

from __future__ import annotations

import abc
from typing import Any, Callable

import numpy as np

from ..openarm.spec import ArmSpec
from .types import BackendStatus, CommandMode, JointCommand, JointLimits, RobotState


class RobotBackend(abc.ABC):
    """Abstract single-arm backend.

    Implementations must be non-blocking in ``read`` and ``write`` (the runtime
    calls them from a real-time loop) and must never raise on transient
    communication errors: report the problem through
    :attr:`RobotBackend.status` and return the last valid state with
    ``RobotState.valid = False`` instead.
    """

    #: Stable identifier used in logs and in the CLI (``mock``, ``mujoco``, ``ros2``...).
    name: str = "abstract"

    def __init__(self, spec: ArmSpec):
        self.spec = spec
        self._connected = False
        self._status = BackendStatus(connected=False, healthy=False, message="not connected")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def connect(self) -> None:
        """Establish the connection and leave the robot in a safe hold."""

    @abc.abstractmethod
    def disconnect(self) -> None:
        """Release the connection.  Must be idempotent."""

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def read(self) -> RobotState:
        """Return the latest state (cached if the transport is asynchronous)."""

    @abc.abstractmethod
    def write(self, command: JointCommand) -> None:
        """Send a command.  Must respect the backend's own command interface."""

    # ------------------------------------------------------------------
    # Capabilities and metadata
    # ------------------------------------------------------------------

    @property
    def limits(self) -> JointLimits:
        return JointLimits.from_spec(self.spec)

    @property
    def status(self) -> BackendStatus:
        return self._status

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def supported_modes(self) -> tuple[CommandMode, ...]:
        return (CommandMode.POSITION,)

    @property
    def command_mode(self) -> CommandMode:
        """The mode this backend is currently configured to accept."""
        return self.supported_modes[0]

    def gravity_torque(self, q: np.ndarray) -> np.ndarray | None:
        """Device-side gravity compensation torque, if the backend provides it.

        Returning ``None`` means "the controller must add the feed-forward
        torque itself".  ros2_control position interfaces normally return
        ``None`` because the vendor firmware handles gravity; a MuJoCo effort
        backend returns the exact model torque.
        """
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "spec": self.spec.key,
            "connected": self._connected,
            "modes": [m.value for m in self.supported_modes],
            "status": {
                "connected": self._status.connected,
                "healthy": self._status.healthy,
                "message": self._status.message,
            },
        }

    # ------------------------------------------------------------------
    # Context manager sugar
    # ------------------------------------------------------------------

    def __enter__(self) -> "RobotBackend":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()


BackendFactory = Callable[[], RobotBackend]
