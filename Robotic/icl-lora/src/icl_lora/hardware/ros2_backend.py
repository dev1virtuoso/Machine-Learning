"""ROS 2 backend for a real OpenArm driven through ros2_control.

The backend implements the contract of :class:`icl_lora.hardware.base.RobotBackend`
on top of the standard ``ros2_control`` interfaces used by the OpenArm bringup:

* **state** -- ``sensor_msgs/msg/JointState`` on ``/joint_states`` (the
  namespaced ``/left/joint_states`` topic is supported through ``namespace``).
* **commands** -- ``std_msgs/msg/Float64MultiArray`` on
  ``<controller_name>/commands``, the topic the
  ``forward_command_controller`` (``forward_position_controller`` or
  ``forward_velocity_controller``) listens on.  The default controller is
  ``left_forward_position_controller``.

Importing this module never imports ROS: ``rclpy``,
``sensor_msgs``/``std_msgs`` are loaded inside :class:`RclpyTransport.connect`
only.  All ROS interaction is hidden behind the injectable
:class:`Ros2Transport` protocol, which is why the whole command-encoding and
state-decoding path is unit tested in CI with a fake transport and no ROS
installation.

The backend never raises on a transient communication problem: a missing or
stale state is reported through ``RobotState.valid = False`` (and
``BackendStatus``), so the runtime's watchdog decides what to do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np

from ..openarm.spec import ArmSpec
from .base import RobotBackend
from .types import BackendStatus, CommandMode, JointCommand, RobotState

DEFAULT_CONTROLLER = "left_forward_position_controller"
DEFAULT_STATE_TOPIC = "/joint_states"


@dataclass(frozen=True)
class JointStateMsg:
    """Transport-neutral snapshot of one ``sensor_msgs/JointState`` message.

    Decoding the ROS message into this dataclass (in the transport) keeps the
    backend testable without ROS: a fake transport constructs one of these
    directly.
    """

    name: Sequence[str]
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray | None = None
    stamp: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", tuple(str(n) for n in self.name))
        object.__setattr__(self, "position", np.asarray(self.position, dtype=float).reshape(-1))
        object.__setattr__(self, "velocity", np.asarray(self.velocity, dtype=float).reshape(-1))
        if self.effort is not None:
            object.__setattr__(self, "effort", np.asarray(self.effort, dtype=float).reshape(-1))


@runtime_checkable
class Ros2Transport(Protocol):
    """The minimal ROS 2 surface the backend needs.

    Implementations: :class:`RclpyTransport` for real ROS, and a fake in the
    test suite.  ``switch_controller`` is optional; the backend calls it only if
    present.
    """

    def connect(self) -> None:
        """Create the node (or the fake's equivalent)."""

    def shutdown(self) -> None:
        """Destroy the node.  Must be idempotent."""

    def spin_once(self, timeout_s: float = 0.0) -> None:
        """Process at most one callback batch, waiting at most ``timeout_s``."""

    def now(self) -> float:
        """Current ROS clock time in seconds (the clock used for state ages)."""

    def subscribe_joint_state(
        self,
        topic: str,
        callback: Callable[[JointStateMsg], None],
        *,
        qos_depth: int = 10,
    ) -> None:
        """Subscribe to a ``JointState`` topic and decode into ``JointStateMsg``."""

    def publish_command(
        self, topic: str, values: np.ndarray, *, qos_depth: int = 10
    ) -> None:
        """Publish a ``Float64MultiArray`` command on ``topic``."""


class RclpyTransport:
    """The real ROS 2 transport (lazy ``rclpy`` import)."""

    def __init__(self, node_name: str = "openarm_deploy", *, namespace: str = ""):
        try:
            import rclpy
            from rclpy.qos import QoSProfile
            from sensor_msgs.msg import JointState
            from std_msgs.msg import Float64MultiArray
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "the ROS 2 backend requires rclpy, sensor_msgs and std_msgs, which are not "
                "importable in this Python environment.  Source the ROS 2 setup file first "
                "(e.g. 'source /opt/ros/humble/setup.bash' and "
                "'source ~/openarm_ros2/install/setup.bash'), and make sure the interpreter "
                "running this package is the ROS 2 Python."
            ) from exc
        self.node_name = node_name
        self.namespace = namespace
        self._rclpy = rclpy
        self._QoSProfile = QoSProfile
        self._JointState = JointState
        self._Float64MultiArray = Float64MultiArray
        self._node = None
        self._publishers: dict[str, object] = {}
        self._own_context = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._node is not None:
            return
        if not self._rclpy.ok():
            self._rclpy.init(args=None)
            self._own_context = True
        self._node = self._rclpy.create_node(self.node_name, namespace=self.namespace)

    def shutdown(self) -> None:
        if self._node is not None:
            try:
                self._node.destroy_node()
            finally:
                self._node = None
        self._publishers.clear()
        if self._own_context and self._rclpy.ok():
            try:
                self._rclpy.shutdown()
            finally:
                self._own_context = False

    # ------------------------------------------------------------------
    # Clock and spinning
    # ------------------------------------------------------------------

    def _require_node(self):
        if self._node is None:
            raise RuntimeError("RclpyTransport.connect() has not been called")
        return self._node

    def now(self) -> float:
        node = self._require_node()
        return float(node.get_clock().now().nanoseconds) * 1e-9

    def spin_once(self, timeout_s: float = 0.0) -> None:
        node = self._require_node()
        self._rclpy.spin_once(node, timeout_sec=max(0.0, float(timeout_s)))

    # ------------------------------------------------------------------
    # Topics
    # ------------------------------------------------------------------

    def subscribe_joint_state(
        self,
        topic: str,
        callback: Callable[[JointStateMsg], None],
        *,
        qos_depth: int = 10,
    ) -> None:
        node = self._require_node()
        qos = self._QoSProfile(depth=int(qos_depth))

        def _on_message(msg) -> None:
            velocity = np.asarray(msg.velocity, dtype=float)
            if velocity.size != len(msg.name):
                velocity = np.zeros(len(msg.name))
            effort = np.asarray(msg.effort, dtype=float)
            stamp = 0.0
            if getattr(msg, "header", None) is not None:
                stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            callback(
                JointStateMsg(
                    name=list(msg.name),
                    position=np.asarray(msg.position, dtype=float),
                    velocity=velocity,
                    effort=None if effort.size == 0 else effort,
                    stamp=stamp,
                )
            )

        node.create_subscription(self._JointState, topic, _on_message, qos)

    def publish_command(
        self, topic: str, values: np.ndarray, *, qos_depth: int = 10
    ) -> None:
        node = self._require_node()
        publisher = self._publishers.get(topic)
        if publisher is None:
            publisher = node.create_publisher(
                self._Float64MultiArray, topic, self._QoSProfile(depth=int(qos_depth))
            )
            self._publishers[topic] = publisher
        msg = self._Float64MultiArray()
        msg.data = [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]
        publisher.publish(msg)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Optional controller switching
    # ------------------------------------------------------------------

    def switch_controller(
        self,
        *,
        start: Sequence[str],
        stop: Sequence[str] = (),
        strict: bool = True,
        timeout_s: float = 5.0,
    ) -> bool:
        """Call ``controller_manager/switch_controller`` (guarded, optional)."""
        try:  # pragma: no cover - requires a live controller_manager
            from controller_manager_msgs.srv import SwitchController

            node = self._require_node()
            client = node.create_client(SwitchController, "/controller_manager/switch_controller")
            if not client.wait_for_service(timeout_sec=min(float(timeout_s), 2.0)):
                return False
            request = SwitchController.Request()
            request.start_controllers = list(start)
            request.stop_controllers = list(stop)
            request.strictness = (
                SwitchController.Request.STRICT if strict else SwitchController.Request.BEST_EFFORT
            )
            request.start_asap = False
            request.timeout = float(timeout_s)
            future = client.call_async(request)
            self._rclpy.spin_until_future_complete(node, future, timeout_sec=float(timeout_s))
            response = future.result()
            return bool(response is not None and response.ok)
        except Exception:  # pragma: no cover - missing package / service
            return False


class Ros2Backend(RobotBackend):
    """A single-arm OpenArm backend over ros2_control topics."""

    name = "ros2"

    def __init__(
        self,
        spec: ArmSpec,
        *,
        transport: Ros2Transport | None = None,
        node_name: str = "openarm_left_deploy",
        joint_names: Sequence[str] | None = None,
        state_topic: str | None = DEFAULT_STATE_TOPIC,
        command_topic: str | None = None,
        controller_name: str = DEFAULT_CONTROLLER,
        mode: CommandMode = CommandMode.POSITION,
        qos_depth: int = 10,
        state_timeout: float = 0.25,
        namespace: str = "",
        enable_controller_switch: bool = False,
        controller_manager_service: str = "/controller_manager/switch_controller",
        connect_timeout: float | None = None,
    ):
        super().__init__(spec)
        if mode not in self.supported_modes:
            raise ValueError(
                f"ros2 backend does not support command mode {mode!r}; "
                f"supported: {[m.value for m in self.supported_modes]}"
            )
        self._mode = mode
        self._transport = transport
        self.node_name = str(node_name)
        self.namespace = str(namespace).strip("/")
        self.controller_name = str(controller_name)
        self.qos_depth = int(qos_depth)
        self.state_timeout = float(state_timeout)
        if self.state_timeout <= 0:
            raise ValueError("state_timeout must be positive")
        self.enable_controller_switch = bool(enable_controller_switch)
        self.controller_manager_service = str(controller_manager_service)
        self.connect_timeout = float(
            connect_timeout if connect_timeout is not None else max(2.0, 4.0 * self.state_timeout)
        )
        self.joint_names = self._resolve_joint_names(joint_names)
        self.state_topic = self._resolve_state_topic(state_topic)
        self.command_topic = str(command_topic) if command_topic else f"/{self.controller_name}/commands"
        self._last_state: RobotState | None = None
        self._last_names: tuple[str, ...] = ()
        self._missing: tuple[str, ...] = ()
        self._command_count = 0
        self._state_count = 0
        self._owned_transport = transport is None
        self._controller_message = ""

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    def _resolve_joint_names(self, joint_names: Sequence[str] | None) -> tuple[str, ...]:
        expected = tuple(self.spec.joint_names)
        if joint_names is None:
            return expected
        names = tuple(str(name) for name in joint_names)
        if names != expected:
            raise ValueError(
                "ros2 backend joint_names must match the arm specification exactly; "
                f"expected {list(expected)}, got {list(names)}"
            )
        return names

    def _resolve_state_topic(self, state_topic: str | None) -> str:
        if state_topic is None:
            return f"/{self.namespace}/joint_states" if self.namespace else DEFAULT_STATE_TOPIC
        topic = str(state_topic)
        if self.namespace and topic == DEFAULT_STATE_TOPIC:
            # Handle the bringup's namespaced state topic automatically.
            return f"/{self.namespace}/joint_states"
        return topic

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._connected:
            return
        if self._transport is None:
            self._transport = RclpyTransport(self.node_name, namespace=self.namespace)
        transport = self._transport
        transport.connect()
        transport.subscribe_joint_state(
            self.state_topic, self._on_joint_state, qos_depth=self.qos_depth
        )
        if self.enable_controller_switch:
            self._try_switch_controller()
        deadline = time.monotonic() + self.connect_timeout
        while self._last_state is None:
            if time.monotonic() > deadline:
                self._teardown_transport()
                raise TimeoutError(
                    f"no JointState received on {self.state_topic!r} within "
                    f"{self.connect_timeout:.1f} s; check that the bringup is running, the "
                    f"topic name, and the ROS_DOMAIN_ID of this process"
                )
            transport.spin_once(min(0.02, max(0.0, deadline - time.monotonic())))
        self._connected = True
        message = "ros2 connected"
        if self._controller_message:
            message += f"; {self._controller_message}"
        self._status = BackendStatus(connected=True, healthy=True, message=message)

    def _teardown_transport(self) -> None:
        if self._transport is not None:
            try:
                self._transport.shutdown()
            finally:
                if self._owned_transport:
                    self._transport = None

    def _try_switch_controller(self) -> None:
        switch = getattr(self._transport, "switch_controller", None)
        if switch is None:
            self._controller_message = "controller switch requested but the transport cannot do it"
            return
        try:
            ok = bool(
                switch(
                    start=[self.controller_name],
                    stop=[],
                    strict=False,
                    timeout_s=max(2.0, self.connect_timeout),
                )
            )
        except Exception as exc:  # pragma: no cover - live service
            ok = False
            self._controller_message = f"controller switch failed: {exc}"
        else:
            self._controller_message = (
                f"activated {self.controller_name}" if ok else f"could not activate {self.controller_name}"
            )

    def disconnect(self) -> None:
        self._teardown_transport()
        self._connected = False
        self._last_state = None
        self._status = BackendStatus(connected=False, healthy=False, message="disconnected")

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    @property
    def transport(self) -> Ros2Transport:
        if self._transport is None:
            raise RuntimeError("ros2 backend is not connected (no transport)")
        return self._transport

    def _on_joint_state(self, msg: JointStateMsg) -> None:
        if msg.position.size != len(msg.name):
            self._status = BackendStatus(
                connected=self._connected, healthy=False, message="JointState position/name size mismatch"
            )
            return
        indexes = self._match_indices(msg.name)
        if indexes is None:
            return
        q = msg.position[indexes]
        qd = msg.velocity[indexes] if msg.velocity.size == len(msg.name) else np.zeros_like(q)
        tau = None
        if msg.effort is not None and msg.effort.size == len(msg.name):
            tau = msg.effort[indexes]
        stamp = float(msg.stamp) if msg.stamp > 0.0 else self.time()
        self._last_names = tuple(msg.name)
        self._state_count += 1
        self._last_state = RobotState(
            q=q,
            qd=qd,
            tau=tau,
            timestamp=stamp,
            valid=True,
            extra={"joint_names": tuple(msg.name), "topic": self.state_topic},
        )
        if self._missing:
            self._missing = ()
            self._status = BackendStatus(connected=self._connected, healthy=True, message="ros2 state ok")

    def _match_indices(self, names: Sequence[str]) -> np.ndarray | None:
        """Map the message's joint names onto the arm's joint order."""
        available: dict[str, int] = {}
        for index, name in enumerate(names):
            for alias in self._aliases(str(name)):
                available.setdefault(alias, index)
        indexes = np.zeros(len(self.joint_names), dtype=int)
        missing: list[str] = []
        for position, expected in enumerate(self.joint_names):
            match = None
            for alias in self._aliases(expected):
                if alias in available:
                    match = available[alias]
                    break
            if match is None:
                missing.append(expected)
            else:
                indexes[position] = match
        if missing:
            self._missing = tuple(missing)
            self._status = BackendStatus(
                connected=self._connected,
                healthy=False,
                message=f"joint state is missing {list(missing)} on {self.state_topic}",
            )
            return None
        return indexes

    @staticmethod
    def _aliases(name: str) -> set[str]:
        name = str(name)
        stripped = name.lstrip("/").split("/")[-1]
        aliases = {name, stripped}
        if stripped.startswith("openarm_"):
            aliases.add(stripped[len("openarm_") :])
        return aliases

    def read(self) -> RobotState:
        now = self.time()
        if self._transport is not None:
            try:
                self._transport.spin_once(0.0)
            except Exception as exc:  # pragma: no cover - rclpy failure
                self._status = BackendStatus(
                    connected=self._connected, healthy=False, message=f"spin failed: {exc}"
                )
        if self._last_state is None:
            return RobotState(
                q=np.zeros(self.spec.n_joints),
                qd=np.zeros(self.spec.n_joints),
                tau=None,
                timestamp=now,
                valid=False,
                extra={"error": "no joint state received yet"},
            )
        last = self._last_state
        age = now - last.timestamp
        valid = age <= self.state_timeout
        if not valid:
            self._status = BackendStatus(
                connected=self._connected,
                healthy=False,
                message=f"state is stale by {age * 1e3:.1f} ms (limit {self.state_timeout * 1e3:.1f} ms)",
                last_state_age=age,
            )
        return RobotState(
            q=last.q.copy(),
            qd=last.qd.copy(),
            tau=None if last.tau is None else last.tau.copy(),
            timestamp=last.timestamp,
            valid=valid,
            extra=dict(last.extra, stale=not valid),
        )

    def write(self, command: JointCommand) -> None:
        if not self._connected or self._transport is None:
            raise RuntimeError("ros2 backend is not connected")
        if command.mode not in self.supported_modes:
            raise ValueError(f"ros2 backend does not support mode {command.mode!r}")
        if command.n_joints != self.spec.n_joints:
            raise ValueError(
                f"command has {command.n_joints} joints, expected {self.spec.n_joints}"
            )
        if command.feedforward is not None:
            raise ValueError(
                "the forward_command_controller interface accepts positions/velocities only; "
                "do not send a torque feed-forward through the ros2 backend"
            )
        values = np.asarray(command.values, dtype=float).reshape(-1)
        self._transport.publish_command(self.command_topic, values, qos_depth=self.qos_depth)
        self._mode = command.mode
        self._command_count += 1

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    @property
    def supported_modes(self) -> tuple[CommandMode, ...]:
        return (CommandMode.POSITION, CommandMode.VELOCITY)

    @property
    def command_mode(self) -> CommandMode:
        return self._mode

    @property
    def missing_joints(self) -> tuple[str, ...]:
        return self._missing

    @property
    def last_state_names(self) -> tuple[str, ...]:
        return self._last_names

    def time(self) -> float:
        if self._transport is None:
            return time.monotonic()
        try:
            return float(self._transport.now())
        except Exception:  # pragma: no cover - transport failure
            return time.monotonic()

    def describe(self) -> dict:
        info = super().describe()
        info.update(
            {
                "node_name": self.node_name,
                "namespace": self.namespace,
                "joint_names": list(self.joint_names),
                "state_topic": self.state_topic,
                "command_topic": self.command_topic,
                "controller": self.controller_name,
                "state_timeout_s": self.state_timeout,
                "qos_depth": self.qos_depth,
                "transport": type(self._transport).__name__ if self._transport else None,
                "states_received": self._state_count,
                "commands_sent": self._command_count,
            }
        )
        return info

    # ------------------------------------------------------------------
    # Optional controller-manager helper
    # ------------------------------------------------------------------

    def switch_controller(
        self,
        *,
        start: Sequence[str] | None = None,
        stop: Sequence[str] = (),
        strict: bool = True,
        timeout_s: float = 5.0,
    ) -> bool:
        """Ask ``controller_manager`` to activate a controller (optional).

        Returns ``False`` when the transport has no such capability or the
        service call fails, and never raises: controller switching is an
        operator convenience, not part of the control path.
        """
        if self._transport is None:
            return False
        switch = getattr(self._transport, "switch_controller", None)
        if switch is None:
            return False
        try:
            return bool(
                switch(
                    start=list(start if start is not None else [self.controller_name]),
                    stop=list(stop),
                    strict=bool(strict),
                    timeout_s=float(timeout_s),
                )
            )
        except Exception:  # pragma: no cover - live service
            return False


__all__ = [
    "DEFAULT_CONTROLLER",
    "DEFAULT_STATE_TOPIC",
    "JointStateMsg",
    "RclpyTransport",
    "Ros2Backend",
    "Ros2Transport",
]
