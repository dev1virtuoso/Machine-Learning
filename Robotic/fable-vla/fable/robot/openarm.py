"""OpenArm (ROS 2) robot backend.

The backend is written against a small adapter protocol
(:class:`fable.robot.ros2_types.Ros2AdapterProtocol`) so that:

* on the robot, :class:`Ros2Adapter` lazily imports ``rclpy`` inside ``connect()``
  and translates the dataclasses in :mod:`fable.robot.ros2_types` to/from real ROS
  messages;
* in tests (and desk-side dry runs), :class:`fable.robot.ros2_types.FakeRos2`
  provides in-memory pub/sub with a controllable clock.

Frames / units / conventions
----------------------------
* Joint commands are **radians**, ordered like ``capabilities.joint_names``
  (``<joint_prefix><ros_suffix>``, e.g. ``openarm_right_joint1``).
* ``RobotCommand.eef_delta`` is a **world/base frame** delta in metres
  (ROS REP-103: +X forward, +Y left, +Z up) — the same convention as
  :func:`fable.robot.kinematics.eef_delta_to_joints`.
* ``RobotCommand.gripper`` is normalised ``[0, 1]`` (0 = closed, 1 = open) and is
  converted to a finger-joint angle with the model's ``normalised_lower/upper``.
* ``read()`` computes the end-effector pose with **FK from the model**, not from
  TF.  ``scripts/openarm_smoke.py --execute`` compares FK against TF on the robot;
  if that comparison fails, the model file does not match the URDF on the
  controller and this backend must not be trusted.
* Published trajectory points use ``time_from_start = 1 / update_rate_hz``
  (10 ms at 100 Hz), i.e. one servo period, so a stream of single-point
  trajectories behaves as a position stream.
* ``healthy`` combines state freshness (``read_timeout_ms``), adapter errors and
  the latched e-stop.

Cameras
-------
``connect()`` subscribes to every topic in ``RobotConfig.camera_topics``
(``sensor_msgs/Image``) when an adapter is plugged in.  Decoding supports
``rgb8``/``bgr8``/``rgba8``/``bgra8``/``mono8`` without ``cv_bridge``; an
unsupported encoding is logged once and that camera is skipped.  First frames can
take a moment to arrive (driver startup, discovery), so ``render_observation()``
returns ``{}`` until a frame has been decoded — the engine treats that as "no
camera" and the policy should fail its own shape check loudly rather than run on
garbage.  The smoke script's preflight reports which cameras have produced frames.

Fail-closed behaviour
---------------------
* The default adapter's ``connect()`` raises
  :class:`~fable.deploy.api.BackendError` with a message pointing at
  ``docs/OPENARM.md`` when ROS 2 is unavailable; nothing pretends to work.
* ``connect()`` waits up to ``connect_timeout_s`` for the first ``/joint_states``
  and raises ``BackendError`` if none arrives.
* Invalid commands (wrong shape, NaN/inf) raise ``BackendError`` and are **not**
  published.  Joint targets are clamped to the model limits before publishing.
* Once an *internal* error occurs (adapter throws) the backend latches
  ``_faulted`` and `healthy` becomes false; the first failure raises
  ``BackendError`` and later ``send()`` calls return silently (the last command
  sticks) so a control tick is never raised at more than once.
* ``estop()`` publishes a hold trajectory at the current joint positions and
  latches; afterwards ``send()`` can only publish holds and ``read()`` keeps
  reporting ``healthy=False``.  Clearing requires ``reset_estop()`` (operator
  action) or a reconnect; nothing in this module resumes motion by itself.
* An IK failure for ``EEF_DELTA`` publishes a hold (never a bad joint target) and
  leaves the backend healthy.

**Hardware status:** this module is verified against :class:`FakeRos2` only.  No
physical OpenArm was available where it was written; everything claimed about real
robots must be re-verified with ``scripts/openarm_smoke.py --execute`` on the
robot.  The repo does not claim a hardware test happened.
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..deploy.api import (
    BackendError,
    ControlMode,
    Observation,
    RobotCapabilities,
    RobotCommand,
    RobotState,
)
from ..deploy.config import RobotConfig, SafetyConfig
from ..utils import get_logger
from .base import capabilities_from_model, load_robot_model
from .kinematics import ArmKinematics, ArmModel
from .ros2_types import (
    Float64MultiArray,
    Image,
    JointState,
    JointTrajectory,
    JointTrajectoryPoint,
    Ros2AdapterProtocol,
    decode_image,
    make_joint_trajectory,
)

__all__ = ["OpenArmBackend", "Ros2Adapter"]

log = get_logger("fable.robot.openarm")

_ROS_UNAVAILABLE = (
    "ROS 2 Python bindings (rclpy and the sensor_msgs/trajectory_msgs/std_msgs "
    "packages) are not importable: {error}.\\n"
    "The OpenArm backend needs ROS 2 Humble: install it, run "
    "`source /opt/ros/humble/setup.bash`, then reconnect. Off-robot development "
    "must use the mock backend (`robot.backend: mock`). "
    "See docs/OPENARM.md and scripts/openarm_smoke.py --dry-run."
)


# --------------------------------------------------------------------------------------
# Real adapter (lazy ROS 2 import)
# --------------------------------------------------------------------------------------
class _RosPublisher:
    """Thin wrapper translating a ros2_types dataclass into a real ROS message."""

    def __init__(self, adapter: "Ros2Adapter", ros_publisher: Any, msg_type: type) -> None:
        self._adapter = adapter
        self._publisher = ros_publisher
        self.msg_type = msg_type

    def publish(self, msg: Any) -> None:
        self._publisher.publish(self._adapter._to_ros(msg))


class Ros2Adapter:
    """Real ROS 2 adapter.  Imports ``rclpy`` only when a node is created."""

    def __init__(self) -> None:
        self._ros: Optional[SimpleNamespace] = None
        self._node: Any = None
        self._executor: Any = None
        self._initialised = False

    # -- lazy loading ------------------------------------------------------------------
    def _load(self) -> SimpleNamespace:
        if self._ros is not None:
            return self._ros
        try:  # pragma: no cover - exercised only on a machine with ROS 2
            import rclpy
            from builtin_interfaces.msg import Duration, Time
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from sensor_msgs.msg import Image as RosImage
            from sensor_msgs.msg import JointState as RosJointState
            from std_msgs.msg import Float64MultiArray as RosFloat64MultiArray
            from trajectory_msgs.msg import JointTrajectory as RosJointTrajectory
            from trajectory_msgs.msg import JointTrajectoryPoint as RosJointTrajectoryPoint
        except Exception as exc:  # ImportError or a broken ROS installation
            raise BackendError(_ROS_UNAVAILABLE.format(error=exc)) from exc
        self._ros = SimpleNamespace(
            rclpy=rclpy,
            Node=Node,
            SingleThreadedExecutor=SingleThreadedExecutor,
            Duration=Duration,
            Time=Time,
            RosImage=RosImage,
            RosJointState=RosJointState,
            RosFloat64MultiArray=RosFloat64MultiArray,
            RosJointTrajectory=RosJointTrajectory,
            RosJointTrajectoryPoint=RosJointTrajectoryPoint,
        )
        return self._ros

    def _require_node(self) -> SimpleNamespace:
        if self._node is None:
            raise BackendError("Ros2Adapter.create_node() must be called before using the adapter")
        return self._load()

    # -- adapter protocol --------------------------------------------------------------
    def create_node(self, name: str) -> Any:
        ros = self._load()
        if not self._initialised:
            if not ros.rclpy.ok():
                ros.rclpy.init(args=None)
            self._initialised = True
        self._node = ros.Node(str(name))
        self._executor = ros.SingleThreadedExecutor()
        self._executor.add_node(self._node)
        log.info("ROS 2 node %r created", name)
        return self._node

    def subscribe(self, topic: str, msg_type: type, callback: Callable[[Any], None]) -> Any:
        ros = self._require_node()
        real_type = self._real_type(msg_type)

        def _callback(ros_msg: Any) -> None:
            try:
                callback(self._from_ros(ros_msg, msg_type))
            except Exception:  # pragma: no cover - never kill the executor thread
                log.exception("ROS 2 callback for topic %s failed", topic)

        return self._node.create_subscription(real_type, topic, _callback, 10)

    def publisher(self, topic: str, msg_type: type, queue_size: int) -> _RosPublisher:
        ros = self._require_node()
        real_publisher = self._node.create_publisher(self._real_type(msg_type), topic, int(queue_size))
        return _RosPublisher(self, real_publisher, msg_type)

    def spin_once(self, timeout_s: float = 0.0) -> None:
        self._require_node()
        self._executor.spin_once(timeout_sec=max(0.0, float(timeout_s)))

    def now_ns(self) -> int:
        self._require_node()
        return int(self._node.get_clock().now().nanoseconds)

    def shutdown(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception:  # pragma: no cover
                log.exception("ROS 2 executor shutdown failed")
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:  # pragma: no cover
                log.exception("ROS 2 node destroy failed")
        self._node = None
        self._executor = None
        if self._initialised:  # pragma: no cover
            try:
                self._load().rclpy.try_shutdown()
            except Exception:
                log.exception("ROS 2 shutdown failed")

    # -- message constructors (protocol) ----------------------------------------------
    def make_joint_trajectory(
        self,
        joint_names: Sequence[str],
        points: Sequence[JointTrajectoryPoint],
        *,
        frame_id: str = "",
    ) -> JointTrajectory:
        stamp = self.now_ns() if self._node is not None else 0
        return make_joint_trajectory(joint_names, points, stamp_ns=stamp, frame_id=frame_id)

    def make_float64_multi_array(self, data: Sequence[float]) -> Float64MultiArray:
        return Float64MultiArray(data=[float(v) for v in data])

    # -- translation -------------------------------------------------------------------
    def _real_type(self, msg_type: type) -> Any:
        ros = self._load()
        mapping = {
            JointState: ros.RosJointState,
            Image: ros.RosImage,
            JointTrajectory: ros.RosJointTrajectory,
            Float64MultiArray: ros.RosFloat64MultiArray,
        }
        if msg_type not in mapping:  # pragma: no cover - programming error
            raise TypeError(f"no ROS 2 type mapping for {msg_type!r}")
        return mapping[msg_type]

    @staticmethod
    def _stamp_ns(stamp: Any) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _from_ros(self, ros_msg: Any, msg_type: type) -> Any:
        if msg_type is JointState:
            return JointState(
                name=list(ros_msg.name),
                position=list(ros_msg.position),
                velocity=list(ros_msg.velocity),
                effort=list(ros_msg.effort),
                header=Header(
                    stamp_ns=self._stamp_ns(ros_msg.header.stamp),
                    frame_id=str(ros_msg.header.frame_id),
                ),
            )
        if msg_type is Image:
            return Image(
                height=int(ros_msg.height),
                width=int(ros_msg.width),
                encoding=str(ros_msg.encoding),
                step=int(ros_msg.step),
                data=bytes(ros_msg.data),
                header=Header(
                    stamp_ns=self._stamp_ns(ros_msg.header.stamp),
                    frame_id=str(ros_msg.header.frame_id),
                ),
            )
        raise TypeError(f"unsupported inbound message type {msg_type!r}")  # pragma: no cover

    def _to_ros(self, msg: Any) -> Any:
        ros = self._load()
        if isinstance(msg, JointTrajectory):
            out = ros.RosJointTrajectory()
            out.header.stamp = ros.Time(sec=int(msg.header.stamp_ns) // 1_000_000_000,
                                       nanosec=int(msg.header.stamp_ns) % 1_000_000_000)
            out.header.frame_id = str(msg.header.frame_id)
            out.joint_names = [str(n) for n in msg.joint_names]
            out.points = []
            for point in msg.points:
                ros_point = ros.RosJointTrajectoryPoint()
                ros_point.positions = [float(v) for v in point.positions]
                if point.velocities is not None:
                    ros_point.velocities = [float(v) for v in point.velocities]
                ns = int(point.time_from_start_ns)
                ros_point.time_from_start = ros.Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
                out.points.append(ros_point)
            return out
        if isinstance(msg, Float64MultiArray):
            out = ros.RosFloat64MultiArray()
            out.data = [float(v) for v in msg.data]
            return out
        raise TypeError(f"unsupported outbound message type {type(msg).__name__}")  # pragma: no cover


# --------------------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------------------
class OpenArmBackend:
    """``RobotBackend`` for the OpenArm 7-DoF arm over ROS 2.

    Parameters
    ----------
    cfg:
        Deployment robot config (topics, joint prefix, timeouts, control mode).
    adapter:
        Optional :class:`Ros2AdapterProtocol` implementation.  ``None`` (default)
        creates a :class:`Ros2Adapter` inside ``connect()``; tests inject
        :class:`~fable.robot.ros2_types.FakeRos2`.
    model:
        Optional pre-loaded :class:`ArmModel` (defaults to ``cfg.arm_model``).
    safety:
        Optional :class:`~fable.deploy.config.SafetyConfig`; only its
        ``joint_margin_rad`` is used here (the supervisor owns the envelope).
    clock_ns:
        Fallback monotonic clock when the adapter cannot provide ``now_ns``.
    """

    name = "openarm"

    def __init__(
        self,
        cfg: RobotConfig,
        adapter: Optional[Ros2AdapterProtocol] = None,
        *,
        model: Optional[ArmModel] = None,
        safety: Optional[SafetyConfig] = None,
        clock_ns: Optional[Callable[[], int]] = None,
    ) -> None:
        if not isinstance(cfg, RobotConfig):
            raise TypeError(f"OpenArmBackend expects a RobotConfig, got {type(cfg).__name__}")
        self.cfg = cfg
        self.model: ArmModel = model or load_robot_model(cfg)
        self.kinematics = ArmKinematics(self.model)
        self.capabilities: RobotCapabilities = capabilities_from_model(self.model, cfg, update_rate_hz=100.0)
        self.safety = safety or SafetyConfig()

        self._adapter = adapter
        self._owns_adapter = adapter is None
        self._fallback_clock = clock_ns or time.monotonic_ns
        self._lock = threading.RLock()

        self._node: Any = None
        self._arm_publisher: Any = None
        self._command_publisher: Any = None
        self._gripper_publisher: Any = None
        self._state_subscription: Any = None
        self._camera_subscriptions: List[Any] = []

        self._joint_names: Tuple[str, ...] = tuple(self.capabilities.joint_names)
        self._gripper_joint = str(self.capabilities.gripper_joint)
        self._joint_state: Optional[JointState] = None
        self._joint_state_ns = 0
        self._last_state: Optional[RobotState] = None
        self._last_target: Optional[np.ndarray] = None
        self._images: Dict[str, np.ndarray] = {}
        self._camera_frames: Dict[str, int] = {name: 0 for name in cfg.camera_topics}
        self._camera_warned: set = set()

        self._connected = False
        self._healthy = False
        self._faulted = False
        self._estop_latched = False
        self._error_count = 0
        self._stale_notified = False
        self._stale_send_notified = False
        self._published_count = 0
        self._hold_count = 0
        self._ik_failures = 0
        self._read_timeout_ms = float(cfg.read_timeout_ms)
        self._servo_period_ns = int(round(1e9 / max(float(self.capabilities.update_rate_hz), 1e-6)))

    # -- properties --------------------------------------------------------------------
    @property
    def healthy(self) -> bool:
        with self._lock:
            if not self._connected or self._faulted or self._estop_latched:
                return False
            if self._joint_state is None or self._joint_state_ns <= 0:
                return False
            age_ms = self._state_age_ms()
            if age_ms > self._read_timeout_ms:
                self._healthy = False
                return False
            return bool(self._healthy)

    @property
    def estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def camera_frames(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._camera_frames)

    # -- lifecycle ---------------------------------------------------------------------
    def connect(self) -> None:
        """Create the ROS 2 node, subscribe/publish, and wait for the first state."""
        with self._lock:
            if self._connected:
                return
            adapter = self._adapter
            if adapter is None:
                adapter = Ros2Adapter()
                self._adapter = adapter
            try:
                self._node = adapter.create_node("fable_openarm")
            except BackendError:
                raise
            except Exception as exc:
                raise BackendError(
                    f"OpenArm backend could not create a ROS 2 node: {exc}. See docs/OPENARM.md."
                ) from exc
            self._arm_publisher = adapter.publisher(self.cfg.controller_topic, JointTrajectory, 10)
            if self.cfg.command_topic:
                self._command_publisher = adapter.publisher(self.cfg.command_topic, Float64MultiArray, 10)
            if self.cfg.gripper_topic and self.model.gripper is not None:
                self._gripper_publisher = adapter.publisher(self.cfg.gripper_topic, JointTrajectory, 10)
            self._state_subscription = adapter.subscribe(self.cfg.state_topic, JointState, self._on_joint_state)
            self._subscribe_cameras(adapter)
            self._connected = True
            self._faulted = False
            self._healthy = True
            self._stale_notified = False

        timeout_s = float(self.cfg.connect_timeout_s)
        deadline = time.monotonic() + max(0.0, timeout_s)
        got_state = False
        while time.monotonic() < deadline:
            try:
                self._adapter.spin_once(0.02)
            except Exception as exc:  # pragma: no cover - adapter failure during connect
                self._fail_locked(f"ROS 2 spin failed during connect: {exc}")
                raise BackendError(f"OpenArm connect failed: ROS 2 spin error: {exc}") from exc
            with self._lock:
                got_state = self._joint_state is not None and self._joint_state_ns > 0
            if got_state:
                break
        if not got_state:
            self._cleanup_failed_connect()
            with self._lock:
                self._healthy = False
            raise BackendError(
                f"OpenArm connect: no joint state received on {self.cfg.state_topic!r} within "
                f"{timeout_s:.1f}s. Is ros2_control running and the topic remapped? See docs/OPENARM.md."
            )
        log.info(
            "OpenArm backend connected: %d joints, controllers %r%s",
            self.model.dof,
            self.cfg.controller_topic,
            f", command topic {self.cfg.command_topic!r}" if self.cfg.command_topic else "",
        )

    def _cleanup_failed_connect(self) -> None:
        """Drop the node/publishers after a failure so a retry starts clean."""
        with self._lock:
            self._connected = False
            self._node = None
            self._arm_publisher = None
            self._command_publisher = None
            self._gripper_publisher = None
            self._state_subscription = None
            self._camera_subscriptions = []
            adapter = self._adapter
            owned = self._owns_adapter
        if owned and adapter is not None:
            try:
                adapter.shutdown()
            except Exception:  # pragma: no cover
                log.exception("OpenArm adapter shutdown after failed connect failed")
        with self._lock:
            self._adapter = None if owned else self._adapter

    def close(self) -> None:
        """Stop publishing and shut the adapter down (idempotent, never raises)."""
        try:
            with self._lock:
                connected = self._connected
                adapter = self._adapter
                owned = self._owns_adapter
                self._connected = False
                self._healthy = False
                self._joint_state = None
                self._last_state = None
                self._images = {}
                self._camera_subscriptions = []
        except Exception:  # pragma: no cover - close must never raise
            log.exception("OpenArm close: failed to clear backend state")
            return
        if connected and adapter is not None and owned:
            try:
                adapter.shutdown()
            except Exception:  # pragma: no cover
                log.exception("OpenArm adapter shutdown failed")

    # -- observations ------------------------------------------------------------------
    def read(self) -> RobotState:
        """Return the latest coherent state from ``/joint_states``.

        Pumps the adapter once (non-blocking) and enforces ``read_timeout_ms``
        freshness.  If the state is stale, an unhealthy state with the last known
        values is returned (it does not raise: the control loop must be able to
        command a hold).
        """
        self._require_connected()
        try:
            self._adapter.spin_once(0.0)
        except Exception as exc:  # pragma: no cover - adapter/executor failure
            self._fail_locked(f"ROS 2 spin failed: {exc}")
            raise BackendError(f"OpenArm read failed: ROS 2 spin error: {exc}") from exc

        with self._lock:
            message = self._joint_state
            message_ns = self._joint_state_ns
            previous = self._last_state
            faulted = self._faulted or self._estop_latched
            age_ms = self._state_age_ms()
        if message is None:
            raise BackendError(
                f"OpenArm read: no joint state received yet on {self.cfg.state_topic!r}"
            )
        stale = age_ms > self._read_timeout_ms
        if stale:
            with self._lock:
                self._healthy = False
            if not self._stale_notified:
                self._stale_notified = True
                log.warning(
                    "OpenArm state is stale (%.1f ms > %.1f ms): holding", age_ms, self._read_timeout_ms
                )
        else:
            with self._lock:
                self._stale_notified = False
                self._stale_send_notified = False
                if not (self._faulted or self._estop_latched):
                    self._healthy = True  # fresh data restores health after a stale episode

        try:
            joints, velocity, effort, gripper = self._map_joint_state(message)
        except BackendError as exc:
            # a joint name / layout mismatch is a configuration fault: never publish
            self._fail_locked(f"joint-state mapping failed: {exc}")
            raise
        if not np.all(np.isfinite(joints)):
            self._fail_locked("non-finite joint positions in /joint_states")
            raise BackendError("OpenArm read: /joint_states contains NaN/inf (fail-closed)")
        pos, rot = self.kinematics.forward(joints)
        healthy_state = bool(self.healthy) and not stale and not faulted
        state = RobotState(
            timestamp_ns=int(message_ns),
            joints=joints,
            joint_velocity=velocity,
            joint_effort=effort,
            eef_position=pos,
            eef_rotation=rot,
            gripper=gripper,
            healthy=healthy_state,
            extra={
                "state_age_ms": float(age_ms),
                "joint_state_dof": float(joints.size),
                "camera_frames": float(sum(self._camera_frames.values())),
            },
        )
        with self._lock:
            self._last_state = state
        return state

    # -- commands ----------------------------------------------------------------------
    def send(self, command: RobotCommand) -> None:
        """Publish one command (holds only after an e-stop; NaN/inf never published)."""
        self._require_connected()
        if not isinstance(command, RobotCommand):
            raise TypeError(f"send expects a RobotCommand, got {type(command).__name__}")
        with self._lock:
            if self._estop_latched:
                self._publish_hold_locked("estop_latched")
                return
            if self._faulted:
                # fail-closed: the last command sticks and a tick is not raised twice
                return
        try:
            self._send_command(command)
        except BackendError:
            raise
        except Exception as exc:  # pragma: no cover - adapter/publisher failure
            self._fail_locked(f"publish failed: {exc}")
            raise BackendError(f"OpenArm send failed: {exc}") from exc

    def estop(self, reason: str = "") -> None:
        """Publish a hold trajectory at the current positions and latch the e-stop."""
        with self._lock:
            self._estop_latched = True
            self._healthy = False
        log.error("OPENARM E-STOP: %s", reason or "operator")
        try:
            with self._lock:
                self._publish_hold_locked("estop")
        except Exception:  # pragma: no cover - never let the e-stop path raise
            log.exception("OpenArm e-stop hold publish failed")

    def reset_estop(self, reason: str = "") -> None:
        """Clear the latched e-stop (explicit operator action; does not move the arm)."""
        with self._lock:
            if not self._estop_latched:
                return
            self._estop_latched = False
            self._faulted = False
        log.warning("OpenArm e-stop reset by operator (%s)", reason or "manual")

    # -- observations (control-loop extension) ----------------------------------------
    def read_observation(
        self,
        instruction: str = "",
        episode_step: int = 0,
        task_index: int = -1,
    ) -> Observation:
        """One coherent :class:`Observation`: latest state + latest camera frames.

        Optional backend extension used by the deployment control loop
        (``ControlLoop._OBSERVATION_METHODS``).  It never raises because of
        *missing images*: before the first camera frame arrives ``images`` is ``{}``
        and the caller logs it.  A genuine state failure (not connected, no
        ``/joint_states`` ever received) still raises
        :class:`~fable.deploy.api.BackendError`.
        """
        state = self.read()
        return Observation(
            images=self.render_observation(),
            state=state,
            instruction=instruction,
            episode_step=int(episode_step),
            wall_ns=self._now_ns(),
            task_index=int(task_index),
        )

    # -- cameras -----------------------------------------------------------------------
    def render_observation(self) -> Dict[str, np.ndarray]:
        """Latest camera frames as ``(H, W, 3) uint8`` RGB, keyed by camera name.

        Returns ``{}`` until at least one frame has been decoded.  Treat the arrays
        as read-only (a new frame replaces the reference, it is never mutated).
        """
        self._require_connected()
        with self._lock:
            return {name: frame for name, frame in self._images.items()}

    # -- internals ---------------------------------------------------------------------
    def _send_command(self, command: RobotCommand) -> None:
        mode = command.mode
        if mode not in self.capabilities.control_modes:
            raise BackendError(f"OpenArm backend does not support control mode {mode!r}")
        scale = float(np.clip(getattr(command, "velocity_scale", 1.0), 0.0, 1.0))
        if scale <= 0.0:
            with self._lock:
                self._publish_hold_locked("zero_velocity_scale")
            return

        if mode == ControlMode.JOINT_POSITION:
            target = self._finite_vector(command.joints, self.model.dof, "joints")
        elif mode == ControlMode.EEF_DELTA:
            delta = self._finite_vector(command.eef_delta, 3, "eef_delta")
            state = self._fresh_state_or_hold()
            if state is None:
                return
            from .kinematics import eef_delta_to_joints

            result = eef_delta_to_joints(delta * scale, state.joints, self.model, gain=1.0)
            if not result.ok:
                self._ik_failures += 1
                log.warning(
                    "OpenArm EEF_DELTA IK failed (pos err %.2e, rot err %.2e): publishing hold",
                    result.pos_error,
                    result.rot_error,
                )
                with self._lock:
                    self._publish_hold_locked("ik_failed")
                return
            target = result.q
        else:  # pragma: no cover - guarded above
            raise BackendError(f"OpenArm backend does not support control mode {mode!r}")

        target = self._clamp_joints(target)
        with self._lock:
            self._publish_joint_target_locked(target)
            if command.gripper is not None:
                self._publish_gripper_locked(command.gripper)

    def _fresh_state_or_hold(self) -> Optional[RobotState]:
        """Return a fresh state for Cartesian conversion, or hold/no-op once."""
        with self._lock:
            state = self._last_state
        if state is None:
            try:
                state = self.read()  # first tick after connect: populate FK state
            except BackendError:
                state = None
        age_ms = self._state_age_ms()
        if state is None or age_ms > self._read_timeout_ms:
            with self._lock:
                self._healthy = False
                already = self._stale_send_notified
                self._stale_send_notified = True
            if already:
                return None  # fail-closed: no publish, do not raise twice
            raise BackendError(
                "OpenArm EEF_DELTA needs a fresh /joint_states state to run IK "
                f"(age {age_ms:.1f} ms > {self._read_timeout_ms:.1f} ms); holding instead"
            )
        with self._lock:
            self._stale_notified = False
            self._stale_send_notified = False
        return state

    def _publish_joint_target_locked(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.size != self.model.dof or not np.all(np.isfinite(target)):
            raise BackendError("refusing to publish a non-finite / wrong-length joint target")
        if self._command_publisher is not None:
            message = self._adapter.make_float64_multi_array(target.tolist())
            self._command_publisher.publish(message)
        else:
            point = JointTrajectoryPoint(
                positions=target.tolist(),
                time_from_start_ns=self._servo_period_ns,
            )
            message = self._adapter.make_joint_trajectory(self._joint_names, [point])
            self._arm_publisher.publish(message)
        self._last_target = target.copy()
        self._published_count += 1

    def _publish_gripper_locked(self, gripper: Any) -> None:
        try:
            value = float(gripper)
        except (TypeError, ValueError) as exc:
            raise BackendError(f"gripper command must be numeric, got {gripper!r}") from exc
        if not math.isfinite(value):
            raise BackendError("gripper command must be finite")
        if self._gripper_publisher is None or self.model.gripper is None:
            return
        angle = self.model.gripper.normalised_to_joint(float(np.clip(value, 0.0, 1.0)))
        joint_name = f"{self.cfg.joint_prefix}{self.model.gripper.ros_suffix}"
        point = JointTrajectoryPoint(positions=[angle], time_from_start_ns=self._servo_period_ns)
        message = self._adapter.make_joint_trajectory((joint_name,), [point])
        self._gripper_publisher.publish(message)

    def _publish_hold_locked(self, reason: str) -> None:
        """Publish a hold at the current (or last commanded) joint positions."""
        if not self._connected:
            return
        with self._lock:
            state = self._last_state
            target = None if state is None else np.asarray(state.joints, dtype=np.float64)
            if target is None or target.size != self.model.dof or not np.all(np.isfinite(target)):
                target = self._last_target
            if target is None:
                target = np.clip(self.model.nominal_posture, self.model.lower_limits, self.model.upper_limits)
        self._publish_joint_target_locked(self._clamp_joints(target))
        self._hold_count += 1
        log.info("OpenArm hold published (%s)", reason)

    def _clamp_joints(self, target: np.ndarray) -> np.ndarray:
        margin = float(getattr(self.safety, "joint_margin_rad", 0.0))
        lower = self.model.lower_limits + margin
        upper = self.model.upper_limits - margin
        return np.clip(np.asarray(target, dtype=np.float64).reshape(-1), lower, upper)

    def _map_joint_state(self, message: JointState) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        names = list(message.name)
        positions = list(message.position)
        if len(positions) != len(names):
            raise BackendError(
                f"OpenArm: JointState position length {len(positions)} != name length {len(names)}"
            )
        index: Dict[str, int] = {name: i for i, name in enumerate(names)}
        joints = np.zeros(self.model.dof, dtype=np.float64)
        for i, expected in enumerate(self._joint_names):
            index_i = index.get(expected)
            if index_i is None:
                index_i = self._suffix_lookup(index, self.model.joints[i].ros_suffix)
            if index_i is None:
                raise BackendError(
                    f"OpenArm: joint {expected!r} missing from {self.cfg.state_topic!r}; "
                    f"received {names[:10]} (check robot.joint_prefix)"
                )
            joints[i] = positions[index_i]
        velocity = self._map_optional(message.velocity, names, index)
        effort = self._map_optional(message.effort, names, index)
        gripper = self._map_gripper(positions, names, index)
        return joints, velocity, effort, gripper

    def _map_optional(self, values: Sequence[float], names: Sequence[str], index: Dict[str, int]) -> np.ndarray:
        out = np.zeros(self.model.dof, dtype=np.float64)
        if not values:
            return out
        for i, expected in enumerate(self._joint_names):
            index_i = index.get(expected)
            if index_i is None:
                index_i = self._suffix_lookup(index, self.model.joints[i].ros_suffix)
            if index_i is not None and index_i < len(values):
                out[i] = float(values[index_i])
        return out

    def _map_gripper(self, positions: Sequence[float], names: Sequence[str], index: Dict[str, int]) -> float:
        if self.model.gripper is None:
            return 0.0
        expected = f"{self.cfg.joint_prefix}{self.model.gripper.ros_suffix}"
        index_i = index.get(expected)
        if index_i is None:
            index_i = self._suffix_lookup(index, self.model.gripper.ros_suffix)
        if index_i is None or index_i >= len(positions):
            return 0.0
        return self.model.gripper.joint_to_normalised(float(positions[index_i]))

    @staticmethod
    def _suffix_lookup(index: Dict[str, int], suffix: str) -> Optional[int]:
        matches = [i for name, i in index.items() if name == suffix or name.endswith(suffix)]
        return matches[0] if len(matches) == 1 else None

    def _on_joint_state(self, message: Any) -> None:
        if not isinstance(message, JointState):  # pragma: no cover - defensive
            return
        stamp = int(message.header.stamp_ns)
        if stamp <= 0:
            stamp = self._now_ns()
        with self._lock:
            self._joint_state = message
            self._joint_state_ns = stamp

    def _subscribe_cameras(self, adapter: Ros2AdapterProtocol) -> None:
        for name, topic in dict(self.cfg.camera_topics).items():
            try:
                subscription = adapter.subscribe(
                    str(topic), Image, lambda msg, camera=str(name): self._on_image(camera, msg)
                )
                self._camera_subscriptions.append(subscription)
            except Exception as exc:  # fail-soft: cameras are not safety-critical
                log.warning("OpenArm: could not subscribe to camera %r (%s): %s", name, topic, exc)

    def _on_image(self, camera: str, message: Any) -> None:
        if not isinstance(message, Image):  # pragma: no cover - defensive
            return
        try:
            frame = decode_image(message)
        except ValueError as exc:
            encoding = str(getattr(message, "encoding", "?"))
            key = f"{camera}:{encoding}"
            if key not in self._camera_warned:
                self._camera_warned.add(key)
                log.warning("OpenArm: skipping camera %r frame (%s)", camera, exc)
            return
        with self._lock:
            self._images[camera] = frame
            self._camera_frames[camera] = self._camera_frames.get(camera, 0) + 1

    # -- small helpers -----------------------------------------------------------------
    def _now_ns(self) -> int:
        adapter = self._adapter
        if adapter is not None:
            try:
                return int(adapter.now_ns())
            except Exception:  # pragma: no cover - adapter clock failure
                pass
        return int(self._fallback_clock())

    def _state_age_ms(self) -> float:
        with self._lock:
            stamp = self._joint_state_ns
        if stamp <= 0:
            return float("inf")
        return max(0.0, (self._now_ns() - stamp) / 1e6)

    def _fail_locked(self, reason: str) -> None:
        with self._lock:
            self._faulted = True
            self._healthy = False
            self._error_count += 1
        log.error("OpenArm backend fault: %s", reason)

    def _require_connected(self) -> None:
        with self._lock:
            connected = self._connected
        if not connected:
            raise BackendError("OpenArm backend is not connected; call connect() first")

    def _finite_vector(self, value: Any, size: int, what: str) -> np.ndarray:
        if value is None:
            raise BackendError(f"{what} is required for this control mode")
        try:
            array = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise BackendError(f"{what} must be numeric") from exc
        if array.size != size:
            raise BackendError(f"{what} must have {size} components, got {array.size}")
        if not np.all(np.isfinite(array)):
            raise BackendError(f"{what} contains NaN/inf; refusing to publish (fail-closed)")
        return array

    # -- telemetry ---------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """JSON-safe status summary (telemetry / smoke script)."""
        with self._lock:
            return {
                "backend": self.name,
                "connected": bool(self._connected),
                "healthy": bool(self.healthy),
                "estop_latched": bool(self._estop_latched),
                "faulted": bool(self._faulted),
                "state_age_ms": float(self._state_age_ms()),
                "state_topic": self.cfg.state_topic,
                "controller_topic": self.cfg.controller_topic,
                "command_topic": self.cfg.command_topic,
                "published": int(self._published_count),
                "holds": int(self._hold_count),
                "ik_failures": int(self._ik_failures),
                "camera_frames": dict(self._camera_frames),
            }
