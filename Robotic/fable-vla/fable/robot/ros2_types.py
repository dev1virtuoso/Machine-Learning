"""Plain-dataclass stand-ins for the ROS 2 messages the OpenArm backend uses.

No ``rclpy`` import happens in this module (nor anywhere else at import time), so
the robot layer loads on a laptop with no ROS 2 installation.  The real adapter
(:class:`fable.robot.openarm.Ros2Adapter`) translates these shapes to/from the
actual ROS messages inside :class:`OpenArmBackend`.

Message semantics
-----------------
* ``Header.stamp_ns``: nanoseconds.  Inbound messages use the ROS clock (which the
  real adapter maps from ``builtin_interfaces/Time``); test doubles use whatever
  monotonic clock the :class:`FakeRos2` adapter exposes.
* ``JointState.position`` / ``velocity`` / ``effort``: radians, rad/s, Nm, in the
  order given by ``name``.  Inbound values are *not* validated here (a broken
  driver must be detected by the backend, not crash the subscription callback);
  outbound command messages *are* validated: no NaN/inf can be constructed.
* ``JointTrajectoryPoint.time_from_start_ns``: nanoseconds.
* :class:`Image`: ``data`` is the raw buffer (``bytes`` or a ``uint8`` array),
  row-major ``height x width`` with row stride ``step``; supported encodings are
  ``rgb8``, ``bgr8``, ``rgba8``, ``bgra8`` and ``mono8``.

``FakeRos2`` is an in-memory adapter: synchronous pub/sub, latched delivery to
late subscribers (like a 100 Hz topic delivering its next sample), an adjustable
clock for freshness tests, and plain lists for inspection.  It is only for tests
and desk-side dry runs — it is not a ROS 2 implementation.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

__all__ = [
    "Header",
    "JointState",
    "JointTrajectoryPoint",
    "JointTrajectory",
    "Float64MultiArray",
    "Image",
    "SUPPORTED_IMAGE_ENCODINGS",
    "decode_image",
    "make_joint_state",
    "make_joint_trajectory",
    "Ros2AdapterProtocol",
    "FakeNode",
    "FakePublisher",
    "FakeSubscription",
    "FakeRos2",
]

SUPPORTED_IMAGE_ENCODINGS: Tuple[str, ...] = ("rgb8", "bgr8", "rgba8", "bgra8", "mono8")


def _finite(values: Sequence[float], what: str) -> List[float]:
    out: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{what} must be numeric, got {value!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"{what} must be finite, got {number!r} (refusing to publish NaN/inf)")
        out.append(number)
    return out


# --------------------------------------------------------------------------------------
# Message shapes
# --------------------------------------------------------------------------------------
@dataclass
class Header:
    """``std_msgs/Header`` without the ROS type."""

    stamp_ns: int = 0
    frame_id: str = ""


@dataclass
class JointState:
    """``sensor_msgs/JointState``.  Inbound only; values are not validated here."""

    name: List[str] = field(default_factory=list)
    position: List[float] = field(default_factory=list)
    velocity: List[float] = field(default_factory=list)
    effort: List[float] = field(default_factory=list)
    header: Header = field(default_factory=Header)

    def __post_init__(self) -> None:
        self.name = [str(n) for n in self.name]
        self.position = [float(v) for v in self.position]
        self.velocity = [float(v) for v in self.velocity]
        self.effort = [float(v) for v in self.effort]
        if not isinstance(self.header, Header):
            raise TypeError("JointState.header must be a Header")
        if self.position and self.name and len(self.position) != len(self.name):
            raise ValueError("JointState.position and .name must have the same length")


@dataclass
class JointTrajectoryPoint:
    """``trajectory_msgs/JointTrajectoryPoint`` (positions mandatory, no NaN)."""

    positions: List[float] = field(default_factory=list)
    velocities: Optional[List[float]] = None
    accelerations: Optional[List[float]] = None
    time_from_start_ns: int = 0

    def __post_init__(self) -> None:
        self.positions = _finite(self.positions, "JointTrajectoryPoint.positions")
        if self.velocities is not None:
            self.velocities = _finite(self.velocities, "JointTrajectoryPoint.velocities")
        if self.accelerations is not None:
            self.accelerations = _finite(self.accelerations, "JointTrajectoryPoint.accelerations")
        if int(self.time_from_start_ns) < 0:
            raise ValueError("time_from_start_ns must be non-negative")
        self.time_from_start_ns = int(self.time_from_start_ns)


@dataclass
class JointTrajectory:
    """``trajectory_msgs/JointTrajectory`` (outbound; refuses NaN/inf)."""

    joint_names: List[str] = field(default_factory=list)
    points: List[JointTrajectoryPoint] = field(default_factory=list)
    header: Header = field(default_factory=Header)

    def __post_init__(self) -> None:
        self.joint_names = [str(n) for n in self.joint_names]
        if not isinstance(self.header, Header):
            raise TypeError("JointTrajectory.header must be a Header")
        self.points = [
            point if isinstance(point, JointTrajectoryPoint) else JointTrajectoryPoint(**dict(point))
            for point in self.points
        ]
        for point in self.points:
            if self.joint_names and len(point.positions) != len(self.joint_names):
                raise ValueError(
                    "each trajectory point must carry exactly one position per joint name "
                    f"({len(self.joint_names)} names, {len(point.positions)} positions)"
                )


@dataclass
class Float64MultiArray:
    """``std_msgs/Float64MultiArray`` (outbound; refuses NaN/inf)."""

    data: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = _finite(self.data, "Float64MultiArray.data")


@dataclass
class Image:
    """``sensor_msgs/Image`` for the wrist/scene cameras (outbound never; inbound)."""

    height: int = 0
    width: int = 0
    encoding: str = "rgb8"
    step: int = 0
    data: Any = b""
    header: Header = field(default_factory=Header)

    def __post_init__(self) -> None:
        self.height = int(self.height)
        self.width = int(self.width)
        self.step = int(self.step)
        self.encoding = str(self.encoding)


# --------------------------------------------------------------------------------------
# Construction helpers
# --------------------------------------------------------------------------------------
def make_joint_state(
    names: Sequence[str],
    positions: Sequence[float],
    *,
    stamp_ns: int = 0,
    velocities: Optional[Sequence[float]] = None,
    efforts: Optional[Sequence[float]] = None,
    frame_id: str = "",
) -> JointState:
    """Build a :class:`JointState` with a header stamp (inbound helper for tests)."""
    return JointState(
        name=[str(n) for n in names],
        position=[float(v) for v in positions],
        velocity=[float(v) for v in (velocities or [])],
        effort=[float(v) for v in (efforts or [])],
        header=Header(stamp_ns=int(stamp_ns), frame_id=frame_id),
    )


def make_joint_trajectory(
    joint_names: Sequence[str],
    points: Sequence[JointTrajectoryPoint],
    *,
    stamp_ns: int = 0,
    frame_id: str = "",
) -> JointTrajectory:
    """Build a :class:`JointTrajectory` with a header stamp (outbound helper)."""
    return JointTrajectory(
        joint_names=[str(n) for n in joint_names],
        points=list(points),
        header=Header(stamp_ns=int(stamp_ns), frame_id=frame_id),
    )


def _image_flat_data(data: Any) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return np.ascontiguousarray(data.astype(np.uint8, copy=False)).reshape(-1)
    if isinstance(data, memoryview):
        data = data.tobytes()
    if isinstance(data, (bytes, bytearray)):
        return np.frombuffer(data, dtype=np.uint8)
    raise ValueError(f"unsupported image buffer type {type(data).__name__}")


def decode_image(msg: Image) -> np.ndarray:
    """Decode a :class:`Image` into ``(H, W, 3) uint8`` RGB.

    Handles ``rgb8`` / ``bgr8`` / ``rgba8`` / ``bgra8`` / ``mono8`` and a row
    stride (``step``) larger than ``width * channels`` (a common padded-buffer
    case).  Raises ``ValueError`` for an unsupported encoding or an inconsistent
    buffer; the caller logs once and skips that camera.
    """
    height, width = int(msg.height), int(msg.width)
    if height <= 0 or width <= 0:
        raise ValueError(f"image has invalid size {width}x{height}")
    encoding = str(msg.encoding).lower()
    if encoding not in SUPPORTED_IMAGE_ENCODINGS:
        raise ValueError(
            f"unsupported image encoding {msg.encoding!r}; expected one of {SUPPORTED_IMAGE_ENCODINGS}"
        )
    channels = 1 if encoding == "mono8" else (4 if encoding in ("rgba8", "bgra8") else 3)
    row_bytes = width * channels
    step = int(msg.step) if int(msg.step) > 0 else row_bytes
    if step < row_bytes:
        raise ValueError(f"image step {step} is smaller than one row ({row_bytes} bytes)")
    flat = _image_flat_data(msg.data)
    needed = step * (height - 1) + row_bytes
    if flat.size < needed:
        raise ValueError(f"image buffer has {flat.size} bytes, need at least {needed}")
    rows = flat[: step * height].reshape(height, step)[:, :row_bytes].reshape(height, width, channels)
    if encoding in ("bgr8", "bgra8"):
        rows = rows[:, :, [2, 1, 0]]
    elif encoding == "mono8":
        rows = np.repeat(rows, 3, axis=2)
    else:
        rows = rows[:, :, :3]
    return np.ascontiguousarray(rows)


# --------------------------------------------------------------------------------------
# Adapter protocol
# --------------------------------------------------------------------------------------
@runtime_checkable
class Ros2AdapterProtocol(Protocol):
    """The seam between the backend and ROS 2 (or an in-memory test double).

    ``subscribe``/``publisher`` take the *dataclass* message type from this
    module; the adapter is responsible for translating to/from real ROS messages.
    ``spin_once`` may be a no-op (the fake delivers synchronously); the backend
    calls it without holding its own lock.
    """

    def create_node(self, name: str) -> Any: ...

    def subscribe(self, topic: str, msg_type: type, callback: Callable[[Any], None]) -> Any: ...

    def publisher(self, topic: str, msg_type: type, queue_size: int) -> Any: ...

    def spin_once(self, timeout_s: float = 0.0) -> None: ...

    def now_ns(self) -> int: ...

    def shutdown(self) -> None: ...

    def make_joint_trajectory(
        self,
        joint_names: Sequence[str],
        points: Sequence[JointTrajectoryPoint],
        *,
        frame_id: str = "",
    ) -> JointTrajectory: ...

    def make_float64_multi_array(self, data: Sequence[float]) -> Float64MultiArray: ...


# --------------------------------------------------------------------------------------
# Fake adapter
# --------------------------------------------------------------------------------------
@dataclass
class FakeNode:
    name: str


@dataclass
class FakeSubscription:
    topic: str
    msg_type: type


class FakePublisher:
    """Records outgoing messages; optional subscriber loopback is off by default."""

    def __init__(self, ros: "FakeRos2", topic: str, msg_type: type, queue_size: int) -> None:
        self._ros = ros
        self.topic = topic
        self.msg_type = msg_type
        self.queue_size = int(queue_size)

    def publish(self, msg: Any) -> None:
        self._ros._record_publish(self.topic, self.msg_type, msg)


class FakeRos2:
    """In-memory pub/sub adapter used by the tests and desk-side dry runs.

    * ``publish(topic, msg)`` injects a message from the "driver" side and
      latches it for late subscribers (the next real sample would arrive within
      one 100 Hz period).
    * ``messages(topic)`` / ``last(topic)`` inspect what the backend published.
    * ``advance(seconds)`` moves the adapter clock (state-freshness tests).
    * Everything is synchronous and single-threaded; a ``RLock`` only guards
      against accidental concurrent use.
    """

    def __init__(self, *, clock_ns: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._now_ns = int(clock_ns or 0)
        self._subs: Dict[str, List[Tuple[type, Callable[[Any], None]]]] = {}
        self._latched: Dict[str, Any] = {}
        self._published: List[Tuple[str, Any]] = []
        self.nodes: List[FakeNode] = []
        self.closed = False

    # -- adapter protocol --------------------------------------------------------------
    def create_node(self, name: str) -> FakeNode:
        node = FakeNode(name=str(name))
        with self._lock:
            self.nodes.append(node)
            self.closed = False
        return node

    def subscribe(self, topic: str, msg_type: type, callback: Callable[[Any], None]) -> FakeSubscription:
        with self._lock:
            self._subs.setdefault(str(topic), []).append((msg_type, callback))
            latest = self._latched.get(str(topic))
        if latest is not None and isinstance(latest, msg_type):
            callback(latest)  # latched delivery, outside the lock
        return FakeSubscription(str(topic), msg_type)

    def publisher(self, topic: str, msg_type: type, queue_size: int) -> FakePublisher:
        with self._lock:
            if self.closed:
                raise RuntimeError("FakeRos2 is shut down")
        return FakePublisher(self, str(topic), msg_type, queue_size)

    def spin_once(self, timeout_s: float = 0.0) -> None:
        return None  # messages are delivered synchronously

    def now_ns(self) -> int:
        with self._lock:
            return int(self._now_ns)

    def shutdown(self) -> None:
        with self._lock:
            self.closed = True

    def make_joint_trajectory(
        self,
        joint_names: Sequence[str],
        points: Sequence[JointTrajectoryPoint],
        *,
        frame_id: str = "",
    ) -> JointTrajectory:
        return make_joint_trajectory(joint_names, points, stamp_ns=self.now_ns(), frame_id=frame_id)

    def make_float64_multi_array(self, data: Sequence[float]) -> Float64MultiArray:
        return Float64MultiArray(data=[float(v) for v in data])

    # -- test-side driver --------------------------------------------------------------
    def publish(self, topic: str, msg: Any) -> None:
        """Inject a message (as a ROS publisher on the driver side would)."""
        topic = str(topic)
        with self._lock:
            self._latched[topic] = msg
            subs = list(self._subs.get(topic, ()))
        for msg_type, callback in subs:
            if isinstance(msg, msg_type):
                callback(msg)

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now_ns += int(round(float(seconds) * 1e9))

    def advance_ms(self, milliseconds: float) -> None:
        self.advance(float(milliseconds) / 1000.0)

    def set_now_ns(self, now_ns: int) -> None:
        with self._lock:
            self._now_ns = int(now_ns)

    def _record_publish(self, topic: str, msg_type: type, msg: Any) -> None:
        if not isinstance(msg, msg_type):
            raise TypeError(f"publisher for {topic} expects {msg_type.__name__}, got {type(msg).__name__}")
        with self._lock:
            if self.closed:
                raise RuntimeError("FakeRos2 is shut down; refusing to publish")
            self._published.append((str(topic), msg))

    def messages(self, topic: Optional[str] = None) -> List[Any]:
        """Published messages (optionally only for ``topic``), in order."""
        with self._lock:
            if topic is None:
                return [msg for _, msg in self._published]
            return [msg for name, msg in self._published if name == str(topic)]

    def last(self, topic: str) -> Optional[Any]:
        messages = self.messages(topic)
        return messages[-1] if messages else None

    def topics(self) -> List[str]:
        with self._lock:
            return sorted({name for name, _ in self._published})

    def clear(self) -> None:
        with self._lock:
            self._published.clear()
            self._latched.clear()
