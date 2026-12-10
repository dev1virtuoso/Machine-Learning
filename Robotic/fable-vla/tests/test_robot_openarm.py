"""Tests for the OpenArm ROS 2 backend, using the in-memory :class:`FakeRos2`.

These tests verify the ROS-facing contract (joint-name mapping, published payload
shapes, IK conversion, freshness, e-stop latch, camera decoding, fail-closed
faults) against a test double.  **No ROS 2 installation and no physical arm are
involved**; on-robot acceptance is ``scripts/openarm_smoke.py --execute``.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from fable.deploy.api import BackendError, ControlMode, RobotBackend, RobotCommand
from fable.deploy.config import RobotConfig
from fable.robot import base as robot_base
from fable.robot.openarm import OpenArmBackend, Ros2Adapter
from fable.robot.ros2_types import (
    FakeRos2,
    Float64MultiArray,
    Image,
    JointTrajectory,
    JointTrajectoryPoint,
    decode_image,
    make_joint_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOW_NS = 1_000_000_000
JOINT_NAMES = tuple(f"openarm_right_joint{i}" for i in range(1, 8))
FINGER = "openarm_right_finger_joint1"
SERVO_PERIOD_NS = 10_000_000  # 100 Hz


def default_cfg(**overrides) -> RobotConfig:
    base = dict(
        backend="openarm",
        joint_prefix="openarm_right_",
        state_topic="/joint_states",
        controller_topic="/right_arm_controller/joint_trajectory",
        gripper_topic="/right_gripper_controller/joint_trajectory",
        connect_timeout_s=0.2,
        read_timeout_ms=250.0,
    )
    base.update(overrides)
    return RobotConfig(**base)


def publish_state(fake: FakeRos2, q: np.ndarray, *, finger: float = 0.0, names=None, stamp_ns=None) -> None:
    names = list(names or (list(JOINT_NAMES) + [FINGER]))
    values = list(np.asarray(q, dtype=np.float64)) + [float(finger)]
    fake.publish(
        "/joint_states",
        make_joint_state(names, values, stamp_ns=fake.now_ns() if stamp_ns is None else stamp_ns),
    )


def make_backend(cfg: RobotConfig | None = None, fake: FakeRos2 | None = None, q=None):
    fake = fake or FakeRos2(clock_ns=NOW_NS)
    cfg = cfg or default_cfg()
    publish_state(fake, np.asarray(q if q is not None else [0.0, 0.6, 0.0, 1.0, 0.0, 0.0, 0.0]))
    backend = OpenArmBackend(cfg, adapter=fake)
    backend.connect()
    return backend, fake


@pytest.fixture
def openarm():
    backend, fake = make_backend()
    yield backend, fake
    backend.close()


# --------------------------------------------------------------------------------------
# Contract / connect
# --------------------------------------------------------------------------------------
def test_backend_protocol_and_capabilities(openarm) -> None:
    backend, _ = openarm
    assert isinstance(backend, RobotBackend)
    assert backend.name == "openarm"
    caps = backend.capabilities
    assert caps.dof == 7
    assert tuple(caps.joint_names) == JOINT_NAMES
    assert caps.gripper_joint == FINGER
    assert caps.update_rate_hz == pytest.approx(100.0)
    assert ControlMode.JOINT_POSITION in caps.control_modes
    assert ControlMode.EEF_DELTA in caps.control_modes
    assert backend.healthy is True


def test_connect_requires_joint_states() -> None:
    fake = FakeRos2(clock_ns=NOW_NS)  # no state published at all
    backend = OpenArmBackend(default_cfg(connect_timeout_s=0.05), adapter=fake)
    with pytest.raises(BackendError) as excinfo:
        backend.connect()
    assert "/joint_states" in str(excinfo.value)
    backend.close()
    backend.close()  # idempotent


def test_default_adapter_without_ros_raises_clear_error() -> None:
    backend = OpenArmBackend(default_cfg(connect_timeout_s=0.05))
    assert isinstance(backend._adapter, type(None))  # no adapter created at construction
    if _rclpy_available():  # pragma: no cover - only on a ROS machine
        pytest.skip("rclpy is importable here; the unavailable-ROS path cannot be exercised")
    with pytest.raises(BackendError) as excinfo:
        backend.connect()
    message = str(excinfo.value)
    assert "rclpy" in message and "docs/OPENARM.md" in message
    assert "rclpy" not in sys.modules  # lazy import: a failed connect must not load it globally


def _rclpy_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("rclpy") is not None


def test_build_backend_factory_constructs_openarm() -> None:
    fake = FakeRos2(clock_ns=NOW_NS)
    backend = robot_base.build_backend(default_cfg(), adapter=fake)
    assert isinstance(backend, OpenArmBackend)
    caps = robot_base.capabilities_from_model(backend.model, default_cfg())
    assert caps.joint_names == JOINT_NAMES
    assert np.allclose(caps.joint_lower, backend.model.lower_limits)


# --------------------------------------------------------------------------------------
# read(): joint-name mapping + FK
# --------------------------------------------------------------------------------------
def test_read_maps_joints_by_name(openarm) -> None:
    backend, fake = openarm
    q = np.array([0.1, 0.7, -0.2, 1.1, 0.05, -0.1, 0.3])
    # scrambled order plus unrelated joints (left arm, mimic finger) must not confuse it
    names = [
        FINGER,
        "openarm_left_joint1",
        "openarm_right_joint3",
        "openarm_right_joint1",
        "openarm_right_joint7",
        "openarm_right_joint2",
        "openarm_right_joint5",
        "openarm_right_joint6",
        "openarm_right_joint4",
    ]
    values = [-0.7854, 9.9, q[2], q[0], q[6], q[1], q[4], q[5], q[3]]  # finger: fully open
    fake.publish(
        "/joint_states",
        make_joint_state(names, values, stamp_ns=fake.now_ns()),
    )
    state = backend.read()
    assert np.allclose(state.joints, q)
    position, rotation = backend.kinematics.forward(q)
    assert np.allclose(state.eef_position, position)
    assert np.allclose(state.eef_rotation, rotation)
    assert state.gripper == pytest.approx(1.0)  # normalised_lower is the fully-open angle
    assert state.healthy is True
    assert state.extra["state_age_ms"] == pytest.approx(0.0, abs=5.0)


def test_read_rejects_missing_joint(openarm) -> None:
    backend, fake = openarm
    names = [name for name in (list(JOINT_NAMES) + [FINGER]) if name != "openarm_right_joint4"]
    fake.publish("/joint_states", make_joint_state(names, [0.0] * len(names), stamp_ns=fake.now_ns()))
    with pytest.raises(BackendError) as excinfo:
        backend.read()
    assert "joint4" in str(excinfo.value) or "openarm_right_joint4" in str(excinfo.value)
    assert backend.healthy is False


# --------------------------------------------------------------------------------------
# send(): payload shapes
# --------------------------------------------------------------------------------------
def test_joint_position_publishes_one_point_trajectory(openarm) -> None:
    backend, fake = openarm
    target = np.array([0.05, 0.65, 0.0, 1.05, 0.0, 0.0, 0.0])
    backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=target))
    messages = fake.messages("/right_arm_controller/joint_trajectory")
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, JointTrajectory)
    assert tuple(message.joint_names) == JOINT_NAMES
    assert len(message.points) == 1
    point = message.points[0]
    assert point.time_from_start_ns == SERVO_PERIOD_NS  # one servo period
    assert np.allclose(point.positions, target)
    assert message.header.stamp_ns == fake.now_ns()


def test_joint_position_is_clamped_to_model_limits(openarm) -> None:
    backend, fake = openarm
    model = backend.model
    backend.send(
        RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=model.upper_limits + 1.0)
    )
    published = np.asarray(fake.last("/right_arm_controller/joint_trajectory").points[0].positions)
    assert np.all(published <= model.upper_limits + 1e-9)
    assert np.all(published >= model.lower_limits - 1e-9)


def test_command_topic_uses_float64_multi_array() -> None:
    cfg = default_cfg(command_topic="/right_arm_controller/commands")
    backend, fake = make_backend(cfg)
    try:
        target = np.array([0.0, 0.6, 0.0, 1.0, 0.0, 0.0, 0.1])
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=target))
        assert fake.messages("/right_arm_controller/joint_trajectory") == []
        message = fake.last("/right_arm_controller/commands")
        assert isinstance(message, Float64MultiArray)
        assert np.allclose(message.data, target)
    finally:
        backend.close()


def test_gripper_is_published_as_a_finger_joint_angle(openarm) -> None:
    backend, fake = openarm
    current = backend.read().joints
    backend.send(
        RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=current, gripper=0.5)
    )
    message = fake.last("/right_gripper_controller/joint_trajectory")
    assert isinstance(message, JointTrajectory)
    assert tuple(message.joint_names) == (FINGER,)
    expected = backend.model.gripper.normalised_to_joint(0.5)
    assert message.points[0].positions[0] == pytest.approx(expected)


# --------------------------------------------------------------------------------------
# send(): EEF delta -> IK
# --------------------------------------------------------------------------------------
def test_eef_delta_is_resolved_by_ik(openarm) -> None:
    backend, fake = openarm
    state = backend.read()
    delta = np.array([0.005, -0.003, 0.002])
    backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_DELTA, eef_delta=delta))
    published = np.asarray(fake.last("/right_arm_controller/joint_trajectory").points[0].positions)
    assert np.all(published <= backend.model.upper_limits + 1e-9)
    before = backend.kinematics.forward(state.joints)
    after = backend.kinematics.forward(published)
    assert np.allclose(after[0] - before[0], delta, atol=2e-4)
    # orientation is held by the converter
    assert float(np.max(np.abs(after[1] - before[1]))) < 1e-3


def test_invalid_commands_are_never_published(openarm) -> None:
    backend, fake = openarm
    count_before = len(fake.messages())
    with pytest.raises(BackendError):
        backend.send(
            RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=np.full(7, np.nan))
        )
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_DELTA, eef_delta=[np.inf, 0, 0]))
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_POSE, eef_position=np.zeros(3)))
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=np.zeros(3)))
    assert len(fake.messages()) == count_before
    assert backend.healthy is True  # input validation errors do not fault the backend


# --------------------------------------------------------------------------------------
# Freshness
# --------------------------------------------------------------------------------------
def test_stale_state_makes_backend_unhealthy_and_send_holds(openarm) -> None:
    backend, fake = openarm
    fake.advance_ms(1000.0)  # well past read_timeout_ms
    state = backend.read()
    assert state.healthy is False
    assert backend.healthy is False
    published_before = len(fake.messages())
    # the first Cartesian command raises (cannot IK without a fresh state) ...
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_DELTA, eef_delta=[0.001, 0, 0]))
    # ... and later ones fail closed without raising or publishing
    backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_DELTA, eef_delta=[0.001, 0, 0]))
    assert len(fake.messages()) == published_before
    # fresh data recovers the backend
    publish_state(fake, backend.model.nominal_posture)
    state = backend.read()
    assert state.healthy is True
    assert backend.healthy is True


# --------------------------------------------------------------------------------------
# E-stop
# --------------------------------------------------------------------------------------
def test_estop_publishes_hold_and_latches(openarm) -> None:
    backend, fake = openarm
    current = backend.read().joints.copy()
    backend.estop("unit test")
    assert backend.estop_latched is True
    assert backend.healthy is False
    hold = fake.last("/right_arm_controller/joint_trajectory")
    assert np.allclose(hold.points[0].positions, current)
    hold_count = len(fake.messages("/right_arm_controller/joint_trajectory"))
    # commands after the latch may only publish holds
    backend.send(
        RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=current + 0.2)
    )
    assert len(fake.messages("/right_arm_controller/joint_trajectory")) == hold_count + 1
    latest = fake.last("/right_arm_controller/joint_trajectory")
    assert np.allclose(latest.points[0].positions, current)
    backend.reset_estop("unit test complete")
    assert backend.estop_latched is False


# --------------------------------------------------------------------------------------
# Faults
# --------------------------------------------------------------------------------------
class _ExplodingPublisher:
    def publish(self, message) -> None:  # noqa: ANN001 - test double
        raise RuntimeError("synthetic ROS publisher failure")


class _ExplodingRos2(FakeRos2):
    def publisher(self, topic, msg_type, queue_size):  # noqa: ANN001 - test double
        return _ExplodingPublisher()


def test_adapter_failure_faults_once_then_silently_holds() -> None:
    fake = _ExplodingRos2(clock_ns=NOW_NS)
    publish_state(fake, np.zeros(7))
    backend = OpenArmBackend(default_cfg(connect_timeout_s=0.05), adapter=fake)
    backend.connect()
    try:
        with pytest.raises(BackendError):
            backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=np.zeros(7)))
        assert backend.healthy is False
        # fail-closed: a later tick must not raise again (last command sticks)
        assert backend.send(
            RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=np.ones(7))
        ) is None
    finally:
        backend.close()


# --------------------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------------------
def _image_message(array: np.ndarray, encoding: str = "rgb8", padding: int = 0) -> Image:
    height, width, _ = array.shape
    step = width * 3 + padding
    buffer = np.zeros((height, step), dtype=np.uint8)
    buffer[:, : width * 3] = array.reshape(height, -1)
    return Image(height=height, width=width, encoding=encoding, step=step, data=buffer.tobytes())


def test_camera_frames_are_decoded(openarm) -> None:
    backend, fake = openarm
    rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 200  # red
    rgb[..., 1] = 100
    fake.publish("/camera/wrist/image_raw", _image_message(rgb, encoding="rgb8", padding=4))
    frames = backend.render_observation()
    assert set(frames) == {"wrist"}
    assert frames["wrist"].shape == (6, 8, 3) and frames["wrist"].dtype == np.uint8
    assert np.array_equal(frames["wrist"], rgb)
    assert backend.camera_frames["wrist"] == 1
    # read_observation returns the same frame, and never raises for missing cameras
    observation = backend.read_observation()
    assert set(observation.images) == {"wrist"}

    # bgr8 is converted to RGB channel order
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[..., 0] = 10  # blue
    bgr[..., 2] = 240  # red
    fake.publish("/camera/scene/image_raw", _image_message(bgr, encoding="bgr8"))
    scene = backend.render_observation()["scene"]
    # bgr8 buffer channels are (B, G, R) -> decoded RGB has R first
    assert scene[0, 0, 0] == 240 and scene[0, 0, 2] == 10


def test_unsupported_camera_encoding_is_skipped(openarm) -> None:
    backend, fake = openarm
    message = Image(height=2, width=2, encoding="yuv422", step=8, data=b"\x00" * 16)
    fake.publish("/camera/wrist/image_raw", message)
    assert backend.render_observation() == {}
    # a supported frame afterwards still decodes
    rgb = np.full((2, 2, 3), 7, dtype=np.uint8)
    fake.publish("/camera/wrist/image_raw", _image_message(rgb))
    assert "wrist" in backend.render_observation()


def test_camera_topics_are_configurable() -> None:
    cfg = default_cfg(camera_topics={"wrist": "/cam_wrist", "scene": "/cam_scene"})
    fake = FakeRos2(clock_ns=NOW_NS)
    backend, fake = make_backend(cfg, fake=fake)
    try:
        publish_state(fake, np.zeros(7))
        rgb = np.full((3, 5, 3), 42, dtype=np.uint8)
        fake.publish("/cam_wrist", _image_message(rgb))
        frames = backend.render_observation()
        assert set(frames) == {"wrist"}
        assert np.array_equal(frames["wrist"], rgb)
    finally:
        backend.close()


# --------------------------------------------------------------------------------------
# ros2_types helpers
# --------------------------------------------------------------------------------------
def test_message_constructors_refuse_nan() -> None:
    with pytest.raises(ValueError):
        JointTrajectoryPoint(positions=[np.nan])
    with pytest.raises(ValueError):
        Float64MultiArray(data=[np.inf])
    with pytest.raises(ValueError):
        JointTrajectory(joint_names=["a", "b"], points=[JointTrajectoryPoint(positions=[1.0])])


def test_decode_image_handles_encodings_and_padding() -> None:
    mono = np.array([[0, 128], [255, 3]], dtype=np.uint8)
    buffer = np.zeros((2, 4), dtype=np.uint8)  # width 2 + 2 bytes of row padding
    buffer[:, :2] = mono
    message = Image(height=2, width=2, encoding="mono8", step=4, data=buffer.tobytes())
    decoded = decode_image(message)
    assert decoded.shape == (2, 2, 3)
    assert np.all(decoded[..., 1] == mono)
    rgba = np.zeros((1, 2, 4), dtype=np.uint8)
    rgba[..., 0] = 9
    rgba[..., 3] = 255
    message = Image(height=1, width=2, encoding="rgba8", step=8, data=rgba.tobytes())
    assert np.array_equal(decode_image(message)[..., 0], [[9, 9]])
    with pytest.raises(ValueError):
        decode_image(Image(height=1, width=1, encoding="nope", step=3, data=b"\x00\x00\x00"))


def test_ros2_adapter_is_instantiable_without_ros() -> None:
    adapter = Ros2Adapter()
    assert adapter is not None
    assert "rclpy" not in sys.modules


# --------------------------------------------------------------------------------------
# Thread safety
# --------------------------------------------------------------------------------------
def test_concurrent_read_and_send_are_thread_safe(openarm) -> None:
    backend, fake = openarm
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            for _ in range(50):
                state = backend.read()
                assert np.all(np.isfinite(state.joints))
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def writer() -> None:
        try:
            q = backend.read().joints.copy()
            for index in range(50):
                target = q.copy()
                target[1] += 0.01 * np.sin(index)
                backend.send(
                    RobotCommand(timestamp_ns=time.monotonic_ns(), mode=ControlMode.JOINT_POSITION, joints=target)
                )
                publish_state(fake, q)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30.0)
    assert not errors, errors
    for message in fake.messages("/right_arm_controller/joint_trajectory"):
        assert np.all(np.isfinite(message.points[0].positions))
