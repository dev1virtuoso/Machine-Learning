"""Tests for the ROS 2 backend using an injectable fake transport.

The whole point of the transport protocol is that the ROS message encoding and
the state decoding are testable with no ROS installation.  The fake transport
reproduces the publisher/subscriber behaviour of rclpy: a queued state is
delivered on the next spin, commands are recorded as (topic, values).
"""

from __future__ import annotations

import numpy as np
import pytest

from icl_lora.hardware.ros2_backend import JointStateMsg, Ros2Backend
from icl_lora.hardware.types import CommandMode, JointCommand
from icl_lora.openarm.spec import load_arm

SPEC = load_arm("v2", "left")
N = SPEC.n_joints
JOINTS = list(SPEC.joint_names)


class FakeTransport:
    """Minimal ``Ros2Transport`` implementation (no ROS)."""

    def __init__(self) -> None:
        self.connected = False
        self.shutdown_calls = 0
        self.clock = 0.0
        self.state_topic: str | None = None
        self.qos_depth: int | None = None
        self.callback = None
        self.commands: list[tuple[str, np.ndarray]] = []
        self.pending: list[JointStateMsg] = []
        self.switch_calls: list[dict] = []
        self.switch_result = True

    # Ros2Transport ------------------------------------------------------
    def connect(self) -> None:
        self.connected = True

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.connected = False

    def spin_once(self, timeout_s: float = 0.0) -> None:
        while self.pending:
            self.callback(self.pending.pop(0))

    def now(self) -> float:
        return self.clock

    def subscribe_joint_state(self, topic, callback, *, qos_depth: int = 10) -> None:
        self.state_topic = topic
        self.qos_depth = qos_depth
        self.callback = callback

    def publish_command(self, topic, values, *, qos_depth: int = 10) -> None:
        self.commands.append((topic, np.asarray(values, dtype=float)))

    def switch_controller(self, *, start, stop=(), strict=True, timeout_s=5.0) -> bool:
        self.switch_calls.append({"start": list(start), "stop": list(stop), "strict": strict})
        return self.switch_result

    # test helpers -------------------------------------------------------
    def queue_state(
        self,
        q,
        *,
        names=None,
        qd=None,
        effort=None,
        stamp: float | None = None,
        advance: float = 0.01,
    ) -> None:
        self.clock += advance
        self.pending.append(
            JointStateMsg(
                name=JOINTS if names is None else list(names),
                position=np.asarray(q, dtype=float),
                velocity=np.zeros(N) if qd is None else np.asarray(qd, dtype=float),
                effort=None if effort is None else np.asarray(effort, dtype=float),
                stamp=self.clock if stamp is None else stamp,
            )
        )


def connected_backend(**kwargs) -> tuple[Ros2Backend, FakeTransport]:
    transport = FakeTransport()
    transport.queue_state(SPEC.home_q)
    backend = Ros2Backend(SPEC, transport=transport, **kwargs)
    backend.connect()
    return backend, transport


# ---------------------------------------------------------------------------
# Command encoding
# ---------------------------------------------------------------------------


def test_position_command_is_encoded_on_the_controller_topic():
    backend, transport = connected_backend()
    target = SPEC.home_q + 0.1
    backend.write(JointCommand(CommandMode.POSITION, target))
    assert transport.commands, "no command was published"
    topic, values = transport.commands[-1]
    assert topic == "/left_forward_position_controller/commands"
    assert values.shape == (N,)
    assert np.allclose(values, target)


def test_explicit_command_topic_wins():
    backend, transport = connected_backend(command_topic="/openarm/left/commands")
    backend.write(JointCommand(CommandMode.POSITION, SPEC.home_q))
    assert transport.commands[-1][0] == "/openarm/left/commands"


def test_velocity_mode_publishes_the_velocity_command():
    backend, transport = connected_backend(mode=CommandMode.VELOCITY)
    velocity = np.array([0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    backend.write(JointCommand(CommandMode.VELOCITY, velocity))
    assert np.allclose(transport.commands[-1][1], velocity)


def test_feedforward_is_rejected_by_the_position_interface():
    backend, _ = connected_backend()
    command = JointCommand(
        CommandMode.POSITION, SPEC.home_q, feedforward=np.zeros(N)
    )
    with pytest.raises(ValueError, match="feed-forward"):
        backend.write(command)


def test_write_before_connect_raises():
    backend = Ros2Backend(SPEC, transport=FakeTransport())
    with pytest.raises(RuntimeError):
        backend.write(JointCommand(CommandMode.POSITION, SPEC.home_q))


# ---------------------------------------------------------------------------
# State decoding
# ---------------------------------------------------------------------------


def test_state_is_reordered_by_joint_name():
    backend, transport = connected_backend()
    # The bringup may publish joints in a different order; the backend must
    # reorder them into the arm's specification order.
    values = np.arange(N, dtype=float) * 0.1
    transport.queue_state(values[::-1].copy(), names=list(reversed(JOINTS)))
    state = backend.read()
    assert state.valid
    assert np.allclose(state.q, values)
    assert state.extra["joint_names"] == tuple(reversed(JOINTS))


def test_namespaced_state_topic_is_derived_from_the_namespace():
    transport = FakeTransport()
    transport.queue_state(SPEC.home_q)
    backend = Ros2Backend(SPEC, transport=transport, namespace="left")
    backend.connect()
    assert backend.state_topic == "/left/joint_states"
    assert transport.state_topic == "/left/joint_states"


def test_explicit_state_topic_is_respected():
    transport = FakeTransport()
    transport.queue_state(SPEC.home_q)
    backend = Ros2Backend(SPEC, transport=transport, state_topic="/openarm/left/joint_states")
    backend.connect()
    assert backend.state_topic == "/openarm/left/joint_states"


def test_effort_is_decoded_when_present():
    backend, transport = connected_backend()
    effort = np.linspace(1.0, 2.0, N)
    transport.queue_state(SPEC.home_q, effort=effort)
    state = backend.read()
    assert state.tau is not None
    assert np.allclose(state.tau, effort)


def test_missing_joint_in_state_is_reported_and_last_state_kept():
    backend, transport = connected_backend()
    transport.queue_state(np.zeros(N - 1), names=JOINTS[:-1])
    state = backend.read()
    assert backend.missing_joints == (JOINTS[-1],)
    assert "missing" in backend.status.message
    # The last complete state is still returned (stale flag is age-based).
    assert state.n_joints == N


# ---------------------------------------------------------------------------
# Stale state and connection behaviour
# ---------------------------------------------------------------------------


def test_stale_state_is_marked_invalid():
    backend, transport = connected_backend(state_timeout=0.1)
    transport.clock += 1.0
    state = backend.read()
    assert state.valid is False
    assert state.extra.get("stale") is True
    assert "stale" in backend.status.message


def test_connect_times_out_without_a_state():
    transport = FakeTransport()
    backend = Ros2Backend(SPEC, transport=transport, connect_timeout=0.05)
    with pytest.raises(TimeoutError, match="JointState"):
        backend.connect()
    assert backend.connected is False


def test_rclpy_missing_gives_a_clear_error():
    try:  # pragma: no cover - only runs on machines without ROS 2
        import rclpy  # noqa: F401
    except ImportError:
        pass
    else:  # pragma: no cover
        pytest.skip("rclpy is installed; the missing-ROS error path cannot be exercised")
    backend = Ros2Backend(SPEC)
    with pytest.raises(RuntimeError, match="rclpy"):
        backend.connect()


# ---------------------------------------------------------------------------
# Configuration validation and optional controller switching
# ---------------------------------------------------------------------------


def test_joint_names_must_match_the_arm_specification():
    with pytest.raises(ValueError, match="joint_names"):
        Ros2Backend(SPEC, transport=FakeTransport(), joint_names=["a", "b", "c", "d", "e", "f", "g"])


def test_torque_mode_is_rejected():
    with pytest.raises(ValueError, match="command mode"):
        Ros2Backend(SPEC, transport=FakeTransport(), mode=CommandMode.TORQUE)


def test_controller_switch_is_optional_and_guarded():
    transport = FakeTransport()
    transport.queue_state(SPEC.home_q)
    backend = Ros2Backend(
        SPEC,
        transport=transport,
        enable_controller_switch=True,
        controller_name="left_forward_position_controller",
    )
    backend.connect()
    assert transport.switch_calls
    assert transport.switch_calls[0]["start"] == ["left_forward_position_controller"]
    assert "activated" in backend.status.message


def test_controller_switch_failure_does_not_block_connect():
    transport = FakeTransport()
    transport.switch_result = False
    transport.queue_state(SPEC.home_q)
    backend = Ros2Backend(SPEC, transport=transport, enable_controller_switch=True)
    backend.connect()  # must not raise
    assert "could not activate" in backend.status.message


def test_disconnect_is_idempotent():
    backend, transport = connected_backend()
    backend.disconnect()
    backend.disconnect()
    assert transport.shutdown_calls >= 1
    assert backend.connected is False


def test_time_uses_the_transport_clock():
    backend, transport = connected_backend()
    transport.clock = 12.5
    assert backend.time() == pytest.approx(12.5)
