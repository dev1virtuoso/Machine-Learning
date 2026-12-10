"""Tests for the mock (digital-twin) robot backend.

The mock backend is the only "robot" available in this environment: it wraps the
NumPy tabletop simulator in the :class:`~fable.deploy.api.RobotBackend` contract.
These tests verify the contract, kinematic consistency, the optional
expert/success oracle used by the adaptation engine, and every injectable failure
mode.  They are **not** evidence about a physical OpenArm.
"""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path
import numpy as np
import pytest

from fable.deploy.api import BackendError, ControlMode, Observation, RobotBackend, RobotCommand
from fable.deploy.config import MockRobotConfig, RobotConfig
from fable.robot import base as robot_base
from fable.robot.kinematics import load_arm_model
from fable.robot.mock import MockRobotBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVO_PERIOD_S = 0.01


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
class FakeClock:
    """Injectable monotonic clock in nanoseconds (deterministic latency tests)."""

    def __init__(self, start_ns: int = 0) -> None:
        self.now_ns = int(start_ns)

    def __call__(self) -> int:
        return int(self.now_ns)

    def advance_s(self, seconds: float) -> None:
        self.now_ns += int(round(seconds * 1e9))


def make_backend(**mock_kwargs) -> MockRobotBackend:
    cfg = RobotConfig(backend="mock", mock=MockRobotConfig(**mock_kwargs))
    return MockRobotBackend(cfg)


def eef_command(delta: np.ndarray, gripper: float | None = None, scale: float = 1.0) -> RobotCommand:
    return RobotCommand(
        timestamp_ns=0,
        mode=ControlMode.EEF_DELTA,
        eef_delta=np.asarray(delta, dtype=np.float64),
        gripper=gripper,
        velocity_scale=scale,
    )


@pytest.fixture
def backend():
    twin = make_backend()
    twin.connect()
    yield twin
    twin.close()


# --------------------------------------------------------------------------------------
# Contract / capabilities
# --------------------------------------------------------------------------------------
def test_implements_robot_backend_protocol(backend: MockRobotBackend) -> None:
    assert isinstance(backend, RobotBackend)
    assert backend.name == "mock"
    caps = backend.capabilities
    assert caps.dof == 7
    assert len(caps.joint_names) == caps.dof
    assert caps.joint_names[0] == "openarm_right_joint1"
    assert caps.gripper_joint == "openarm_right_finger_joint1"
    assert caps.update_rate_hz == pytest.approx(100.0)
    assert ControlMode.EEF_DELTA in caps.control_modes
    assert ControlMode.JOINT_POSITION in caps.control_modes
    assert caps.has_gripper is True
    assert backend.healthy is True


def test_build_backend_factory() -> None:
    assert isinstance(robot_base.build_backend(RobotConfig(backend="mock")), MockRobotBackend)
    with pytest.raises(ValueError):
        robot_base.build_backend(RobotConfig(backend="not-a-robot"))
    assert robot_base.backend_names() == ("mock", "openarm", "ros2")
    # arm model resolution by name and by path
    model_by_name = robot_base.load_robot_model(RobotConfig(arm_model="openarm_v2"))
    model_by_path = load_arm_model(REPO_ROOT / "configs" / "robots" / "openarm_v2.yaml")
    assert model_by_name.name == model_by_path.name
    with pytest.raises(FileNotFoundError):
        robot_base.resolve_arm_model_path("no_such_arm_model_xyz")


# --------------------------------------------------------------------------------------
# read(): coherence, images, observations
# --------------------------------------------------------------------------------------
def test_read_state_is_finite_and_kinematically_consistent(backend: MockRobotBackend) -> None:
    state = backend.read()
    assert state.joints.shape == (7,)
    assert state.joint_velocity.shape == (7,)
    assert state.joint_effort.shape == (7,)
    assert np.all(np.isfinite(state.joints))
    assert np.all(np.isfinite(state.joint_velocity))
    assert state.eef_position.shape == (3,) and np.all(np.isfinite(state.eef_position))
    assert state.eef_rotation.shape == (3, 3)
    assert 0.0 <= state.gripper <= 1.0
    assert state.healthy is True
    # FK(state.joints) must equal the reported pose: joints were obtained by IK
    position, rotation = backend.kinematics.forward(state.joints)
    assert np.allclose(position, state.eef_position, atol=1e-9)
    assert np.allclose(rotation, state.eef_rotation, atol=1e-9)
    assert state.extra["ik_residual_m"] < 1e-3
    # servo-rate state is present even when images are cached
    assert "sim_grip_x" in state.extra and "tick" in state.extra


def test_read_observation_returns_state_and_images(backend: MockRobotBackend) -> None:
    observation = backend.read_observation(instruction="pick the cube", episode_step=3, task_index=2)
    assert isinstance(observation, Observation)
    assert observation.instruction == "pick the cube"
    assert observation.episode_step == 3
    assert observation.task_index == 2
    assert sorted(observation.images) == ["scene", "wrist"]
    for image in observation.images.values():
        assert image.shape == (96, 96, 3)
        assert image.dtype == np.uint8
    assert observation.state.healthy is True


def test_twin_anchor_is_inside_the_workspace_envelope(backend: MockRobotBackend) -> None:
    anchor = backend.twin_anchor
    assert anchor is not None
    model = backend.model
    workspace = model.workspace
    assert workspace is not None
    position = np.asarray(anchor.position)
    assert workspace.minimum[0] <= position[0] <= workspace.maximum[0]
    assert workspace.minimum[1] <= position[1] <= workspace.maximum[1]
    assert workspace.lower_z <= position[2] <= workspace.maximum[2]
    # the anchor is a real joint configuration of the model
    fk_position, _ = backend.kinematics.forward(anchor.joints)
    assert np.allclose(fk_position, position, atol=1e-9)
    assert np.all(model.margins(anchor.joints) > 0.0)


def test_render_observation_is_cached_and_render_every_limits_work() -> None:
    twin = MockRobotBackend(RobotConfig(backend="mock"), render_every=5)
    twin.connect()
    try:
        for _ in range(12):
            twin.read()
        assert twin.counters["images_rendered"] < twin.counters["reads"]
        images = twin.render_observation()
        assert set(images) == {"wrist", "scene"}
        # timestamps keep advancing even on ticks that reuse a cached image
        first = twin.read().timestamp_ns
        second = twin.read().timestamp_ns
        assert second >= first
    finally:
        twin.close()


def test_images_change_when_the_twin_moves(backend: MockRobotBackend) -> None:
    before = {name: image.copy() for name, image in backend.render_observation().items()}
    for _ in range(10):
        backend.send(eef_command([0.004, 0.0, 0.0]))
        backend.read()
    after = backend.render_observation()
    assert any(not np.array_equal(before[name], after[name]) for name in before)


# --------------------------------------------------------------------------------------
# Closed-loop control
# --------------------------------------------------------------------------------------
def test_closed_loop_50_ticks_eef_deltas() -> None:
    clock = FakeClock()
    cfg = RobotConfig(backend="mock", mock=MockRobotConfig(seed=3))
    twin = MockRobotBackend(cfg, clock_ns=clock)
    twin.connect()
    try:
        rng = np.random.default_rng(7)
        start = twin.read().eef_position.copy()
        states = []
        for _ in range(50):
            action = np.zeros(4, dtype=np.float64)
            angle = _ * 0.15
            action[0] = 0.25 * np.cos(angle)
            action[1] = 0.25 * np.sin(angle)
            action[3] = -1.0  # keep the gripper open
            gripper = (action[3] + 1.0) / 2.0
            twin.send(eef_command(action[:3] * twin.action_scale, gripper=gripper))
            state = twin.read()
            assert np.all(np.isfinite(state.joints))
            assert state.healthy is True
            states.append(state)
            clock.advance_s(SERVO_PERIOD_S)
        assert twin.counters["sends"] == 50
        assert all(np.isfinite(state.joint_velocity).all() for state in states)
        assert any(np.any(np.abs(state.joint_velocity) > 0.0) for state in states)
        end = twin.read().eef_position
        assert np.linalg.norm(end - start) > 0.005, "the twin did not move"
        assert twin.counters["ik_rejections"] <= 10
        assert len(twin.events) == 0
    finally:
        twin.close()


def test_joint_position_mode_moves_the_twin(backend: MockRobotBackend) -> None:
    start_state = backend.read()
    start_joints = start_state.joints.copy()
    start_sim = backend.sim_state.grip.copy()
    target = start_joints.copy()
    target[1] += 0.05
    backend.send(
        RobotCommand(
            timestamp_ns=0,
            mode=ControlMode.JOINT_POSITION,
            joints=target,
            gripper=1.0,
        )
    )
    state = backend.read()
    assert np.all(np.isfinite(state.joints))
    # at least part of the commanded motion was realised and the plant moved with it
    assert state.joints[1] > start_joints[1]
    assert not np.allclose(backend.sim_state.grip, start_sim)
    position, rotation = backend.kinematics.forward(state.joints)
    assert np.allclose(position, state.eef_position, atol=1e-9)


def test_large_eef_delta_is_rate_limited(backend: MockRobotBackend) -> None:
    before = backend.read().eef_position.copy()
    backend.send(eef_command([1.0, 0.0, 0.0]))  # absurd 1 m command
    after = backend.read().eef_position
    assert np.linalg.norm(after - before) <= 0.02 + 1e-6  # one tick of max_eef_step
    assert backend.counters["clamped"] >= 1


def test_deterministic_seed() -> None:
    first = make_backend(seed=13)
    second = make_backend(seed=13)
    first.connect()
    second.connect()
    try:
        state_a = first.read()
        state_b = second.read()
        assert np.allclose(state_a.joints, state_b.joints)
        assert np.allclose(state_a.eef_position, state_b.eef_position)
        assert np.allclose(first.sim_state.grip, second.sim_state.grip)
        assert np.allclose(first.sim_state.obj, second.sim_state.obj)
    finally:
        first.close()
        second.close()


# --------------------------------------------------------------------------------------
# reset / task switching (twin-only extension)
# --------------------------------------------------------------------------------------
def test_reset_is_deterministic_and_switches_tasks(backend: MockRobotBackend) -> None:
    backend.reset(seed=11)
    first = backend.read()
    first_grip = backend.sim_state.grip.copy()
    backend.reset(seed=11)
    second = backend.read()
    assert np.allclose(first.joints, second.joints)
    assert np.allclose(first_grip, backend.sim_state.grip)

    backend.reset(task="grasp_blue_ball")
    assert backend.task_name == "grasp_blue_ball"
    assert backend.sim.spec.name == "grasp_blue_ball"
    backend.reset(task=2)
    assert backend.task_name == "push_green_cylinder"
    with pytest.raises(BackendError):
        backend.reset(task=999)


def test_reset_requires_connection() -> None:
    twin = make_backend()
    with pytest.raises(BackendError):
        twin.reset()
    with pytest.raises(BackendError):
        twin.read()
    with pytest.raises(BackendError):
        twin.send(eef_command([0.0, 0.0, 0.0]))


# --------------------------------------------------------------------------------------
# Expert / success oracle (twin-only extension)
# --------------------------------------------------------------------------------------
def test_expert_action_layout_and_mapping(backend: MockRobotBackend) -> None:
    action = backend.expert_action()
    assert action.shape == (backend.action_dim,)
    assert np.all(np.isfinite(action))
    assert np.all(action >= -1.0) and np.all(action <= 1.0)
    assert action[2] == 0.0  # the tabletop simulator is planar
    assert action[3] in (-1.0, 1.0)
    # the normalised delta maps to a world delta through action_scale
    before = backend.read().eef_position.copy()
    backend.send(eef_command(action[:3] * backend.action_scale, gripper=(action[3] + 1.0) / 2.0))
    after = backend.read().eef_position
    world_delta = action[:3] * backend.action_scale
    if np.linalg.norm(world_delta) > 1e-6:
        assert float(np.dot(after - before, world_delta)) > 0.0


def test_expert_chunk_matches_rolled_expert(backend: MockRobotBackend) -> None:
    chunk = backend.expert_chunk(5)
    assert chunk.shape == (5, backend.action_dim)
    assert np.all(np.isfinite(chunk))
    assert np.all(chunk >= -1.0) and np.all(chunk <= 1.0)
    # the first row is the expert's action for the current state
    assert np.allclose(chunk[0], backend.expert_action())
    # the live plant is not mutated by asking for a chunk
    assert np.allclose(chunk[0], backend.expert_action())
    with pytest.raises(ValueError):
        backend.expert_chunk(0)


def test_episode_success_with_the_scripted_expert(backend: MockRobotBackend) -> None:
    backend.reset(seed=7)
    assert backend.episode_success() is False
    succeeded = False
    for _ in range(80):
        action = backend.expert_action()
        backend.send(eef_command(action[:3] * backend.action_scale, gripper=(action[3] + 1.0) / 2.0))
        backend.read()
        if backend.episode_success():
            succeeded = True
            break
    assert succeeded, "the scripted expert should solve the tabletop task in the twin"
    assert isinstance(backend.episode_success(), bool)


# --------------------------------------------------------------------------------------
# Injected faults
# --------------------------------------------------------------------------------------
def test_dropout_produces_stale_unhealthy_state_but_keeps_twin_running() -> None:
    twin = make_backend(dropout_prob=1.0)
    twin.connect()
    try:
        first = twin.read()
        second = twin.read()
        assert first.healthy is True
        assert second.healthy is False
        assert second.timestamp_ns == first.timestamp_ns  # stale observation
        assert twin.healthy is True  # packet loss is not a backend fault
        assert twin.counters["dropouts"] >= 1
    finally:
        twin.close()


def test_injected_failure_raises_once_then_fails_closed() -> None:
    twin = make_backend(fail_after_ticks=3)
    twin.connect()
    try:
        for _ in range(3):
            twin.send(eef_command([0.001, 0.0, 0.0]))
        with pytest.raises(BackendError):
            twin.send(eef_command([0.001, 0.0, 0.0]))
        assert twin.healthy is False
        # fail-closed: a later call must not silently succeed, and read stays unhealthy
        with pytest.raises(BackendError):
            twin.send(eef_command([0.001, 0.0, 0.0]))
        state = twin.read()
        assert state.healthy is False
        assert twin.counters["faults"] == 1
    finally:
        twin.close()


def test_estop_freezes_until_reconnect() -> None:
    twin = make_backend()
    twin.connect()
    try:
        twin.estop("unit test")
        assert twin.healthy is False
        assert twin.read().healthy is False
        with pytest.raises(BackendError):
            twin.send(eef_command([0.001, 0.0, 0.0]))
        # an explicit reconnect clears the freeze (only way to do so)
        twin.connect()
        assert twin.healthy is True
        twin.send(eef_command([0.001, 0.0, 0.0]))
        assert twin.read().healthy is True
    finally:
        twin.close()


def test_invalid_commands_never_move_the_plant(backend: MockRobotBackend) -> None:
    grip_before = backend.sim_state.grip.copy()
    with pytest.raises(BackendError):
        backend.send(eef_command([np.nan, 0.0, 0.0]))
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.EEF_POSE, eef_position=np.zeros(3)))
    with pytest.raises(BackendError):
        backend.send(RobotCommand(timestamp_ns=0, mode=ControlMode.JOINT_POSITION, joints=np.zeros(3)))
    assert np.allclose(backend.sim_state.grip, grip_before)
    assert backend.healthy is True


def test_latency_queues_commands_until_due() -> None:
    clock = FakeClock()
    cfg = RobotConfig(backend="mock", mock=MockRobotConfig(latency_ms=20.0))
    twin = MockRobotBackend(cfg, clock_ns=clock)
    twin.connect()
    try:
        before = twin.read().eef_position.copy()
        twin.send(eef_command([0.005, 0.0, 0.0]))
        immediate = twin.read().eef_position
        assert np.allclose(immediate, before)  # command not applied yet
        clock.advance_s(0.03)
        late = twin.read().eef_position
        assert np.linalg.norm(late - before) > 0.0
    finally:
        twin.close()


# --------------------------------------------------------------------------------------
# Memory / long-run behaviour
# --------------------------------------------------------------------------------------
def test_100hz_loop_does_not_leak_or_grow_buffers() -> None:
    clock = FakeClock()
    twin = MockRobotBackend(RobotConfig(backend="mock"), clock_ns=clock, render_images=False, event_log_size=32)
    twin.connect()
    try:
        # warm up so one-off allocations (numpy caches, IK workspace) are excluded
        for _ in range(20):
            twin.send(eef_command([0.001, 0.0, 0.0]))
            twin.read()
            clock.advance_s(SERVO_PERIOD_S)
        gc.collect()
        tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        for _ in range(200):
            twin.send(eef_command([0.001, 0.0, 0.0], gripper=0.5))
            twin.read()
            clock.advance_s(SERVO_PERIOD_S)
        gc.collect()
        growth = tracemalloc.get_traced_memory()[0] - baseline
        tracemalloc.stop()
        assert growth < 2 * 1024 * 1024, f"memory grew by {growth / 1024:.0f} KiB over 200 ticks"
        assert len(twin._pending) == 0
        assert len(twin.events) <= 32
        assert twin.counters["reads"] >= 220
    finally:
        twin.close()


def test_close_is_idempotent_and_releases_the_plant() -> None:
    twin = make_backend()
    twin.connect()
    twin.close()
    twin.close()
    assert twin.healthy is False
    assert twin.sim is None
    with pytest.raises(BackendError):
        twin.read()


def test_snapshot_is_json_safe(backend: MockRobotBackend) -> None:
    import json

    payload = backend.snapshot()
    json.dumps(payload)
    assert payload["backend"] == "mock"
    assert payload["connected"] is True
    assert "twin_anchor" in payload
