"""Tests for the control loop: state machine, interpolation, watchdog, adapter swaps.

Everything is injected (robot, policy, supervisor, action space, clock), so no torch,
no hardware, no network — the whole file runs in well under a second of real time.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fable.deploy.api import (
    ActionChunk,
    AdapterVersion,
    ControlMode,
    Health,
    Observation,
    RobotCommand,
    RobotState,
)
from fable.deploy.config import DeployConfig
from fable.deploy.runtime import (
    AdapterBank,
    ControlLoop,
    FakeClock,
    LoopState,
)

SERVO_HZ = 100.0
CONTROL_HZ = 10.0
PERIOD_NS = int(1e9 / SERVO_HZ)


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------
class FakeRobot:
    name = "fake-robot"

    def __init__(self, clock: FakeClock, dof: int = 4) -> None:
        self.clock = clock
        self._dof = dof
        self.commands: list[RobotCommand] = []
        self.estopped = False
        self.estop_reason = ""
        self.healthy = True
        self.instruction = "test"
        self.capabilities = SimpleNamespace(
            dof=dof,
            joint_lower=np.full(dof, -3.0),
            joint_upper=np.full(dof, 3.0),
        )

    def read(self) -> RobotState:
        return RobotState(
            timestamp_ns=self.clock.now_ns(),
            joints=np.zeros(self._dof),
            joint_velocity=np.zeros(self._dof),
            joint_effort=np.zeros(self._dof),
            eef_position=np.zeros(3),
            eef_rotation=np.eye(3),
        )

    def read_observation(self) -> Observation:
        return Observation(images={}, state=self.read(), instruction=self.instruction)

    def send(self, command: RobotCommand) -> None:
        self.commands.append(command)

    def estop(self, reason: str = "") -> None:
        self.estopped = True
        self.estop_reason = reason


class FakePolicy:
    name = "fake-policy"

    def __init__(
        self,
        clock: FakeClock | None = None,
        action_dim: int = 4,
        horizon: int = 8,
        slow_ns: int = 0,
        error: BaseException | None = None,
        value_fn=None,
        accepts_task: bool = True,
    ) -> None:
        self.clock = clock
        self.action_dim = action_dim
        self.horizon = horizon
        self.slow_ns = int(slow_ns)
        self.error = error
        self.value_fn = value_fn
        self.accepts_task = accepts_task
        self.calls = 0
        self.task_indices: list[int] = []
        self.warmup_calls = 0

    def _actions(self, call: int) -> np.ndarray:
        if self.value_fn is not None:
            return np.asarray(self.value_fn(call, self.horizon, self.action_dim), dtype=np.float32)
        return np.zeros((self.horizon, self.action_dim), dtype=np.float32)

    def _act(self, observation: Observation, task_index: int) -> ActionChunk:
        self.calls += 1
        self.task_indices.append(int(task_index))
        if self.error is not None:
            raise self.error
        created_ns = int(self.clock.now_ns()) if self.clock is not None else 0
        if self.slow_ns and self.clock is not None:
            self.clock.advance(self.slow_ns)
        return ActionChunk(
            actions=self._actions(self.calls),
            task_index=int(task_index),
            created_ns=created_ns,
        )

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk:  # noqa: D401
        if not self.accepts_task:
            return self._act(observation, task_index)
        return self._act(observation, task_index)

    def warmup(self, observation: Observation) -> None:
        self.warmup_calls += 1


class FakeActionSpace:
    dim = 4
    mode = ControlMode.EEF_DELTA

    def __init__(self) -> None:
        self.calls = 0

    def to_robot(self, action: np.ndarray, state: RobotState) -> RobotCommand:
        self.calls += 1
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        return RobotCommand(
            timestamp_ns=int(state.timestamp_ns),
            mode=self.mode,
            eef_delta=act[:3].copy(),
            gripper=float(act[3]) if act.size > 3 else 0.0,
        )

    def normalise(self, command: RobotCommand, state: RobotState) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float64)

    def clamp(self, action: np.ndarray) -> np.ndarray:
        return np.clip(action, -1.0, 1.0)


class FakeSupervisor:
    def __init__(self, clock: FakeClock | None = None, max_scale: float = 1.0) -> None:
        self.clock = clock
        self.max_scale = float(max_scale)
        self.latched = False
        self.estopped = False
        self.calls = 0
        self.events: list = []

    def step(self, state, desired_command, now_ns):
        self.calls += 1
        command = desired_command
        clamped = False
        if float(desired_command.velocity_scale) > self.max_scale:
            command = replace(desired_command, velocity_scale=self.max_scale)
            clamped = True
        self.events.append(SimpleNamespace(reason="ok", clamped=clamped))
        return command, self.events[-1]

    def estop(self, reason: str = "") -> None:
        self.latched = True
        self.estopped = True


class FakeAdaptation:
    """Adaptation worker stand-in: exposes health and a method that must never be called."""

    health = "healthy"

    def __init__(self) -> None:
        self.train_calls = 0

    def train(self) -> None:  # pragma: no cover - the loop must never call this
        self.train_calls += 1
        raise AssertionError("the control loop must never call training methods")


class Telemetry:
    def __init__(self, on_tick=None) -> None:
        self.reports: list = []
        self.events: list = []
        self._on_tick = on_tick

    def on_tick(self, report) -> None:
        self.reports.append(report)
        if self._on_tick is not None:
            self._on_tick(report)

    def on_event(self, event) -> None:
        self.events.append(event)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def make_cfg(**runtime_overrides) -> DeployConfig:
    cfg = DeployConfig()
    runtime = cfg.runtime
    runtime.servo_hz = SERVO_HZ
    runtime.control_hz = CONTROL_HZ
    runtime.deadline_ms = 0.0
    runtime.watchdog_ms = 700.0
    runtime.stop_ms = 2_000.0
    runtime.max_overruns = 3
    runtime.warmup_ticks = 0
    runtime.telemetry_every = 1
    runtime.max_episode_steps = 100_000
    runtime.estop_file = ""
    runtime.sync_gate = False
    cfg.policy.action_dim = 4
    cfg.policy.max_action_step = 0.05
    cfg.adaptation.task_index = 0
    for key, value in runtime_overrides.items():
        setattr(runtime, key, value)
    return cfg


def make_loop(
    *,
    cfg: DeployConfig | None = None,
    clock: FakeClock | None = None,
    robot: FakeRobot | None = None,
    policy: FakePolicy | None = None,
    bank: AdapterBank | None = None,
    supervisor: FakeSupervisor | None = None,
    telemetry=None,
    gate_fn=None,
    adaptation=None,
):
    cfg = cfg or make_cfg()
    clock = clock or FakeClock()
    robot = robot or FakeRobot(clock)
    policy = policy or FakePolicy(clock)
    bank = bank if bank is not None else AdapterBank()
    supervisor = supervisor or FakeSupervisor(clock)
    loop = ControlLoop(
        robot,
        policy,
        cfg,
        bank,
        supervisor,
        action_space=FakeActionSpace(),
        clock=clock,
        telemetry=telemetry,
        gate_fn=gate_fn,
        adaptation=adaptation,
    )
    return loop, robot, policy, clock, bank, supervisor


def advance_steps(loop: ControlLoop, clock: FakeClock, count: int) -> list:
    actions = []
    for _ in range(count):
        clock.advance(PERIOD_NS)
        loop.step_group()
        action = loop.last_action
        actions.append(None if action is None else action.copy())
    return actions


def ramp_policy_values(call: int, horizon: int, dim: int) -> np.ndarray:
    """Chunk rows globally increasing by 0.001 across calls (continuous at boundaries)."""
    start = (call - 1) * horizon
    values = np.arange(start, start + horizon, dtype=np.float64) * 0.001
    actions = np.zeros((horizon, dim), dtype=np.float64)
    actions[:, 0] = values
    return actions


def make_adapter(version: int) -> AdapterVersion:
    return AdapterVersion(
        version=int(version),
        task_index=0,
        created_ns=int(version) * 1_000_000,
        state={"head": np.full((2, 2), float(version), dtype=np.float32)},
        certificate_id=f"cert-{version}",
    )


# --------------------------------------------------------------------------------------
# Nominal run: exact tick count, zero misses, real commands
# --------------------------------------------------------------------------------------
def test_hundred_fake_ticks_exact_count_zero_misses():
    loop, robot, policy, clock, _, _ = make_loop()
    result = loop.run(max_ticks=100)

    assert result.ticks == 100
    assert result.ticks_missed == 0
    assert result.health is Health.OK
    assert result.final_state == "running"
    assert result.stop_reason == "max_ticks"
    assert result.chunks_served == 13  # chunks of 8 rows: boundaries at ticks 0,8,...,96
    assert policy.calls == 13
    assert len(robot.commands) == 100
    assert result.ticks_per_s > 0.0
    assert result.wall_s >= 0.0
    assert result.adapter_swaps == 0  # empty bank: nothing to adopt
    assert result.latency.series("tick").n == 100
    assert result.latency.series("policy").n == 13
    transitions = [event for event in result.events if event.from_state != event.to_state]
    assert [event.to_state for event in transitions] == ["armed", "running"]
    assert result.deadline_stats["missed"] == 0


def test_commands_carry_adapter_version_and_timestamps():
    bank = AdapterBank()
    bank.publish(make_adapter(1))
    loop, robot, _, clock, _, _ = make_loop(bank=bank)
    result = loop.run(max_ticks=10)
    assert result.ticks == 10
    assert min(c.timestamp_ns for c in robot.commands) == 0
    assert max(c.timestamp_ns for c in robot.commands) == 9 * PERIOD_NS
    assert all(c.adapter_version == 1 for c in robot.commands)
    assert result.adapter_swaps == 1  # first adoption counts as a swap


# --------------------------------------------------------------------------------------
# Policy failures
# --------------------------------------------------------------------------------------
def test_slow_policy_safe_hold_then_stopped():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=8, slow_ns=900_000_000)  # 900 ms > 700 ms watchdog
    loop, robot, _, _, _, _ = make_loop(clock=clock, policy=policy)
    result = loop.run(max_ticks=400)

    states = [event.to_state for event in result.events if event.from_state != event.to_state]
    assert "safe_hold" in states
    assert result.final_state == "stopped"
    assert "chunk_stale_stop" in result.stop_reason
    assert result.health is Health.DEGRADED
    assert result.policy_failures == 0  # slow is not a policy exception
    assert result.chunks_served == 0  # the chunk was born stale every time
    assert robot.estopped is False
    assert 0 < result.ticks <= 400


def test_raising_policy_safe_hold_then_fault_without_crash():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=8, error=RuntimeError("inference exploded"))
    loop, robot, _, _, _, _ = make_loop(clock=clock, policy=policy)
    result = loop.run(max_ticks=50)

    states = [event.to_state for event in result.events if event.from_state != event.to_state]
    assert "safe_hold" in states
    assert result.final_state == "fault"
    assert result.policy_failures == 4  # max_overruns=3 consecutive failures -> FAULT
    assert result.health is Health.FAULT
    assert robot.estopped is False  # a fault is not an e-stop
    assert len(robot.commands) >= 3  # hold commands were still sent while degrading


def test_invalid_chunks_are_rejected():
    cases = {
        "non_finite": lambda call, h, d: np.full((h, d), np.nan),
        "max_step": lambda call, h, d: np.arange(h, dtype=np.float64)[:, None] * 0.5 * np.ones((1, d)),
        "empty": lambda call, h, d: np.zeros((0, d)),
    }
    for name, value_fn in cases.items():
        clock = FakeClock()
        policy = FakePolicy(clock, horizon=8, value_fn=value_fn)
        loop, robot, _, _, _, _ = make_loop(clock=clock, policy=policy)
        result = loop.run(max_ticks=20)
        assert result.final_state == "fault", name
        assert result.chunks_served == 0, name
        assert result.policy_failures == 4, name


# --------------------------------------------------------------------------------------
# Watchdog / e-stop
# --------------------------------------------------------------------------------------
def test_watchdog_safe_hold_then_stopped_and_decelerates():
    loop, robot, _, clock, _, _ = make_loop()
    loop.step_group()  # first tick: RUNNING
    assert loop.state is LoopState.RUNNING

    clock.advance(701_000_000)  # chunk older than watchdog_ms
    report = loop.step_group()
    assert loop.state is LoopState.SAFE_HOLD
    assert any("chunk_stale" in event.reason for event in loop.events)
    assert report.health is Health.SAFE_HOLD

    scales = []
    for _ in range(8):
        clock.advance(PERIOD_NS)
        loop.step_group()
        scales.append(robot.commands[-1].velocity_scale)
    assert scales == sorted(scales, reverse=True)  # monotone deceleration
    assert scales[-1] < scales[0]

    clock.advance(2_000_000_000)  # past stop_ms
    loop.step_group()
    assert loop.state is LoopState.STOPPED
    assert "chunk_stale_stop" in loop.stop_reason
    sent = len(robot.commands)
    loop.step_group()  # terminal: no further commands
    assert len(robot.commands) == sent


def test_estop_file_latches_loop(tmp_path):
    estop_path = tmp_path / "ESTOP"
    cfg = make_cfg(estop_file=str(estop_path))

    def touch_at_tick_three(report) -> None:
        if report.tick == 3:
            estop_path.touch()

    telemetry = Telemetry(on_tick=touch_at_tick_three)
    loop, robot, policy, _, _, _ = make_loop(cfg=cfg, telemetry=telemetry)
    result = loop.run(max_ticks=50)

    assert result.final_state == "estop"
    assert "estop_file" in result.stop_reason
    assert robot.estopped is True
    assert result.health is Health.ESTOP
    sent = len(robot.commands)
    loop.step_group()  # latched: no more commands
    assert len(robot.commands) == sent
    assert len(telemetry.reports) == result.ticks


def test_supervisor_latch_triggers_estop():
    supervisor = FakeSupervisor()
    loop, robot, _, _, _, _ = make_loop(supervisor=supervisor)
    loop.step_group()
    supervisor.latched = True
    loop.step_group()
    assert loop.state is LoopState.ESTOP
    assert robot.estopped is True
    assert "supervisor_latched" in loop.stop_reason


def test_stop_event_graceful_stop():
    event = threading.Event()

    def set_event_on_tick_two(report) -> None:
        if report.tick == 2:
            event.set()

    loop, robot, _, _, _, _ = make_loop(telemetry=Telemetry(on_tick=set_event_on_tick_two))
    result = loop.run(max_ticks=100, stop_event=event)
    assert result.final_state == "stopped"
    assert result.stop_reason == "stop_event"
    assert result.ticks == 3  # ticks 0,1,2 executed, then the stop check fires
    assert robot.estopped is False


# --------------------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------------------
def test_interpolation_monotone_and_continuous_across_chunks():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=8, value_fn=ramp_policy_values)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    loop.step_group()
    values = [float(loop.last_action[0])]
    for _ in range(23):
        clock.advance(PERIOD_NS)
        loop.step_group()
        values.append(float(loop.last_action[0]))

    steps = np.diff(values)
    assert np.all(steps >= -1e-9), steps
    assert np.allclose(steps, 0.001)  # one row per tick, continuous at chunk boundaries
    assert np.max(steps) <= 0.05  # policy.max_action_step


def test_action_stride_interpolates_between_rows():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=8, value_fn=ramp_policy_values)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    loop.action_stride_ticks = 4
    loop.step_group()
    values = [float(loop.last_action[0])]
    for _ in range(7):
        clock.advance(PERIOD_NS)
        loop.step_group()
        values.append(float(loop.last_action[0]))

    # Rows are reached over 4 servo ticks: [0,0,0,0] then 1/4 .. 4/4 of row 1.
    assert values[0] == pytest.approx(0.0)
    assert values[4] == pytest.approx(0.001 / 4)
    assert values[5] == pytest.approx(0.001 * 2 / 4)
    assert values[6] == pytest.approx(0.001 * 3 / 4)
    assert values[7] == pytest.approx(0.001)


def test_short_chunk_is_requeried_early():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=3, value_fn=ramp_policy_values)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    loop.step_group()
    for _ in range(9):
        clock.advance(PERIOD_NS)
        loop.step_group()
    # 10 servo ticks = one policy period, but horizon 3 forces ~4 queries.
    assert policy.calls == 4
    assert loop.chunks_served == 4


def test_long_chunk_is_truncated_at_policy_boundary():
    clock = FakeClock()
    policy = FakePolicy(clock, horizon=16, value_fn=ramp_policy_values)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    loop.step_group()
    values = [float(loop.last_action[0])]
    for _ in range(24):
        clock.advance(PERIOD_NS)
        loop.step_group()
        values.append(float(loop.last_action[0]))
    # Policy queried at ticks 0, 10, 20: only the first 10 rows of each chunk run.
    assert policy.calls == 3
    assert values[9] == pytest.approx(0.009)  # last executed row of chunk 1
    assert values[10] == pytest.approx(0.016)  # chunk 2 starts at row 16
    assert not any(0.009 < value < 0.016 for value in values)  # rows 10..15 never ran


# --------------------------------------------------------------------------------------
# Adapter swaps on the control path
# --------------------------------------------------------------------------------------
def test_adapter_swap_at_chunk_boundary():
    clock = FakeClock()
    bank = AdapterBank()
    bank.publish(make_adapter(1))
    loop, robot, _, clock, bank, _ = make_loop(clock=clock, bank=bank)
    loop.step_group()
    for _ in range(5):
        clock.advance(PERIOD_NS)
        loop.step_group()
    assert loop.adapter_version == 1
    assert loop.adapter_swaps == 1

    bank.publish(make_adapter(2))
    for _ in range(10):
        clock.advance(PERIOD_NS)
        loop.step_group()
    assert loop.adapter_version == 2
    assert loop.adapter_swaps == 2
    assert bank.stats().swaps_served == 2
    assert robot.commands[-1].adapter_version == 2
    versions = [event.reason for event in loop.events if event.reason.startswith("adapter_swap")]
    assert versions == ["adapter_swap:version=1", "adapter_swap:version=2"]


def test_bank_lock_taken_only_at_chunk_boundaries():
    clock = FakeClock()
    bank = AdapterBank()
    bank.publish(make_adapter(1))
    lock_calls = {"n": 0}
    original = bank.acquire_pinned

    def counting_acquire(*args, **kwargs):
        lock_calls["n"] += 1
        return original(*args, **kwargs)

    bank.acquire_pinned = counting_acquire  # type: ignore[method-assign]
    loop, _, _, _, _, _ = make_loop(clock=clock, bank=bank)
    for _ in range(20):
        clock.advance(PERIOD_NS)
        loop.step_group()
    # 20 ticks, chunk of 8: policy boundaries at ticks 0, 8, 16 -> 3 bank reads.
    assert lock_calls["n"] == 3


# --------------------------------------------------------------------------------------
# Async vs synchronous gating (research measurement mode)
# --------------------------------------------------------------------------------------
def test_sync_gate_measures_gate_cost_at_policy_boundaries_only():
    clock = FakeClock()
    gate_calls: list[int] = []
    gate_ms = 3.0

    def gate_fn() -> None:
        gate_calls.append(int(clock.now_ns()))
        clock.advance(int(gate_ms * 1_000_000))

    cfg = make_cfg(sync_gate=True)
    telemetry = Telemetry()
    loop, _, _, _, _, _ = make_loop(cfg=cfg, clock=clock, gate_fn=gate_fn, telemetry=telemetry)
    result = loop.run(max_ticks=20)

    # Policy boundaries at ticks 0, 8, 16 => three synchronous gate calls.
    assert len(gate_calls) == 3
    boundary_reports = [report for report in telemetry.reports if report.gate_ms > 0]
    assert len(boundary_reports) == 3
    assert all(report.gate_ms > 0.0 for report in boundary_reports)
    assert result.latency.series("gate").n == 3
    assert result.gate_account["observations"] == 3
    assert result.gate_account["overruns"] == 0  # 3 ms < 100 ms control period


def test_gate_off_by_default_is_never_called():
    calls = []
    cfg = make_cfg(sync_gate=False)
    loop, _, _, _, _, _ = make_loop(cfg=cfg, gate_fn=lambda: calls.append(1))
    loop.run(max_ticks=20)
    assert calls == []


# --------------------------------------------------------------------------------------
# Context, episodes, telemetry, adaptation
# --------------------------------------------------------------------------------------
def test_set_context_drops_chunk_and_resets_episode():
    clock = FakeClock()
    policy = FakePolicy(clock)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    for _ in range(3):
        clock.advance(PERIOD_NS)
        loop.step_group()
    assert loop.episode_step == 3
    assert loop.chunk_horizon == 8

    loop.set_context(7, "pick the red cube")
    assert loop.episode_step == 0
    assert loop.chunk_horizon == 0  # fresh query, not the previous chunk's tail
    clock.advance(PERIOD_NS)
    loop.step_group()
    assert policy.task_indices[-1] == 7
    assert loop.chunk_horizon == 8


def test_request_chunk_switches_context_at_next_policy_boundary():
    clock = FakeClock()
    policy = FakePolicy(clock)
    loop, _, _, _, _, _ = make_loop(clock=clock, policy=policy)
    loop.step_group()
    loop.request_chunk(task_index=3)
    assert loop.chunk_horizon == 8  # current chunk is not interrupted
    clock.advance(PERIOD_NS)
    loop.step_group()
    assert policy.task_indices[-1] == 3


def test_max_episode_steps_stops_with_episode_complete_then_reset():
    cfg = make_cfg(max_episode_steps=5)
    loop, robot, _, clock, _, _ = make_loop(cfg=cfg)
    result = loop.run()
    assert result.ticks == 5
    assert result.final_state == "stopped"
    assert result.stop_reason == "episode_complete"
    assert result.health is Health.OK  # a finished episode is not a degraded system
    assert len(robot.commands) == 5

    loop.clock.advance(10_000_000_000)  # 10 s of robot re-homing between episodes
    loop.reset_episode()
    assert loop.state is LoopState.IDLE
    result2 = loop.run(max_ticks=3)
    assert result2.ticks == 3
    assert result2.total_ticks == 8
    assert result2.episode_step == 3
    assert result2.final_state == "running"  # the pause was not misread as a stale chunk
    assert result2.stop_reason == "max_ticks"


def test_policy_without_task_index_kwarg_works():
    class SimplePolicy:
        name = "simple"

        def __init__(self) -> None:
            self.calls = 0

        def act(self, observation):
            self.calls += 1
            return ActionChunk(actions=np.zeros((4, 4), dtype=np.float32), created_ns=0)

    clock = FakeClock()
    policy = SimplePolicy()
    loop = ControlLoop(
        FakeRobot(clock),
        policy,
        make_cfg(),
        AdapterBank(),
        FakeSupervisor(clock),
        action_space=FakeActionSpace(),
        clock=clock,
    )
    result = loop.run(max_ticks=10)
    assert result.ticks == 10
    assert policy.calls >= 2


def test_telemetry_receives_reports_and_events_and_errors_are_contained():
    telemetry = Telemetry()
    loop, _, _, _, _, _ = make_loop(telemetry=telemetry)
    loop.run(max_ticks=10)
    assert len(telemetry.reports) == 10
    assert [report.tick for report in telemetry.reports] == list(range(10))
    assert all(isinstance(report.health, Health) for report in telemetry.reports)
    assert any(event.to_state == "running" for event in telemetry.events)

    def explode(report) -> None:
        raise RuntimeError("telemetry bug")

    loop2, _, _, _, _, _ = make_loop(telemetry=Telemetry(on_tick=explode))
    result = loop2.run(max_ticks=5)
    assert result.ticks == 5  # telemetry exceptions never break control
    assert result.telemetry_errors == 5


def test_adaptation_health_is_read_but_training_never_called():
    adaptation = FakeAdaptation()
    loop, _, _, _, _, _ = make_loop(adaptation=adaptation)
    result = loop.run(max_ticks=10)
    assert result.adaptation_health == "healthy"
    assert adaptation.train_calls == 0


def test_set_health_reports_degraded_while_controlling():
    loop, _, _, clock, _, _ = make_loop()
    loop.step_group()
    loop.set_health(Health.DEGRADED, "certificate stale")
    clock.advance(PERIOD_NS)
    report = loop.step_group()
    assert loop.state is LoopState.RUNNING
    assert report.health is Health.DEGRADED
    assert any("health_set" in event.reason for event in loop.events)


# --------------------------------------------------------------------------------------
# Contract-level checks required by the deployment engine
# --------------------------------------------------------------------------------------
def test_loop_result_has_engine_contract_fields():
    loop, _, _, _, _, _ = make_loop()
    result = loop.run(max_ticks=5)
    payload = result.to_dict()
    for key in (
        "ticks",
        "chunks_served",
        "ticks_missed",
        "health",
        "events",
        "latency",
        "stop_reason",
        "wall_s",
        "ticks_per_s",
    ):
        assert key in payload
    assert payload["health"] in {health.value for health in Health}
    assert isinstance(payload["latency"], dict) and "tick" in payload["latency"]
    assert payload["latency"]["tick"]["n"] == 5
    assert payload["episode_step"] == 5


def test_shutdown_is_graceful():
    loop, robot, _, _, _, _ = make_loop()
    loop.step_group()
    loop.shutdown()
    assert loop.state is LoopState.STOPPED
    assert loop.stop_reason == "shutdown"
    assert robot.estopped is False
    loop.step_group()  # terminal: harmless
    assert loop.state is LoopState.STOPPED


def test_engine_episode_loop_rearms_after_episode_complete():
    """The deployment engine runs set_context -> run -> set_context -> run on one loop."""
    cfg = make_cfg(max_episode_steps=4)
    loop, _, policy, _, _, _ = make_loop(cfg=cfg)
    loop.set_context(0, "episode zero")
    first = loop.run()
    assert first.final_state == "stopped"
    assert first.stop_reason == "episode_complete"
    assert first.ticks == 4

    # An episode reset / robot re-home takes real time; that gap must not look like a
    # stale chunk to the watchdog (otherwise every new episode would SAFE_HOLD->STOP).
    loop.clock.advance(30_000_000_000)  # 30 s between episodes
    loop.set_context(1, "episode one")  # same loop, next episode
    second = loop.run()
    assert second.final_state == "stopped"
    assert second.stop_reason == "episode_complete"
    assert second.ticks == 4  # ticks executed in this episode's run() call
    assert second.total_ticks == 8  # cumulative for the loop instance
    assert "chunk_stale_stop" not in second.stop_reason
    assert second.episode_step == 4  # per-episode count was reset
    assert policy.task_indices[-1] == 1


def test_on_chunk_hook_sees_every_installed_chunk_and_cannot_break_control():
    loop, _, _, clock, _, _ = make_loop()
    seen = []
    loop.on_chunk = seen.append
    for _ in range(20):
        clock.advance(PERIOD_NS)
        loop.step_group()
    assert len(seen) == loop.chunks_served == 3  # boundaries at ticks 0, 8, 16

    def broken_hook(chunk):
        raise RuntimeError("engine hook exploded")

    loop2, _, _, clock2, _, _ = make_loop()
    loop2.on_chunk = broken_hook
    result = loop2.run(max_ticks=10)
    assert result.ticks == 10  # the hook failure is logged, not fatal
    assert any("on_chunk_failed" in event.reason for event in loop2.events)
