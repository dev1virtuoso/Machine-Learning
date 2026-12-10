"""The control loop: serve a cached chunk on the servo path, adapt off-path.

Execution model
---------------
Two rates, one actuator:

* **servo rate** (``runtime.servo_hz``): the hard-ish real-time path.  Each tick reads
  the robot state, takes one action row out of the *cached* action chunk, interpolates
  it (see below), maps it to a :class:`~fable.deploy.api.RobotCommand` through the
  injected ``action_space``, passes it through the safety supervisor, and sends it.
  The servo path never calls the policy, never calls the admission gate, never imports
  torch, never blocks on I/O.
* **policy rate** (``runtime.control_hz``): when the cached chunk is exhausted (or the
  policy period elapsed, or the context/task changed), the loop calls
  ``policy.act(observation)`` once, validates the returned chunk, attaches the current
  immutable adapter version from the :class:`~fable.deploy.runtime.swap.AdapterBank`,
  and resets the interpolation cursor.  A servo tick that happens to be a chunk
  boundary pays the policy latency; every other tick serves the cache.

Chunk execution (exact semantics)
---------------------------------
A chunk's rows are **dense servo-rate setpoints**: row ``i`` is the target for the
servo ticks of the chunk, one per tick when ``action_stride_ticks == 1`` (default).
The loop covers ``min(horizon, ticks_per_control_period)`` ticks per chunk:

* ``horizon < ticks_per_control_period``: the chunk is exhausted before the policy
  period elapses, so the loop **re-queries early** (policy evaluated above
  ``control_hz``; freshness over compute).
* ``horizon > ticks_per_control_period``: the loop consumes only the first
  ``ticks_per_control_period`` rows and **truncates** the rest at the next policy
  boundary (stale tail is never executed).
* ``action_stride_ticks > 1``: consecutive rows are reached over ``stride`` servo
  ticks with **linear interpolation** from the last *commanded* action
  (``u = (slot_tick + 1) / stride``).  With the default stride of 1 the interpolation
  degenerates to setpoint pass-through — genuine interpolation happens at chunk
  boundaries when a coarser stride is configured.

State machine
-------------
``IDLE -> ARMED -> RUNNING <-> SAFE_HOLD -> STOPPED / FAULT / ESTOP``

Every transition is recorded as a :class:`LoopEvent` with a reason.  ``STOPPED`` (via
watchdog ``stop_ms``, ``stop_event``, ``shutdown`` or ``episode_complete``), ``FAULT``
and ``ESTOP`` are terminal for the loop instance; :meth:`ControlLoop.reset_episode`
clears a *graceful* ``STOPPED`` so the deployment engine can run the next episode.

Timing contract and honest limits
---------------------------------
* Every tick is scheduled on an absolute deadline (``start + k * servo_period``) and
  its lateness is recorded in a :class:`~fable.deploy.runtime.clock.DeadlineTracker`.
  A deadline miss never throws; it is counted and reported (``ticks_missed``).
* **Python cannot provide hard real-time.**  The GIL, GC, the allocator and the OS
  scheduler can delay any tick by milliseconds.  This loop is *soft* real-time with
  explicit deadline accounting and a watchdog: when a chunk or the state goes stale it
  enters ``SAFE_HOLD`` (decelerate to a hold through the supervisor) and, past
  ``stop_ms``, latches ``STOPPED``.  Use the ``runtime.nice`` /*``cpu_affinity``* hints
  and a ``PREEMPT_RT`` kernel for better bounds; a genuine hard-real-time deployment
  needs the servo path in C/C++ with a real-time executor.
* The servo path is allocation-light but **not allocation-free**: one frozen
  ``RobotCommand`` (via ``dataclasses.replace`` / the action space) and a few small
  numpy temporaries per tick are unavoidable in Python.  It is designed so the
  *chunk-sized* work (policy inference, gate, telemetry serialisation) is off the
  servo path; see the measured per-tick overhead in the report.
* At most one bank-lock acquisition per tick (only at a chunk boundary, via
  ``AdapterBank.acquire_pinned``, which also counts the adoption in the same critical
  section).  The supervisor may take its own lock internally.
* The only file-system access is ``os.path.exists(cfg.runtime.estop_file)`` when an
  e-stop file is configured — a single ``stat`` per tick, deliberately kept because an
  externally triggered e-stop must work even if the process is otherwise wedged.
What is NOT guaranteed
---------------------
* No hard deadline: a Python tick can be preempted for milliseconds (GC, allocator,
  page fault, scheduler).  Misses are reported, not prevented.
* No automatic recovery from ``FAULT``/``ESTOP``: those are latched and require an
  operator (or a process restart).  Only a graceful ``STOPPED`` with reason
  ``episode_complete`` is auto-cleared by the next :meth:`ControlLoop.run`.
* ``TickReport``/``LoopEvent``/``RobotCommand`` objects are allocated per tick (or per
  event); this loop is allocation-*light*, not allocation-free.  A real hard-real-time
  servo path belongs in a compiled executor.
* The loop does not verify the certificate, does not read the gate decision on the
  servo path, and does not call training methods.  It trusts that the adaptation
  worker only publishes a version after the gate certified it.

* ``sync_gate=True`` is a **research mode**: it calls ``gate_fn`` inside the
  policy-rate step purely to *measure* the cost of synchronous gating for the paper.
  It is not the recommended deployment mode (the recommended mode keeps the gate in
  the background adaptation worker; the control path only ever sees a published
  adapter version).

Adapter swaps
-------------
The loop is adaptation-agnostic.  It reads ``bank.latest()`` at chunk boundaries (never
between ticks), keeps a pinned snapshot for the lifetime of the chunk, records
``adapter_version`` on every command/report, and increments ``adapter_swaps`` when the
version changes.  The first adopted version counts as a swap (from "none").  The loop
never calls training methods; it only reads ``adaptation.health`` for telemetry.

Injection seams (tests need no heavy dependencies)
--------------------------------------------------
``robot``, ``policy``, ``supervisor``, ``action_space``, ``clock``, ``telemetry``,
``gate_fn`` and ``adaptation`` are all duck-typed and injected.  If ``supervisor`` or
``action_space`` is ``None`` they are built lazily from the local packages
(``fable.robot.safety`` / ``fable.deploy.policy.base``) with a documented fallback, so
unit tests can pass fakes and the real deployment can pass the production objects.
"""

from __future__ import annotations

import inspect
import os
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ..api import (
    ActionChunk,
    AdapterVersion,
    ControlMode,
    Health,
    Observation,
    RobotCommand,
    RobotState,
    TickReport,
    with_velocity_scale,
)
from ..config import DeployConfig
from .clock import Clock, DeadlineTracker, MonotonicClock, PeriodicTimer
from .latency import DeadlineAccount, LatencyReport
from .swap import AdapterBank

__all__ = ["ControlLoop", "LoopEvent", "LoopResult", "LoopState"]


NS_PER_MS = 1_000_000


class LoopState(str, Enum):
    """Control-loop lifecycle.  ``STOPPED``/``FAULT``/``ESTOP`` are terminal."""

    IDLE = "idle"
    ARMED = "armed"
    RUNNING = "running"
    SAFE_HOLD = "safe_hold"
    STOPPED = "stopped"
    FAULT = "fault"
    ESTOP = "estop"


_TERMINAL = (LoopState.STOPPED, LoopState.FAULT, LoopState.ESTOP)


@dataclass(frozen=True)
class LoopEvent:
    """One state-machine transition or notable decision, in order."""

    tick: int
    timestamp_ns: int
    from_state: str
    to_state: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "tick": int(self.tick),
            "timestamp_ns": int(self.timestamp_ns),
            "from": self.from_state,
            "to": self.to_state,
            "reason": self.reason,
        }


@dataclass
class LoopResult:
    """Everything one control run produced.

    ``ticks`` / ``ticks_missed`` describe **this** ``run()`` call (they are what the
    deployment engine reports per episode); ``total_ticks`` / ``total_ticks_missed``
    are cumulative for the loop instance across episodes.  ``wall_s`` /
    ``ticks_per_s`` also describe this call only.  ``latency`` is the per-stage
    :class:`~fable.deploy.runtime.latency.LatencyReport` (stages: ``tick``, ``read``,
    ``policy``, ``gate``, ``supervisor``, ``send``).  ``ticks_missed`` counts servo
    deadlines that were late by more than half a period.
    """

    ticks: int
    chunks_served: int
    ticks_missed: int
    health: Health
    events: List[LoopEvent]
    latency: LatencyReport
    stop_reason: str
    adapter_swaps: int
    wall_s: float
    ticks_per_s: float
    final_state: str = ""
    episode_step: int = 0
    policy_failures: int = 0
    chunks_rejected: int = 0
    telemetry_errors: int = 0
    deadline_stats: Dict[str, Any] = field(default_factory=dict)
    gate_account: Dict[str, Any] = field(default_factory=dict)
    adaptation_health: Optional[str] = None
    total_ticks: int = 0
    total_ticks_missed: int = 0

    def to_dict(self) -> dict:
        return {
            "ticks": int(self.ticks),
            "chunks_served": int(self.chunks_served),
            "ticks_missed": int(self.ticks_missed),
            "health": self.health.value,
            "events": [event.to_dict() for event in self.events],
            "latency": self.latency.to_dict(),
            "stop_reason": self.stop_reason,
            "adapter_swaps": int(self.adapter_swaps),
            "wall_s": float(self.wall_s),
            "ticks_per_s": float(self.ticks_per_s),
            "final_state": self.final_state,
            "episode_step": int(self.episode_step),
            "policy_failures": int(self.policy_failures),
            "chunks_rejected": int(self.chunks_rejected),
            "telemetry_errors": int(self.telemetry_errors),
            "deadline_stats": dict(self.deadline_stats),
            "gate_account": dict(self.gate_account),
            "adaptation_health": self.adaptation_health,
            "total_ticks": int(self.total_ticks),
            "total_ticks_missed": int(self.total_ticks_missed),
        }


def _health_for(state: LoopState) -> Health:
    if state is LoopState.SAFE_HOLD:
        return Health.SAFE_HOLD
    if state is LoopState.FAULT:
        return Health.FAULT
    if state is LoopState.ESTOP:
        return Health.ESTOP
    if state is LoopState.STOPPED:
        # A latched stop is not a healthy state for control; the deployment engine
        # must treat STOPPED as "no longer commanding" regardless of reason.
        return Health.DEGRADED
    return Health.OK


class _DefaultActionSpace:
    """Fallback mapping normalised policy rows -> :class:`RobotCommand`.

    Used only when the deployment engine does not inject a real
    ``fable.deploy.api.ActionSpace``.  Implements the same protocol: ``to_robot``,
    ``normalise``, ``clamp``.  Deliberately simple: deltas are scaled by
    ``cfg.policy.action_scale`` and joint targets are clipped to the robot's declared
    limits when the backend exposes them.  The production path should inject the
    policy stack's own action space (it knows the training-time normalisation).
    """

    def __init__(self, cfg: DeployConfig, robot=None) -> None:
        self.mode = ControlMode(cfg.robot.control_mode)
        self.dim = int(cfg.policy.action_dim)
        scale = np.asarray(cfg.policy.action_scale, dtype=np.float64).reshape(-1)
        if scale.size < self.dim:
            scale = np.concatenate([scale, np.ones(self.dim - scale.size)])
        self.scale = scale[: self.dim]
        caps = getattr(robot, "capabilities", None)
        self.lower = np.asarray(getattr(caps, "joint_lower", np.full(self.dim, -2.9)), dtype=np.float64)
        self.upper = np.asarray(getattr(caps, "joint_upper", np.full(self.dim, 2.9)), dtype=np.float64)
        self._clamped = False

    def clamp(self, action: np.ndarray) -> np.ndarray:
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.size != self.dim:
            raise ValueError(f"action must have {self.dim} entries, got {arr.size}")
        clipped = np.clip(arr, -1.0, 1.0)
        self._clamped = not np.array_equal(clipped, arr)
        return clipped

    def to_robot(self, action: np.ndarray, state: RobotState) -> RobotCommand:
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        if act.size != self.dim:
            raise ValueError(f"action must have {self.dim} entries, got {act.size}")
        self._clamped = False
        now = int(getattr(state, "timestamp_ns", 0))
        if self.mode is ControlMode.EEF_DELTA:
            delta = act[:3] * self.scale[:3]
            gripper = float(np.clip(act[3], 0.0, 1.0)) if self.dim > 3 else None
            return RobotCommand(timestamp_ns=now, mode=self.mode, eef_delta=delta, gripper=gripper)
        if self.mode is ControlMode.JOINT_POSITION:
            target = np.clip(act * self.scale, self.lower[: self.dim], self.upper[: self.dim])
            if not np.array_equal(target, act):
                self._clamped = True
            gripper = float(np.clip(act[3], 0.0, 1.0)) if self.dim > 3 else None
            return RobotCommand(timestamp_ns=now, mode=self.mode, joints=target, gripper=gripper)
        if self.mode is ControlMode.EEF_POSE:
            base_pos = np.asarray(getattr(state, "eef_position", np.zeros(3)), dtype=np.float64)[:3]
            pos = base_pos + act[:3] * self.scale[:3]
            rot = np.asarray(getattr(state, "eef_rotation", np.eye(3)), dtype=np.float64).reshape(3, 3)
            return RobotCommand(timestamp_ns=now, mode=self.mode, eef_position=pos, eef_rotation=rot)
        # VELOCITY
        vel = act * self.scale
        return RobotCommand(timestamp_ns=now, mode=self.mode, velocities=vel)

    def normalise(self, command: RobotCommand, state: RobotState) -> np.ndarray:
        if self.mode is ControlMode.EEF_DELTA and command.eef_delta is not None:
            arr = np.zeros(self.dim, dtype=np.float64)
            arr[:3] = np.asarray(command.eef_delta, dtype=np.float64)[:3] / np.where(
                np.abs(self.scale[:3]) > 1e-12, self.scale[:3], 1.0
            )
            return arr
        if self.mode is ControlMode.JOINT_POSITION and command.joints is not None:
            arr = np.asarray(command.joints, dtype=np.float64).reshape(-1)[: self.dim]
            return arr / np.where(np.abs(self.scale) > 1e-12, self.scale, 1.0)
        return np.zeros(self.dim, dtype=np.float64)


class _PassthroughSupervisor:
    """Fail-closed *placeholder* supervisor used when no real supervisor is available.

    It only clips ``velocity_scale`` to [0, 1] and stamps nothing else.  It performs
    **no** safety checking — it exists so the loop is importable and testable without
    the safety package, and the loop logs one event when it is used.  A real deployment
    must inject :class:`fable.robot.safety.SafetySupervisor`.
    """

    def __init__(self, safety_cfg=None) -> None:
        self.safety_cfg = safety_cfg
        self.latched = False
        self.estopped = False
        self.degraded = True

    def step(self, state, desired_command, now_ns):  # noqa: ANN001 - protocol shape
        return with_velocity_scale(desired_command, float(desired_command.velocity_scale)), None

    def estop(self, reason: str = "") -> None:
        self.latched = True
        self.estopped = True


class ControlLoop:
    """The deployment control loop.  See the module docstring for the full contract.

    Parameters
    ----------
    robot:
        ``fable.deploy.api.RobotBackend`` implementation (or a fake with ``read`` /
        ``send`` / ``estop`` / ``healthy``).
    policy:
        ``fable.deploy.api.VLAPolicy`` implementation (or a fake with ``act``).
    cfg:
        The deployment :class:`~fable.deploy.config.DeployConfig`.
    bank:
        :class:`~fable.deploy.runtime.swap.AdapterBank`: the only channel between the
        adaptation worker and the control path.
    supervisor:
        ``fable.robot.safety.SafetySupervisor``-like object exposing
        ``step(state, desired_command, now_ns) -> (RobotCommand, SafetyEvent)`` and
        ``estop(reason)``.  May be ``None`` for import-only/test use, in which case a
        lazily built supervisor is used (real package if importable, otherwise a
        documented passthrough placeholder).
    action_space:
        ``fable.deploy.api.ActionSpace`` mapping one chunk row to a ``RobotCommand``.
        If ``None``, built lazily from ``cfg.policy.action_space`` / ``action_scale``;
        the lazy builder first tries ``fable.deploy.policy.base`` (the policy stack's
        real action space) and falls back to :class:`_DefaultActionSpace`.
    clock:
        :class:`~fable.deploy.runtime.clock.Clock`; defaults to ``MonotonicClock``.
        **Inject a FakeClock in tests** — the loop never calls ``time`` for scheduling.
    telemetry:
        Optional callable ``(TickReport) -> None`` or object with ``on_tick(report)``
        and/or ``on_event(LoopEvent)``.  Exceptions are counted, never propagated.
    gate_fn:
        Only used when ``cfg.runtime.sync_gate`` is true (research measurement mode).
    adaptation:
        Optional adaptation worker object; the loop only reads ``.health``.
    """

    #: Observation keys the loop tries on ``robot`` before synthesising one.
    _OBSERVATION_METHODS = ("read_observation",)

    def __init__(
        self,
        robot,
        policy,
        cfg: DeployConfig,
        bank: AdapterBank,
        supervisor=None,
        *,
        action_space=None,
        clock: Optional[Clock] = None,
        telemetry=None,
        gate_fn: Optional[Callable[[], Any]] = None,
        adaptation=None,
    ) -> None:
        self.robot = robot
        self.policy = policy
        self.cfg = cfg
        self.bank = bank
        self.clock: Clock = clock if clock is not None else MonotonicClock()
        self.telemetry = telemetry
        self.gate_fn = gate_fn
        self.adaptation = adaptation

        rt = cfg.runtime
        self._servo_hz = float(rt.servo_hz)
        self._control_hz = float(rt.control_hz)
        self._servo_period_ns = max(1, int(round(1e9 / self._servo_hz)))
        self._ticks_per_control = max(1, int(round(self._servo_hz / self._control_hz)))
        deadline_ms = float(rt.deadline_ms) if rt.deadline_ms > 0 else 1.5 * (1000.0 / self._control_hz)
        self._deadline_ms = deadline_ms
        self._deadline_ns = int(round(deadline_ms * NS_PER_MS))
        self._watchdog_ns = int(round(float(rt.watchdog_ms) * NS_PER_MS))
        self._stop_ns = int(round(float(rt.stop_ms) * NS_PER_MS))
        self._state_freshness_ns = int(round(float(cfg.safety.state_freshness_ms) * NS_PER_MS))
        self._max_overruns = int(rt.max_overruns)
        self._max_episode_steps = int(rt.max_episode_steps)
        self._telemetry_every = max(1, int(rt.telemetry_every))
        self._max_action_step = float(cfg.policy.max_action_step)
        #: Interpolation stride: rows reached over this many servo ticks (>1 enables
        #: genuine linear interpolation; 1 = dense servo-rate setpoints).
        self.action_stride_ticks = 1
        self._hold_ramp_ticks = max(
            1,
            int(round(min(500.0, 0.5 * float(rt.watchdog_ms)) / (1000.0 / self._servo_hz))),
        )

        # -- collaborators (lazy where documented) ----------------------------------
        self._supervisor = supervisor
        self._supervisor_fallback = False
        self._action_space = action_space
        self._action_dim = (
            int(getattr(action_space, "dim", cfg.policy.action_dim))
            if action_space is not None
            else int(cfg.policy.action_dim)
        )
        self._sync_gate = bool(rt.sync_gate and gate_fn is not None)
        self._gate_account = DeadlineAccount(1000.0 / self._control_hz)

        # -- state ------------------------------------------------------------------
        self._state = LoopState.IDLE
        self._health = Health.OK
        self._health_override: Optional[Health] = None
        self._tick = 0
        self._episode_step = 0
        self._context_id = 0
        self._task_index = int(cfg.adaptation.task_index)
        self._instruction = str(cfg.policy.task_instruction)
        self._pending_task_index: Optional[int] = None
        self._pending_instruction: Optional[str] = None
        self._chunk_dirty = False
        self._events: List[LoopEvent] = []
        self._max_events = 2048
        self._stop_reason = ""
        self._shutdown_requested = False
        self._estopped = False
        self._estop_reason = ""
        self._telemetry_errors = 0
        self._latency = LatencyReport(capacity=4096)
        self._deadlines = DeadlineTracker(capacity=8192, tolerance_ns=max(1, self._servo_period_ns // 2))
        self._timer = PeriodicTimer(self._servo_period_ns, self.clock)
        self._phase_start_ns: Optional[int] = None
        self._phase_tick0 = 0

        # -- chunk / interpolation state -------------------------------------------
        self._chunk: Optional[ActionChunk] = None
        self._chunk_context_id = -1
        self._chunk_arrival_ns = 0
        self._last_good_chunk_ns = 0
        #: Watchdog reference for "no usable chunk yet": reset at run/episode/context
        #: boundaries so an episode gap is never mistaken for a stale chunk.
        self._chunk_watch_ns = 0
        self._idx = 0
        self._slot_tick = 0
        self._ticks_since_policy = 0
        self._exec_ticks = 0
        self._action_dim_buffer = 0
        self._prev_action: Optional[np.ndarray] = None
        self._out_action: Optional[np.ndarray] = None
        self._scratch: Optional[np.ndarray] = None
        self._last_horizon_index = -1
        self._last_policy_ms = 0.0
        self._last_gate_ms = 0.0
        self._policy_call_start_ns = 0

        # -- adapter / pinning ------------------------------------------------------
        self._adapter: Optional[AdapterVersion] = None
        self._adapter_version = -1
        self._adapter_swaps = 0
        self._pin_cm = None
        self._pin_release = None
        self._adaptation_health = None

        # -- robot / safety state ---------------------------------------------------
        self._last_safe_command: Optional[RobotCommand] = None
        self._hold_base_command: Optional[RobotCommand] = None
        self._hold_ticks = 0
        self._policy_failures = 0
        self._consecutive_failures = 0
        self._chunks_served = 0
        self._chunks_rejected = 0
        self._ticks_missed = 0

        # -- policy signature detection (once; keeps the hot path branch-free) ------
        self._act_task_kw = self._detect_act_task_kw()

        #: Optional hook called with the raw chunk after install (engine integrations).
        self.on_chunk: Optional[Callable[[ActionChunk], None]] = None

        # Build the action space here, at construction, never lazily on the servo path.
        # (The engine passes one explicitly; the lazy path imports the policy stack,
        # which imports torch — that must not happen inside a control tick.)
        if self._action_space is None:
            self._action_space = self._build_action_space()

    # ----------------------------------------------------------------------------------
    # Public read-only surface
    # ----------------------------------------------------------------------------------
    @property
    def state(self) -> LoopState:
        return self._state

    @property
    def health(self) -> Health:
        return self._health

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def episode_step(self) -> int:
        return self._episode_step

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    @property
    def adapter_version(self) -> int:
        return self._adapter_version

    @property
    def adapter(self) -> Optional[AdapterVersion]:
        return self._adapter

    @property
    def chunks_served(self) -> int:
        return self._chunks_served

    @property
    def adapter_swaps(self) -> int:
        return self._adapter_swaps

    @property
    def events(self) -> List[LoopEvent]:
        return list(self._events)

    @property
    def latency(self) -> LatencyReport:
        return self._latency

    @property
    def last_action(self) -> Optional[np.ndarray]:
        """Copy of the last commanded (interpolated) policy-space action, for tests."""
        return None if self._out_action is None else self._out_action.copy()

    @property
    def chunk_horizon(self) -> int:
        return int(self._chunk.horizon) if self._chunk is not None else 0

    @property
    def held_chunk_age_ms(self) -> float:
        if self._last_good_chunk_ns == 0:
            return 0.0
        return (int(self.clock.now_ns()) - self._last_good_chunk_ns) / NS_PER_MS

    @property
    def control_period_ms(self) -> float:
        return 1000.0 / self._control_hz

    # ----------------------------------------------------------------------------------
    # Context / episode control
    # ----------------------------------------------------------------------------------
    def set_context(self, task_index: int, instruction: str = "") -> None:
        """Switch task/instruction immediately and drop the cached chunk.

        The next tick issues a fresh ``policy.act`` for the new context, so a new
        episode never starts by executing the tail of the previous chunk.  Resets
        :attr:`episode_step` to 0.
        """
        self._task_index = int(task_index)
        self._instruction = str(instruction)
        self._pending_task_index = None
        self._pending_instruction = None
        self._context_id += 1
        self._episode_step = 0
        self._drop_chunk()
        self._chunk_dirty = False
        self._record_event(f"context_set:task={self._task_index}")

    def request_chunk(self, task_index: Optional[int] = None, instruction: str = "") -> None:
        """Schedule a task/instruction for the *next* policy query (next chunk).

        Unlike :meth:`set_context` this does not interrupt the current chunk: the
        current episode may finish its cached actions, and the new context is applied
        when the loop next queries the policy.  The chunk is marked dirty so the query
        happens at the next policy boundary even if the chunk has not been exhausted.
        """
        if task_index is not None:
            self._pending_task_index = int(task_index)
        if instruction:
            self._pending_instruction = str(instruction)
        self._chunk_dirty = True

    def reset_episode(self, task_index: Optional[int] = None, instruction: str = "") -> None:
        """Clear a graceful ``STOPPED`` (e.g. ``episode_complete``) to start a new one.

        Refuses from ``FAULT``/``ESTOP``: those need a human and a re-arm, by design.
        """
        if self._state in (LoopState.FAULT, LoopState.ESTOP):
            raise RuntimeError(f"cannot reset episode from {self._state.value}")
        old = self._state
        self._drop_chunk()
        self._release_pin()
        self._state = LoopState.IDLE
        self._health = Health.OK
        self._health_override = None
        self._stop_reason = ""
        self._estopped = False
        self._estop_reason = ""
        self._episode_step = 0
        self._hold_ticks = 0
        self._hold_base_command = None
        self._last_good_chunk_ns = 0
        self._chunk_watch_ns = int(self.clock.now_ns())
        if old is not LoopState.IDLE:
            self._record_event(f"reset_episode:from={old.value}")
        if task_index is not None or instruction:
            self.set_context(task_index if task_index is not None else self._task_index, instruction)

    def set_health(self, health, reason: str = "") -> None:
        """External health signal (e.g. the adaptation worker reports DEGRADED).

        ``ESTOP`` latches the loop, ``FAULT`` stops it, anything else only changes the
        reported health while the loop keeps controlling (e.g. ``DEGRADED`` while the
        certificate layer is stale).
        """
        value = health if isinstance(health, Health) else Health(str(health))
        if value is Health.ESTOP:
            self.trigger_estop(reason or "set_health")
            return
        if value is Health.FAULT:
            self._transition(LoopState.FAULT, reason or "set_health")
            return
        self._health_override = value
        if self._state is LoopState.RUNNING:
            self._health = value
        self._record_event(f"health_set:{value.value}:{reason}")

    def trigger_estop(self, reason: str = "") -> None:
        """Latched emergency stop: command ``robot.estop`` once, never command again."""
        if self._state is LoopState.ESTOP:
            return
        self._estopped = True
        self._estop_reason = str(reason)
        self._transition(LoopState.ESTOP, reason or "estop")

    def shutdown(self) -> None:
        """Graceful stop (no e-stop): latch ``STOPPED`` and release the adapter pin."""
        if self._state in _TERMINAL:
            return
        self._shutdown_requested = True
        self._transition(LoopState.STOPPED, "shutdown")

    # ----------------------------------------------------------------------------------
    # Main entry points
    # ----------------------------------------------------------------------------------
    def run(self, max_ticks: Optional[int] = None, stop_event=None) -> LoopResult:
        """Run the control loop until a limit/terminal state; return the result.

        ``max_ticks`` limits servo ticks *for this call* (``None`` = until
        ``max_episode_steps``/stop conditions).  A natural completion leaves the loop
        in ``RUNNING`` with ``stop_reason="max_ticks"``; watchdog/shutdown/estop
        transitions are terminal.  ``stop_event`` is polled once per tick (an
        object with ``is_set()``, e.g. ``threading.Event``).
        """
        if self._state in (LoopState.FAULT, LoopState.ESTOP):
            raise RuntimeError(f"control loop is terminal ({self._state.value}); re-arm is required")
        if self._state is LoopState.STOPPED:
            if self._stop_reason != "episode_complete":
                raise RuntimeError(
                    f"control loop stopped ({self._stop_reason!r}); reset_episode() before running again"
                )
            # A natural episode boundary is re-armable: the deployment engine runs its
            # episode loop as set_context -> run -> set_context -> run on one loop.
            self.reset_episode()
        # Per-run latency accounting: the report attached to LoopResult describes this
        # run only (the previous episode's samples must not blur the percentiles).
        self._latency = LatencyReport(capacity=self._latency.capacity)
        wall0 = time.perf_counter()
        start = int(self.clock.now_ns())
        self._phase_start_ns = start
        self._phase_tick0 = self._tick
        self._timer.reset(start + self._servo_period_ns)

        if self._state is LoopState.IDLE:
            self._transition(LoopState.ARMED, "run")
        if self._state is LoopState.ARMED:
            self._warmup()
        if self._state is LoopState.ARMED:
            self._transition(LoopState.RUNNING, "armed")

        limit = int(max_ticks) if max_ticks is not None else None
        executed = 0
        missed_before = self._ticks_missed
        while True:
            if self._state in _TERMINAL:
                break
            if stop_event is not None and getattr(stop_event, "is_set", lambda: False)():
                self._stop_reason = self._stop_reason or "stop_event"
                self._transition(LoopState.STOPPED, "stop_event")
                break
            if self._shutdown_requested:
                break
            if limit is not None and executed >= limit:
                self._stop_reason = self._stop_reason or "max_ticks"
                break
            ticks_before = self._tick
            try:
                self.step_group()
            except Exception as exc:  # defensive: a bug must not leave the arm moving
                self._note_error(f"loop_exception:{type(exc).__name__}:{exc}")
                self._transition(LoopState.FAULT, f"loop_exception:{type(exc).__name__}")
                break
            if self._tick > ticks_before:
                executed += 1  # a real servo tick ran (not a terminal no-op report)
            if self._state in _TERMINAL:
                break
            if limit is not None and executed >= limit:
                self._stop_reason = self._stop_reason or "max_ticks"
                break
            # Sleep until the next absolute servo deadline (FakeClock: instant).
            self._timer.wait()

        wall_s = time.perf_counter() - wall0
        ticks = int(executed)  # ticks executed in THIS run() call
        result = LoopResult(
            ticks=ticks,
            chunks_served=self._chunks_served,
            ticks_missed=self._ticks_missed - missed_before,
            health=self._health,
            events=list(self._events),
            latency=self._latency,
            stop_reason=self._stop_reason,
            adapter_swaps=self._adapter_swaps,
            wall_s=float(wall_s),
            ticks_per_s=(float(ticks) / wall_s) if wall_s > 1e-12 else 0.0,
            final_state=self._state.value,
            episode_step=self._episode_step,
            policy_failures=self._policy_failures,
            chunks_rejected=self._chunks_rejected,
            telemetry_errors=self._telemetry_errors,
            deadline_stats=self._deadlines.stats(),
            gate_account=self._gate_account.to_dict(),
            adaptation_health=self._adaptation_health,
            total_ticks=self._tick,
            total_ticks_missed=self._ticks_missed,
        )
        self._release_pin()
        return result

    def step_group(self) -> TickReport:
        """Advance exactly one servo tick (the unit tests drive the loop with this).

        Auto-arms an ``IDLE`` loop so a test can call ``step_group()`` directly.  In a
        terminal state this returns a synthetic terminal report without commanding the
        robot (the loop is latched; only :meth:`reset_episode` clears a graceful stop).
        """
        if self._state in _TERMINAL:
            return self._terminal_report()
        if self._state is LoopState.IDLE:
            self._transition(LoopState.ARMED, "step_group")
            self._transition(LoopState.RUNNING, "step_group")
        if self._episode_complete():
            self._transition(LoopState.STOPPED, "episode_complete")
            return self._terminal_report()

        t0 = time.perf_counter_ns()
        report: TickReport
        try:
            report = self._step_once()
            self._tick += 1
            self._episode_step += 1
        finally:
            elapsed_ns = time.perf_counter_ns() - t0
            self._latency.record("tick", elapsed_ns)
        self._emit_telemetry(report)
        return report

    # ----------------------------------------------------------------------------------
    # One tick
    # ----------------------------------------------------------------------------------
    def _step_once(self) -> TickReport:
        tick_index = self._tick
        now = int(self.clock.now_ns())
        if self._phase_start_ns is None:
            self._phase_start_ns = now
            self._phase_tick0 = tick_index
        expected = self._phase_start_ns + (tick_index - self._phase_tick0) * self._servo_period_ns
        jitter = now - expected
        if jitter < 0:
            jitter = 0
        missed = self._deadlines.record(jitter)
        if missed:
            self._ticks_missed += 1

        # --- fail-closed conditions, checked before anything touches the actuator ---
        estop_reason = self._estop_condition()
        if estop_reason:
            self.trigger_estop(estop_reason)
            return self._report(tick_index, now, jitter, missed, note=f"estop:{estop_reason}")
        if self._state is LoopState.ESTOP:  # latched by another thread
            return self._report(tick_index, now, jitter, missed, note="estop:latched")

        # --- 1. read one coherent state ---------------------------------------------
        read_t0 = time.perf_counter_ns()
        try:
            state = self.robot.read()
        except Exception as exc:
            self._latency.record("read", time.perf_counter_ns() - read_t0)
            self._note_error(f"robot_read_failed:{type(exc).__name__}:{exc}")
            self._transition(LoopState.FAULT, f"robot_read_failed:{type(exc).__name__}")
            return self._report(tick_index, now, jitter, missed, note="robot_read_failed")
        self._latency.record("read", time.perf_counter_ns() - read_t0)

        if not getattr(self.robot, "healthy", True) or not getattr(state, "healthy", True):
            self.trigger_estop("robot_unhealthy")
            return self._report(tick_index, now, jitter, missed, note="estop:robot_unhealthy")

        now = int(self.clock.now_ns())

        # --- 2. watchdog: stale state or stale chunk -> SAFE_HOLD / STOPPED ---------
        state_age_ns = now - int(getattr(state, "timestamp_ns", now))
        reference_ns = self._last_good_chunk_ns
        if self._chunk_watch_ns > reference_ns:
            reference_ns = self._chunk_watch_ns
        if not reference_ns:
            reference_ns = self._phase_start_ns if self._phase_start_ns is not None else now
        chunk_age_ns = now - reference_ns
        if chunk_age_ns > self._stop_ns and self._stop_ns > 0:
            self._transition(LoopState.STOPPED, f"chunk_stale_stop:{chunk_age_ns / NS_PER_MS:.0f}ms")
            return self._report(tick_index, now, jitter, missed, note="chunk_stale_stop")
        watch_reason = ""
        if state_age_ns > self._state_freshness_ns:
            watch_reason = f"state_stale:{state_age_ns / NS_PER_MS:.0f}ms"
        elif chunk_age_ns > self._watchdog_ns:
            # Covers both "the cached chunk aged out" and "we have not obtained a
            # usable chunk since the run/episode started" (e.g. a policy that is
            # consistently too slow to produce a fresh chunk).
            watch_reason = f"chunk_stale:{chunk_age_ns / NS_PER_MS:.0f}ms"
        if watch_reason:
            self._enter_safe_hold(watch_reason)
            return self._hold_tick(tick_index, state, now, jitter, missed, watch_reason)

        # --- 3. policy-rate step at a chunk boundary --------------------------------
        policy_ms = 0.0
        gate_ms = 0.0
        if self._policy_due():
            ok = self._update_chunk(state, now)
            policy_ms = self._last_policy_ms
            gate_ms = self._last_gate_ms
            if self._state in _TERMINAL:
                return self._report(
                    tick_index, now, jitter, missed,
                    policy_ms=policy_ms, gate_ms=gate_ms, note="terminal_after_chunk",
                )
            now = int(self.clock.now_ns())
            if not ok:
                # No usable chunk: enter (or stay in) SAFE_HOLD, keep the last safe
                # command and decelerate through the supervisor.
                self._enter_safe_hold("chunk_unavailable")
                return self._hold_tick(
                    tick_index, state, now, jitter, missed, "chunk_unavailable", policy_ms, gate_ms
                )

        if self._chunk is None:  # pragma: no cover - defensive
            self._enter_safe_hold("no_chunk")
            return self._hold_tick(tick_index, state, now, jitter, missed, "no_chunk", policy_ms, gate_ms)

        if self._state is LoopState.SAFE_HOLD:
            self._transition(LoopState.RUNNING, "chunk_recovered")

        # --- 4. consume one interpolated action ------------------------------------
        action = self._next_action()
        desired = self._build_desired(action, state, now)
        if desired is None:
            return self._report(
                tick_index, now, jitter, missed,
                policy_ms=policy_ms, gate_ms=gate_ms, note="action_space_failed",
            )

        # --- 5. safety supervisor (single gate between policy and actuator) -------
        sup_t0 = time.perf_counter_ns()
        command, safety_event = self._supervise(state, desired, now)
        self._latency.record("supervisor", time.perf_counter_ns() - sup_t0)
        if command is None:
            return self._report(
                tick_index, now, jitter, missed,
                policy_ms=policy_ms, gate_ms=gate_ms, note="supervisor_veto",
            )
        clamped = bool(getattr(safety_event, "clamped", False)) or self._was_clamped(desired, command)

        # --- 6. send ---------------------------------------------------------------
        send_t0 = time.perf_counter_ns()
        try:
            self.robot.send(command)
        except Exception as exc:
            self._latency.record("send", time.perf_counter_ns() - send_t0)
            self._note_error(f"robot_send_failed:{type(exc).__name__}:{exc}")
            self.trigger_estop("robot_send_failed")
            return self._report(
                tick_index, now, jitter, missed,
                policy_ms=policy_ms, gate_ms=gate_ms, note="robot_send_failed",
            )
        self._latency.record("send", time.perf_counter_ns() - send_t0)
        self._last_safe_command = command

        return self._report(
            tick_index,
            now,
            jitter,
            missed,
            policy_ms=policy_ms,
            gate_ms=gate_ms,
            horizon_index=self._last_horizon_index,
            clamped=clamped,
            note=self._event_note(safety_event),
        )

    # ----------------------------------------------------------------------------------
    # Policy-rate chunk update
    # ----------------------------------------------------------------------------------
    def _update_chunk(self, state: RobotState, now: int) -> bool:
        """Query the policy at a chunk boundary.  Returns True iff a chunk was installed."""
        self._apply_pending_context()
        observation = self._observe(state, now)
        self._swap_adapter_if_needed()

        self._policy_call_start_ns = int(self.clock.now_ns())
        policy_t0 = time.perf_counter_ns()
        error: Optional[BaseException] = None
        chunk = None
        try:
            chunk = self._call_act(observation)
        except Exception as exc:  # policy failures are handled, never propagated
            error = exc
        policy_ms = (time.perf_counter_ns() - policy_t0) / NS_PER_MS
        self._last_policy_ms = policy_ms
        self._latency.add("policy", policy_ms)

        gate_ms = 0.0
        if self._sync_gate:
            gate_t0 = time.perf_counter_ns()
            try:
                self.gate_fn()  # type: ignore[misc]
            except Exception as exc:
                self._note_error(f"gate_fn_failed:{type(exc).__name__}:{exc}")
            gate_ms = (time.perf_counter_ns() - gate_t0) / NS_PER_MS
            self._last_gate_ms = gate_ms
            self._latency.add("gate", gate_ms)
            self._gate_account.observe(gate_ms)

        if error is not None:
            return self._policy_failure(f"policy_exception:{type(error).__name__}:{error}", now)

        now_after = int(self.clock.now_ns())
        ok, reason = self._validate_chunk(chunk, now_after)
        if not ok:
            if reason.startswith("stale"):
                self._chunks_rejected += 1
                self._record_event(f"chunk_rejected:{reason}")
                return False  # not a policy failure: the policy answered, just too late
            return self._policy_failure(f"invalid_chunk:{reason}", now_after)

        self._install_chunk(chunk, now_after)
        return True

    def _install_chunk(self, chunk: ActionChunk, now: int) -> None:
        self._read_adaptation_health()
        self._chunk = chunk
        self._chunk_context_id = self._context_id
        self._chunk_arrival_ns = now
        self._last_good_chunk_ns = now
        self._idx = 0
        self._slot_tick = 0
        self._ticks_since_policy = 0
        self._chunk_dirty = False
        self._chunks_served += 1
        self._consecutive_failures = 0
        self._last_horizon_index = -1
        self._ensure_action_buffers(int(chunk.actions.shape[1]))
        self._record_event(
            f"chunk_installed:h={chunk.horizon},v={int(getattr(chunk, 'adapter_version', -1))},"
            f"task={self._task_index}"
        )
        hook = self.on_chunk
        if hook is not None:
            try:
                hook(chunk)
            except Exception as exc:  # an integration hook must not break control
                self._note_error(f"on_chunk_failed:{type(exc).__name__}:{exc}")

    def _validate_chunk(self, chunk, now: int) -> "tuple[bool, str]":
        """Validate a chunk before it may reach the servo path.

        Checks, in order: it is chunk-like, horizon > 0, finite, action dimension
        stable, per-row step bounded by ``cfg.policy.max_action_step``, and it is not
        already older than ``runtime.watchdog_ms`` when it arrives (a chunk born stale
        must never be executed).
        """
        if chunk is None:
            return False, "none"
        actions = getattr(chunk, "actions", None)
        if actions is None:
            return False, "not_a_chunk"
        actions = np.asarray(actions)
        if actions.ndim != 2:
            return False, f"bad_shape:{actions.shape}"
        horizon = int(actions.shape[0])
        if horizon <= 0:
            return False, "empty_horizon"
        if not bool(np.isfinite(actions).all()):
            return False, "non_finite"
        if actions.shape[1] != self._action_dim:
            return False, f"shape_changed:{actions.shape[1]}!={self._action_dim}"
        if horizon > 1 and self._max_action_step > 0:
            steps = np.abs(np.diff(actions, axis=0))
            worst = float(steps.max()) if steps.size else 0.0
            if worst > self._max_action_step + 1e-12:
                return False, f"max_step_exceeded:{worst:.4f}>{self._max_action_step:.4f}"
        stamp = int(getattr(chunk, "created_ns", 0) or 0) or self._policy_call_start_ns
        age = int(now) - stamp
        if age > self._watchdog_ns:
            return False, f"stale_at_arrival:{age / NS_PER_MS:.1f}ms"
        return True, ""

    def _call_act(self, observation: Observation):
        if self._act_task_kw:
            return self.policy.act(observation, task_index=self._task_index)
        return self.policy.act(observation)

    def _detect_act_task_kw(self) -> bool:
        try:
            signature = inspect.signature(self.policy.act)
        except (TypeError, ValueError):
            return False
        params = signature.parameters.values()
        return any(
            param.name == "task_index" or param.kind is inspect.Parameter.VAR_KEYWORD for param in params
        )

    # ----------------------------------------------------------------------------------
    # Action selection / interpolation
    # ----------------------------------------------------------------------------------
    def _next_action(self) -> np.ndarray:
        chunk = self._chunk
        assert chunk is not None
        horizon = int(chunk.horizon)
        index = int(min(self._idx, horizon - 1))
        target = chunk.actions[index]
        stride = max(1, int(self.action_stride_ticks))
        if stride <= 1:
            # Dense servo-rate setpoint: the row *is* the command.  Keeping
            # `_prev_action` in sync is what makes a later stride>1 run continuous.
            self._out_action[:] = target  # type: ignore[index]
            self._prev_action[:] = target  # type: ignore[index]
            self._idx += 1
            self._slot_tick = 0
        else:
            fraction = min(1.0, (self._slot_tick + 1) / stride)
            np.subtract(target, self._prev_action, out=self._scratch)  # type: ignore[arg-type]
            self._scratch *= fraction  # type: ignore[union-attr]
            np.add(self._prev_action, self._scratch, out=self._out_action)  # type: ignore[arg-type]
            if fraction >= 1.0:
                self._prev_action[:] = target  # type: ignore[index]
                self._idx += 1
                self._slot_tick = 0
            else:
                self._slot_tick += 1
        self._ticks_since_policy += 1
        self._last_horizon_index = index
        return self._out_action  # type: ignore[return-value]

    def _policy_due(self) -> bool:
        """True when the next servo tick must query the policy at a chunk boundary."""
        if self._chunk is None or self._chunk_dirty:
            return True
        if self._context_id != self._chunk_context_id:
            return True
        if self._ticks_since_policy >= self._ticks_per_control:
            return True  # policy period elapsed (truncates a longer chunk)
        return self._idx >= int(self._chunk.horizon)  # chunk exhausted (re-query early)

    def _ensure_action_buffers(self, dim: int) -> None:
        if self._prev_action is not None and self._action_dim_buffer == dim:
            return
        self._action_dim_buffer = int(dim)
        self._prev_action = np.zeros(dim, dtype=np.float64)
        self._out_action = np.zeros(dim, dtype=np.float64)
        self._scratch = np.zeros(dim, dtype=np.float64)

    def _build_desired(self, action: np.ndarray, state: RobotState, now: int) -> Optional[RobotCommand]:
        space = self._action_space
        if space is None:
            self._action_space = self._build_action_space()
            space = self._action_space
        try:
            command = space.to_robot(np.asarray(action, dtype=np.float64), state)
        except Exception as exc:
            self._note_error(f"action_space_failed:{type(exc).__name__}:{exc}")
            self._transition(LoopState.FAULT, "action_space_failed")
            return None
        if not isinstance(command, RobotCommand):
            self._note_error("action_space_bad_return")
            self._transition(LoopState.FAULT, "action_space_bad_return")
            return None
        return replace(
            command,
            timestamp_ns=int(now),
            adapter_version=self._adapter_version,
        )

    def _build_action_space(self):
        """Lazily build the real action space (engine should inject one instead).

        Tries ``fable.deploy.policy.base`` first — that module knows the
        training-time normalisation.  Any import/signature failure falls back to
        :class:`_DefaultActionSpace`, and the deviation is recorded as an event so it
        shows up in the run report instead of silently changing the action space.
        """
        cfg = self.cfg
        try:
            from ..policy import base as _policy_base  # noqa: F401  (lazy on purpose)
        except Exception:
            _policy_base = None
        if _policy_base is not None:
            for factory_name in ("make_action_space", "build_action_space", "action_space_from_config"):
                factory = getattr(_policy_base, factory_name, None)
                if callable(factory):
                    try:
                        space = factory(cfg)
                        if space is not None and hasattr(space, "to_robot"):
                            return space
                    except Exception:
                        continue
            for class_name in ("DirectActionSpace", "EEFActionSpace", "JointActionSpace"):
                klass = getattr(_policy_base, class_name, None)
                if klass is None:
                    continue
                try:
                    return klass(cfg)
                except Exception:
                    try:
                        return klass(cfg=cfg)
                    except Exception:
                        continue
        self._record_event("action_space_fallback:default")
        return _DefaultActionSpace(cfg, self.robot)

    # ----------------------------------------------------------------------------------
    # Safety / holding
    # ----------------------------------------------------------------------------------
    @staticmethod
    def _supervisor_latched(supervisor) -> bool:
        """True if the injected supervisor exposes a latched e-stop (any spelling)."""
        return bool(
            getattr(supervisor, "latched", False)
            or getattr(supervisor, "estopped", False)
            or getattr(supervisor, "estop_latched", False)
        )

    def _supervise(self, state: RobotState, desired: RobotCommand, now: int):
        supervisor = self._get_supervisor()
        try:
            result = supervisor.step(state, desired, int(now))
        except Exception as exc:
            self._note_error(f"supervisor_error:{type(exc).__name__}:{exc}")
            self.trigger_estop("supervisor_error")
            return None, None
        try:
            command, safety_event = result
        except Exception:
            self.trigger_estop("supervisor_bad_return")
            return None, None
        if command is None:
            self.trigger_estop("supervisor_returned_none")
            return None, safety_event
        if self._supervisor_latched(supervisor):
            self.trigger_estop("supervisor_latched")
            return None, safety_event
        return command, safety_event

    def _get_supervisor(self):
        """Lazily build the real supervisor when none was injected.

        The deployment engine always injects one; this path exists so unit tests and
        small scripts work without the safety package.  Tries
        ``SafetySupervisor(safety_cfg, capabilities, clock=...)`` first, then narrower
        constructor shapes, and finally a documented passthrough placeholder (which
        is logged as a run event because it performs no safety checking).
        """
        if self._supervisor is not None:
            return self._supervisor
        supervisor = None
        try:
            from fable.robot.safety import SafetySupervisor  # lazy: package may be absent

            capabilities = getattr(self.robot, "capabilities", None)
            clock_fn = self.clock.now_ns
            attempts = []
            if capabilities is not None:
                attempts.extend(
                    [
                        lambda: SafetySupervisor(self.cfg.safety, capabilities, clock=clock_fn),
                        lambda: SafetySupervisor(self.cfg.safety, capabilities),
                    ]
                )
            attempts.extend(
                [
                    lambda: SafetySupervisor(self.cfg.safety, clock=clock_fn),
                    lambda: SafetySupervisor(self.cfg.safety),
                ]
            )
            for attempt in attempts:
                try:
                    supervisor = attempt()
                    break
                except TypeError:
                    continue
        except Exception:
            supervisor = None
        if supervisor is None:
            supervisor = _PassthroughSupervisor(self.cfg.safety)
            if not self._supervisor_fallback:
                self._supervisor_fallback = True
                self._record_event("supervisor_fallback:passthrough")
        self._supervisor = supervisor
        return supervisor

    def _hold_tick(
        self,
        tick_index: int,
        state: RobotState,
        now: int,
        jitter: int,
        missed: bool,
        reason: str,
        policy_ms: float = 0.0,
        gate_ms: float = 0.0,
    ) -> TickReport:
        """One SAFE_HOLD tick: hold the last safe command, decelerating to zero."""
        self._hold_ticks += 1
        fraction = min(1.0, self._hold_ticks / max(1, self._hold_ramp_ticks))
        factor = max(0.0, 1.0 - fraction)
        base = self._hold_base_command
        if base is None:
            # Never commanded yet: hold at the measured joint positions, zero speed.
            joints = np.array(getattr(state, "joints", np.zeros(1)), dtype=np.float64)
            base = RobotCommand(
                timestamp_ns=now,
                mode=ControlMode.JOINT_POSITION,
                joints=joints,
                velocity_scale=0.0,
                source="safe_hold",
            )
            self._hold_base_command = base
        conditioned = with_velocity_scale(
            base, float(base.velocity_scale) * factor, reason=f"safe_hold:{reason}"
        )
        desired = replace(conditioned, timestamp_ns=int(now), adapter_version=self._adapter_version)

        sup_t0 = time.perf_counter_ns()
        command, safety_event = self._supervise(state, desired, now)
        self._latency.record("supervisor", time.perf_counter_ns() - sup_t0)
        clamped = False
        if command is not None:
            clamped = bool(getattr(safety_event, "clamped", False)) or self._was_clamped(desired, command)
            try:
                self.robot.send(command)
                self._last_safe_command = command
            except Exception as exc:
                self._note_error(f"robot_send_failed:{type(exc).__name__}:{exc}")
                self.trigger_estop("robot_send_failed")
                reason = "robot_send_failed"
        return self._report(
            tick_index,
            now,
            jitter,
            missed,
            policy_ms=policy_ms,
            gate_ms=gate_ms,
            horizon_index=-1,
            clamped=clamped,
            note=f"safe_hold:{reason}",
        )

    def _enter_safe_hold(self, reason: str) -> None:
        if self._state is LoopState.SAFE_HOLD or self._state in _TERMINAL:
            return
        # Capture the last *running* command once: the ramp is linear from that speed
        # to zero, not an exponential decay of an already-decayed command.
        self._hold_base_command = self._last_safe_command
        self._hold_ticks = 0
        self._transition(LoopState.SAFE_HOLD, reason)

    def _estop_condition(self) -> str:
        if self._estopped:
            return "latched"
        estop_file = getattr(self.cfg.runtime, "estop_file", "")
        if estop_file:
            try:
                if os.path.exists(estop_file):
                    return f"estop_file:{estop_file}"
            except OSError:
                pass
        supervisor = self._supervisor
        if supervisor is not None and (
            getattr(supervisor, "latched", False) or getattr(supervisor, "estopped", False)
        ):
            return "supervisor_latched"
        return ""

    @staticmethod
    def _was_clamped(desired: RobotCommand, command: RobotCommand) -> bool:
        """Cheap structural check that the supervisor changed the command."""
        if float(command.velocity_scale) != float(desired.velocity_scale):
            return True
        for field_name in ("joints", "velocities", "eef_position", "eef_rotation", "eef_delta"):
            left = getattr(desired, field_name, None)
            right = getattr(command, field_name, None)
            if left is None and right is None:
                continue
            if left is None or right is None:
                return True
            if not np.array_equal(np.asarray(left), np.asarray(right)):
                return True
        if (desired.gripper is None) != (command.gripper is None):
            return True
        if desired.gripper is not None and command.gripper is not None:
            if float(desired.gripper) != float(command.gripper):
                return True
        return False

    # ----------------------------------------------------------------------------------
    # Adapter bank integration
    # ----------------------------------------------------------------------------------
    def _swap_adapter_if_needed(self) -> None:
        if self.bank is None:
            return
        adapter, release = self.bank.acquire_pinned(  # exactly ONE lock acquisition
            served_if_newer_than=self._adapter_version
        )
        if adapter is None:
            return
        if int(adapter.version) == self._adapter_version:
            release()
            return
        self._release_pin()
        self._pin_release = release
        self._adapter = adapter
        self._adapter_version = int(adapter.version)
        self._adapter_swaps += 1
        self._record_event(f"adapter_swap:version={adapter.version}")

    def _release_pin(self) -> None:
        release = self._pin_release
        self._pin_release = None
        self._pin_cm = None
        if release is not None:
            try:
                release()
            except Exception:  # pragma: no cover
                pass

    # ----------------------------------------------------------------------------------
    # State machine / reporting
    # ----------------------------------------------------------------------------------
    def _transition(self, to_state: LoopState, reason: str) -> None:
        if self._state is to_state:
            return
        old = self._state
        self._state = to_state
        if to_state is LoopState.RUNNING and self._health_override is not None:
            self._health = self._health_override
        elif to_state is LoopState.STOPPED and reason == "episode_complete":
            # A completed episode is a normal end of control, not a degraded system.
            self._health = Health.OK
        else:
            self._health = _health_for(to_state)
        if to_state is LoopState.RUNNING:
            self._hold_ticks = 0
            self._hold_base_command = None
        if to_state in _TERMINAL:
            if not self._stop_reason:
                self._stop_reason = reason
            self._release_pin()
        event = LoopEvent(
            tick=self._tick,
            timestamp_ns=int(self.clock.now_ns()),
            from_state=old.value,
            to_state=to_state.value,
            reason=reason,
        )
        self._append_event(event)
        if to_state is LoopState.ESTOP:
            try:
                self.robot.estop(reason)
            except Exception as exc:  # pragma: no cover - backend must fail closed
                self._note_error(f"robot_estop_failed:{type(exc).__name__}:{exc}")
        te = self.telemetry
        if te is not None:
            callback = getattr(te, "on_event", None)
            if callable(callback):
                try:
                    callback(event)
                except Exception:
                    self._telemetry_errors += 1

    def _append_event(self, event: LoopEvent) -> None:
        self._events.append(event)
        if len(self._events) > self._max_events:
            # Keep the most recent transitions; a bounded log is better than an OOM.
            del self._events[: len(self._events) - self._max_events]

    def _record_event(self, reason: str) -> None:
        """Record a non-transition event (still in the current state)."""
        self._append_event(
            LoopEvent(
                tick=self._tick,
                timestamp_ns=int(self.clock.now_ns()),
                from_state=self._state.value,
                to_state=self._state.value,
                reason=reason,
            )
        )

    def _note_error(self, reason: str) -> None:
        self._record_event(f"error:{reason}")

    def _report(
        self,
        tick: int,
        now: int,
        jitter: int,
        missed: bool,
        *,
        policy_ms: float = 0.0,
        gate_ms: float = 0.0,
        horizon_index: Optional[int] = None,
        clamped: bool = False,
        note: str = "",
    ) -> TickReport:
        return TickReport(
            tick=int(tick),
            timestamp_ns=int(now),
            period_ns=self._servo_period_ns,
            jitter_ns=int(jitter),
            horizon_index=int(self._last_horizon_index if horizon_index is None else horizon_index),
            adapter_version=int(self._adapter_version),
            policy_ms=float(policy_ms),
            gate_ms=float(gate_ms),
            command_clamped=bool(clamped),
            deadline_missed=bool(missed),
            health=self._health,
            note=note,
        )

    def _terminal_report(self) -> TickReport:
        return TickReport(
            tick=int(self._tick),
            timestamp_ns=int(self.clock.now_ns()),
            period_ns=self._servo_period_ns,
            jitter_ns=0,
            horizon_index=-1,
            adapter_version=int(self._adapter_version),
            policy_ms=0.0,
            gate_ms=0.0,
            command_clamped=False,
            deadline_missed=False,
            health=self._health,
            note=f"terminal:{self._state.value}",
        )

    @staticmethod
    def _event_note(safety_event) -> str:
        if safety_event is None:
            return ""
        for attribute in ("reason", "kind", "message"):
            value = getattr(safety_event, attribute, None)
            if value:
                return str(value)[:200]
        return str(safety_event)[:200]

    # ----------------------------------------------------------------------------------
    # Policy failure / observation / telemetry
    # ----------------------------------------------------------------------------------
    def _policy_failure(self, reason: str, now: int) -> bool:
        self._policy_failures += 1
        self._consecutive_failures += 1
        self._record_event(f"policy_failure:{reason}")
        if self._consecutive_failures > self._max_overruns:
            self._transition(
                LoopState.FAULT,
                f"policy_failures>{self._max_overruns}:{reason}",
            )
        else:
            self._enter_safe_hold(f"policy_failure:{reason}")
        return False

    def _read_adaptation_health(self) -> None:
        """Telemetry only: read ``adaptation.health``, never call worker methods."""
        adaptation = self.adaptation
        if adaptation is None:
            return
        try:
            health = getattr(adaptation, "health", None)
        except Exception:  # pragma: no cover - a health probe must never break control
            return
        if health is None:
            return
        value = getattr(health, "value", health)
        self._adaptation_health = str(value)

    def _observe(self, state: RobotState, now: int) -> Observation:
        for method_name in self._OBSERVATION_METHODS:
            reader = getattr(self.robot, method_name, None)
            if not callable(reader):
                continue
            try:
                observation = reader()
            except Exception as exc:
                self._note_error(f"read_observation_failed:{type(exc).__name__}:{exc}")
                continue
            if observation is not None and getattr(observation, "state", None) is not None:
                return observation
        return Observation(
            images={},
            state=state,
            instruction=self._instruction,
            episode_step=self._episode_step,
            wall_ns=int(now),
            task_index=self._task_index,
        )

    def _emit_telemetry(self, report: TickReport) -> None:
        telemetry = self.telemetry
        if telemetry is None:
            return
        if self._tick % self._telemetry_every != 0:
            return
        try:
            if callable(telemetry):
                telemetry(report)
                return
            callback = getattr(telemetry, "on_tick", None) or getattr(telemetry, "emit", None)
            if callable(callback):
                callback(report)
        except Exception:
            self._telemetry_errors += 1

    def _apply_pending_context(self) -> None:
        changed = False
        if self._pending_task_index is not None:
            self._task_index = int(self._pending_task_index)
            self._pending_task_index = None
            changed = True
        if self._pending_instruction is not None:
            self._instruction = str(self._pending_instruction)
            self._pending_instruction = None
            changed = True
        if changed:
            self._context_id += 1
            self._chunk_dirty = False

    def _drop_chunk(self) -> None:
        self._chunk = None
        self._chunk_context_id = -1
        self._idx = 0
        self._slot_tick = 0
        self._ticks_since_policy = 0
        self._last_horizon_index = -1
        self._chunk_watch_ns = int(self.clock.now_ns())

    def _episode_complete(self) -> bool:
        return self._max_episode_steps > 0 and self._episode_step >= self._max_episode_steps

    def _warmup(self) -> None:
        """One dummy inference so the first real tick is not the slow one."""
        if int(self.cfg.runtime.warmup_ticks) <= 0:
            return
        warm = getattr(self.policy, "warmup", None)
        if not callable(warm):
            return
        try:
            state = self.robot.read()
            observation = self._observe(state, int(self.clock.now_ns()))
            warm(observation)
        except Exception as exc:
            self._note_error(f"warmup_failed:{type(exc).__name__}:{exc}")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ControlLoop(state={self._state.value}, tick={self._tick}, "
            f"chunks={self._chunks_served}, adapter={self._adapter_version})"
        )
