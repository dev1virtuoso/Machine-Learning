"""Digital-twin robot backend: the NumPy tabletop simulator dressed as an OpenArm.

The mock backend lets the whole deployment loop (policy -> safety -> backend ->
observation) run on a laptop with no hardware.  It reuses the repository's
existing tabletop simulator (:mod:`fable.data.sim`) and task specs
(:mod:`fable.data.spec`) as the plant, and adds the robot layer around it:

* a **kinematically consistent arm state**: the twin's end-effector pose is the
  ground truth (the 2-D tabletop position mapped into the arm's workspace) and
  the reported joint vector is the IK solution for that pose, so
  ``FK(state.joints) ~= state.eef_position`` on every tick (the residual is
  reported in ``RobotState.extra["ik_residual_m"]``);
* **servo-rate I/O** with injectable latency, packet loss and backend failure;
* an **expert / success oracle** used by the adaptation engine as a stand-in for
  teleoperated demonstrations and a human success judge.

Frames and units
----------------
* Joints: radians, ordered like ``capabilities.joint_names``.
* ``RobotCommand.eef_delta``: **world/base frame** metres (ROS REP-103: +X
  forward, +Y left, +Z up), exactly the frame of :mod:`fable.robot.kinematics`.
* ``RobotCommand.gripper``: normalised ``[0, 1]``, ``0 = closed``, ``1 = open``.
* The tabletop simulator works in its own ``[0, 1]^2`` table coordinates.  The
  twin maps table ``(x, y)`` to a world ``(x, y)`` box of width
  ``twin_extent_m`` around a **kinematically reachable anchor pose**
  (``FK(q_anchor)``, found deterministically at ``connect()``), at a fixed tool
  orientation ``R0 = FK(q_anchor).rotation``.  The tool's ``z`` is a synthetic
  vertical offset in ``[z_min, z_max]`` (the simulator is planar); it is clamped
  inside the arm model's workspace envelope.  The mapping is fixed per backend
  instance and exposed via :attr:`MockRobotBackend.twin_anchor` /
  :attr:`MockRobotBackend.twin_extent_m`.
* ``RobotState`` timestamps come from an injectable monotonic clock
  (``clock_ns``), default ``time.monotonic_ns``.

Motion model (deliberately simple, documented rather than hidden)
-----------------------------------------------------------------
The twin is *rate limited by the simulator*: a Cartesian command is converted to
a table displacement, the simulator advances (``TabletopSim.step``), and the
arm joints are re-solved by IK to the *simulator's* realised pose.  A per-tick
Cartesian step is therefore at most ``twin_extent_m * step_scale`` (~1.8 cm with
the defaults), and the reported joint state always matches the pose the twin
actually reached.  If IK cannot realise the new pose (edge of the reachable box)
the twin rejects the motion, keeps the previous state and counts
``ik_rejections``; it never publishes an inconsistent pose.  Tall/narrow tool
motions are executed free-hand before IK, so the twin's reachable set is bounded
by the arm model, not by the simulator's table bounds.

Normalised policy action space (expert oracle)
----------------------------------------------
``action_dim = 4``: ``[dx, dy, dz, gripper]`` in ``[-1, 1]`` with
``world_delta = action[:3] * action_scale`` (metres, ``action_scale = 0.02`` by
default, matching ``PolicyConfig.action_scale``) and ``gripper = (action[3]+1)/2``
mapping to the normalised ``[0, 1]`` command.  The scripted expert's table-space
step is converted into this same space; because the simulator's maximum step
(``step_scale * twin_extent_m = 1.8 cm``) is below one full policy unit
(2 cm), expert actions never need clipping beyond ``[-1, 1]``.

Expert / success oracle scope
-----------------------------
:meth:`MockRobotBackend.reset`, :meth:`expert_action`, :meth:`expert_chunk`,
:meth:`episode_success` and :meth:`render_observation` / :meth:`read_observation` exist **only on the
digital twin**.  They stand in for teleoperated demonstrations and the human
success judge so the adaptation engine can be exercised end to end; they are not
part of :class:`~fable.deploy.api.RobotBackend` and the OpenArm backend does not
pretend to have them.  Do not use these numbers as evidence of robot performance.

Fail-closed behaviour
---------------------
* ``connect()`` must be called before ``read``/``send``/``reset``; otherwise
  :class:`~fable.deploy.api.BackendError`.
* After :meth:`estop` the twin is frozen and unhealthy until a new ``connect()``;
  ``send`` raises ``BackendError`` and ``read`` keeps returning the last state
  with ``healthy=False``.
* Injected ``fail_after_ticks`` makes ``send`` raise ``BackendError`` once and
  then for every later call, while ``read`` returns an unhealthy state.
* ``dropout_prob`` models a *lost observation packet* (returned state is stale and
  ``healthy=False``) but does not fault the backend: the twin keeps running.
* Invalid commands (wrong shape / non-finite) raise ``BackendError`` and never
  move the plant.

Verification status: this is a simulator.  Nothing here is evidence about a
physical OpenArm; hardware acceptance is ``scripts/openarm_smoke.py --execute``.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import numpy as np

from ..deploy.api import (
    BackendError,
    ControlMode,
    Observation,
    RobotCapabilities,
    RobotCommand,
    RobotState,
)
from ..deploy.config import MockRobotConfig, RobotConfig, SafetyConfig
from ..utils import get_logger
from .base import capabilities_from_model, load_robot_model
from .kinematics import ArmKinematics, ArmModel, IKResult

__all__ = ["MockRobotBackend", "TwinAnchor"]

log = get_logger("fable.robot.mock")


# --------------------------------------------------------------------------------------
# Twin anchor
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TwinAnchor:
    """The reachable pose the digital twin maps its tabletop onto.

    ``position`` metres in the world/base frame, ``rotation`` the fixed tool
    orientation (3x3 world-from-tool), ``joints`` the joint configuration whose FK
    produced it.
    """

    position: np.ndarray
    rotation: np.ndarray
    joints: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {
            "position": self.position.tolist(),
            "rotation": self.rotation.tolist(),
            "joints": self.joints.tolist(),
        }


# --------------------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------------------
class MockRobotBackend:
    """NumPy tabletop simulator behind the :class:`RobotBackend` interface.

    Parameters
    ----------
    cfg:
        Deployment robot config.  ``cfg.mock`` selects the task, seed, image size
        and the injectable faults; ``cfg.arm_model`` selects the kinematic model.
    model:
        Optional pre-loaded :class:`ArmModel` (defaults to ``cfg.arm_model``).
    task_spec:
        Optional :class:`~fable.data.spec.TaskSpec`, task name or stream index used
        by the first ``connect()`` (overrides ``cfg.mock.task``).
    safety:
        Safety envelope consulted for the twin's own defensive rate limits
        (``SafetyConfig()`` by default).  The supervisor still owns the real
        envelope; this only mirrors it.
    clock_ns:
        Injectable monotonic clock in nanoseconds (tests / determinism).
    render_images:
        When False, ``read()`` skips rendering (control-only loops) and
        :meth:`render_observation` renders on demand.
    render_every:
        Render every N reads; the last image is cached and reused in between
        (the servo-rate state is always fresh).
    extent_m:
        Width in metres of the world box the tabletop maps onto.
    """

    name = "mock"

    #: Policy action layout: ``[dx, dy, dz, gripper]``.
    action_dim = 4
    #: Metres per unit of normalised ``(dx, dy, dz)`` (matches PolicyConfig.action_scale).
    action_scale = np.array([0.02, 0.02, 0.02], dtype=np.float64)

    _MAX_PENDING = 256

    def __init__(
        self,
        cfg: RobotConfig,
        *,
        model: Optional[ArmModel] = None,
        task_spec: Any = None,
        safety: Optional[SafetyConfig] = None,
        clock_ns: Optional[Callable[[], int]] = None,
        render_images: bool = True,
        render_every: int = 1,
        extent_m: float = 0.18,
        event_log_size: int = 256,
    ) -> None:
        if not isinstance(cfg, RobotConfig):
            raise TypeError(f"MockRobotBackend expects a RobotConfig, got {type(cfg).__name__}")
        self.cfg = cfg
        self.mock: MockRobotConfig = cfg.mock if isinstance(cfg.mock, MockRobotConfig) else MockRobotConfig()
        self.model: ArmModel = model or load_robot_model(cfg)
        self.kinematics = ArmKinematics(self.model)
        self.capabilities: RobotCapabilities = capabilities_from_model(self.model, cfg, update_rate_hz=100.0)
        self.safety = safety or SafetyConfig()

        self._clock = clock_ns or time.monotonic_ns
        self._render_images = bool(render_images)
        self._render_every = max(1, int(render_every))
        self._image_size = int(self.mock.image_size or cfg.image_size or 96)
        self._servo_hz = float(self.mock.servo_hz) if self.mock.servo_hz > 0 else 100.0
        self._extent = float(extent_m)
        if not math.isfinite(self._extent) or self._extent <= 0.0:
            raise ValueError("extent_m must be a positive finite number")
        self._task_arg = task_spec
        self._seed = int(self.mock.seed)

        self._events: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(event_log_size)))
        self.counters: Dict[str, int] = {
            "sends": 0,
            "reads": 0,
            "clamped": 0,
            "ik_rejections": 0,
            "dropouts": 0,
            "faults": 0,
            "estop": 0,
            "hold_commands": 0,
            "images_rendered": 0,
        }

        # plant state ---------------------------------------------------------------
        self._sim: Any = None
        self._spec: Any = None
        self._state: Any = None
        self._q: Optional[np.ndarray] = None
        self._prev_q: Optional[np.ndarray] = None
        self._prev_read_ns: Optional[int] = None
        self._gripper = 1.0
        self._gripper_target = 1.0
        self._z_offset = 0.0
        self._tick = 0
        self._read_count = 0
        self._pending: Deque[Tuple[int, RobotCommand]] = deque()
        self._last_state: Optional[RobotState] = None
        self._last_images: Optional[Dict[str, np.ndarray]] = None
        self._twin: Optional[TwinAnchor] = None
        self._z_min = -0.02
        self._z_max = 0.05
        self._box_lo = np.zeros(3)
        self._box_hi = np.zeros(3)
        self._rng = np.random.default_rng(self._seed)
        self._fail_after = int(self.mock.fail_after_ticks)

        self._connected = False
        self._healthy = False
        self._frozen = False
        self._faulted = False

    # -- introspection -----------------------------------------------------------------
    @property
    def healthy(self) -> bool:
        return bool(self._connected and self._healthy and not self._frozen and not self._faulted)

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def twin_anchor(self) -> Optional[TwinAnchor]:
        return self._twin

    @property
    def twin_extent_m(self) -> float:
        return self._extent

    @property
    def task_name(self) -> str:
        return "" if self._spec is None else str(self._spec.name)

    @property
    def events(self) -> Tuple[Dict[str, Any], ...]:
        return tuple(self._events)

    @property
    def sim(self) -> Any:
        """The underlying ``TabletopSim`` (None before ``connect``)."""
        return self._sim

    @property
    def sim_state(self) -> Any:
        return self._state

    # -- lifecycle ---------------------------------------------------------------------
    def connect(self) -> None:
        """Build the plant and reset to a fresh episode (idempotent).

        A latched e-stop or an injected fault is cleared only by reconnecting,
        which is implemented as close()+connect() here.
        """
        if self._connected:
            if not (self._frozen or self._faulted):
                return
            self.close()
        self._ensure_twin()
        self._seed = int(self.mock.seed)
        self._rng = np.random.default_rng(self._seed + 101)
        self._connected = True
        self._frozen = False
        self._faulted = False
        self._healthy = True
        self._fail_after = int(self.mock.fail_after_ticks)
        self._reset_internal(task=self._task_arg, seed=self._seed)

    def close(self) -> None:
        """Drop the plant and release references (idempotent)."""
        self._connected = False
        self._healthy = False
        self._sim = None
        self._state = None
        self._q = None
        self._prev_q = None
        self._last_state = None
        self._last_images = None
        self._pending.clear()

    def reset(self, *, task: Union[str, int, None] = None, seed: Optional[int] = None) -> None:
        """Reset the twin to a fresh episode (deterministic given ``seed``).

        ``task`` switches to a different stream task (name or index) before the
        reset.  The backend must be connected; an e-stop is *not* cleared here —
        only a new ``connect()`` clears it (fail-closed).
        """
        if not self._connected:
            raise BackendError("mock backend is not connected; call connect() first")
        if self._frozen:
            log.error("mock reset() while the e-stop is latched: the twin stays frozen")
        self._reset_internal(task=task, seed=seed)
        if not self._frozen:
            self._healthy = True

    def _reset_internal(self, *, task: Union[str, int, None], seed: Optional[int]) -> None:
        spec = self._resolve_task(task)
        from ..data.sim import TabletopSim  # lazy: keeps `import fable.robot` light

        self._spec = spec
        self._sim = TabletopSim(spec)
        use_seed = self._seed if seed is None else int(seed)
        rng = np.random.default_rng(use_seed)
        self._state = self._sim.reset(1, rng)
        self._gripper = 1.0
        self._gripper_target = 1.0
        self._z_offset = 0.0
        self._tick = 0
        self._read_count = 0
        self._prev_read_ns = None
        self._pending.clear()
        self._last_state = None
        self._last_images = None

        assert self._twin is not None
        pose = self._twin_pose_from_sim(self._state.grip[0], 0.0)
        result = self.kinematics.inverse(pose[0], pose[1], self._twin.joints, joint_margin=0.02, max_iters=40)
        if not result.ok:
            # the sampled start pose was not reachable: snap the plant to the anchor
            anchor_xy = self._world_to_sim(self._twin.position[:2])
            self._state.grip[0, :] = np.clip(anchor_xy, 0.02, 0.98)
            self._state.obj[0, :] = np.clip(self._state.obj[0, :], 0.02, 0.98)
            self._q = self._twin.joints.copy()
            log.warning("mock reset: sampled pose unreachable, snapped the twin to its anchor pose")
        else:
            self._q = result.q
        self._prev_q = self._q.copy()
        if self._render_images:
            self._last_images = self._render_views()

    # -- observations ------------------------------------------------------------------
    def read(self) -> RobotState:
        """Return the latest servo-rate state (and refresh the cached camera images).

        Never blocks: pending latency-injected commands that are due are applied
        first.  With ``dropout_prob`` set, a lost packet returns the previous state
        with ``healthy=False`` and an unchanged timestamp (the twin keeps running).
        """
        self._require_connected()
        if self._q is None or self._state is None:  # pragma: no cover - defensive
            raise BackendError("mock backend has no plant state; call connect()")
        now = int(self._clock())
        self._drain_pending(now)
        self._advance_gripper()

        dropout = False
        if self.mock.dropout_prob > 0.0 and self._last_state is not None:
            dropout = bool(self._rng.random() < float(self.mock.dropout_prob))
        if dropout:
            self.counters["dropouts"] += 1
            stale = self._last_state
            assert stale is not None
            return RobotState(
                timestamp_ns=stale.timestamp_ns,
                joints=stale.joints,
                joint_velocity=stale.joint_velocity,
                joint_effort=stale.joint_effort,
                eef_position=stale.eef_position,
                eef_rotation=stale.eef_rotation,
                gripper=stale.gripper,
                healthy=False,
                extra=dict(stale.extra),
            )

        pos, rot = self.kinematics.forward(self._q)
        nominal_dt = 1.0 / self._servo_hz
        if self._prev_read_ns is None or self._prev_q is None:
            velocity = np.zeros(self.model.dof, dtype=np.float64)
        else:
            dt = (now - self._prev_read_ns) / 1e9
            dt = float(np.clip(dt, 0.25 * nominal_dt, 10.0 * nominal_dt))
            velocity = (self._q - self._prev_q) / dt
        residual = 0.0
        if self._state is not None:
            target = self._twin_pose_from_sim(self._state.grip[0], self._z_offset)[0]
            residual = float(np.linalg.norm(pos - target))
        state = RobotState(
            timestamp_ns=now,
            joints=self._q.copy(),
            joint_velocity=velocity,
            joint_effort=np.zeros(self.model.dof, dtype=np.float64),
            eef_position=pos,
            eef_rotation=rot,
            gripper=float(np.clip(self._gripper, 0.0, 1.0)),
            healthy=self.healthy,
            extra={
                "sim_grip_x": float(self._state.grip[0, 0]),
                "sim_grip_y": float(self._state.grip[0, 1]),
                "z_offset_m": float(self._z_offset),
                "ik_residual_m": residual,
                "tick": float(self._tick),
                "gripped": 1.0 if bool(self._state.gripped[0]) else 0.0,
            },
        )
        self._last_state = state
        self._prev_q = self._q.copy()
        self._prev_read_ns = now
        self._read_count += 1
        self.counters["reads"] += 1
        if self._render_images and (
            self._last_images is None or self._read_count % self._render_every == 0
        ):
            self._last_images = self._render_views()
        return state

    def render_observation(self) -> Dict[str, np.ndarray]:
        """Return the cached camera images ``(H, W, 3) uint8`` from ``read()``.

        The engine can build an :class:`Observation` without re-rendering.  Treat
        the arrays as read-only.  If no ``read()`` has happened yet, renders now.
        """
        self._require_connected()
        if self._last_images is None:
            self._last_images = self._render_views()
        return self._last_images

    def read_observation(
        self,
        instruction: str = "",
        episode_step: int = 0,
        task_index: int = -1,
    ) -> Observation:
        """One coherent :class:`Observation`: latest state + latest camera frames.

        Optional backend extension used by the deployment control loop
        (``ControlLoop._OBSERVATION_METHODS``); on the digital twin it delegates to
        :meth:`observe`.
        """
        return self.observe(instruction=instruction, episode_step=episode_step, task_index=task_index)

    def observe(
        self,
        instruction: str = "",
        episode_step: int = 0,
        task_index: int = -1,
    ) -> Observation:
        """Convenience: one :class:`Observation` from the latest state + images."""
        self._require_connected()
        if self._last_state is None:
            self.read()
        assert self._last_state is not None
        index = int(task_index)
        if index < 0 and self._spec is not None:
            index = int(getattr(self._spec, "slot", 0))
        return Observation(
            images=self.render_observation(),
            state=self._last_state,
            instruction=instruction,
            episode_step=int(episode_step),
            wall_ns=int(self._clock()),
            task_index=index,
        )

    # -- commands ----------------------------------------------------------------------
    def send(self, command: RobotCommand) -> None:
        """Apply one command (after the twin's defensive clamps).

        Supports ``JOINT_POSITION`` and ``EEF_DELTA``.  With ``latency_ms`` > 0 the
        command is queued and applied by a later ``read()``.
        """
        self._require_connected()
        if not isinstance(command, RobotCommand):
            raise TypeError(f"send expects a RobotCommand, got {type(command).__name__}")
        self._tick += 1
        self.counters["sends"] += 1
        if self._frozen:
            raise BackendError("mock twin is frozen by the latched e-stop; reconnect to clear")
        if self._faulted:
            raise BackendError("mock twin is faulted (fail-closed): no further commands are accepted")
        self._maybe_fail()

        now = int(self._clock())
        latency_ns = int(round(float(self.mock.latency_ms) * 1e6))
        if latency_ns > 0:
            if len(self._pending) >= self._MAX_PENDING:
                self._fault(f"latency queue overflow ({self._MAX_PENDING} pending commands)")
                raise BackendError("mock twin latency queue overflow (fail-closed)")
            self._pending.append((now + latency_ns, command))
            return
        self._apply_command(command)

    def _maybe_fail(self) -> None:
        if self._fail_after < 0:
            return
        if self._tick > self._fail_after:
            self._fault(f"injected failure after {self._fail_after} ticks")
            raise BackendError(f"injected mock failure after {self._fail_after} ticks (fail-closed)")

    def _apply_command(self, command: RobotCommand) -> None:
        mode = command.mode
        if mode not in self.capabilities.control_modes:
            raise BackendError(f"mock twin does not support control mode {mode!r}")
        scale = float(np.clip(getattr(command, "velocity_scale", 1.0), 0.0, 1.0))
        if command.gripper is not None:
            gripper = self._finite_scalar(command.gripper, "gripper")
            self._gripper_target = float(np.clip(gripper, 0.0, 1.0))
        if scale <= 0.0:
            self.counters["hold_commands"] += 1
            return
        if mode == ControlMode.JOINT_POSITION:
            joints = self._finite_vector(command.joints, self.model.dof, "joints")
            target = np.clip(joints, self.model.lower_limits, self.model.upper_limits)
            step = float(self.safety.max_joint_step)
            target = self._q + np.clip(target - self._q, -step, step)
            target_pos, _ = self.kinematics.forward(target)
            current_pos, _ = self.kinematics.forward(self._q)
            self._apply_world_delta(target_pos - current_pos)
        elif mode == ControlMode.EEF_DELTA:
            delta = self._finite_vector(command.eef_delta, 3, "eef_delta")
            self._apply_world_delta(delta)
        else:  # pragma: no cover - guarded above
            raise BackendError(f"mock twin does not support control mode {mode!r}")

    def _apply_world_delta(self, delta: np.ndarray) -> bool:
        """Move the twin by a world-frame Cartesian delta.  Returns True if moved."""
        if self._q is None or self._state is None or self._sim is None:  # pragma: no cover
            raise BackendError("mock twin is not initialised")
        delta = np.asarray(delta, dtype=np.float64).reshape(-1)
        if delta.size != 3 or not np.all(np.isfinite(delta)):
            raise BackendError("eef delta must be a finite 3-vector")
        limit = float(self.safety.max_eef_step)
        norm = float(np.linalg.norm(delta))
        if norm > limit:
            delta = delta * (limit / norm)
            self.counters["clamped"] += 1
        if delta.size == 3:
            # keep the synthetic vertical offset inside the arm's workspace envelope
            current_pos, _ = self.kinematics.forward(self._q)
            wanted = current_pos + delta
            anchor_z = float(self._twin.position[2]) if self._twin is not None else 0.0
            z = float(np.clip(wanted[2], anchor_z + self._z_min, anchor_z + self._z_max))
            wanted[2] = z
            wanted[:2] = np.clip(wanted[:2], self._box_lo[:2], self._box_hi[:2])
            want_sim = self._world_to_sim(wanted[:2])
            want_sim = np.clip(want_sim, 0.02, 0.98)
            action_xy = np.clip(
                (want_sim - self._state.grip[0]) / max(float(self._sim.step_scale), 1e-9), -1.0, 1.0
            )
            grip_action = 1.0 if self._gripper < 0.5 else -1.0
            action = np.array([[action_xy[0], action_xy[1], grip_action]], dtype=np.float32)
            new_state = self._sim.step(self._state, action)
            realised = self._sim_to_world(new_state.grip[0])
            target_pos = np.array([realised[0], realised[1], z], dtype=np.float64)
            result: IKResult = self.kinematics.inverse(
                target_pos, self._twin.rotation, self._q, joint_margin=0.02, max_iters=40
            )
            if not result.ok:
                result = self.kinematics.inverse(
                    target_pos, self._twin.rotation, self._q, joint_margin=0.0, max_iters=40
                )
            if not result.ok:
                self.counters["ik_rejections"] += 1
                log.debug(
                    "mock twin rejected an unreachable pose (pos err %.2e, rot err %.2e)",
                    result.pos_error,
                    result.rot_error,
                )
                return False
            self._prev_q = self._q.copy()
            self._q = result.q
            self._state = new_state
            self._z_offset = float(z - anchor_z)
            return True
        return False  # pragma: no cover - unreachable

    def _drain_pending(self, now: int) -> None:
        while self._pending and self._pending[0][0] <= now:
            _, command = self._pending.popleft()
            try:
                self._apply_command(command)
            except BackendError as exc:
                self._fault(f"latency replay failed: {exc}")
                raise

    # -- expert / success oracle (digital twin only) -----------------------------------
    def expert_action(self) -> np.ndarray:
        """Scripted expert's next action, ``(4,)`` in the normalised policy space.

        Deltas are mapped through the same table->world conversion as ``send``:
        ``world_delta_xy = sim_action_xy * step_scale * extent`` and
        ``action_xy = world_delta / action_scale``.  ``dz = 0`` (the simulator is
        planar) and ``action[3] = -sim_grip`` so ``+1`` means "open" in the
        normalised ``gripper in [0, 1]`` convention.

        This is the simulator's oracle standing in for teleoperated
        demonstrations; it is not available on real hardware.
        """
        self._require_connected()
        raw = np.asarray(self._sim.expert_action(self._state), dtype=np.float64).reshape(-1)
        return self._map_expert_row(raw)

    def expert_chunk(self, horizon: int) -> np.ndarray:
        """Expert action chunk ``(horizon, action_dim)`` for the *current* state.

        Mirrors ``fable/data/tasks.py``: the simulator is rolled forward with the
        scripted expert for ``horizon`` steps without mutating the live plant.
        """
        self._require_connected()
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        chunk = np.asarray(self._sim.expert_chunk(self._state, horizon), dtype=np.float64)  # (H, B, 3)
        rows = chunk[:, 0, :]
        return np.stack([self._map_expert_row(row) for row in rows], axis=0)

    def episode_success(self) -> bool:
        """Success flag from the simulator's own criterion (bin + still gripped)."""
        self._require_connected()
        return bool(self._sim.success(self._state)[0])

    def _map_expert_row(self, raw: np.ndarray) -> np.ndarray:
        row = np.asarray(raw, dtype=np.float64).reshape(-1)
        if row.size != 3:
            raise BackendError(f"simulator expert action must have 3 components, got {row.size}")
        step_scale = float(self._sim.step_scale)
        world_xy = row[:2] * step_scale * self._extent
        out = np.zeros(self.action_dim, dtype=np.float64)
        out[0] = np.clip(world_xy[0] / self.action_scale[0], -1.0, 1.0)
        out[1] = np.clip(world_xy[1] / self.action_scale[1], -1.0, 1.0)
        out[2] = 0.0
        out[3] = -float(np.clip(row[2], -1.0, 1.0))
        return out

    # -- e-stop ------------------------------------------------------------------------
    def estop(self, reason: str = "") -> None:
        """Freeze the twin and mark it unhealthy until ``connect()`` is called again."""
        self.counters["estop"] += 1
        self._frozen = True
        self._healthy = False
        self._events.append(
            {
                "event": "estop",
                "reason": str(reason),
                "tick": int(self._tick),
                "timestamp_ns": int(self._clock()),
            }
        )
        log.error("MOCK ROBOT E-STOP: %s (twin frozen, reconnect to clear)", reason or "operator")

    # -- internals ---------------------------------------------------------------------
    def _require_connected(self) -> None:
        if not self._connected:
            raise BackendError("mock backend is not connected; call connect() first")

    def _fault(self, reason: str) -> None:
        self.counters["faults"] += 1
        self._faulted = True
        self._healthy = False
        self._events.append(
            {"event": "fault", "reason": str(reason), "tick": int(self._tick), "timestamp_ns": int(self._clock())}
        )
        log.error("mock backend fault: %s", reason)

    def _finite_scalar(self, value: Any, what: str) -> float:
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise BackendError(f"{what} must be a number, got {value!r}") from exc
        if not math.isfinite(out):
            raise BackendError(f"{what} must be finite, got {out!r}")
        return out

    def _finite_vector(self, value: Any, size: int, what: str) -> np.ndarray:
        if value is None:
            raise BackendError(f"{what} is required for this control mode")
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise BackendError(f"{what} must be numeric") from exc
        if arr.size != size:
            raise BackendError(f"{what} must have {size} components, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise BackendError(f"{what} contains NaN/inf")
        return arr

    def _advance_gripper(self) -> None:
        rate_step = float(self.safety.max_gripper_rate) / self._servo_hz
        if self._gripper < self._gripper_target:
            self._gripper = min(self._gripper_target, self._gripper + rate_step)
        elif self._gripper > self._gripper_target:
            self._gripper = max(self._gripper_target, self._gripper - rate_step)

    # -- twin geometry -----------------------------------------------------------------
    def _ensure_twin(self) -> None:
        if self._twin is not None:
            return
        model = self.model
        kin = self.kinematics
        workspace = model.workspace
        if workspace is None:
            from .kinematics import WorkspaceSpec

            workspace = WorkspaceSpec(minimum=np.array([-0.55, -0.55, -0.05]), maximum=np.array([0.55, 0.55, 0.75]))
        lo, hi = workspace.minimum, workspace.maximum
        lower_z = workspace.lower_z
        x_lo, x_hi = lo[0] + 0.10, hi[0] - 0.10
        y_lo, y_hi = lo[1] + 0.10, hi[1] - 0.10
        z_lo = lower_z + 0.02
        z_hi = min(hi[2] - 0.10, lower_z + 0.55)
        margin = 0.08
        joint_lo = model.lower_limits + margin
        joint_hi = model.upper_limits - margin
        rng = np.random.default_rng(0xFAB1E5)
        candidates: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        for _ in range(600):
            q = rng.uniform(joint_lo, joint_hi)
            pos, rot = kin.forward(q)
            if not (
                x_lo <= pos[0] <= x_hi
                and y_lo <= pos[1] <= y_hi
                and z_lo <= pos[2] <= z_hi
            ):
                continue
            candidates.append((kin.manipulability(q), q, pos, rot))
        candidates.sort(key=lambda item: -item[0])
        probe_offsets = [
            np.zeros(3),
            np.array([0.06, 0.0, 0.0]),
            np.array([-0.06, 0.0, 0.0]),
            np.array([0.0, 0.06, 0.0]),
            np.array([0.0, -0.06, 0.0]),
            np.array([0.0, 0.0, 0.04]),
            np.array([0.0, 0.0, -0.04]),
        ]
        best: Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = None
        for manip, q, pos, rot in candidates[:15]:
            ok = 0
            for offset in probe_offsets:
                probe = kin.inverse(pos + offset, rot, q, joint_margin=0.02, max_iters=40)
                ok += int(probe.ok)
            score = ok / float(len(probe_offsets)) + 1e-3 * manip
            if best is None or score > best[0]:
                best = (score, q, pos, rot)
        if best is None:
            pos, rot = kin.home_pose()
            best = (0.0, model.nominal_posture.copy(), pos, rot)
            log.warning(
                "no well-conditioned twin anchor found inside the workspace envelope; "
                "using the nominal posture (reachability is not guaranteed)"
            )
        _, q_anchor, pos_anchor, rot_anchor = best
        self._twin = TwinAnchor(position=pos_anchor.copy(), rotation=rot_anchor.copy(), joints=q_anchor.copy())
        self._box_lo = np.array([lo[0], lo[1], lower_z], dtype=np.float64)
        self._box_hi = np.asarray(hi, dtype=np.float64).copy()
        z_min = max(lower_z + 0.005 - pos_anchor[2], -0.05)
        z_max = min(hi[2] - 0.005 - pos_anchor[2], 0.05)
        self._z_min = float(min(z_min, 0.0))
        self._z_max = float(max(z_max, 0.0))
        log.info(
            "mock twin anchor: pos=%s extent=%.3fm z=[%.3f, %.3f]",
            np.round(pos_anchor, 3).tolist(),
            self._extent,
            self._z_min,
            self._z_max,
        )

    def _sim_to_world(self, sim_xy: np.ndarray) -> np.ndarray:
        assert self._twin is not None
        xy = np.asarray(sim_xy, dtype=np.float64).reshape(2)
        return self._twin.position[:2] + (xy - 0.5) * self._extent

    def _world_to_sim(self, world_xy: np.ndarray) -> np.ndarray:
        assert self._twin is not None
        xy = np.asarray(world_xy, dtype=np.float64).reshape(2)
        return 0.5 + (xy - self._twin.position[:2]) / self._extent

    def _twin_pose_from_sim(self, sim_xy: np.ndarray, z_offset: float) -> Tuple[np.ndarray, np.ndarray]:
        assert self._twin is not None
        xy = self._sim_to_world(sim_xy)
        anchor_z = float(self._twin.position[2])
        return np.array([xy[0], xy[1], anchor_z + float(z_offset)]), self._twin.rotation.copy()

    def _resolve_task(self, task: Union[str, int, None]) -> Any:
        from ..data.spec import STREAM_TASKS, TaskSpec  # lazy

        if isinstance(task, TaskSpec):
            return task
        if task is None:
            task = self._task_arg if self._task_arg is not None else self.mock.task
            return self._resolve_task(task)
        if isinstance(task, (int, np.integer)) and not isinstance(task, bool):
            index = int(task)
            if not 0 <= index < len(STREAM_TASKS):
                raise BackendError(f"mock task index {index} out of range (0..{len(STREAM_TASKS) - 1})")
            return STREAM_TASKS[index]
        name = str(task)
        for spec in STREAM_TASKS:
            if spec.name == name:
                return spec
        # The default MockRobotConfig.task is "pick_place", which is not a stream
        # task; use a generic pick-and-place spec rather than failing to connect.
        log.warning("unknown mock task %r; using a generic pick-and-place spec", name)
        return TaskSpec(
            name=name,
            slot=0,
            mode="grasp",
            shape="cube",
            color="red",
            size=0.07,
            goal=(0.80, 0.20),
            description="Generic pick-and-place (mock fallback task).",
        )

    # -- rendering ---------------------------------------------------------------------
    def _render_views(self) -> Dict[str, np.ndarray]:
        from ..data.render import render_state  # lazy

        size = self._image_size
        assert self._state is not None
        # One supersampled render at 2x: the 2x2 box-averaged version is the scene
        # camera (equivalent anti-aliasing to a 2x supersampled S-pixel render) and a
        # half-field-of-view crop is the wrist camera (2x zoom).  Rendering once keeps
        # a 100 Hz mock loop cheap.
        big = np.asarray(render_state(self._state, self._spec, size=2 * size, ss=1))[0]  # (3,2S,2S)
        scene = self._downsample2(big)
        grip_xy = np.asarray(self._state.grip[0], dtype=np.float64)
        wrist = self._zoom_crop(big, grip_xy * (2 * size), size)
        scene_img = self._to_uint8(scene)
        wrist_img = self._to_uint8(wrist)
        configured = [key for key in self.cfg.camera_topics if key in ("wrist", "scene")]
        names = configured or ["wrist", "scene"]
        images: Dict[str, np.ndarray] = {}
        for name in names:
            images[name] = wrist_img if name == "wrist" else scene_img
        if not images:  # pragma: no cover - defensive
            images["wrist"] = wrist_img
        self.counters["images_rendered"] += 1
        return images

    @staticmethod
    def _downsample2(image_chw: np.ndarray) -> np.ndarray:
        """2x2 box filter over a ``(3, 2S, 2S)`` image -> ``(3, S, S)``."""
        c, h, w = image_chw.shape
        return image_chw.reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))

    @staticmethod
    def _to_uint8(image_chw: np.ndarray) -> np.ndarray:
        img = np.clip(np.asarray(image_chw, dtype=np.float32), 0.0, 1.0)
        hwc = np.transpose(img, (1, 2, 0)) * 255.0
        return np.ascontiguousarray(np.round(hwc).astype(np.uint8))

    @staticmethod
    def _zoom_crop(image_chw: np.ndarray, center_xy: np.ndarray, size: int) -> np.ndarray:
        h, w = int(image_chw.shape[1]), int(image_chw.shape[2])
        half = max(1, size // 2)
        cx = int(round(float(center_xy[0])))
        cy = int(round(float(center_xy[1])))
        x0 = int(np.clip(cx - half, 0, max(w - size, 0)))
        y0 = int(np.clip(cy - half, 0, max(h - size, 0)))
        x1 = min(x0 + size, w)
        y1 = min(y0 + size, h)
        return np.ascontiguousarray(image_chw[:, y0:y1, x0:x1])

    # -- operator convenience ----------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """JSON-safe status summary (telemetry / smoke script)."""
        return {
            "backend": "mock",
            "connected": bool(self._connected),
            "healthy": bool(self.healthy),
            "task": self.task_name,
            "tick": int(self._tick),
            "reads": int(self._read_count),
            "estop_frozen": bool(self._frozen),
            "faulted": bool(self._faulted),
            "twin_anchor": None if self._twin is None else self._twin.to_dict(),
            "twin_extent_m": float(self._extent),
            "gripper": float(self._gripper),
            "counters": {k: int(v) for k, v in self.counters.items()},
        }
