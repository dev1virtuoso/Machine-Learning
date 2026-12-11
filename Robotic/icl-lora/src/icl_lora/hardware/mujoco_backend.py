"""MuJoCo backend for dry runs against the OpenArm model.

This backend wraps :class:`icl_lora.openarm.env.OpenArmSim`, the same simulator
the controller and dynamics experiments use, so a deployment dry run exercises
the exact model the controller was tuned against.  Two actutation paths are
offered:

``POSITION``
    The generated MJCF uses the vendor's position actuators (``position_kp`` /
    ``position_kv`` from the upstream MJCF).  This is the simulation parity path
    for ros2_control's position interface: the runtime writes a position
    setpoint and MuJoCo closes the same loop the firmware closes.

``TORQUE``
    The effort MJCF variant receives joint torques directly.  The runtime's
    :class:`~icl_lora.openarm.controller.JointPDController` adds gravity
    compensation, so this path validates the torque-control code that would run
    on a direct-drive test bench.

Time semantics
--------------
:meth:`MuJoCoBackend.read` timestamps states with the *simulation* clock and
:meth:`MuJoCoBackend.time` returns the same clock.  Cycle-to-cycle state age is
therefore (almost exactly) zero regardless of how much wall-clock time a
physics step takes.  The runtime's real-time pacing still uses
:func:`time.monotonic` for its deadline schedule -- the two clocks are
deliberately separate.  Consequence: a watchdog configured in seconds does not
catch a slow physics step in simulation; use the runtime's jitter/overrun
statistics for that, and remember that the watchdog is a hardware-path safety
mechanism whose subject is a stalled driver, not a slow simulator.

Rendering
---------
Pass ``render_every=N`` to capture one RGB frame every ``N`` cycles.  Frames are
collected in memory; :meth:`save_video` writes an MP4/GIF when ``imageio`` is
available and falls back to PNG frames (via matplotlib) otherwise.  No new
dependency is required: if neither library is installed the frames simply stay
in memory and a warning is recorded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..openarm.env import OpenArmSim
from ..openarm.spec import ArmSpec
from .base import RobotBackend
from .types import BackendStatus, CommandMode, JointCommand, RobotState


class MuJoCoBackend(RobotBackend):
    """A robot backend backed by the OpenArm MuJoCo model."""

    name = "mujoco"

    def __init__(
        self,
        spec: ArmSpec,
        *,
        mode: CommandMode = CommandMode.POSITION,
        variant: str | None = None,
        control_dt: float = 0.01,
        physics_dt: float = 0.001,
        scene: bool = True,
        self_collision: bool = False,
        base_height: float | None = None,
        initial_q: np.ndarray | None = None,
        render_every: int = 0,
        render_width: int = 640,
        render_height: int = 480,
        render_camera: str = "overview",
        max_frames: int = 2000,
    ):
        super().__init__(spec)
        if mode not in self.supported_modes:
            raise ValueError(f"MuJoCo backend does not support mode {mode!r}")
        self._mode = mode
        if variant is None:
            variant = "position" if mode is CommandMode.POSITION else "effort"
        expected = "position" if mode is CommandMode.POSITION else "effort"
        if variant != expected:
            raise ValueError(
                f"variant {variant!r} is inconsistent with command mode {mode.value!r}; "
                f"expected variant {expected!r}"
            )
        self.variant = variant
        self.control_dt = float(control_dt)
        self.physics_dt = float(physics_dt)
        self.scene = bool(scene)
        self.self_collision = bool(self_collision)
        self.base_height = base_height
        self._initial_q = None if initial_q is None else np.asarray(initial_q, dtype=float).reshape(-1)
        self.render_every = int(render_every)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.render_camera = str(render_camera)
        self.max_frames = int(max_frames)
        self.frames: list[np.ndarray] = []
        self._sim: OpenArmSim | None = None
        self._write_count = 0
        self._render_error: str | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        if self._connected:
            return
        try:
            import mujoco  # noqa: F401  (fail early with a clear error)
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "the MuJoCo backend requires the optional 'sim' dependency; "
                "install it with: pip install -e '.[sim]'"
            ) from exc
        self._sim = OpenArmSim(
            self.spec,
            variant=self.variant,
            physics_dt=self.physics_dt,
            control_dt=self.control_dt,
            scene=self.scene,
            self_collision=self.self_collision,
            base_height=self.base_height,
        )
        q0 = self.spec.home_q if self._initial_q is None else self._initial_q
        if q0.size != self.spec.n_joints:
            raise ValueError(f"initial_q must have {self.spec.n_joints} entries")
        self._sim.reset(q0)
        self.frames = []
        self._write_count = 0
        self._render_error = None
        self._connected = True
        self._status = BackendStatus(connected=True, healthy=True, message="mujoco connected")

    def disconnect(self) -> None:
        if self._sim is not None:
            self._sim.close()
        self._sim = None
        self._connected = False
        self._status = BackendStatus(connected=False, healthy=False, message="disconnected")

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def read(self) -> RobotState:
        if self._sim is None:
            return RobotState(
                q=np.zeros(self.spec.n_joints),
                qd=np.zeros(self.spec.n_joints),
                tau=None,
                timestamp=0.0,
                valid=False,
                extra={"error": "not connected"},
            )
        sim = self._sim
        return RobotState(
            q=sim.q,
            qd=sim.qd,
            tau=sim.tau,
            timestamp=sim.time(),
            valid=True,
            extra={"variant": self.variant},
        )

    def write(self, command: JointCommand) -> None:
        if self._sim is None:
            raise RuntimeError("MuJoCo backend is not connected")
        if command.mode not in self.supported_modes:
            raise ValueError(f"MuJoCo backend does not support mode {command.mode!r}")
        if command.n_joints != self.spec.n_joints:
            raise ValueError(
                f"command has {command.n_joints} joints, expected {self.spec.n_joints}"
            )
        values = np.asarray(command.values, dtype=float).reshape(-1).copy()
        if command.feedforward is not None:
            if command.mode is not CommandMode.TORQUE:
                raise ValueError("feed-forward is only meaningful in torque mode")
            values = values + np.asarray(command.feedforward, dtype=float).reshape(-1)
        if command.mode is CommandMode.POSITION:
            self._sim.apply_position(values)
        else:
            self._sim.apply_torque(np.clip(values, -self.spec.torque_limits, self.spec.torque_limits))
        self._mode = command.mode
        # Exactly one control period of physics per command.
        self._sim.advance()
        self._write_count += 1
        self._maybe_render()

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    @property
    def sim(self) -> OpenArmSim:
        if self._sim is None:
            raise RuntimeError("MuJoCo backend is not connected")
        return self._sim

    @property
    def joint_names(self) -> tuple[str, ...]:
        """The joint order the simulated state vectors are expressed in."""
        return tuple(self.spec.joint_names)

    @property
    def supported_modes(self) -> tuple[CommandMode, ...]:
        return (CommandMode.POSITION, CommandMode.TORQUE)

    @property
    def command_mode(self) -> CommandMode:
        return self._mode

    def gravity_torque(self, q: np.ndarray | None = None) -> np.ndarray | None:
        """Gravity torque from MuJoCo's ``mj_rne`` (exact for the loaded model)."""
        if self._sim is None:
            return None
        if q is None:
            return np.asarray(self._sim.gravity_torque(), dtype=float)
        return np.asarray(self._sim.gravity_torque(np.asarray(q, dtype=float).reshape(-1)), dtype=float)

    def time(self) -> float:
        """The simulation clock in seconds (0.0 before :meth:`connect`)."""
        return 0.0 if self._sim is None else self._sim.time()

    @property
    def render_error(self) -> str | None:
        return self._render_error

    def describe(self) -> dict:
        info = super().describe()
        info.update(
            {
                "variant": self.variant,
                "control_dt": self.control_dt,
                "physics_dt": self.physics_dt,
                "render_every": self.render_every,
                "frames": len(self.frames),
                "reads": self._write_count,
            }
        )
        return info

    # ------------------------------------------------------------------
    # Rendering / recording
    # ------------------------------------------------------------------

    def _maybe_render(self) -> None:
        if self.render_every <= 0 or self._sim is None:
            return
        if self._render_error is not None or len(self.frames) >= self.max_frames:
            return
        if self._write_count % self.render_every != 0:
            return
        try:
            frame = self._sim.render(
                width=self.render_width,
                height=self.render_height,
                camera=self.render_camera,
            )
        except Exception as exc:  # pragma: no cover - depends on the GL stack
            self._render_error = f"rendering disabled: {exc}"
            self._status = BackendStatus(
                connected=True, healthy=True, message=self._render_error
            )
            return
        self.frames.append(np.asarray(frame, dtype=np.uint8))

    def save_video(self, path: str | Path, *, fps: float | None = None) -> Path:
        """Write the collected frames to ``path``.

        MP4/GIF require ``imageio``; PNG frames only require matplotlib.  If
        neither is importable a :class:`RuntimeError` with an actionable message
        is raised.  The returned path is the file written, or the directory of
        PNG frames.
        """
        if not self.frames:
            raise RuntimeError("no frames were captured; pass render_every > 0 and run some cycles")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fps = float(fps) if fps is not None else 1.0 / max(self.control_dt * self.render_every, 1e-9)
        frames = np.stack(self.frames)
        try:
            import imageio.v2 as imageio  # type: ignore[import-not-found]

            if path.suffix.lower() == ".gif":
                imageio.mimsave(path, frames, duration=1.0 / max(fps, 1e-9))
            else:
                imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)
            return path
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover - codec availability
            raise RuntimeError(f"could not write video {path}: {exc}") from exc
        try:
            import matplotlib.image as mpimg  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - matplotlib is the 'viz' extra
            raise RuntimeError(
                "saving frames requires imageio or matplotlib; install 'pip install -e .[viz]' "
                "or use imageio for MP4 output"
            ) from exc
        target_dir = path if path.suffix == "" else path.with_suffix("")
        target_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(frames):
            mpimg.imsave(target_dir / f"frame_{index:05d}.png", frame)
        return target_dir
