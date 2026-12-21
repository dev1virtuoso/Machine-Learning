"""The demo loop: MuJoCo in real time, the model reading every frame.

Structure
---------
``GraspEnv.run_episode`` already exposes a ``step_callback`` that fires after
every 500 Hz control step.  The demo hangs everything off that one hook:

* render the 128x128 encoder view at ~15 Hz, keeping the last ``n_frames``
  (exactly the stack layout ``PairDataset`` feeds the encoder at training time),
* run the encoder + calibration on that stack (CPU, ~1.3 ms),
* render the 560x560 view at ~20 Hz for the window,
* pace the simulation to wall-clock time (``speed`` 1.0 == real time; the
  physics itself runs ~14x faster, so there is plenty of slack),
* score every estimate against the simulator's contact wrench, which the model
  never sees.

Nothing here needs the dataset: once a model is calibrated it runs on fresh
MuJoCo pixels, which is precisely the "deployed" condition.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from pdl_openarm.config import RunConfig
from pdl_openarm.demo.estimator import ForceEstimator, ModelState, Prediction
from pdl_openarm.demo.viewer import SCENE, Hud, HudCanvas, Recorder
from pdl_openarm.sim.env import PHASE_ID, GraspEnv

HOLD_PHASE = PHASE_ID["hold"]
#: Phases the dataset stores frames for -- the only ones scored live, so the
#: numbers are comparable with the offline benchmark.
SCORED_PHASES = frozenset(PHASE_ID[p] for p in ("approach", "close", "hold"))


class DemoStop(Exception):
    """Raised from the step callback to unwind out of ``run_episode``."""


@dataclass
class StaticProgress:
    """Stands in for a live trainer when the demo runs a saved checkpoint."""

    state: str = "pretrained"
    epoch: int = -1
    n_epochs: int = 0
    loss: float = float("nan")
    del_loss: float = float("nan")
    val_r2: float = float("nan")
    calib_r2: float = float("nan")
    elapsed_s: float = 0.0
    error: str = ""


@dataclass
class DemoResult:
    episodes: int = 0
    samples: int = 0
    r2: float = float("nan")
    mae: float = float("nan")
    onset_acc: float = float("nan")
    wall_seconds: float = 0.0
    sim_seconds: float = 0.0
    per_setpoint: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "episodes": self.episodes,
            "samples": self.samples,
            "r2_log_force": _clean(self.r2),
            "mae_n": _clean(self.mae),
            "onset_accuracy": _clean(self.onset_acc),
            "wall_seconds": round(self.wall_seconds, 2),
            "sim_seconds": round(self.sim_seconds, 2),
            "per_setpoint": self.per_setpoint,
        }


def _clean(value: float) -> float | None:
    try:
        if value is None or not math.isfinite(float(value)):
            return None
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


class DemoSession:
    """Drives the arm, the model and the view for one demo run."""

    def __init__(
        self,
        cfg: RunConfig,
        estimator: ForceEstimator,
        view,
        *,
        setpoints: tuple[float, ...] = (4.0, 8.0, 16.0, 31.0, 45.0),
        camera: str = "cam_grasp",
        display_camera: str = "cam_grasp",
        alternate_camera: str = "cam_side",
        speed: float = 1.0,
        max_episodes: int = 0,
        display_fps: float = 20.0,
        infer_hz: float = 15.0,
        recorder: Recorder | None = None,
        trainer=None,
        progress=None,
        state_loader: Callable[[Path], ModelState] | None = None,
        episode_scenes: list[dict] | None = None,
        session_templates: list[int] | None = None,
        seed: int = 0,
        verbose: bool = True,
    ):
        self.cfg = cfg
        self.estimator = estimator
        self.view = view
        self.recorder = recorder
        self.trainer = trainer
        self.state_loader = state_loader
        self.progress = progress if progress is not None else StaticProgress()
        self.setpoints = tuple(float(s) for s in setpoints)
        self.episode_scenes = episode_scenes
        self.session_templates = session_templates or list(range(len(episode_scenes or [])))
        self.camera = camera
        self.visible_cameras = [c for c in (display_camera, alternate_camera) if c]
        self.speed = max(float(speed), 0.05)
        self.max_episodes = int(max_episodes)
        self.display_fps = float(display_fps)
        self.infer_hz = float(infer_hz)
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)

        self.env = GraspEnv(cfg.env, render=True, camera=camera)
        self.env.step_callback = self.on_step
        self.scene_renderer = mujoco.Renderer(self.env.model, SCENE, SCENE)
        self.canvas = HudCanvas()
        self.dt = float(cfg.env.control_dt)
        self.n_frames = int(cfg.model.n_frames)
        self.frame_buffer: deque[np.ndarray] = deque(maxlen=self.n_frames)

        # cadences, in control steps
        self._min_display_every = max(1, int(round(1.0 / (60.0 * self.dt))))
        self.display_every = max(1, int(round(1.0 / (self.display_fps * self.dt))))
        self.infer_every = max(1, int(round(1.0 / (self.infer_hz * self.dt))))
        self._display_cost_ema = 0.015

        # run state
        self.steps = 0
        self.episode = 0
        self.template = -1
        self.phase = "settle"
        self.target = 0.0
        self.measured = 0.0
        self.prediction = Prediction(float("nan"), float("nan"), float("nan"), has_model=False)
        self.model_inset: np.ndarray | None = None
        self.history: deque = deque(maxlen=900)
        self.samples: list[tuple[float, float]] = []          # (true, pred) in contact
        self.onset_pairs: list[tuple[float, float]] = []      # (true_on, p)
        self._pending: ModelState | None = None
        self._pending_lock = threading.Lock()
        self._pause_accum = 0.0
        self._wall_origin = time.perf_counter()
        self._sim_time = 0.0
        self._fps = 0.0
        self._last_display = 0.0
        self._last_image = None
        self._display_count = 0
        self._score_cache = (0.0, {"r2": float("nan"), "mae": float("nan"),
                                   "onset_acc": float("nan")})
        self._final_state_applied = False
        self._mode = "trained"
        self._variant = "pdl_full"
        self.note = ""

    # -- model handoff (thread safe) ----------------------------------------
    def request_model(self, state: ModelState) -> None:
        with self._pending_lock:
            self._pending = state

    def _apply_pending(self) -> None:
        with self._pending_lock:
            state = self._pending
            self._pending = None
        if state is not None:
            self.estimator.apply(state)

    # -- hooks --------------------------------------------------------------
    def on_step(self, env: GraspEnv, phase: str) -> None:
        self.steps += 1
        self.phase = phase
        self.measured = env.grip_force()

        if self.view.should_quit:
            raise DemoStop()
        if self.view.paused:
            self._wait_while_paused()

        if self.steps % self.infer_every == 0:
            self._infer(env)
        if self.steps % self.display_every == 0:
            self._display(env)
        self._pace()

    # -- inference ----------------------------------------------------------
    def _capture_model_frame(self, env: GraspEnv) -> None:
        """Render the encoder view natively at 128x128.

        Downscaling the 560x560 view instead would be cheaper but shifts the
        estimate by ~5%, because the encoder was trained on native 128x128
        renders.  Rendering it right after the display frame keeps the two GL
        contexts adjacent (one switch per display frame, not per inference).
        """
        frame = env.render(self.camera)
        self.model_inset = frame
        self.frame_buffer.append(frame)
        while len(self.frame_buffer) < self.n_frames:      # pad the first stack
            self.frame_buffer.appendleft(frame)

    def _infer(self, env: GraspEnv) -> None:
        self._apply_pending()
        if not self.frame_buffer:
            self._capture_model_frame(env)
        stack = np.stack(list(self.frame_buffer))
        force_hint = env.grip_force() if self.estimator.cfg.force_input else None
        prediction = self.estimator.predict(stack, force_input=force_hint)
        self.prediction = prediction

        truth = float(env.grip_force())
        scored = PHASE_ID.get(self.phase, -1) in SCORED_PHASES
        if scored and prediction.has_model and math.isfinite(prediction.onset_prob):
            self.onset_pairs.append((1.0 if truth > 0.5 else 0.0, prediction.onset_prob))
            if truth > 1.0 and math.isfinite(prediction.force_n):
                self.samples.append((truth, prediction.force_n,
                                     PHASE_ID.get(self.phase, -1)))
        self.history.append((self._sim_time, truth, prediction.force_n, self.target))

    # -- display ------------------------------------------------------------
    def _display(self, env: GraspEnv) -> None:
        start = time.perf_counter()
        cameras = self.visible_cameras or [self.camera]
        camera = cameras[getattr(self.view, "view_cycle", 0) % len(cameras)]
        self.scene_renderer.update_scene(env.data, camera=camera)
        scene = self.scene_renderer.render()
        self._capture_model_frame(env)          # 128 native, immediately after
        image = self.canvas.render(scene, self.model_inset, self._hud())
        self.view.show(image)
        self._last_image = image
        if self.recorder is not None:
            self.recorder.every = max(1, int(round(self.display_fps / max(self.recorder.fps, 1.0))))
            if self._display_count % self.recorder.every == 0:
                self.recorder.add(image)
        self._display_count += 1

        cost = time.perf_counter() - start
        self._display_cost_ema = 0.9 * self._display_cost_ema + 0.1 * cost
        # degrade gracefully instead of silently falling behind real time
        effective_fps = min(self.display_fps, 0.85 / max(self._display_cost_ema, 1e-3))
        self.display_every = max(self._min_display_every,
                                 int(round(1.0 / (max(effective_fps, 5.0) * self.dt))))
        now = time.perf_counter()
        if self._last_display:
            instant = 1.0 / max(now - self._last_display, 1e-6)
            self._fps = instant if not self._fps else 0.85 * self._fps + 0.15 * instant
        self._last_display = now

    def _hud(self) -> Hud:
        progress = self.progress
        score = self._running_score()
        return Hud(
            mode=self._mode,
            variant=self._variant,
            device=str(self.estimator.device),
            episode=self.episode,
            template=self.template,
            phase=self.phase,
            force_target=self.target,
            force_measured=self.measured,
            force_pred=self.prediction.force_n,
            onset_prob=self.prediction.onset_prob,
            projection=self.prediction.projection,
            epoch=getattr(progress, "epoch", -1),
            n_epochs=getattr(progress, "n_epochs", 0),
            loss=getattr(progress, "loss", float("nan")),
            del_loss=getattr(progress, "del_loss", float("nan")),
            val_r2=getattr(progress, "val_r2", float("nan")),
            calib_r2=getattr(progress, "calib_r2", float("nan")),
            train_state=getattr(progress, "state", "idle"),
            score_r2=score["r2"],
            score_mae=score["mae"],
            onset_acc=score["onset_acc"],
            fps=self._fps,
            speed=self.speed,
            paused=self.view.paused,
            note=self.note,
            history=self.history,
        )

    # -- scoring ------------------------------------------------------------
    def _running_score(self, force: bool = False) -> dict:
        """Live score, refreshed at most 5x/s (it walks every sample so far)."""
        now = time.perf_counter()
        stamp, value = self._score_cache
        if not force and now - stamp < 0.2:
            return value
        value = _score_arrays(self.samples, self.onset_pairs)
        self._score_cache = (now, value)
        return value

    def _slice_score(self, start: int) -> dict:
        """Score one episode: R^2 over contact frames, mean prediction during hold
        (the grip force regime)."""
        window = self.samples[start:]
        if not window:
            return {"n": 0, "r2": float("nan"), "mean_pred": float("nan")}
        true = np.array([s[0] for s in window], dtype=np.float64)
        pred = np.array([s[1] for s in window], dtype=np.float64)
        hold = np.array([s[2] == HOLD_PHASE for s in window])
        lt, lp = np.log(true), np.log(np.maximum(pred, 1e-3))
        ss_res = float(np.sum((lt - lp) ** 2))
        ss_tot = float(np.sum((lt - lt.mean()) ** 2))
        return {
            "n": len(window),
            "r2": 1.0 - ss_res / max(ss_tot, 1e-12),
            "mean_pred": float(pred[hold].mean()) if hold.any() else float(pred.mean()),
        }

    # -- pacing -------------------------------------------------------------
    def _pace(self) -> None:
        self._sim_time = self.steps * self.dt
        target_wall = self._wall_origin + self._sim_time / self.speed + self._pause_accum
        now = time.perf_counter()
        if target_wall > now:
            time.sleep(min(target_wall - now, 0.05))

    def _wait_while_paused(self) -> None:
        started = time.perf_counter()
        while self.view.paused and not self.view.should_quit:
            time.sleep(0.03)
            if self._last_image is not None:
                self.view.show(self._last_image)
        self._pause_accum += time.perf_counter() - started

    # -- main loop ----------------------------------------------------------
    def run(self, mode: str = "trained", variant: str = "pdl_full") -> DemoResult:
        self._mode = mode
        self._variant = variant
        t_start = time.perf_counter()
        self._wall_origin = t_start
        result = DemoResult()
        per_setpoint: dict[float, dict] = {}
        try:
            index = 0
            while True:
                if self.max_episodes and self.episode >= self.max_episodes:
                    break
                if self.view.should_quit:
                    break
                if self._should_switch_to_checkpoint():
                    self._switch_to_checkpoint()

                force = self.setpoints[index % len(self.setpoints)]
                index += 1
                self.episode += 1
                self.target = float(force)
                if self.episode_scenes:
                    # replay a collection-time template: same camera, light,
                    # plate pose and distractor, different force only
                    sweep = max(len(self.setpoints), 1)
                    self.template = self.session_templates[
                        (self.episode // sweep) % len(self.session_templates)]
                    scene = self.episode_scenes[self.template]
                    self.env.reset(scene["offset"], 0.0, variation=scene["variation"],
                                   radius=scene.get("radius"))
                else:
                    offset = tuple(self.rng.uniform(-0.008, 0.008, size=2))
                    yaw = float(self.rng.uniform(-0.10, 0.10))
                    self.env.reset(offset, yaw)
                before = len(self.samples)
                try:
                    ep = self.env.run_episode(float(force), record_frames=False)
                except (DemoStop, KeyboardInterrupt):
                    break
                except RuntimeError as exc:            # IK hiccup: skip the episode
                    if self.verbose:
                        print(f"[demo] episode {self.episode} skipped: {exc}", flush=True)
                    continue

                stats = self._slice_score(before)
                entry = per_setpoint.setdefault(float(force), {"n": 0, "abs_err": 0.0})
                entry["n"] += 1
                if stats["n"] and math.isfinite(stats["mean_pred"]):
                    entry["abs_err"] += abs(stats["mean_pred"] - force)
                hold = ep.log["force_n"][ep.log["phase"] == HOLD_PHASE]
                if self.verbose:
                    print(
                        f"[demo] ep {self.episode:02d} tpl {self.template:02d}  "
                        f"target {force:5.1f} N  "
                        f"hold {hold.mean() if len(hold) else float('nan'):5.2f} N  "
                        f"model {stats['mean_pred']:5.2f} N  R2 {stats['r2']:+.3f}  "
                        f"valid {ep.valid}",
                        flush=True,
                    )
        finally:
            if self.recorder is not None:
                path = self.recorder.save()
                if path and self.verbose:
                    print(f"[demo] recording -> {path}", flush=True)
            try:
                self.view.close()
            except Exception:
                pass

        score = self._running_score(force=True)
        result.episodes = self.episode
        result.samples = len(self.samples)
        result.r2 = score["r2"]
        result.mae = score["mae"]
        result.onset_acc = score["onset_acc"]
        result.wall_seconds = time.perf_counter() - t_start
        result.sim_seconds = self._sim_time
        result.per_setpoint = {
            f"{k:.1f}": {"episodes": v["n"],
                         "mean_abs_err_n": round(v["abs_err"] / max(v["n"], 1), 3)}
            for k, v in sorted(per_setpoint.items())
        }
        return result

    # -- training handoff ---------------------------------------------------
    def _should_switch_to_checkpoint(self) -> bool:
        if self._final_state_applied or self.state_loader is None or self.trainer is None:
            return False
        state = getattr(getattr(self.trainer, "progress", None), "state", "")
        finished = getattr(self.trainer, "finished", None)
        return state == "done" and (finished is None or finished.is_set())

    def _switch_to_checkpoint(self) -> None:
        self._final_state_applied = True
        run_dir = getattr(self.trainer, "run_dir", None)
        ckpt = Path(run_dir) / "checkpoint.pt" if run_dir else None
        if ckpt is None or not ckpt.exists():
            return
        try:
            state = self.state_loader(ckpt)
        except Exception as exc:
            self.note = f"checkpoint load failed: {exc}"
            return
        self.request_model(state)
        self._apply_pending()
        self.note = f"training done - using checkpoint (epoch {state.epoch})"
        self.progress.state = "done"
        self.progress.epoch = state.epoch
        self.progress.n_epochs = max(state.epoch + 1, self.progress.n_epochs)
        self.progress.calib_r2 = state.calib_r2
        if self.verbose:
            print(f"[demo] {self.note}: calib R2 {state.calib_r2:.3f}", flush=True)


def _score_arrays(samples, onset_pairs) -> dict:
    """Log-domain R^2 and MAE on contact frames, plus onset accuracy."""
    r2 = mae = acc = float("nan")
    if len(samples) >= 4:
        true = np.array([s[0] for s in samples], dtype=np.float64)
        pred = np.array([s[1] for s in samples], dtype=np.float64)
        lt = np.log(true)
        lp = np.log(np.maximum(pred, 1e-3))
        ss_res = float(np.sum((lt - lp) ** 2))
        ss_tot = float(np.sum((lt - lt.mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        mae = float(np.mean(np.abs(pred - true)))
    if len(onset_pairs) >= 4:
        y = np.array([p[0] for p in onset_pairs])
        p = np.array([p[1] for p in onset_pairs])
        acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    return {"r2": r2, "mae": mae, "onset_acc": acc}
