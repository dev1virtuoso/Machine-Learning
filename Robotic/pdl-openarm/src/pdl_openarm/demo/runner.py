"""Entry point: ``pdl-openarm demo``.

Two ways to demo the same trained quantity, chosen with ``--mode``:

``trained``  load ``artifacts/runs/<variant>/checkpoint.pt`` (or ``--checkpoint``)
             and run the arm immediately.  This is the "訓練完成後直接用那個模型"
             case: the model is frozen, calibrated once, and only ever sees
             camera pixels.

``train``    open the window first and let the model learn *while* the demo is
             on screen.  Each epoch the trainer publishes a calibrated snapshot
             which the demo loop swaps in between inferences, so the audience
             watches F_hat converge onto the measured force.  When training
             finishes the demo switches to the saved best checkpoint and keeps
             going -- both halves of the request in one run.

``auto``     ``trained`` if a checkpoint exists, otherwise ``train``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pdl_openarm.config import ModelConfig, RunConfig, load_config
from pdl_openarm.demo.estimator import (
    ForceEstimator,
    calib_dataset,
    state_from_checkpoint,
)
from pdl_openarm.demo.session import DemoResult, DemoSession, StaticProgress
from pdl_openarm.demo.trainer import LiveTrainer
from pdl_openarm.demo.viewer import Recorder, SilentView


@dataclass
class DemoOptions:
    mode: str = "auto"                  # auto | train | trained
    variant: str = "pdl_full"
    checkpoint: str | None = None
    data: str = "artifacts/data/tier1"
    run_dir: str = "artifacts/runs"
    tag: str | None = None
    config: str | None = "configs/default.yaml"
    epochs: int = 8
    max_steps_per_epoch: int | None = 100
    episodes: int = 0
    speed: float = 1.0
    window: bool = True
    renderer: str = "auto"              # auto | gl | tk
    record: str | None = None
    record_fps: float = 12.0
    camera: str = "cam_grasp"
    display_camera: str = "cam_grasp"
    alternate_camera: str = "cam_side"
    setpoints: tuple[float, ...] = (4.0, 8.0, 16.0, 31.0, 45.0)
    train_device: str = "auto"
    inference_device: str = "cpu"
    seed: int = 0
    display_fps: float = 20.0
    infer_hz: float = 15.0
    out: str | None = None
    verbose: bool = True


def _model_cfg_for(variant: str, cfg: RunConfig) -> ModelConfig:
    """Mirror ``pdl.train._model_cfg_for`` without importing the private helper."""
    force_input = variant == "force_inject"
    if force_input == cfg.model.force_input:
        return cfg.model
    return ModelConfig(**{**cfg.model.__dict__, "force_input": force_input})


def dataset_env_config(cfg: RunConfig, data: str) -> RunConfig:
    """Rebuild ``cfg.env`` from the dataset manifest.

    A model is only valid inside the scene it was trained on.  The manifest is
    the authoritative record of that scene (gripper, silicone pad stiffness,
    object, cameras, render size, control rate), so the demo prefers it over
    the YAML file: a config that drifted from the collected data would silently
    make the silicone compress by the wrong amount and shift every force
    reading.
    """
    import dataclasses

    from pdl_openarm.config import (
        CameraSpec,
        GripperSpec,
        ObjectSpec,
        SceneConfig,
        SiliconeSpec,
        dataclass_from_dict,
    )

    manifest_path = Path(data) / "manifest.json"
    if not manifest_path.exists():
        return cfg
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scene_raw = manifest.get("scene", {})
    try:
        gripper = dataclass_from_dict(GripperSpec, manifest.get("gripper", {}))
        silicone = dataclass_from_dict(SiliconeSpec, manifest.get("silicone", {}))
        obj = dataclass_from_dict(ObjectSpec, manifest.get("object", {}))
        cameras = tuple(dataclass_from_dict(CameraSpec, c) for c in scene_raw.get("cameras", []))
        scene_kwargs = {"gripper": gripper, "silicone": silicone, "object": obj}
        if cameras:
            scene_kwargs["cameras"] = cameras
        if "table_top" in scene_raw:
            scene_kwargs["table_top"] = scene_raw["table_top"]
        scene = dataclasses.replace(cfg.env.scene, **scene_kwargs)

        env_kwargs = {"scene": scene}
        for field_name, key in (("render_size", "render_size"),
                                ("control_dt", "control_dt"),
                                ("record_hz", "record_hz")):
            if key in manifest:
                env_kwargs[field_name] = manifest[key]
        env = dataclasses.replace(cfg.env, **env_kwargs)
    except Exception as exc:                       # never block a demo on this
        print(f"[demo] could not read the dataset manifest ({exc}); using the YAML env")
        return cfg
    return dataclasses.replace(cfg, env=env)


def template_scenes(cfg: RunConfig) -> list[dict]:
    """Reproduce every collection-time scene variation (deterministic seeds).

    ``collect_dataset`` draws the object offsets/radii and the per-template
    camera / light / distractor seeds from ``cfg.data.seed``; regenerating them
    lets the demo replay a *seen* template exactly, which is the Tier-1
    condition the model is calibrated for (same scene, only the grip force
    changes).
    """
    from pdl_openarm.data.collect import template_offsets, template_radii

    data_cfg = cfg.data
    offsets = template_offsets(data_cfg, data_cfg.seed)
    radii = template_radii(data_cfg, cfg.env, data_cfg.seed)
    rng = np.random.default_rng(data_cfg.seed + 7)
    scenes = []
    for _ in range(data_cfg.n_templates):
        scenes.append({
            "offset": tuple(float(v) for v in offsets[len(scenes)]),
            "radius": float(radii[len(scenes)]),
            "variation": {
                "camera_jitter_pos": data_cfg.camera_jitter_pos,
                "camera_jitter_deg": data_cfg.camera_jitter_deg,
                "light_jitter": data_cfg.light_jitter,
                "distractor_xy": data_cfg.distractor_xy,
                "seed": int(rng.integers(1, 2**31 - 1)),
            },
        })
    return scenes


def _calib_templates(cfg: RunConfig, data: str) -> list[int]:
    from pdl_openarm.data.schema import EpisodeStore
    from pdl_openarm.pdl.train import template_split

    n = len(EpisodeStore.open(data))
    split = template_split(n, cfg.eval.n_train_templates, cfg.eval.n_val_templates)
    return split.train[:3]


def _resolve_mode(opts: DemoOptions, checkpoint: Path) -> str:
    if opts.mode in ("train", "trained"):
        return opts.mode
    return "trained" if checkpoint.exists() else "train"


def _checkpoint_candidates(opts: DemoOptions) -> list[Path]:
    """Where a checkpoint may live, in priority order.

    A live training demo writes to ``demo_<variant>`` by default so it can never
    clobber the evaluated ``<variant>`` run.  ``--mode trained`` prefers the
    evaluated run and falls back to a demo-trained one (use ``--tag
    demo_<variant>`` to demo the checkpoint a live demo just produced).
    """
    if opts.checkpoint:
        return [Path(opts.checkpoint)]
    run = Path(opts.run_dir)
    if opts.tag:
        return [run / opts.tag / "checkpoint.pt"]
    return [
        run / opts.variant / "checkpoint.pt",
        run / f"demo_{opts.variant}" / "checkpoint.pt",
    ]


def _checkpoint_path(opts: DemoOptions) -> Path:
    candidates = _checkpoint_candidates(opts)
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _ensure_dataset(opts: DemoOptions, cfg: RunConfig) -> None:
    """Collect the Tier-1 dataset once if it is missing (one-time setup)."""
    from pdl_openarm.data.schema import EpisodeStore

    try:
        if len(EpisodeStore.open(opts.data)) > 0:
            return
    except Exception:
        pass
    print(f"[demo] dataset not found at {opts.data} - collecting it once "
          f"({cfg.data.n_templates} templates, a few minutes)...", flush=True)
    from pdl_openarm.data.collect import collect_dataset

    collect_dataset(cfg.data, env_cfg=cfg.env, out_dir=opts.data, camera=opts.camera)


def _make_view(opts: DemoOptions):
    """GL window first (fast), Tk second (portable), silent last (no display)."""
    if not opts.window:
        return SilentView()
    from pdl_openarm.demo.viewer import GLWindow, LiveWindow

    order = {"auto": (GLWindow, LiveWindow), "gl": (GLWindow,), "tk": (LiveWindow,)}
    errors = []
    for cls in order.get(opts.renderer, order["auto"]):
        try:
            return cls()
        except Exception as exc:                 # no GL context / no Tk / no display
            errors.append(f"{cls.__name__}: {exc}")
    if opts.record is None:
        print(f"[demo] no window available ({'; '.join(errors)}); running headless",
              flush=True)
    else:
        print(f"[demo] no window available ({'; '.join(errors)}); recording only", flush=True)
    return SilentView()


def _install_stop_handler(view) -> None:
    """Ctrl-C / SIGTERM stop the demo instead of killing it mid-run.

    The loop notices the flag on its next step, so the recording and the summary
    are still written (a killed process would lose both).
    """
    import signal

    def handler(_signum, _frame):
        view.quit_requested = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):        # not the main thread / unsupported
            pass


def _print_banner(opts: DemoOptions, mode: str, cfg: RunConfig) -> None:
    print("=" * 74)
    print("  PDL on OpenArm  -  MuJoCo live demo")
    print("=" * 74)
    print(f"  mode       : {mode}")
    print(f"  variant    : {opts.variant}")
    print(f"  force sweep: {', '.join(f'{s:g}' for s in opts.setpoints)} N")
    print(f"  speed      : {opts.speed:g}x real time    camera: {opts.camera}")
    if mode == "train":
        steps = "all" if opts.max_steps_per_epoch is None else opts.max_steps_per_epoch
        print(f"  training   : {opts.epochs} epochs x {steps} steps (live, on {opts.train_device})")
    print(f"  inference  : {opts.inference_device}")
    if opts.record:
        print(f"  recording  : {opts.record}")
    print("=" * 74, flush=True)


def run_demo(opts: DemoOptions) -> DemoResult:
    cfg = load_config(opts.config)
    if not Path(opts.data).exists():
        _ensure_dataset(opts, cfg)
    if not Path(opts.data).exists():
        raise SystemExit(f"dataset missing at {opts.data}; run `pdl-openarm collect` first")

    # run the scene the model was trained in, not necessarily the YAML one
    cfg = dataset_env_config(cfg, opts.data)
    scenes = template_scenes(cfg)

    if opts.checkpoint and not Path(opts.checkpoint).exists():
        raise SystemExit(f"--checkpoint {opts.checkpoint} does not exist")
    checkpoint = _checkpoint_path(opts)
    mode = _resolve_mode(opts, checkpoint)
    if mode == "trained" and not checkpoint.exists():
        raise SystemExit(
            f"no checkpoint at {checkpoint}\n"
            f"  -> train one first:  pdl-openarm demo --mode train\n"
            f"  -> or point at an existing run:  pdl-openarm demo --checkpoint <path>"
        )
    _print_banner(opts, mode, cfg)

    calib_templates = _calib_templates(cfg, opts.data)
    if len(scenes) < max(calib_templates) + 1:
        print(f"[demo] dataset has {len(scenes)} templates; disabling scene replay")
        scenes = None
    view = _make_view(opts)
    _install_stop_handler(view)
    recorder = Recorder(opts.record, fps=opts.record_fps) if opts.record else None

    if mode == "trained":
        state = state_from_checkpoint(checkpoint, device=opts.inference_device,
                                      calib_root=opts.data, calib_templates=calib_templates)
        estimator = ForceEstimator(state.model_cfg, device=opts.inference_device)
        estimator.apply(state)
        print(f"[demo] loaded {checkpoint} ({state.variant}, epoch {state.epoch})")
        print(f"[demo] calibration R2 {state.calib_r2:.3f} "
              f"({'u^T z' if state.direction is not None else 'full latent'} probe)", flush=True)
        progress = StaticProgress(state="pretrained", epoch=state.epoch,
                                  calib_r2=state.calib_r2, val_r2=state.val_r2)
        session = DemoSession(
            cfg, estimator, view, setpoints=opts.setpoints, camera=opts.camera,
            display_camera=opts.display_camera, alternate_camera=opts.alternate_camera,
            speed=opts.speed, max_episodes=opts.episodes,
            display_fps=opts.display_fps, infer_hz=opts.infer_hz,
            recorder=recorder, progress=progress, seed=opts.seed, verbose=opts.verbose,
            episode_scenes=scenes, session_templates=calib_templates,
        )
        result = session.run(mode="trained", variant=state.variant)
    else:
        estimator = ForceEstimator(_model_cfg_for(opts.variant, cfg),
                                   device=opts.inference_device)
        images, forces = calib_dataset(opts.data, calib_templates, cfg.model.n_frames)
        holder: dict[str, DemoSession | None] = {"session": None}
        trainer = LiveTrainer(
            cfg, opts.data, opts.variant, out_dir=opts.run_dir,
            calib_images=images, calib_forces=forces,
            on_update=lambda s: holder["session"] and holder["session"].request_model(s),
            epochs=opts.epochs, max_steps_per_epoch=opts.max_steps_per_epoch,
            device=opts.train_device, tag=opts.tag or f"demo_{opts.variant}",
            verbose=opts.verbose,
        )
        trainer.run_dir = Path(opts.run_dir) / (opts.tag or f"demo_{opts.variant}")
        session = DemoSession(
            cfg, estimator, view, setpoints=opts.setpoints, camera=opts.camera,
            display_camera=opts.display_camera, alternate_camera=opts.alternate_camera,
            speed=opts.speed, max_episodes=opts.episodes,
            display_fps=opts.display_fps, infer_hz=opts.infer_hz,
            recorder=recorder, trainer=trainer, progress=trainer.progress,
            state_loader=lambda p: state_from_checkpoint(
                p, device=opts.inference_device, calib_root=opts.data,
                calib_templates=calib_templates),
            seed=opts.seed, verbose=opts.verbose,
            episode_scenes=scenes, session_templates=calib_templates,
        )
        holder["session"] = session
        trainer.start()
        try:
            result = session.run(mode="train", variant=opts.variant)
        finally:
            trainer.stop()
            if trainer.is_alive() and opts.verbose:
                print("[demo] waiting for the training thread to finish...", flush=True)
            trainer.join(timeout=20.0)
        if trainer.error is not None:
            print(f"[demo] training failed: {trainer.error}", flush=True)
        elif trainer.progress.state == "done":
            print(f"[demo] checkpoint -> {trainer.run_dir / 'checkpoint.pt'}", flush=True)

    _print_summary(result, opts)
    if opts.out:
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        Path(opts.out).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"[demo] wrote {opts.out}")
    return result


def _print_summary(result: DemoResult, opts: DemoOptions) -> None:
    def fmt(value: float, spec: str = "{:.3f}") -> str:
        return "  n/a" if not np.isfinite(value) else spec.format(value)

    print()
    print("=" * 74)
    print(f"  demo finished: {result.episodes} episodes, {result.samples} scored estimates")
    print(f"  R2 (log force) : {fmt(result.r2)}")
    print(f"  MAE            : {fmt(result.mae, '{:.2f} N')}")
    print(f"  onset accuracy : {fmt(result.onset_acc, '{:.1%}')}")
    print(f"  wall / sim     : {result.wall_seconds:.1f} s / {result.sim_seconds:.1f} s")
    if result.per_setpoint:
        print("  per setpoint   :")
        for key, entry in result.per_setpoint.items():
            print(f"    {key:>5} N  x{entry['episodes']:<3d} mean |F_hat - target| "
                  f"{entry['mean_abs_err_n']:.2f} N")
    print("=" * 74, flush=True)


def quick_train_checkpoint(opts: DemoOptions) -> Path:
    """Train one short variant synchronously and return its checkpoint path."""
    from pdl_openarm.pdl.train import train_variant

    cfg = load_config(opts.config)
    _ensure_dataset(opts, cfg)
    cfg = cfg.__class__(**{**cfg.__dict__, "train": cfg.train.__class__(
        **{**cfg.train.__dict__, "epochs": opts.epochs})})
    t0 = time.perf_counter()
    train_variant(cfg, opts.data, opts.variant, out_dir=opts.run_dir,
                  device=opts.train_device, tag=opts.tag or f"demo_{opts.variant}",
                  max_steps_per_epoch=opts.max_steps_per_epoch)
    print(f"[demo] trained in {time.perf_counter() - t0:.1f}s", flush=True)
    return _checkpoint_path(opts)
