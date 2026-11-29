"""Tier-1 dimensional-pair data collection in MuJoCo.

For each *template* (a fixed plate pose and approach trajectory) the same
episode is executed at every force setpoint.  Because the scene, the camera and
the trajectory are identical, any two episodes of a template differ only by the
force-induced compression of the compliant tool: they are exact dimensional
pairs in the sense of report Section 3.3 / 4.4 (Tier 1).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pdl_openarm.config import DataConfig, EnvConfig
from pdl_openarm.data.schema import Manifest, episode_to_arrays, save_template
from pdl_openarm.data.pairs import build_pairs
from pdl_openarm.sim.env import PressEnv


def template_offsets(cfg: DataConfig, seed: int) -> np.ndarray:
    """Per-template plate displacements ``(dy, dz)`` in metres."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, cfg.pad_jitter_xy / 2.0, size=(cfg.n_templates, 2))
    return np.clip(raw, -cfg.pad_jitter_xy, cfg.pad_jitter_xy)


def collect_dataset(
    cfg: DataConfig,
    env_cfg: EnvConfig | None = None,
    out_dir: str | Path | None = None,
    camera: str | None = None,
    templates: range | None = None,
    verbose: bool = True,
) -> Manifest:
    """Run the full collection sweep and write a dataset directory."""
    out = Path(out_dir or cfg.out_dir)
    (out / "templates").mkdir(parents=True, exist_ok=True)
    env = PressEnv(env_cfg or EnvConfig(), render=True, camera=camera)
    env.camera = camera or env.camera
    offsets = template_offsets(cfg, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 7)
    variations = [
        {
            "camera_jitter_pos": cfg.camera_jitter_pos,
            "camera_jitter_deg": cfg.camera_jitter_deg,
            "light_jitter": cfg.light_jitter,
            "distractor_xy": cfg.distractor_xy,
            "seed": int(rng.integers(1, 2**31 - 1)),
        }
        for _ in range(cfg.n_templates)
    ]
    indices = list(templates if templates is not None else range(cfg.n_templates))
    setpoints = list(cfg.force_setpoints)

    manifest = Manifest(
        n_templates=cfg.n_templates,
        force_setpoints=list(setpoints),
        camera=env.camera,
        render_size=env.cfg.render_size,
        control_dt=env.cfg.control_dt,
        record_hz=env.cfg.record_hz,
        frames_per_episode=cfg.n_descend_frames + cfg.n_press_frames + cfg.n_hold_frames,
        n_advance_frames=cfg.n_descend_frames,
        n_press_frames=cfg.n_press_frames,
        n_hold_frames=cfg.n_hold_frames,
        pad_jitter_xy=cfg.pad_jitter_xy,
        seed=cfg.seed,
        tool=dict(env.cfg.scene.tool.__dict__),
        scene={
            "pad": dict(env.cfg.scene.pad.__dict__),
            "cameras": [c.__dict__ for c in env.cfg.scene.cameras],
            "table_top": env.cfg.scene.table_top,
        },
    )

    n_total = len(indices) * len(setpoints)
    done = 0
    valid_count = 0
    t0 = time.time()
    for ti in indices:
        episodes = []
        for sp in setpoints:
            env.reset(tuple(offsets[ti]), 0.0, variation=variations[ti])
            ep = env.run_episode(sp, record_frames=True, camera=env.camera, template=ti)
            episodes.append(
                episode_to_arrays(ep, cfg.n_descend_frames, cfg.n_press_frames, cfg.n_hold_frames)
            )
            valid_count += int(ep.valid)
            done += 1
            if verbose and (done % 8 == 0 or done == n_total):
                rate = done / max(time.time() - t0, 1e-6)
                print(
                    f"[collect] {done}/{n_total} episodes "
                    f"({valid_count}/{done} valid, {rate:.1f} ep/s)",
                    flush=True,
                )
        save_template(out / "templates" / f"t{ti:03d}.npz", episodes)

    manifest.valid_fraction = valid_count / max(n_total, 1)
    manifest.save(out / "manifest.json")

    store_summary = {
        "templates": len(indices),
        "episodes": n_total,
        "valid": valid_count,
        "valid_fraction": manifest.valid_fraction,
        "out_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(store_summary, indent=2), encoding="utf-8")
    if verbose:
        print(f"[collect] wrote {out} in {time.time() - t0:.1f}s: {store_summary}", flush=True)
    return manifest


def dataset_stats(root: str | Path) -> dict:
    """Aggregate counts and pair counts of an existing dataset directory."""
    from pdl_openarm.data.schema import EpisodeStore

    store = EpisodeStore.open(root)
    info = store.summary()
    pairs = 0
    for t in range(len(store)):
        pairs += len(build_pairs(store.template(t), frame_kind="hold"))
    info["pairs"] = pairs
    return info
