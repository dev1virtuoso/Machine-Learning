"""On-disk layout of a PDL dataset.

One ``.npz`` file per task template (fixed object pose/radius + camera context)::

    templates/t000.npz
        images        (K, F, H, W, 3) uint8    selected RGB frames
        frame_log_idx (K, F) int32            index of each frame in the log arrays
        frame_phase   (K, F) int8             phases.PHASES id of each frame
        frame_progress(K, F) float32          0..1 progress inside its phase
        force_n       (K, T) float32          grip force from the pad contact wrench (N)
        sea_force     (K, T) float32          grip force implied by the silicone deflection
        compression   (K, T) float32          total pad compression (m)
        qpos          (K, T, 7) float32       arm joint positions
        qvel          (K, T, 7) float32
        tcp           (K, T, 3) float32       nominal TCP position
        phase         (K, T) int8
        cmd           (K, T) float32          commanded axial TCP coordinate
        force_sp      (K,) float32            grip force setpoint of the episode
        valid         (K,) bool
        pad_offset    (3,) float32            per-template object dx, dy (m) and radius (m)
        axis          (3,) float32            approach axis in world coordinates
        camera        () <U16

``K`` is the number of force setpoints, ``F`` the number of stored frames and
``T`` the number of control steps (500 Hz).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pdl_openarm.sim.env import PHASE_ID, Episode, select_frames

FRAME_PHASES = ("approach", "close", "hold")


@dataclass
class Manifest:
    """Dataset-level metadata written next to the template files."""

    n_templates: int
    force_setpoints: list[float]
    camera: str
    render_size: int
    control_dt: float
    record_hz: float
    frames_per_episode: int
    n_approach_frames: int
    n_close_frames: int
    n_hold_frames: int
    object_xy_jitter: float
    seed: int
    gripper: dict[str, Any] = field(default_factory=dict)
    silicone: dict[str, Any] = field(default_factory=dict)
    object: dict[str, Any] = field(default_factory=dict)
    scene: dict[str, Any] = field(default_factory=dict)
    valid_fraction: float = 0.0
    notes: str = ""

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Manifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Manifest(**data)


def episode_to_arrays(
    episode: Episode,
    n_advance: int,
    n_press: int,
    n_hold: int,
) -> dict[str, np.ndarray]:
    """Select the stored frames of an episode and pack the arrays."""
    sel = select_frames(episode, n_advance, n_press, n_hold)
    log_idx = episode.frame_idx[sel]
    phase = episode.log["phase"][log_idx]
    # progress inside the phase, used to pair frames at equal phase progress
    progress = np.zeros(len(sel), dtype=np.float32)
    for ph in np.unique(phase):
        idx = np.where(phase == ph)[0]
        span = max(len(idx) - 1, 1)
        progress[idx] = np.arange(len(idx), dtype=np.float32) / span
    out = {
        "images": episode.images[sel],
        "frame_log_idx": log_idx.astype(np.int32),
        "frame_phase": phase.astype(np.int8),
        "frame_progress": progress,
        "force_n": episode.log["force_n"].astype(np.float32),
        "sea_force": episode.log["sea_force"].astype(np.float32),
        "compression": episode.log["compression"].astype(np.float32),
        "qpos": episode.log["qpos"].astype(np.float32),
        "qvel": episode.log["qvel"].astype(np.float32),
        "tcp": episode.log["tcp"].astype(np.float32),
        "phase": episode.log["phase"].astype(np.int8),
        "cmd": episode.log["cmd"].astype(np.float32),
        "force_sp": np.float32(episode.force_sp),
        "valid": np.bool_(episode.valid),
        "pad_offset": episode.pad_offset.astype(np.float32),
        "axis": episode.log["axis"].astype(np.float32),
        "camera": np.array(episode.camera),
    }
    return out


def save_template(path: str | Path, episodes: list[dict[str, np.ndarray]]) -> None:
    """Stack the per-setpoint dicts of one template and write a single ``.npz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = episodes[0].keys()
    stacked: dict[str, np.ndarray] = {}
    for key in keys:
        if key in ("pad_offset", "axis", "camera"):
            stacked[key] = episodes[0][key]
        else:
            stacked[key] = np.stack([ep[key] for ep in episodes], axis=0)
    np.savez_compressed(path, **stacked)


def load_template(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as data:
        return {k: data[k] for k in data.files}


@dataclass
class EpisodeStore:
    """Lazy view over all templates of a dataset directory."""

    root: Path
    files: list[Path]
    manifest: Manifest | None = None

    @staticmethod
    def open(root: str | Path, with_manifest: bool = True) -> "EpisodeStore":
        root = Path(root)
        files = sorted((root / "templates").glob("t*.npz"))
        if not files:
            raise FileNotFoundError(f"no template files under {root / 'templates'}")
        manifest = None
        mpath = root / "manifest.json"
        if with_manifest and mpath.exists():
            manifest = Manifest.load(mpath)
        return EpisodeStore(root=root, files=files, manifest=manifest)

    def __len__(self) -> int:
        return len(self.files)

    def template(self, index: int) -> dict[str, np.ndarray]:
        return load_template(self.files[index])

    def force_setpoints(self) -> np.ndarray:
        if self.manifest is not None:
            return np.asarray(self.manifest.force_setpoints, dtype=float)
        return np.asarray(self.template(0)["force_sp"], dtype=float)

    def camera(self) -> str:
        if self.manifest is not None:
            return self.manifest.camera
        return str(self.template(0)["camera"])

    def valid_mask(self) -> np.ndarray:
        return np.stack([self.template(i)["valid"] for i in range(len(self))])

    def summary(self) -> dict[str, Any]:
        valid = self.valid_mask()
        n_episodes = int(np.prod(valid.shape))
        return {
            "templates": len(self),
            "episodes": n_episodes,
            "valid_episodes": int(valid.sum()),
            "valid_fraction": float(valid.mean()),
            "force_setpoints": self.force_setpoints().tolist(),
            "camera": self.camera(),
        }
