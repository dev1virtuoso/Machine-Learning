"""Torch datasets built on top of a collected PDL dataset directory.

The dataset keeps images as ``uint8`` in memory and normalises them per batch,
which keeps a 5k-frame dataset at ~300 MB while still feeding the encoder with
``float32`` tensors.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from pdl_openarm.data.pairs import build_null_pairs, build_pairs
from pdl_openarm.data.schema import EpisodeStore
from pdl_openarm.sim.env import PHASE_ID


class StackedFrames:
    """Stack the last ``n_frames`` stored frames of an episode into channels."""

    def __init__(self, images: np.ndarray, n_frames: int = 2):
        self.images = images            # (K, F, H, W, 3) uint8
        self.n_frames = int(n_frames)

    def __call__(self, episode: int, frame: int) -> np.ndarray:
        idx = [max(frame - k, 0) for k in range(self.n_frames - 1, -1, -1)]
        stack = self.images[episode, idx]                     # (n, H, W, 3)
        return np.transpose(stack, (0, 3, 1, 2)).reshape(-1, *stack.shape[1:3])


def frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """uint8 ``(N, C, H, W)`` -> float32 ``(N, C, H, W)`` in [-1, 1]."""
    tensor = torch.from_numpy(np.ascontiguousarray(frames)).float()
    return tensor.div_(127.5).sub_(1.0)


def _onset_of(force_n: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (force_n > threshold).astype(np.float32)


class PairDataset(Dataset):
    """Dimensional pairs of one template split.

    Each item returns the two observations, the known log force ratio, and the
    contact-onset label of both observations (the task every encoder is trained
    on, so that the only difference between variants is the geometry term).
    """

    def __init__(
        self,
        root: str,
        templates: list[int],
        n_frames: int = 2,
        frame_kind: str = "hold",
        with_onset: bool = True,
        null_pair_fraction: float = 0.0,
        seed: int = 0,
    ):
        store = EpisodeStore.open(root)
        self.stacked: list[StackedFrames] = []
        self.onset: list[np.ndarray] = []
        self.pre_contact: list[list[tuple[int, int]]] = []
        parts = []
        for t in templates:
            arrays = store.template(t)
            self.stacked.append(StackedFrames(arrays["images"], n_frames))
            force = arrays["force_n"][np.arange(arrays["force_n"].shape[0])[:, None],
                                      arrays["frame_log_idx"]]
            self.onset.append(_onset_of(force))
            # frames of the same template with no contact, used as negatives for
            # the onset task (hold frames are all in contact, so the task would
            # otherwise be trivially one-class)
            phase = arrays["frame_phase"]
            contact = force > 0.5
            self.pre_contact.append(list(zip(*np.where((phase == PHASE_ID["approach"]) & ~contact))))
            parts.append(build_pairs(arrays, frame_kind=frame_kind))
        for t_idx, part in enumerate(parts):
            part["template_a"] = np.full(len(part["log_alpha"]), t_idx, dtype=np.int64)
            part["template_b"] = part["template_a"].copy()
            part["is_null"] = np.zeros(len(part["log_alpha"]), dtype=bool)
        # equal-force cross-context pairs (the u^T z_c = 0 constraint)
        if null_pair_fraction > 0 and len(templates) > 1:
            rng = np.random.default_rng(seed)
            null_parts = []
            n_real = int(sum(len(p["log_alpha"]) for p in parts))
            n_null = int(null_pair_fraction * n_real / max(1.0 - null_pair_fraction, 1e-6))
            n_null = min(n_null, max(1, n_null))
            arrays = [store.template(t) for t in templates]
            while sum(len(p["log_alpha"]) for p in null_parts) < n_null:
                i, j = rng.choice(len(templates), size=2, replace=False)
                try:
                    part = build_null_pairs(arrays[i], arrays[j], frame_kind=frame_kind)
                except ValueError:
                    continue
                take = min(len(part["log_alpha"]), n_null - sum(len(p["log_alpha"]) for p in null_parts))
                part = {k: v[:take] for k, v in part.items()}
                part["template_a"] = np.full(take, int(i), dtype=np.int64)
                part["template_b"] = np.full(take, int(j), dtype=np.int64)
                part["is_null"] = np.ones(take, dtype=bool)
                null_parts.append(part)
            parts.extend(null_parts)
        self.pairs = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.with_onset = with_onset
        self.templates = templates

    def __len__(self) -> int:
        return len(self.pairs["log_alpha"])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ta = int(self.pairs["template_a"][i])
        tb = int(self.pairs["template_b"][i])
        ea, eb = int(self.pairs["episode_a"][i]), int(self.pairs["episode_b"][i])
        fa, fb = int(self.pairs["frame_a"][i]), int(self.pairs["frame_b"][i])
        frames_a = self.stacked[ta](ea, fa)
        frames_b = self.stacked[tb](eb, fb)
        item = {
            "image_a": torch.from_numpy(frames_a),
            "image_b": torch.from_numpy(frames_b),
            "log_alpha": torch.tensor(float(self.pairs["log_alpha"][i])),
            "force_a": torch.tensor(float(self.pairs["force_a"][i])),
            "force_b": torch.tensor(float(self.pairs["force_b"][i])),
            "is_null": torch.tensor(bool(self.pairs["is_null"][i])),
        }
        if self.with_onset:
            item["onset_a"] = torch.tensor(float(self.onset[ta][ea, fa]))
            item["onset_b"] = torch.tensor(float(self.onset[tb][eb, fb]))
            negatives = self.pre_contact[ta]
            k, f = negatives[i % len(negatives)] if negatives else (ea, fa)
            item["image_n"] = torch.from_numpy(self.stacked[ta](int(k), int(f)))
            item["onset_n"] = torch.tensor(0.0)
        return item


class FrameDataset(Dataset):
    """All stored frames of a split, with force labels and metadata."""

    def __init__(
        self,
        root: str,
        templates: list[int],
        n_frames: int = 2,
        phase_filter: str | None = None,
    ):
        store = EpisodeStore.open(root)
        self.stacked: list[StackedFrames] = []
        rows: list[tuple[int, int, int, float, float, int]] = []
        for local, t in enumerate(templates):
            arrays = store.template(t)
            self.stacked.append(StackedFrames(arrays["images"], n_frames))
            frame_phase = arrays["frame_phase"]
            frame_force = arrays["force_n"][
                np.arange(arrays["frame_log_idx"].shape[0])[:, None], arrays["frame_log_idx"]
            ]
            k, f = np.where(frame_phase >= 0)
            keep = np.ones(len(k), dtype=bool)
            if phase_filter is not None:
                keep &= frame_phase[k, f] == PHASE_ID[phase_filter]
            for kk, ff in zip(k[keep], f[keep]):
                rows.append(
                    (local, int(kk), int(ff), float(frame_force[kk, ff]),
                     float(frame_phase[kk, ff]), int(arrays["frame_log_idx"][kk, ff]))
                )
        self.rows = rows
        self.templates = templates

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        t, k, f, force, phase, log_idx = self.rows[i]
        frames = self.stacked[t](k, f)
        return {
            "image": torch.from_numpy(frames),
            "force": torch.tensor(force),
            "phase": torch.tensor(phase, dtype=torch.long),
            "episode": torch.tensor(k, dtype=torch.long),
            "frame": torch.tensor(f, dtype=torch.long),
            "template": torch.tensor(t, dtype=torch.long),
            "log_idx": torch.tensor(log_idx, dtype=torch.long),
        }


class ProbeDataset(Dataset):
    """Frames used by the probing benchmark (hold phase by default)."""

    def __init__(self, root: str, templates: list[int], n_frames: int = 2, phase: str = "hold"):
        self.inner = FrameDataset(root, templates, n_frames=n_frames, phase_filter=phase)

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return self.inner[i]


def encode_dataset(encoder, dataset: Dataset, device: torch.device, batch_size: int = 64) -> dict[str, np.ndarray]:
    """Run an encoder over a dataset and return latents plus metadata."""
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    zs, forces, phases, episodes, frames, templates = [], [], [], [], [], []
    encoder.eval()
    with torch.no_grad():
        for batch in loader:
            images = frames_to_tensor(batch["image"].numpy()).to(device)
            z = encoder(images)
            zs.append(z.cpu().numpy())
            forces.append(batch["force"].numpy())
            phases.append(batch["phase"].numpy())
            episodes.append(batch["episode"].numpy())
            frames.append(batch["frame"].numpy())
            templates.append(batch["template"].numpy())
    return {
        "z": np.concatenate(zs).astype(np.float32),
        "force": np.concatenate(forces).astype(np.float32),
        "phase": np.concatenate(phases),
        "episode": np.concatenate(episodes),
        "frame": np.concatenate(frames),
        "template": np.concatenate(templates),
    }
