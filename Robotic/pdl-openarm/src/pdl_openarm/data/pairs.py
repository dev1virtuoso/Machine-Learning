"""Construction of dimensional pairs from collected episodes.

A *dimensional pair* is two observations that differ only in the magnitude of
the target quantity (report Section 3.3).  In this dataset a pair is two frames
of the same template, the same phase and the same normalised phase progress,
executed at two different force setpoints; the log-ratio ``ln(alpha)`` is known
exactly from the measured forces.
"""
from __future__ import annotations

import itertools

import numpy as np

from pdl_openarm.sim.env import PHASE_ID


def build_pairs(
    template: dict[str, np.ndarray],
    frame_kind: str = "hold",
    min_force: float = 1.0,
    require_valid: bool = True,
    max_pairs_per_template: int | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """All ordered pairs ``(i, j)`` with ``F_j > F_i`` on matching frames.

    Returns arrays of episode indices, frame indices inside the stored frames,
    measured forces and the log-ratio.
    """
    phase = PHASE_ID[frame_kind]
    force_sp = template["force_sp"]
    valid = template["valid"] if require_valid else np.ones_like(force_sp, dtype=bool)
    frame_phase = template["frame_phase"]        # (K, F)
    k_idx, f_idx = np.where(frame_phase == phase)
    if len(k_idx) == 0:
        raise ValueError(f"template has no frames in phase {frame_kind!r}")

    # frames of each episode, in order, of this phase
    per_k: dict[int, np.ndarray] = {}
    for k in np.unique(k_idx):
        per_k[int(k)] = f_idx[k_idx == k]

    rows: list[tuple[int, int, int, int, float, float]] = []
    for i, j in itertools.permutations([int(k) for k in per_k], 2):
        if not (valid[i] and valid[j]):
            continue
        if force_sp[j] <= force_sp[i]:
            continue
        fi = per_k[i]
        fj = per_k[j]
        n = min(len(fi), len(fj))
        for a, b in zip(fi[:n], fj[:n]):
            rows.append((i, j, int(a), int(b), float(force_sp[i]), float(force_sp[j])))
    if not rows:
        raise ValueError("no valid pairs found")
    arr = np.asarray(rows, dtype=float)
    if max_pairs_per_template is not None and len(arr) > max_pairs_per_template:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(arr), size=max_pairs_per_template, replace=False)
        arr = arr[np.sort(keep)]
    return {
        "episode_a": arr[:, 0].astype(int),
        "episode_b": arr[:, 1].astype(int),
        "frame_a": arr[:, 2].astype(int),
        "frame_b": arr[:, 3].astype(int),
        "force_a": arr[:, 4].astype(np.float32),
        "force_b": arr[:, 5].astype(np.float32),
        "log_alpha": np.log(arr[:, 5] / np.maximum(arr[:, 4], min_force)).astype(np.float32),
    }


def rank_pairs(
    template: dict[str, np.ndarray],
    frame_kind: str = "hold",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Tier-3 pairs: only the ordering is known (report Section 4.4).

    The sign of ``ln(alpha)`` is available but its magnitude is not, so these
    pairs drive the rank-based variant of the equivariance loss.
    """
    pairs = build_pairs(template, frame_kind=frame_kind)
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=len(pairs["log_alpha"])).astype(np.float32)
    out = dict(pairs)
    out["log_alpha"] = np.abs(pairs["log_alpha"]) * sign
    out["rank_only"] = np.ones(len(sign), dtype=bool)
    return out


def concat_pairs(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate pair dictionaries that share keys."""
    keys = set(parts[0]).intersection(*[set(p) for p in parts[1:]]) if len(parts) > 1 else set(parts[0])
    return {k: np.concatenate([p[k] for p in parts]) for k in sorted(keys)}


def build_null_pairs(
    template_a: dict[str, np.ndarray],
    template_b: dict[str, np.ndarray],
    frame_kind: str = "hold",
    require_valid: bool = True,
) -> dict[str, np.ndarray]:
    """Equal-force pairs drawn from *two different templates* (report §3.2).

    Both members carry the same force setpoint, so the true log-ratio is exactly
    zero: any difference between the two representations is semantic/context
    variation.  Minimising ``(u^T (z' - z))^2`` on these pairs is the explicit
    form of the ``u^T z_c = 0`` orthogonality assumption, which within-template
    pairs alone cannot constrain (the context is constant inside a pair).
    """
    phase = PHASE_ID[frame_kind]
    fa = template_a["frame_phase"]
    fb = template_b["frame_phase"]
    force_a = template_a["force_sp"]
    force_b = template_b["force_sp"]
    valid_a = template_a["valid"] if require_valid else np.ones_like(force_a, dtype=bool)
    valid_b = template_b["valid"] if require_valid else np.ones_like(force_b, dtype=bool)

    rows = []
    for ka in range(len(force_a)):
        if not valid_a[ka]:
            continue
        for kb in range(len(force_b)):
            if not valid_b[kb] or abs(float(force_a[ka]) - float(force_b[kb])) > 1e-6:
                continue
            idx_a = np.where(fa[ka] == phase)[0]
            idx_b = np.where(fb[kb] == phase)[0]
            n = min(len(idx_a), len(idx_b))
            for a, b in zip(idx_a[:n], idx_b[:n]):
                rows.append((ka, int(a), kb, int(b), float(force_a[ka])))
    if not rows:
        raise ValueError("no cross-context pairs found")
    arr = np.asarray(rows, dtype=float)
    return {
        "episode_a": arr[:, 0].astype(int),
        "frame_a": arr[:, 1].astype(int),
        "episode_b": arr[:, 2].astype(int),
        "frame_b": arr[:, 3].astype(int),
        "force_a": arr[:, 4].astype(np.float32),
        "force_b": arr[:, 4].astype(np.float32),
        "log_alpha": np.zeros(len(arr), dtype=np.float32),
    }
