"""Vectorised procedural renderer for the tabletop scenes.

The renderer is pure NumPy: a small supersampled rasteriser that draws the table,
the object (cube / sphere / cylinder), the goal bin ring and the two-finger
gripper.  Everything is batched, so a 512-sample dataset and a 64-episode
closed-loop evaluation both render in milliseconds.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .spec import TaskSpec

TABLE_RGB = np.asarray([0.72, 0.70, 0.66], dtype=np.float32)
GOAL_RGB = np.asarray([0.18, 0.18, 0.20], dtype=np.float32)
GRIPPER_RGB = np.asarray([0.10, 0.10, 0.12], dtype=np.float32)

_TABLE_TEXTURE: Optional[np.ndarray] = None


def _table_texture(size: int) -> np.ndarray:
    """Deterministic low-frequency table texture, cached per resolution."""
    global _TABLE_TEXTURE
    if _TABLE_TEXTURE is not None and _TABLE_TEXTURE.shape[-1] == size:
        return _TABLE_TEXTURE
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 1.0, size=(size, size)).astype(np.float32)
    # cheap smooth blur (3x3 box, twice) so the texture reads as a surface, not noise
    for _ in range(2):
        base = (
            base
            + np.roll(base, 1, 0)
            + np.roll(base, -1, 0)
            + np.roll(base, 1, 1)
            + np.roll(base, -1, 1)
        ) / 5.0
    base = base / (np.std(base) + 1e-6) * 0.012
    _TABLE_TEXTURE = base[None, :, :]  # (1, S, S)
    return _TABLE_TEXTURE


def _grid(size: int, ss: int) -> tuple[np.ndarray, np.ndarray]:
    n = size * ss
    coords = (np.arange(n, dtype=np.float32) + 0.5) / n
    ys, xs = np.meshgrid(coords, coords, indexing="ij")
    return xs, ys


def render_scene(
    grip_xy: np.ndarray,
    obj_xy: np.ndarray,
    goal_xy: np.ndarray,
    gripped: np.ndarray,
    spec: TaskSpec,
    size: int = 64,
    ss: int = 2,
    shape_ids: Optional[np.ndarray] = None,
    object_rgb: Optional[np.ndarray] = None,
    object_size: Optional[np.ndarray] = None,
    chunk: int = 128,
) -> np.ndarray:
    """Render a batch of scenes as ``(B, 3, size, size)`` float32 images in ``[0, 1]``.

    Parameters
    ----------
    grip_xy, obj_xy, goal_xy:
        ``(B, 2)`` positions in table coordinates ``[0, 1]^2``.
    gripped:
        ``(B,)`` boolean gripper state.
    spec:
        Task specification (defaults for shape / colour / size).
    shape_ids, object_rgb, object_size:
        Optional per-sample overrides used by the mixed pretraining distribution.
    """
    grip_xy = np.asarray(grip_xy, dtype=np.float32).reshape(-1, 2)
    obj_xy = np.asarray(obj_xy, dtype=np.float32).reshape(-1, 2)
    goal_xy = np.asarray(goal_xy, dtype=np.float32).reshape(-1, 2)
    gripped = np.asarray(gripped, dtype=bool).reshape(-1)
    B = grip_xy.shape[0]
    if B == 0:
        return np.zeros((0, 3, size, size), dtype=np.float32)

    if shape_ids is None:
        shape_ids = {"cube": 0, "sphere": 1, "cylinder": 2}[spec.shape] * np.ones(B, dtype=np.int64)
    if object_rgb is None:
        object_rgb = np.tile(spec.rgb[None, :], (B, 1))
    if object_size is None:
        object_size = np.full(B, spec.size, dtype=np.float32)
    object_rgb = np.asarray(object_rgb, dtype=np.float32).reshape(B, 3)
    object_size = np.asarray(object_size, dtype=np.float32).reshape(B)

    xs, ys = _grid(size, ss)
    tex = _table_texture(size * ss)
    base = TABLE_RGB[None, :, None, None] + tex[None, :, :, :]  # (1, 3, S*ss, S*ss)
    base = np.broadcast_to(base, (B, 3, size * ss, size * ss)).astype(np.float32)
    img = base.copy()

    X = xs[None, :, :]
    Y = ys[None, :, :]

    # -- object ------------------------------------------------------------------------
    dx = X - obj_xy[:, 0, None, None]
    dy = Y - obj_xy[:, 1, None, None]
    r = np.maximum(object_size[:, None, None], 1e-3)
    in_circle = (dx * dx + dy * dy) < (r * r)
    in_square = (np.abs(dx) < r) & (np.abs(dy) < r)
    in_squircle = (np.abs(dx / r) ** 4 + np.abs(dy / r) ** 4) < 1.0
    shape_mask = np.where(
        (shape_ids == 0)[:, None, None],
        in_square,
        np.where((shape_ids == 1)[:, None, None], in_circle, in_squircle),
    )
    # simple top-left lighting so the shape reads as a solid object
    shade = 0.72 + 0.28 * (1.0 - np.clip(dy / r, -1.0, 1.0))
    obj_rgb = np.clip(object_rgb[:, :, None, None] * shade[:, None, :, :], 0.0, 1.0)
    img = np.where(shape_mask[:, None, :, :], obj_rgb, img)

    # -- goal bin ring ------------------------------------------------------------------
    gdx = X - goal_xy[:, 0, None, None]
    gdy = Y - goal_xy[:, 1, None, None]
    gd = np.sqrt(gdx * gdx + gdy * gdy)
    ring = (gd < 0.105) & (gd > 0.085)
    img = np.where(ring[:, None, :, :], GOAL_RGB[None, :, None, None], img)
    cross = ((np.abs(gdx) < 0.006) & (np.abs(gdy) < 0.05)) | (
        (np.abs(gdy) < 0.006) & (np.abs(gdx) < 0.05)
    )
    img = np.where(cross[:, None, :, :], GOAL_RGB[None, :, None, None] * 0.88, img)

    # -- gripper: hollow ring when open, filled disc when closed -------------------------
    gdx = X - grip_xy[:, 0, None, None]
    gdy = Y - grip_xy[:, 1, None, None]
    gdist = np.sqrt(gdx * gdx + gdy * gdy)
    outer = gdist < 0.050
    inner = gdist < 0.027
    gripper_mask = np.where(gripped[:, None, None], outer, outer & ~inner)
    img = np.where(gripper_mask[:, None, :, :], GRIPPER_RGB[None, :, None, None], img)
    prong = (np.abs(gdx) < 0.007) & (np.abs(gdy) < 0.062) & (np.abs(gdy) > 0.030)
    img = np.where(prong[:, None, :, :], GRIPPER_RGB[None, :, None, None], img)

    # -- downsample (box filter = anti-aliasing) ------------------------------------------
    if ss > 1:
        img = img.reshape(B, 3, size, ss, size, ss).mean(axis=(3, 5))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def render_state(state, spec: TaskSpec, size: int = 64, **kwargs) -> np.ndarray:
    """Convenience wrapper around :func:`render_scene` for a ``SimState``."""
    return render_scene(
        state.grip,
        state.obj,
        state.goal,
        state.gripped,
        spec,
        size=size,
        shape_ids=getattr(state, "shape_ids", None),
        object_rgb=getattr(state, "rgb", None),
        object_size=getattr(state, "size", None),
        **kwargs,
    )
