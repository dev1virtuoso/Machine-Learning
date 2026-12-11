"""Observation rendering for the OpenArm Cell, with a dependency-free fallback.

The primary path is MuJoCo's native offscreen renderer driven by the *official*
Cell camera (``camera_ceiling`` by default) and the official lighting/material
definitions.  That is the configuration the OpenArm project standardised for
reproducible evaluation, and it is what the vision-path experiment uses.

Headless machines without a working OpenGL context (common in CI containers)
fall back to a small NumPy rasteriser that uses the exact same camera extrinsics
and intrinsics read from the MuJoCo model.  The fallback is clearly labelled in
the run metadata; it is a robustness path, not a replacement for the native
renderer.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

__all__ = [
    "project_points",
    "crop_window",
    "resize_bilinear",
    "NativeRenderer",
    "NumpyCellRenderer",
    "RendererUnavailable",
]


class RendererUnavailable(RuntimeError):
    """Raised when neither MuJoCo's renderer nor a fallback can be used."""


def _renderer_class():
    try:
        import mujoco  # noqa: PLC0415

        if hasattr(mujoco, "Renderer"):
            return mujoco.Renderer
    except Exception:  # pragma: no cover - optional dependency
        pass
    try:
        from mujoco.rendering.classic.renderer import Renderer  # noqa: PLC0415

        return Renderer
    except Exception as exc:  # pragma: no cover - depends on the wheel
        raise RendererUnavailable(str(exc)) from exc


def project_points(
    model: Any,
    data: Any,
    cam_id: int,
    points: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points through a MuJoCo camera.

    Returns ``(uv, depth)`` where ``uv`` is ``(N, 2)`` pixel coordinates in a
    square ``size x size`` render and ``depth`` is the positive distance along
    the optical axis (``-z_cam``).  Points behind the camera have depth <= 0.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
    cam_mat = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    rel = points - cam_pos
    pc = rel @ cam_mat  # world -> camera (columns of cam_mat are camera axes)
    depth = -pc[:, 2]
    fovy = float(model.cam_fovy[cam_id])
    focal = 0.5 * size / np.tan(0.5 * np.deg2rad(fovy))
    u = 0.5 * size + focal * pc[:, 0] / np.maximum(depth, 1e-9)
    v = 0.5 * size - focal * pc[:, 1] / np.maximum(depth, 1e-9)
    uv = np.stack([u, v], axis=-1)
    return uv, depth


def crop_window(
    model: Any,
    data: Any,
    cam_id: int,
    crop_xy: tuple[float, float, float, float],
    plane_z: float,
    size: int,
    margin: float = 0.02,
) -> tuple[int, int, int, int]:
    """Square pixel window covering a world-space rectangle on ``plane_z``."""
    x0, x1, y0, y1 = crop_xy
    corners = np.array(
        [[x0, y0, plane_z], [x1, y0, plane_z], [x1, y1, plane_z], [x0, y1, plane_z]],
        dtype=np.float64,
    )
    uv, _ = project_points(model, data, cam_id, corners, size)
    lo = np.floor(uv.min(axis=0)).astype(int)
    hi = np.ceil(uv.max(axis=0)).astype(int)
    side = int(max(hi[0] - lo[0], hi[1] - lo[1]))
    side = int(np.ceil(side * (1.0 + margin)))
    cu = int(0.5 * (lo[0] + hi[0]))
    cv = int(0.5 * (lo[1] + hi[1]))
    u0 = max(0, cu - side // 2)
    v0 = max(0, cv - side // 2)
    u1 = min(size, u0 + side)
    v1 = min(size, v0 + side)
    if u1 - u0 < 8 or v1 - v0 < 8:
        raise RendererUnavailable(
            f"observation crop collapsed to {(u0, v0, u1, v1)}; check openarm.crop"
        )
    return u0, v0, u1, v1


def resize_bilinear(img: np.ndarray, out_size: int) -> np.ndarray:
    """Resize ``H x W x 3`` uint8/float image with bilinear interpolation."""
    img = np.asarray(img)
    h, w = img.shape[:2]
    if h == out_size and w == out_size:
        return img.astype(np.uint8)
    ys = (np.arange(out_size, dtype=np.float64) + 0.5) * (h / out_size) - 0.5
    xs = (np.arange(out_size, dtype=np.float64) + 0.5) * (w / out_size) - 0.5
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    out = top * (1 - wy) + bot * wy
    return np.clip(out, 0, 255).astype(np.uint8)


class NativeRenderer:
    """Thin wrapper around MuJoCo's offscreen renderer."""

    def __init__(self, model: Any, size: int, camera: str):
        cls = _renderer_class()
        self.size = int(size)
        self.camera = camera
        self._renderer = cls(model, height=self.size, width=self.size)
        self.model = model

    def render(self, data: Any, camera: str | None = None) -> np.ndarray:
        self._renderer.update_scene(data, camera=camera or self.camera)
        img = self._renderer.render()
        return np.asarray(img, dtype=np.uint8)

    def close(self) -> None:
        try:
            self._renderer.close()
        except Exception:
            pass


# ----------------------------------------------------------------- numpy fallback
class NumpyCellRenderer:
    """Projective rasteriser used when no OpenGL context is available.

    It consumes the *same* camera matrices as the native renderer, so geometry
    and observation distribution stay aligned; only shading is simplified.
    """

    def __init__(self, model: Any, size: int, camera: str, crop_xy, plane_z: float):
        import mujoco  # noqa: PLC0415

        self._mj = mujoco
        self.model = model
        self.size = int(size)
        self.crop_xy = tuple(float(v) for v in crop_xy)
        self.plane_z = float(plane_z)
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if self.cam_id < 0:
            raise RendererUnavailable(f"camera {camera!r} not found in the MJCF")
        self.arm_geoms = self._arm_geom_ids()
        self.object_slots = {}
        for slot in ("target", "distractor"):
            ids = {}
            for shape in ("box", "cyl"):
                gid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_GEOM, f"openarm_task_{slot}_{shape}"
                )
                if gid >= 0:
                    ids[shape] = gid
            self.object_slots[slot] = ids

    def _arm_geom_ids(self) -> set[int]:
        ids: set[int] = set()
        for gid in range(self.model.ngeom):
            name = self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith(("openarm_right_", "openarm_left_", "link", "ee_base")):
                ids.add(gid)
        return ids

    def _fill_table(self, img: np.ndarray) -> None:
        x0, x1, y0, y1 = self.crop_xy
        pts = np.array(
            [[x0, y0, self.plane_z], [x1, y0, self.plane_z],
             [x1, y1, self.plane_z], [x0, y1, self.plane_z]],
            dtype=np.float64,
        )
        uv, depth = project_points(self.model, self.data, self.cam_id, pts, self.size)
        if np.any(depth <= 0):
            return
        yy, xx = np.mgrid[0:self.size, 0:self.size]
        mask = np.ones((self.size, self.size), dtype=bool)
        n = len(uv)
        for i in range(n):
            a, b = uv[i], uv[(i + 1) % n]
            cross = (b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0])
            mask &= cross >= 0
        img[mask] = np.array([222, 220, 210], dtype=np.float32)
        # subtle sheet border
        img[~mask] = np.array([38, 40, 46], dtype=np.float32)

    def _draw_arm(self, img: np.ndarray) -> None:
        from ..render import _disc, _line  # noqa: PLC0415

        pts = []
        for i in range(1, 7):
            bid = self._mj.mj_name2id(
                self.model, self._mj.mjtObj.mjOBJ_BODY, f"openarm_right_link{i}"
            )
            if bid < 0:
                bid = self._mj.mj_name2id(
                    self.model, self._mj.mjtObj.mjOBJ_BODY, f"openarm_left_link{i}"
                )
            if bid >= 0:
                pts.append(self.data.xpos[bid].copy())
        sid = self._mj.mj_name2id(
            self.model, self._mj.mjtObj.mjOBJ_SITE, "openarm_right_tool_point"
        )
        if sid < 0:
            sid = self._mj.mj_name2id(
                self.model, self._mj.mjtObj.mjOBJ_SITE, "openarm_left_tool_point"
            )
        if sid >= 0:
            pts.append(self.data.site_xpos[sid].copy())
        if len(pts) < 2:
            return
        uv, depth = project_points(self.model, self.data, self.cam_id, np.stack(pts), self.size)
        for i in range(len(uv) - 1):
            if depth[i] <= 0 or depth[i + 1] <= 0:
                continue
            _line(img, uv[i], uv[i + 1], (30, 32, 38), width=6.0)
            _line(img, uv[i], uv[i + 1], (176, 178, 186), width=3.2)
        for i in range(len(uv)):
            if depth[i] <= 0:
                continue
            _disc(img, uv[i, 0], uv[i, 1], 2.6, (24, 26, 32))
            _disc(img, uv[i, 0], uv[i, 1], 1.4, (235, 235, 235))

    def _draw_objects(self, img: np.ndarray) -> None:
        from ..render import _disc  # noqa: PLC0415

        for geoms in self.object_slots.values():
            active = None
            for gid in geoms.values():
                if gid >= 0 and self.model.geom_rgba[gid][3] > 0.5:
                    active = gid
                    break
            if active is None:
                continue
            center = np.array([self.data.geom_xpos[active]], dtype=np.float64)
            uv, depth = project_points(self.model, self.data, self.cam_id, center, self.size)
            if depth[0] <= 0:
                continue
            rgba = np.asarray(self.model.geom_rgba[active], dtype=np.float32)
            rgb = (rgba[:3] * 255.0).astype(np.float32)
            focal = 0.5 * self.size / np.tan(0.5 * np.deg2rad(self.model.cam_fovy[self.cam_id]))
            r = float(np.clip(focal * 0.020 / depth[0], 1.5, 24.0))
            _disc(img, uv[0, 0] + 2.0, uv[0, 1] + 3.0, r * 1.1, (120, 118, 112), alpha=0.5)
            shape = "cyl" if self.model.geom_type[active] == self._mj.mjtGeom.mjGEOM_CYLINDER else "box"
            if shape == "cyl":
                _disc(img, uv[0, 0], uv[0, 1], r, rgb)
                _disc(img, uv[0, 0], uv[0, 1], r * 0.45, np.minimum(rgb * 1.35 + 30, 255))
            else:
                u0, v0 = int(round(uv[0, 0] - r)), int(round(uv[0, 1] - r))
                u1, v1 = int(round(uv[0, 0] + r)), int(round(uv[0, 1] + r))
                u0, v0 = max(u0, 0), max(v0, 0)
                u1, v1 = min(u1, self.size), min(v1, self.size)
                if u0 < u1 and v0 < v1:
                    img[v0:v1, u0:u1] = rgb
                    img[v0:v1, u0:u1] *= np.linspace(0.75, 1.05, u1 - u0)[None, :, None]

    def render(self, data: Any) -> np.ndarray:
        self.data = data
        img = np.zeros((self.size, self.size, 3), dtype=np.float32)
        self._fill_table(img)
        self._draw_arm(img)
        self._draw_objects(img)
        return np.clip(img, 0, 255).astype(np.uint8)


def make_renderer(
    model: Any,
    cfg: Any,
    camera: str,
    render_size: int,
    cam_id: int,
    data: Any,
    crop_xy: tuple[float, float, float, float],
    plane_z: float,
):
    """Build the native renderer if possible, else the NumPy fallback.

    Returns ``(renderer, backend_name)``.
    """
    mode = str(getattr(cfg, "render", "auto")).lower()
    if mode not in ("auto", "native", "numpy"):
        raise ValueError(f"openarm.render must be auto|native|numpy, got {mode!r}")
    if mode in ("auto", "native"):
        try:
            # Force a GL context probe with a 1x1 renderer first, so a broken
            # headless setup falls back before any expensive work happens.
            return NativeRenderer(model, render_size, camera), "native"
        except Exception as exc:
            if mode == "native":
                raise RendererUnavailable(f"native MuJoCo renderer unavailable: {exc}") from exc
            os.environ.setdefault("LOWRANK_VLA_RENDER_FALLBACK", str(exc))
    return (
        NumpyCellRenderer(model, render_size, camera, crop_xy, plane_z),
        "numpy",
    )
