"""A tiny pure-NumPy rasteriser for the tabletop scenes.

The renderer is intentionally minimal (no OpenGL, no MuJoCo): a 64x64 RGB image
is enough for the reference VLA to localise coloured objects, and keeping the
renderer dependency-free makes the whole repository runnable on a CPU-only
laptop.  The view is top-down with a mild height parallax so that the arm's
posture is visible.

Objects are composited *after* the arm so the task target is never occluded;
this is a deliberate learnability choice (see ``docs/METHOD.md``).
"""

from __future__ import annotations

import numpy as np

from ..sim.embodiments import SerialArm

__all__ = ["Camera", "render_scene", "COLORS"]

#: Object palette used by the language instructions.
COLORS: dict[str, tuple[int, int, int]] = {
    "red": (206, 62, 54),
    "blue": (52, 84, 200),
}

_SHAPES = ("cube", "cylinder")


class Camera:
    """Orthographic top-down camera with a small height parallax."""

    def __init__(
        self,
        size: int = 64,
        x_range: tuple[float, float] = (0.18, 0.66),
        y_range: tuple[float, float] = (-0.24, 0.24),
        z_ref: float = 0.10,
        parallax_v: float = 26.0,
        parallax_u: float = 5.0,
    ) -> None:
        self.size = int(size)
        self.x_range = x_range
        self.y_range = y_range
        self.z_ref = float(z_ref)
        self.parallax_v = float(parallax_v)
        self.parallax_u = float(parallax_u)

    def project(self, p: np.ndarray) -> np.ndarray:
        """World ``(x, y, z)`` -> pixel ``(u, v)`` (float)."""
        p = np.asarray(p, dtype=np.float64)
        u = (p[..., 0] - self.x_range[0]) / (self.x_range[1] - self.x_range[0]) * self.size
        v = (self.y_range[1] - p[..., 1]) / (self.y_range[1] - self.y_range[0]) * self.size
        u = u + (p[..., 2] - self.z_ref) * self.parallax_u
        v = v - (p[..., 2] - self.z_ref) * self.parallax_v
        return np.stack([u, v], axis=-1)


def _disc(img: np.ndarray, cu: float, cv: float, radius: float, color, alpha: float = 1.0) -> None:
    h, w = img.shape[:2]
    r = max(radius, 0.5)
    u0, u1 = max(int(np.floor(cu - r)), 0), min(int(np.ceil(cu + r)) + 1, w)
    v0, v1 = max(int(np.floor(cv - r)), 0), min(int(np.ceil(cv + r)) + 1, h)
    if u0 >= u1 or v0 >= v1:
        return
    uu, vv = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
    d2 = (uu - cu) ** 2 + (vv - cv) ** 2
    mask = d2 <= r * r
    if not mask.any():
        return
    col = np.asarray(color, dtype=np.float32)
    if alpha >= 1.0:
        img[v0:v1, u0:u1][mask] = col
    else:
        patch = img[v0:v1, u0:u1]
        patch[mask] = (1.0 - alpha) * patch[mask] + alpha * col


def _line(img: np.ndarray, p0: np.ndarray, p1: np.ndarray, color, width: float = 2.0) -> None:
    """Vectorised thick-line rasterisation (distance to segment in a bbox)."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    h, w = img.shape[:2]
    r = max(width * 0.5, 0.5)
    u0 = max(int(np.floor(min(p0[0], p1[0]) - r)) - 1, 0)
    u1 = min(int(np.ceil(max(p0[0], p1[0]) + r)) + 2, w)
    v0 = max(int(np.floor(min(p0[1], p1[1]) - r)) - 1, 0)
    v1 = min(int(np.ceil(max(p0[1], p1[1]) + r)) + 2, h)
    if u0 >= u1 or v0 >= v1:
        return
    d = p1 - p0
    L2 = float(d @ d)
    if L2 < 1e-9:
        _disc(img, p0[0], p0[1], r, color)
        return
    uu, vv = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
    t = np.clip(((uu - p0[0]) * d[0] + (vv - p0[1]) * d[1]) / L2, 0.0, 1.0)
    du = uu - (p0[0] + t * d[0])
    dv = vv - (p0[1] + t * d[1])
    mask = du * du + dv * dv <= r * r
    img[v0:v1, u0:u1][mask] = np.asarray(color, dtype=np.float32)


def _height_shade(z: float, z_lo: float = 0.02, z_hi: float = 0.55) -> tuple[int, int, int]:
    a = float(np.clip((z - z_lo) / (z_hi - z_lo), 0.0, 1.0))
    # dark slate (low) -> warm light grey (high)
    lo = np.array([58, 62, 74], dtype=np.float32)
    hi = np.array([168, 170, 178], dtype=np.float32)
    return tuple(np.round(lo * (1.0 - a) + hi * a).astype(int).tolist())


def _background(cam: Camera, rng: np.random.Generator) -> np.ndarray:
    s = cam.size
    gx = np.linspace(-1.0, 1.0, s, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, s, dtype=np.float32)[:, None]
    base = 232.0 + 7.0 * gx - 5.0 * gy
    img = np.stack([base + 2.0, base + 1.0, base - 2.0], axis=-1)
    img += rng.normal(0.0, 2.2, size=(s, s, 1)).astype(np.float32)
    return np.clip(img, 0.0, 255.0)


def _draw_object(
    img: np.ndarray,
    cam: Camera,
    xy: np.ndarray,
    color: str,
    shape: str,
    z: float = 0.10,
) -> None:
    rgb = COLORS[color]
    uv = cam.project(np.array([xy[0], xy[1], z]))
    cu, cv = float(uv[0]), float(uv[1])
    # soft contact shadow, offset down-right
    _disc(img, cu + 2.0, cv + 3.0, 5.0, (150, 148, 144), alpha=0.35)
    if shape == "cube":
        side = 9
        u0, v0 = int(round(cu - side / 2)), int(round(cv - side / 2))
        h, w = img.shape[:2]
        u0c, v0c = max(u0, 0), max(v0, 0)
        u1c, v1c = min(u0 + side, w), min(v0 + side, h)
        if u0c < u1c and v0c < v1c:
            img[v0c:v1c, u0c:u1c] = np.array(rgb, dtype=np.float32)
            dark = np.array(rgb, dtype=np.float32) * 0.55
            img[v0c : v0c + 1, u0c:u1c] = dark
            img[v0c:v1c, u0c : u0c + 1] = dark
            img[v1c - 1 : v1c, u0c:u1c] = dark
            img[v0c:v1c, u1c - 1 : u1c] = dark
            # specular highlight
            bright = np.minimum(np.array(rgb, dtype=np.float32) * 1.35 + 25, 255)
            img[v0c + 1 : v0c + 3, u0c + 1 : u0c + 3] = bright
    else:  # cylinder
        _disc(img, cu, cv, 5.0, rgb)
        _disc(img, cu, cv, 2.2, np.minimum(np.array(rgb, dtype=np.float32) * 1.35 + 30, 255))
        _disc(img, cu, cv, 5.0, np.array(rgb, dtype=np.float32) * 0.4, alpha=0.0)  # no-op, keeps shapes symmetric


def render_scene(
    arm: SerialArm,
    q: np.ndarray,
    target_xy: np.ndarray,
    target_color: str,
    target_shape: str,
    distractor_xy: np.ndarray,
    distractor_color: str,
    distractor_shape: str,
    cam: Camera | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render one 64x64x3 uint8 observation."""
    cam = cam or Camera()
    rng = rng or np.random.default_rng(0)
    img = _background(cam, rng)

    # --- arm ---------------------------------------------------------------
    pts = arm.joint_positions(np.asarray(q, dtype=np.float64))
    uv = cam.project(pts)
    for i in range(len(pts) - 1):
        z = 0.5 * (pts[i, 2] + pts[i + 1, 2])
        col = _height_shade(z)
        _line(img, uv[i], uv[i + 1], (30, 32, 38), width=4.0)
        _line(img, uv[i], uv[i + 1], col, width=2.4)
    for i in range(len(pts) - 1):
        _disc(img, uv[i][0], uv[i][1], 2.0, (24, 26, 32))
        _disc(img, uv[i][0], uv[i][1], 1.1, (210, 212, 218))
    # end-effector marker
    _disc(img, uv[-1][0], uv[-1][1], 3.0, (20, 20, 24))
    _disc(img, uv[-1][0], uv[-1][1], 1.6, (250, 250, 250))

    # --- objects on top so the target is never hidden ----------------------
    _draw_object(img, cam, distractor_xy, distractor_color, distractor_shape)
    _draw_object(img, cam, target_xy, target_color, target_shape)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)
