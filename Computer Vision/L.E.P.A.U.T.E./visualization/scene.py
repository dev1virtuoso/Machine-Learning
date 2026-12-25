"""A procedural camera feed for zero-setup, fully live demos.

The scene is a small 3D gallery/projection environment rendered from a moving
virtual camera at the requested timestamp.  It is deliberately labelled as a
procedural feed in the UI.  It is *not* a recording: frames are generated on
the fly, and the tracker, matches and 3D points shown over it are computed live.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class _Plane:
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: float
    height: float
    texture: np.ndarray


def _make_texture(seed: int, width: int = 640, height: int = 480, label: str = "") -> np.ndarray:
    rng = np.random.default_rng(seed)
    c1 = rng.integers(24, 72, 3)
    c2 = rng.integers(92, 182, 3)
    gx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    gy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    tex = (c1[None, None, :] * (1.0 - gx) + c2[None, None, :] * gx).astype(np.uint8)
    tex = np.repeat(tex, height, axis=0)
    # A warm/cool diagonal wash adds depth variety without hurting features.
    wash = (np.sin((gx + gy) * 3.1 + seed) * 18.0).astype(np.int16)
    tex = np.clip(tex.astype(np.int16) + wash, 0, 255).astype(np.uint8)

    palette = [(245, 104, 78), (76, 214, 238), (247, 206, 92), (134, 230, 148),
               (255, 132, 198), (163, 151, 255), (238, 236, 220)]
    for _ in range(34):
        x = int(rng.integers(24, width - 24))
        y = int(rng.integers(24, height - 24))
        s = int(rng.integers(18, 86))
        col = palette[int(rng.integers(0, len(palette)))]
        op = int(rng.integers(0, 4))
        th = int(rng.integers(2, 6))
        if op == 0:
            cv2.circle(tex, (x, y), s, col, th, cv2.LINE_AA)
        elif op == 1:
            cv2.rectangle(tex, (x, y), (min(width - 3, x + s), min(height - 3, y + s // 2)), col, th, cv2.LINE_AA)
        elif op == 2:
            cv2.line(tex, (x - s, y), (x + s, y + s // 2), col, th, cv2.LINE_AA)
        else:
            pts = np.array([[x, y - s], [x + s, y + s], [x - s, y + s]], np.int32)
            cv2.polylines(tex, [pts], True, col, th, cv2.LINE_AA)

    # Many small, high-contrast blobs are exactly what ORB likes.
    for _ in range(720):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        r = int(rng.integers(1, 4))
        cv2.circle(tex, (x, y), r, tuple(int(v) for v in rng.integers(110, 255, 3)), -1)
    codes = ["A7", "K4", "9B", "R2", "X5", "08", "L3", "S9", "M6", "T1", "W8", "D5"]
    for _ in range(12):
        x = int(rng.integers(20, width - 170))
        y = int(rng.integers(42, height - 22))
        size = float(rng.uniform(0.72, 1.35))
        col = tuple(int(v) for v in rng.integers(175, 255, 3))
        cv2.putText(tex, codes[int(rng.integers(0, len(codes)))], (x, y),
                    cv2.FONT_HERSHEY_DUPLEX, size, col, 2, cv2.LINE_AA)
    if label:
        cv2.putText(tex, label, (30, height - 32), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    (248, 242, 226), 2, cv2.LINE_AA)
    return tex


class ProceduralGallery:
    """Render a textured 3D gallery from a smoothly moving virtual camera."""

    period = 24.0
    WIDTH = 360
    HEIGHT = 270

    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fx = 0.78 * self.width
        self.K = np.array(
            [[self.fx, 0.0, (self.width - 1) / 2.0],
             [0.0, self.fx, (self.height - 1) / 2.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._planes: List[_Plane] = [
            self._plane((-2.4, -1.8, 5.0), (1, 0, 0), (0, 1, 0), 4.8, 3.6,
                        _make_texture(1, label="L.E.P.A.U.T.E. / SE(3) LAB")),
            self._plane((-2.5, -1.6, 1.6), (0, 0, 1), (0, 1, 0), 3.4, 3.2,
                        _make_texture(2, label="RIGHT WALL")),
            self._plane((2.5, -1.6, 1.6), (0, 0, -1), (0, 1, 0), 3.4, 3.2,
                        _make_texture(3, label="LEFT WALL")),
            self._plane((-2.4, 1.45, 1.2), (1, 0, 0), (0, 0, 1), 4.8, 3.8,
                        _make_texture(4, label="FLOOR / SIM(3)")),
            self._plane((-0.8, -1.0, 3.2), (1, 0, 0), (0, 1, 0), 1.6, 2.0,
                        _make_texture(5, label="NEAR A")),
            self._plane((0.45, -0.7, 2.9), (1, 0, 0), (0, 1, 0), 1.4, 1.7,
                        _make_texture(6, label="NEAR B")),
        ]

    @staticmethod
    def _plane(origin, u, v, width: float, height: float, texture: np.ndarray) -> _Plane:
        return _Plane(np.asarray(origin, dtype=np.float64), np.asarray(u, dtype=np.float64),
                      np.asarray(v, dtype=np.float64), float(width), float(height), texture)

    def camera_pose(self, t: float) -> np.ndarray:
        """Ground-truth camera-to-world pose at time ``t`` seconds."""
        tt = float(t) % self.period
        x = 0.42 * math.sin(tt * 0.72)
        y = 0.10 * math.sin(tt * 0.90)
        z = 0.018 * tt + 0.15 * math.sin(tt * 0.50)
        yaw = math.radians(9.0 * math.sin(tt * 0.60))
        pitch = math.radians(2.0 * math.sin(tt * 0.80))
        roll = math.radians(1.0 * math.sin(tt * 0.35))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Ry @ Rx @ Rz
        T[:3, 3] = [x, y, z]
        return T

    def frame_at(self, t: float) -> np.ndarray:
        """Render a BGR frame for time ``t`` (seconds, wrapped by period)."""
        T_wc = self.camera_pose(t)
        T_cw = np.linalg.inv(T_wc)
        out = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        out[:] = (30, 34, 40)
        ordered = []
        for plane in self._planes:
            center = plane.origin + plane.u * plane.width / 2 + plane.v * plane.height / 2
            depth = float((T_cw @ np.r_[center, 1.0])[2])
            ordered.append((depth, plane))
        for _, plane in sorted(ordered, key=lambda item: -item[0]):
            w = plane.width
            h = plane.height
            corners = np.array([
                plane.origin,
                plane.origin + plane.u * w,
                plane.origin + plane.u * w + plane.v * h,
                plane.origin + plane.v * h,
            ], dtype=np.float64)
            cam = (T_cw[:3, :3] @ corners.T + T_cw[:3, 3:4]).T
            if np.any(cam[:, 2] <= 0.08):
                continue
            proj = (self.K @ cam.T).T
            proj = proj[:, :2] / proj[:, 2:3]
            src = np.float32([[0, 0], [plane.texture.shape[1], 0],
                              [plane.texture.shape[1], plane.texture.shape[0]],
                              [0, plane.texture.shape[0]]])
            H = cv2.getPerspectiveTransform(src, proj.astype(np.float32))
            layer = cv2.warpPerspective(plane.texture, H, (self.width, self.height),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            mask = cv2.warpPerspective(np.full(plane.texture.shape[:2], 255, np.uint8), H,
                                       (self.width, self.height), flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[mask > 0] = layer[mask > 0]
        return out
