"""Camera sources and observation preprocessing for deployment.

The policy was trained on observations rendered from the official OpenArm Cell
``camera_ceiling`` viewpoint.  On hardware, the same view must be reproduced by
a physical camera (mounted at the cell ceiling position) or calibrated to it.
This module supports the common capture paths and applies exactly the same
preprocessing as the simulator:

* RGB, ``H x W x 3`` uint8;
* a normalised crop ``(x0, y0, x1, y1)`` in ``[0, 1]`` image coordinates;
* bilinear resize to ``image_size``;
* ``(pixel / 255 - mean) / std`` and channels-first layout.

``deploy.camera_crop`` is the calibration knob: set it so that the physical
camera's crop contains the same table area as the simulator's crop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import torch

__all__ = [
    "CameraSource",
    "NullCamera",
    "ReplayCamera",
    "OpenCVCamera",
    "RealSenseCamera",
    "make_camera",
    "preprocess_frame",
]


class CameraSource(Protocol):
    def capture(self) -> np.ndarray: ...
    def close(self) -> None: ...


class NullCamera:
    """Returns a black frame; useful for dry-runs and interface testing."""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = int(width)
        self.height = int(height)

    def capture(self) -> np.ndarray:
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


class ReplayCamera:
    """Replays image files from a directory (``--camera replay``)."""

    def __init__(self, directory: str | Path):
        self.files = sorted(
            p for p in Path(directory).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
        )
        if not self.files:
            raise SystemExit(f"replay camera: no images found in {directory}")
        self.index = 0

    def capture(self) -> np.ndarray:
        import matplotlib.image as mpimg  # noqa: PLC0415

        img = mpimg.imread(str(self.files[self.index % len(self.files)]))
        self.index += 1
        if img.dtype != np.uint8:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        return img[:, :, :3].copy()

    def close(self) -> None:
        pass


class OpenCVCamera:
    """USB / MIPI camera through OpenCV."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        try:
            import cv2  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - hardware path
            raise SystemExit("OpenCV camera needs `pip install -e '.[deploy]'`") from exc
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(int(index))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera index {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, int(fps))

    def capture(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("camera read failed")
        return self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.cap.release()


class RealSenseCamera:
    """Intel RealSense colour stream (optional dependency)."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        try:
            import pyrealsense2 as rs  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - hardware path
            raise SystemExit("RealSense camera needs `pip install -e '.[realsense]'`") from exc
        self._rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, int(width), int(height), rs.format.rgb8, int(fps))
        self.pipeline.start(config)

    def capture(self) -> np.ndarray:
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("RealSense: no colour frame")
        return np.asanyarray(color.get_data())

    def close(self) -> None:
        self.pipeline.stop()


def make_camera(kind: str, cfg) -> CameraSource:
    kind = str(kind or "").lower()
    if kind in ("null", "none"):
        return NullCamera(cfg.camera_width, cfg.camera_height)
    if kind == "replay":
        return ReplayCamera(cfg.replay_dir or ".")
    if kind == "opencv":
        return OpenCVCamera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps)
    if kind == "realsense":
        return RealSenseCamera(cfg.camera_width, cfg.camera_height, cfg.camera_fps)
    raise SystemExit(f"unknown camera {kind!r}; expected opencv|realsense|replay|null")


def _resize_bilinear(img: np.ndarray, size: int) -> np.ndarray:
    from ..sim.openarm.render import resize_bilinear  # noqa: PLC0415

    return resize_bilinear(img, size)


def preprocess_frame(
    frame: np.ndarray,
    image_size: int,
    mean: float = 0.5,
    std: float = 0.5,
    crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> torch.Tensor:
    """RGB uint8 frame -> normalised ``1 x 3 x S x S`` tensor."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    if frame.shape[2] > 3:
        frame = frame[:, :, :3]
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = crop
    u0, u1 = int(round(x0 * w)), int(round(x1 * w))
    v0, v1 = int(round(y0 * h)), int(round(y1 * h))
    u0, u1 = max(0, min(u0, w - 2)), max(1, min(u1, w))
    v0, v1 = max(0, min(v0, h - 2)), max(1, min(v1, h))
    frame = frame[v0:v1, u0:u1]
    resized = _resize_bilinear(frame, int(image_size))
    x = resized.astype(np.float32) / 255.0
    x = (x - float(mean)) / float(std)
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).contiguous()
