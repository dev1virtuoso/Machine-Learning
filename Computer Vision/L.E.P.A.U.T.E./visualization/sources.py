"""Live input sources: procedural feed, camera, or a video file.

The video path is only ever an *input*.  The demo never encodes or saves a
video; snapshots are single PNG stills.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from .scene import ProceduralGallery


class SourceError(RuntimeError):
    """Raised when an input cannot be opened (with an actionable message)."""


@dataclass
class SourceFrame:
    image: np.ndarray
    seq: int
    ended: bool = False
    restarted: bool = False


def _fit_4x3(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre-crop to 4:3, then resize to the tracker resolution."""
    if frame is None or frame.size == 0:
        raise SourceError("Input produced an empty frame")
    h, w = frame.shape[:2]
    target_aspect = width / float(height)
    aspect = w / float(h)
    if aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        x0 = (w - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    elif aspect < target_aspect:
        new_h = int(round(w / target_aspect))
        y0 = (h - new_h) // 2
        frame = frame[y0:y0 + new_h, :]
    if frame.shape[1] != width or frame.shape[0] != height:
        interp = cv2.INTER_AREA if frame.shape[1] > width else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (width, height), interpolation=interp)
    return np.ascontiguousarray(frame, dtype=np.uint8)


class ProceduralSource:
    """A fully live, camera-free gallery feed (see ``ProceduralGallery``)."""

    label = "PROCEDURAL FEED"

    def __init__(self, width: int = 360, height: int = 270) -> None:
        self.width = int(width)
        self.height = int(height)
        self.gallery = ProceduralGallery(self.width, self.height)
        self._seq = 0
        self._last_cycle: Optional[int] = None
        self._started_t: Optional[float] = None

    def read(self, timestamp: float) -> SourceFrame:
        """Return the frame for elapsed time ``timestamp`` (seconds)."""
        cycle = int(max(timestamp, 0.0) // self.gallery.period)
        t = max(timestamp, 0.0) % self.gallery.period
        restarted = self._last_cycle is not None and cycle != self._last_cycle
        self._last_cycle = cycle
        self._seq += 1
        return SourceFrame(self.gallery.frame_at(t), self._seq, ended=False, restarted=restarted)

    def restart(self) -> None:
        self._last_cycle = None

    def close(self) -> None:
        pass


class CaptureSource:
    """Background-captured webcam or video file, always downsampled to 4:3."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        video_path: Optional[Union[str, Path]] = None,
        loop: bool = True,
        width: int = 360,
        height: int = 270,
    ) -> None:
        self.camera_index = int(camera_index)
        self.video_path = Path(video_path) if video_path is not None else None
        self.loop = bool(loop)
        self.width = int(width)
        self.height = int(height)
        self.is_camera = self.video_path is None
        backend = cv2.CAP_ANY

        if self.is_camera:
            backend = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(self.camera_index, backend)
            self.label = f"CAMERA {self.camera_index}"
            if not self.cap.isOpened():
                self.cap.release()
                # Some backends reject AVFoundation while CAP_ANY works (or the
                # reverse); give the generic backend one chance before failing.
                self.cap = cv2.VideoCapture(self.camera_index)
                if not self.cap.isOpened():
                    self.cap.release()
                    raise SourceError(
                        f"Could not open camera {self.camera_index}. Grant camera access to the "
                        "terminal/Python, check another app is not using it, or run the "
                        "zero-setup demo: python visualize.py"
                    )
            self.fps = 30.0
        else:
            if not self.video_path.is_file():
                raise SourceError(f"Video file not found: {self.video_path}")
            self.cap = cv2.VideoCapture(str(self.video_path))
            shown_name = self.video_path.name
            if len(shown_name) > 32:
                shown_name = shown_name[:14] + "..." + shown_name[-14:]
            self.label = f"VIDEO  {shown_name}"
            if not self.cap.isOpened():
                self.cap.release()
                raise SourceError(f"OpenCV could not decode this video: {self.video_path}")
            raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fps = min(60.0, max(5.0, raw_fps if raw_fps > 1.0 else 30.0))
        self._interval = 1.0 / self.fps
        self._lock = threading.Lock()
        self._latest: Optional[SourceFrame] = None
        self._seq = 0
        self._ended = False
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._backend = backend if self.is_camera else cv2.CAP_ANY
        self._thread = threading.Thread(target=self._run, name="lepaute-capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_deadline = time.monotonic()
        consecutive_failures = 0
        wrapped = False
        while not self._stop.is_set():
            with self._lock:
                ended = self._ended
            if ended:
                # Non-looping file at EOF: stay alive so R can rewind it.
                if self._restart.wait(0.05):
                    self._restart.clear()
                    if self.is_camera:
                        self.cap.release()
                        self.cap = cv2.VideoCapture(self.camera_index, self._backend)
                        if not self.cap.isOpened():
                            self.cap.release()
                            self.cap = cv2.VideoCapture(self.camera_index)
                    else:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    consecutive_failures = 0
                    next_deadline = time.monotonic()
                    with self._lock:
                        self._ended = False
                continue

            now = time.monotonic()
            if not self.is_camera:
                delay = next_deadline - now
                if delay > 0:
                    self._stop.wait(min(delay, 0.1))
                    continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if self.is_camera:
                    if consecutive_failures > 25:
                        with self._lock:
                            self._ended = True
                    else:
                        time.sleep(0.05)
                    continue
                if self.loop and consecutive_failures <= 4:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    wrapped = True
                    next_deadline = time.monotonic()
                    continue
                with self._lock:
                    self._ended = True
                    if self._latest is not None:
                        self._latest = SourceFrame(self._latest.image, self._latest.seq, ended=True,
                                                   restarted=self._latest.restarted)
                continue

            consecutive_failures = 0
            try:
                fitted = _fit_4x3(frame, self.width, self.height)
            except SourceError:
                continue
            with self._lock:
                self._seq += 1
                self._latest = SourceFrame(fitted, self._seq, ended=False, restarted=wrapped)
            wrapped = False
            if not self.is_camera:
                now = time.monotonic()
                next_deadline += self._interval
                if next_deadline < now - self._interval:
                    next_deadline = now + self._interval

    def read(self, timestamp: float) -> Optional[SourceFrame]:
        del timestamp  # capture is paced by the source itself
        with self._lock:
            return self._latest

    def restart(self) -> None:
        if self.is_camera:
            with self._lock:
                self._ended = False
            self._restart.set()
            return
        with self._lock:
            self._ended = False
        self._restart.set()

    def close(self) -> None:
        self._stop.set()
        self._restart.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.2)
        self.cap.release()
