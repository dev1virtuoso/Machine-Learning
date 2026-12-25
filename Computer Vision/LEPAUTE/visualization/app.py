"""OpenCV HighGUI front-end and headless harness for the live visualisation.

The GUI deliberately decouples tracking from drawing:

* a worker thread continuously consumes live frames, runs L.E.P.A.U.T.E. and
  updates the geometry snapshot;
* the main thread only renders and presents the newest snapshot, handles keys
  and mouse drags.

That overlap matters: the tracker and HighGUI take turns using the GIL, but the
resulting live update rate is roughly twice what a single synchronous
process-render-present loop achieves.  No Tk/macOS main-loop dependency is
needed for the window.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .reconstruction import LiveGeometry, Snapshot
from .renderer import DESIGN_H, DESIGN_W, DashboardRenderer
from .sources import CaptureSource, ProceduralSource, SourceError

BG = "#080c12"
FRAME_WIDTH, FRAME_HEIGHT = 360, 270
WINDOW_NAME = "L.E.P.A.U.T.E. / Live Geometry"


def build_source(args, *, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
    if args.source == "demo":
        return ProceduralSource(width, height)
    if args.source == "camera":
        return CaptureSource(camera_index=args.camera, loop=False, width=width, height=height)
    if args.source == "video":
        if not args.video:
            raise SourceError("--source video requires --video PATH")
        return CaptureSource(video_path=args.video, loop=args.loop, width=width, height=height)
    raise SourceError(f"Unknown source: {args.source}")


def build_geometry(args, *, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT) -> LiveGeometry:
    return LiveGeometry(
        width=width,
        height=height,
        fx=args.fx,
        scale_prior=args.scale_prior,
        device=args.device,
    )


def print_summary(summary: dict) -> None:
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def run_headless(args) -> int:
    """Run the complete live pipeline without a window and print metrics."""
    from geometry import has_c_optimization

    source = build_source(args)
    live = build_geometry(args)
    renderer = DashboardRenderer(
        scale_prior=args.scale_prior,
        native_c=has_c_optimization(),
        resolution=(FRAME_WIDTH, FRAME_HEIGHT),
    )
    renderer.auto_orbit = bool(args.auto_orbit)

    target_fps = float(args.fps)
    total = max(2, int(round(float(args.headless) * target_fps)))
    src_started = time.monotonic()
    wall_started = time.monotonic()
    snap: Optional[Snapshot] = None
    last_image = None
    tracker_ms = []
    render_ms = []
    last_seq = -1
    frames_processed = 0

    try:
        for i in range(total):
            if args.source == "demo":
                t = i / target_fps
            else:
                t = time.monotonic() - src_started
                # Let the capture thread deliver a fresh frame.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    sf = source.read(t)
                    if sf is not None and (sf.seq != last_seq or sf.ended):
                        break
                    time.sleep(0.005)
            sf = source.read(t)
            if sf is None:
                if args.source != "demo":
                    time.sleep(1.0 / target_fps)
                    continue
                raise SourceError("Procedural source returned no frame")
            if sf.restarted:
                live.reset()
                renderer.reset_view()
            if sf.ended:
                if snap is not None:
                    last_image = renderer.render(
                        snap, ended=True, source_label=source.label,
                        now=time.monotonic(),
                    )
                break
            if sf.seq == last_seq:
                time.sleep(1.0 / target_fps)
                continue
            last_seq = sf.seq

            sim_time = i / target_fps if args.source == "demo" else time.monotonic()
            t0 = time.perf_counter()
            snap = live.update(sf.image, sim_time)
            tracker_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            last_image = renderer.render(
                snap, source_label=source.label, now=sim_time,
            )
            render_ms.append((time.perf_counter() - t0) * 1000.0)
            frames_processed += 1

        preview_path = None
        if args.preview and last_image is not None:
            preview_path = Path(args.preview)
            if preview_path.parent:
                preview_path.parent.mkdir(parents=True, exist_ok=True)
            last_image.save(preview_path)

        if snap is None:
            print("Headless run produced no usable frames.", file=sys.stderr)
            return 1
        summary = {
            "source": args.source,
            "tracker_backend": "native C-LM" if has_c_optimization() else "PyTorch fallback",
            "requested_seconds": float(args.headless),
            "simulated_frames": frames_processed,
            "unique_source_frames": last_seq,
            "accepted_pose_updates": snap.accepted_frames,
            "last_tracking_score": round(float(snap.score), 4),
            "last_inliers": snap.inliers,
            "last_total_matches": snap.total_matches,
            "landmarks": len(snap.landmarks),
            "median_depth_m": round(float(snap.median_depth), 3),
            "path_length_m": round(float(snap.path_length), 3),
            "camera_translation_m": [round(float(v), 3) for v in snap.camera_pose[:3, 3]],
            "mean_tracker_ms": round(float(np.mean(tracker_ms)), 2) if tracker_ms else None,
            "mean_render_ms": round(float(np.mean(render_ms)), 2) if render_ms else None,
            "wall_seconds": round(time.monotonic() - wall_started, 2),
            "preview": str(preview_path) if preview_path else None,
        }
        print_summary(summary)
        # A useful demo must actually reconstruct and move, not just draw a UI.
        ok = bool(snap.accepted_frames > 0 and snap.inliers > 0 and len(snap.landmarks) > 0)
        return 0 if ok else 1
    finally:
        source.close()


def _available_screen() -> Tuple[int, int]:
    """Best-effort desktop size, used only to choose a window that fits."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        size = int(root.winfo_screenwidth()), int(root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 1920, 1080


class LiveWindow:
    """Threaded live tracker + a single OpenCV HighGUI window."""

    def __init__(self, args) -> None:
        from geometry import has_c_optimization

        self.args = args
        self.source = build_source(args)
        self.live = build_geometry(args)
        self.renderer = DashboardRenderer(
            scale_prior=args.scale_prior,
            native_c=has_c_optimization(),
            resolution=(FRAME_WIDTH, FRAME_HEIGHT),
        )
        self.renderer.auto_orbit = bool(args.auto_orbit)
        self.snapshot_dir = Path(args.snapshot_dir) if getattr(args, "snapshot_dir", None) else Path("snapshots")

        screen_w, screen_h = _available_screen()
        self.display_scale = min(1.0, (screen_w - 120) / DESIGN_W, (screen_h - 170) / DESIGN_H)
        self.display_scale = max(0.68, self.display_scale)
        self.display_w = int(round(DESIGN_W * self.display_scale))
        self.display_h = int(round(DESIGN_H * self.display_scale))
        wx = max(0, (screen_w - self.display_w) // 2)
        wy = max(0, (screen_h - self.display_h) // 2)
        self.desired_window_origin = (wx, wy)

        # Shared state is only ever swapped atomically.
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._commands: "queue.Queue[str]" = queue.Queue()
        self._snap: Optional[Snapshot] = None
        self._ended = False
        self._session_epoch = 0
        self._worker_error: Optional[BaseException] = None
        self._source_started = time.monotonic()
        self._last_seq = -1
        self.paused = False
        self.last_image = None
        self.last_snapshot: Optional[Snapshot] = None
        self.toast: Optional[str] = None
        self.toast_until = 0.0
        self._drag_active = False
        self._drag_last: Optional[Tuple[float, float]] = None
        self._window_ready = False
        self._worker = threading.Thread(target=self._worker_loop, name="lepaute-tracker", daemon=True)

    # ------------------------------------------------------------------- worker
    def _worker_loop(self) -> None:
        period = 1.0 / max(1, int(self.args.fps))
        next_allowed = time.monotonic()
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                # Commands (reset) are honoured even while paused or ended.
                drain = True
                while drain:
                    try:
                        command = self._commands.get_nowait()
                    except queue.Empty:
                        drain = False
                        continue
                    if command == "reset":
                        self.live.reset()
                        self.source.restart()
                        self._source_started = time.monotonic()
                        self._last_seq = -1
                        with self._lock:
                            self._ended = False
                            self._session_epoch += 1
                        next_allowed = time.monotonic()

                if self.paused:
                    time.sleep(0.008)
                    continue
                if now < next_allowed:
                    self._stop.wait(min(next_allowed - now, 0.02))
                    continue

                sf = self.source.read(time.monotonic() - self._source_started)
                if sf is None:
                    time.sleep(0.003)
                    continue
                if sf.ended:
                    with self._lock:
                        self._ended = True
                    time.sleep(0.02)
                    continue
                if sf.seq == self._last_seq:
                    time.sleep(0.002)
                    continue
                self._last_seq = sf.seq
                with self._lock:
                    self._ended = False
                if sf.restarted:
                    self.live.reset()
                    with self._lock:
                        self._session_epoch += 1
                snap = self.live.update(sf.image, time.monotonic())
                with self._lock:
                    self._snap = snap
                next_allowed = max(next_allowed + period, now + 0.002)
        except BaseException as exc:  # surfaced on the UI thread
            self._worker_error = exc

    # --------------------------------------------------------------- window/run
    def run(self, *, max_seconds: float = 0.0) -> None:
        self.run_started = time.monotonic()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW_NAME, *self.desired_window_origin)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        self._worker.start()
        period = 1.0 / max(1, int(self.args.fps))
        next_present = time.monotonic()
        last_epoch = -1
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if max_seconds > 0 and now - self.run_started >= max_seconds:
                    break
                with self._lock:
                    snap = self._snap
                    ended = self._ended
                    epoch = self._session_epoch
                    error = self._worker_error
                if error is not None:
                    raise RuntimeError(f"Tracker worker failed: {error}") from error
                if epoch != last_epoch:
                    self.renderer.reset_view()
                    last_epoch = epoch
                if snap is not None and now >= next_present:
                    image = self.renderer.render(
                        snap,
                        paused=self.paused,
                        ended=ended,
                        source_label=self.source.label,
                        toast=self.toast if self.toast and now < self.toast_until else None,
                        now=now,
                    )
                    self.last_image = image
                    self.last_snapshot = snap
                    self._present(image)
                    next_present = max(next_present + period, now + 0.002)
                    if self.toast and now >= self.toast_until:
                        self.toast = None

                key = cv2.pollKey()
                if key != -1:
                    self._on_key(key)

                try:
                    visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    break
                if visible < 1:
                    break

                wait = next_present - time.monotonic()
                if wait > 0.003:
                    time.sleep(min(wait, 0.02))
                elif snap is None:
                    time.sleep(0.003)
        finally:
            self.close()
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except cv2.error:
                pass

    def _present(self, image) -> None:
        arr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if (self.display_w, self.display_h) != (arr.shape[1], arr.shape[0]):
            arr = cv2.resize(arr, (self.display_w, self.display_h), interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW_NAME, arr)
        self._window_ready = True

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self._commands.put("reset")  # wake any waiting control path
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)
        try:
            self.source.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ controls
    def _on_key(self, key: int) -> None:
        key = int(key) & 0xFF
        ch = chr(key).lower() if 32 <= key < 127 else ""
        if key in (27, ord("q")):
            self.close()
        elif key == 32:
            self.paused = not self.paused
        elif ch == "r":
            self.toast = "SESSION RESET"
            self.toast_until = time.monotonic() + 2.4
            self._commands.put("reset")
        elif ch == "o":
            self.renderer.auto_orbit = not self.renderer.auto_orbit
            self.toast = "AUTO-ORBIT " + ("ON" if self.renderer.auto_orbit else "OFF")
            self.toast_until = time.monotonic() + 2.4
        elif ch == "s":
            self._save_png()
        elif key in (ord("+"), ord("="), 43):
            self.renderer.zoom = float(np.clip(self.renderer.zoom * 1.12, 0.55, 2.6))
        elif key in (ord("-"), ord("_"), 45):
            self.renderer.zoom = float(np.clip(self.renderer.zoom / 1.12, 0.55, 2.6))

    def _save_png(self) -> None:
        if self.last_image is None:
            return
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = self.snapshot_dir / f"lepaute_geometry_{stamp}.png"
            suffix = 2
            while path.exists():
                path = self.snapshot_dir / f"lepaute_geometry_{stamp}_{suffix}.png"
                suffix += 1
            self.last_image.save(path)
            self.toast = f"PNG SAVED / {path}"
            self.toast_until = time.monotonic() + 2.8
            print(f"[visualize] Snapshot saved: {path}")
        except Exception as exc:
            self.toast = "PNG SAVE FAILED"
            self.toast_until = time.monotonic() + 2.4
            print(f"[visualize] Snapshot failed: {exc}", file=sys.stderr)

    @staticmethod
    def _in_3d_view(x: float, y: float) -> bool:
        return 866 <= x <= 1558 and 170 <= y <= 562

    def _mouse_to_design(self, x: float, y: float) -> Tuple[float, float]:
        return x / self.display_scale, y / self.display_scale

    def _on_mouse(self, event: int, x: int, y: int, flags: int, _param) -> None:
        dx, dy = self._mouse_to_design(float(x), float(y))
        if event == cv2.EVENT_LBUTTONDOWN:
            if self._in_3d_view(dx, dy):
                self._drag_active = True
                self._drag_last = (dx, dy)
        elif event == cv2.EVENT_MOUSEMOVE and self._drag_active and self._drag_last is not None:
            mx, my = dx - self._drag_last[0], dy - self._drag_last[1]
            self._drag_last = (dx, dy)
            if abs(mx) + abs(my) < 0.01:
                return
            if self.renderer.auto_orbit:
                self.renderer.auto_orbit = False
            self.renderer.yaw -= mx * 0.007
            self.renderer.pitch = float(np.clip(self.renderer.pitch + my * 0.005, -0.12, 1.12))
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag_active = False
            self._drag_last = None
        elif event == cv2.EVENT_MOUSEWHEEL:
            try:
                delta = cv2.getMouseWheelDelta(flags)
                steps = delta / 120.0
            except Exception:
                steps = 1.0 if flags > 0 else -1.0
            if steps:
                self.renderer.zoom = float(np.clip(self.renderer.zoom * (1.1 ** steps), 0.55, 2.6))


def run_gui(args) -> int:
    try:
        window = LiveWindow(args)
    except SourceError as exc:
        print(f"[visualize] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[visualize] Could not start the visualiser: {exc}", file=sys.stderr)
        raise
    try:
        window.run()
    except KeyboardInterrupt:
        window.close()
    except cv2.error as exc:
        print(
            "[visualize] Could not open a GUI window. This build of OpenCV may lack "
            f"HighGUI support ({exc}). Install opencv-python (not only opencv-python-headless) "
            "or use --headless SECONDS --preview snapshots/demo.png.",
            file=sys.stderr,
        )
        window.close()
        return 2
    except Exception:
        traceback.print_exc()
        window.close()
        return 1
    return 0
