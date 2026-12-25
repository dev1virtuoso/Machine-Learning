"""Acceptance tests for the L.E.P.A.U.T.E. live geometry visualiser.

Run from the repository root with:

    .venv/bin/python -m unittest tests.test_visualization -v
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "main"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2
import numpy as np
from PIL import Image

from visualization.app import LiveWindow, FRAME_HEIGHT, FRAME_WIDTH
from visualization.reconstruction import LiveGeometry as _LiveGeometry
from visualization.renderer import DESIGN_H, DESIGN_W, DashboardRenderer
from visualization.scene import ProceduralGallery
from visualization.sources import CaptureSource, ProceduralSource


class GeometryPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        logging.disable(logging.CRITICAL)
        cls.gallery = ProceduralGallery(FRAME_WIDTH, FRAME_HEIGHT)
        cls.live = _LiveGeometry(width=FRAME_WIDTH, height=FRAME_HEIGHT)
        cls.snap = None
        for i in range(41):
            cls.snap = cls.live.update(cls.gallery.frame_at(i / 30.0), i / 30.0)

    def test_demo_tracks_actual_camera_motion(self) -> None:
        snap = self.snap
        self.assertIsNotNone(snap)
        self.assertEqual(snap.status, "TRACKING")
        self.assertGreaterEqual(snap.accepted_frames, 38)
        # Known path at t≈1.33 s: x = 0.42 sin(0.72 t) ≈ +0.34 m.  A wrong
        # SE(3) composition sign would move the camera the opposite way.
        self.assertGreater(snap.camera_pose[0, 3], 0.15)
        self.assertGreater(snap.path_length, 0.2)
        self.assertLess(snap.camera_pose[0, 3], 0.65)

    def test_matches_are_real_orb_observations_and_geometric_inliers(self) -> None:
        snap = self.snap
        self.assertGreater(snap.total_matches, 20)
        self.assertLessEqual(snap.total_matches, 140)
        self.assertGreater(snap.inliers, 20)
        self.assertLessEqual(snap.inliers, snap.total_matches)
        seen_key = set()
        seen_current = set()
        for line in snap.lines:
            if not line.inlier:
                continue
            self.assertLess(line.error, 2.4)
            self.assertGreater(line.depth, 0.12)
            self.assertLess(line.depth, 25.0)
            self.assertTrue(math.isfinite(line.parallax))
            self.assertGreater(line.parallax, 0.08)
            seen_key.add((round(line.key[0], 1), round(line.key[1], 1)))
            seen_current.add((round(line.current[0], 1), round(line.current[1], 1)))
        self.assertGreaterEqual(len(seen_key), 20)
        self.assertGreaterEqual(len(seen_current), 20)

    def test_points_are_accumulated_world_frame_landmarks(self) -> None:
        snap = self.snap
        self.assertGreater(len(snap.landmarks), 30)
        self.assertGreater(snap.median_depth, 0.5)
        self.assertLess(snap.median_depth, 10.0)
        finite = np.isfinite([lm.xyz for lm in snap.landmarks])
        self.assertTrue(bool(finite.all()))
        # The gallery is metres in front of the initial camera (+Z), so the
        # cloud must lie mostly in front of the starting point rather than
        # collapsing onto the camera or being arbitrary screen coordinates.
        med_z = float(np.median([lm.xyz[2] for lm in snap.landmarks]))
        self.assertGreater(med_z, 0.5)
        self.assertLess(med_z, 8.0)

    def test_renderer_produces_full_dashboard_image(self) -> None:
        renderer = DashboardRenderer(scale_prior=2.0, native_c=True, resolution=(FRAME_WIDTH, FRAME_HEIGHT))
        renderer.auto_orbit = False
        image = renderer.render(self.snap, source_label="PROCEDURAL FEED", now=1.33)
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.size, (DESIGN_W, DESIGN_H))
        arr = np.asarray(image.convert("RGB"))
        self.assertGreater(len(np.unique(arr.reshape(-1, 3), axis=0)), 2000)
        # Bright cyan/green accents and the dark panels must both be present.
        self.assertGreater(int(np.sum((arr[:, :, 1] > 190) & (arr[:, :, 2] > 150))), 500)
        self.assertLess(float(arr.mean()), 100.0)
        self.assertGreater(renderer.last_render_ms, 0.0)

    def test_procedural_source_is_deterministic_and_loops(self) -> None:
        source = ProceduralSource(FRAME_WIDTH, FRAME_HEIGHT)
        a = source.read(0.0)
        b = source.read(1.0)
        self.assertFalse(a.restarted)
        self.assertFalse(b.restarted)
        self.assertEqual(a.image.shape, (FRAME_HEIGHT, FRAME_WIDTH, 3))
        self.assertGreater(float(np.mean(np.abs(a.image.astype(np.float32) - b.image.astype(np.float32)))), 1.0)
        # Crossing the internal 24 s period must signal a session boundary.
        source2 = ProceduralSource(FRAME_WIDTH, FRAME_HEIGHT)
        source2.read(23.99)
        wrapped = source2.read(24.01)
        self.assertTrue(wrapped.restarted)


class ControlTests(unittest.TestCase):
    def _args(self, extra=()):
        import visualize
        return visualize._build_parser().parse_args(list(extra))

    def test_window_mouse_orbit_and_keyboard_controls(self) -> None:
        logging.disable(logging.CRITICAL)
        with tempfile.TemporaryDirectory() as tmp:
            win = LiveWindow(self._args(["--source", "demo", "--snapshot-dir", tmp]))
            try:
                scale = win.display_scale
                self.assertTrue(win.renderer.auto_orbit)
                yaw0 = win.renderer.yaw
                # Press inside the 3D view then drag: orbit, manual mode.
                win._on_mouse(cv2.EVENT_LBUTTONDOWN, int(1200 * scale), int(320 * scale), 0, None)
                win._on_mouse(cv2.EVENT_MOUSEMOVE, int(1240 * scale), int(330 * scale), 0, None)
                self.assertNotAlmostEqual(win.renderer.yaw, yaw0, places=4)
                self.assertFalse(win.renderer.auto_orbit)
                win._on_mouse(cv2.EVENT_LBUTTONUP, int(1240 * scale), int(330 * scale), 0, None)
                # Drag starting outside the 3D view must not orbit.
                yaw_after = win.renderer.yaw
                win._on_mouse(cv2.EVENT_LBUTTONDOWN, int(100 * scale), int(320 * scale), 0, None)
                win._on_mouse(cv2.EVENT_MOUSEMOVE, int(160 * scale), int(360 * scale), 0, None)
                win._on_mouse(cv2.EVENT_LBUTTONUP, int(160 * scale), int(360 * scale), 0, None)
                self.assertAlmostEqual(win.renderer.yaw, yaw_after, places=6)
                # O toggles auto-orbit, +/- changes zoom, space toggles pause.
                win._on_key(ord("o"))
                self.assertTrue(win.renderer.auto_orbit)
                zoom0 = win.renderer.zoom
                win._on_key(ord("+"))
                self.assertGreater(win.renderer.zoom, zoom0)
                win._on_key(ord("-"))
                self.assertAlmostEqual(win.renderer.zoom, zoom0, places=6)
                win._on_key(32)
                self.assertTrue(win.paused)
                win._on_key(32)
                self.assertFalse(win.paused)
                # R queues a reset command instead of reaching into the worker.
                win._on_key(ord("r"))
                self.assertEqual(win._commands.get_nowait(), "reset")
            finally:
                win.close()

    def test_cli_headless_contract_and_no_video_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            preview = Path(tmp) / "preview.png"
            proc = subprocess.run(
                [sys.executable, "visualize.py", "--headless", "2", "--fps", "30",
                 "--preview", str(preview)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            payload = json.loads(proc.stdout[proc.stdout.index("{"):])
            self.assertEqual(payload["source"], "demo")
            self.assertGreater(payload["accepted_pose_updates"], 30)
            self.assertGreater(payload["landmarks"], 50)
            self.assertGreater(payload["last_inliers"], 10)
            self.assertTrue(preview.is_file())
            self.assertGreater(preview.stat().st_size, 50_000)
            self.assertEqual(list(Path(tmp).glob("*.mp4")), [])
            self.assertEqual(list(Path(tmp).glob("*.avi")), [])
            self.assertEqual(list(Path(tmp).glob("*.mov")), [])
            # A still preview is a PNG image at the full dashboard resolution.
            with Image.open(preview) as im:
                self.assertEqual(im.size, (DESIGN_W, DESIGN_H))

    def test_cli_missing_video_is_an_actionable_error(self) -> None:
        proc = subprocess.run(
            [sys.executable, "visualize.py", "--source", "video", "--video",
             "/definitely/not/a/real/clip.mp4", "--headless", "1"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Video file not found", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_video_source_can_restart_after_end_of_file(self) -> None:
        """A one-shot clip must reach ENDED and then resume after restart()."""
        logging.disable(logging.CRITICAL)
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "tiny.avi"
            gallery = ProceduralGallery(FRAME_WIDTH, FRAME_HEIGHT)
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30,
                                     (FRAME_WIDTH, FRAME_HEIGHT))
            self.assertTrue(writer.isOpened(), "MJPG test codec unavailable")
            for i in range(18):
                writer.write(gallery.frame_at(i / 30.0))
            writer.release()

            source = CaptureSource(video_path=clip, loop=False,
                                   width=FRAME_WIDTH, height=FRAME_HEIGHT)
            try:
                last_seq = -1
                ended = False
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and not ended:
                    frame = source.read(0.0)
                    if frame is not None:
                        last_seq = max(last_seq, frame.seq)
                        ended = frame.ended
                    time.sleep(0.01)
                self.assertTrue(ended)
                source.restart()
                resumed_seq = last_seq
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    frame = source.read(0.0)
                    if frame is not None and frame.seq > last_seq and not frame.ended:
                        resumed_seq = frame.seq
                        break
                    time.sleep(0.01)
                self.assertGreater(resumed_seq, last_seq)
            finally:
                source.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
