#!/usr/bin/env python3
"""L.E.P.A.U.T.E. Live Geometry — one-command realtime visualisation demo.

Examples
--------
    python visualize.py
    python visualize.py --source camera --camera 0
    python visualize.py --source video --video ./my_clip.mp4
    python visualize.py --headless 8 --preview snapshots/demo.png

The script never writes an MP4.  It reads live frames (or a clip as *input*),
runs the real L.E.P.A.U.T.E. tracker, and displays:

  * keyframe→live-frame ORB correspondences, coloured by triangulated depth;
  * those inliers reconstructed as a world-frame 3D point cloud;
  * the live SE(3) camera motion, trajectory, and tracking quality.

Controls: SPACE pause · R reset · O auto-orbit · S save PNG · +/- zoom · Q/Esc quit
Mouse:    drag inside the 3D view to orbit · scroll wheel to zoom (where supported)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "main") not in sys.path:
    sys.path.insert(0, str(ROOT / "main"))


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="visualize.py",
        description="L.E.P.A.U.T.E. Live Geometry — a realtime tracking + 3D reconstruction visualiser.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", choices=("demo", "camera", "video"), default="demo",
                        help="demo = zero-setup procedural feed; camera = webcam; video = an input clip")
    parser.add_argument("--camera", type=int, default=0, help="Camera index when --source camera")
    parser.add_argument("--video", type=Path, default=None, help="Input clip when --source video")
    parser.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True,
                        help="Loop a video input")
    parser.add_argument("--fps", type=int, default=30, help="Maximum processing / UI rate")
    parser.add_argument("--scale-prior", dest="scale_prior", type=float, default=2.0,
                        help="Metric depth prior (metres) used by the direct tracker and triangulation")
    parser.add_argument("--fx", type=float, default=None,
                        help="Focal length in pixels (default: 0.78 * 360 = 280.8, ~65.7° HFOV)")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu",
                        help="Torch device for the tracker's fallback path; native C-LM always runs on CPU")
    parser.add_argument("--auto-orbit", action=argparse.BooleanOptionalAction, default=True,
                        help="Rotate the 3D view slowly when the mouse is idle")
    parser.add_argument("--snapshot-dir", type=Path, default=Path("snapshots"),
                        help="Directory for PNG snapshots saved with S")
    parser.add_argument("--headless", type=float, default=0.0, metavar="SECONDS",
                        help="Run without a window for this many seconds, print JSON and exit")
    parser.add_argument("--preview", type=Path, default=None,
                        help="With --headless, save the final 1600x1000 dashboard as PNG")
    parser.add_argument("--verbose", action="store_true", help="Show the underlying tracker logs")
    return parser


def _validate_args(parser, args) -> None:
    if args.fps < 5 or args.fps > 120:
        parser.error("--fps must be between 5 and 120")
    if args.scale_prior <= 0:
        parser.error("--scale-prior must be positive")
    if args.fx is not None and args.fx <= 1.0:
        parser.error("--fx must be greater than 1 pixel")
    if args.source == "video" and args.video is None:
        parser.error("--source video requires --video PATH")
    if args.video is not None and args.source != "video":
        parser.error("--video is used with --source video (use --source demo for the no-file demo)")
    if args.preview is not None and args.headless <= 0:
        parser.error("--preview requires --headless SECONDS")
    if args.headless < 0:
        parser.error("--headless must be zero or positive")


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    if not args.verbose:
        # The native direct tracker logs one INFO line per frame; keep the live
        # terminal calm for demos while retaining real warnings/errors.
        logging.getLogger("LEPAUTE.Core").setLevel(logging.ERROR)

    from geometry import has_c_optimization
    from visualization.app import run_gui, run_headless
    from visualization.sources import SourceError

    if not args.verbose:
        print("L.E.P.A.U.T.E. / LIVE GEOMETRY")
        print(f"  input    : {args.source}"
              + (f"  ({args.video})" if args.source == "video" else ""))
        print(f"  tracker  : {'native C-LM' if has_c_optimization() else 'PyTorch fallback'}  |  "
              f"direct SE(3)  |  scale prior {args.scale_prior:.2f} m")
        if args.headless <= 0:
            print("  controls : SPACE pause  ·  R reset  ·  O auto-orbit  ·  S save PNG  ·  Q quit")
            print("  mouse    : drag the 3D view to orbit  ·  scroll to zoom")
            print()

    try:
        if args.headless > 0:
            return run_headless(args)
        return run_gui(args)
    except SourceError as exc:
        print(f"[visualize] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
