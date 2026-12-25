# L.E.P.A.U.T.E. Live Geometry

A one-command, **realtime** visualisation demo for the L.E.P.A.U.T.E. pose
tracker.  It turns the tracker's SE(3) estimate into two immediately readable
views, in the spirit of the feature-matching and 3D-depth demos the project was
asked to resemble:

1. **Tracked correspondences** — keyframe and live frames side by side, with
   bright lines for matches that agree with the estimated pose and dim lines
   for matches that do not.
2. **3D reconstruction** — the verified matches triangulated into a sparse
   world-frame point cloud, with the live camera trajectory and a draggable
   orbit view.

![L.E.P.A.U.T.E. Live Geometry dashboard](snapshots/lepaute_live_geometry.png)

> Quick start: from the `L.E.P.A.U.T.E.` directory, run
> `.venv/bin/python visualize.py`. It immediately runs the real tracker on a
> live-generated demo scene with no camera or video file required. For real
> footage, add `--source camera --camera 0` or
> `--source video --video path/to/clip.mp4`. The script only produces live
> visuals; pressing `S` saves a PNG snapshot and no MP4 is ever written.

## Quick start

```bash
cd L.E.P.A.U.T.E.

# One-time setup (skip whatever is already present)
uv sync --frozen
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release
cmake --build core/build -j4

# Zero-setup demo: a live, procedurally generated gallery feed
.venv/bin/python visualize.py
```

macOS / Linux use `.venv/bin/python`; Windows uses `.venv\Scripts\python.exe`.
The command prints which tracker backend it uses: **native C-LM** is the fast
path (recommended), **PyTorch fallback** still works but is slower.

### Show your own camera or a phone clip

```bash
# Webcam (grant Camera access to Terminal/iTerm/the Python app when prompted)
.venv/bin/python visualize.py --source camera --camera 0

# A clip as *input*; the output remains an interactive live window
.venv/bin/python visualize.py --source video --video ~/Movies/my_clip.mp4

# Play a clip once, without looping
.venv/bin/python visualize.py --source video --video ~/Movies/my_clip.mp4 --no-loop
```

`--source video` accepts formats OpenCV can decode (MP4/MOV/AVI/MKV).
Non-4:3 footage is centre-cropped to 4:3 before tracking.  `--scale-prior 2.0`
is the assumed scene depth in metres for the planar direct tracker; adjust it
to your scene (for example `1.0` for a desk, `4.0` for a room).

If a new build does not show a window, check that `opencv-python` (the HighGUI
build, not only `opencv-python-headless`) is installed in `.venv`.

## Controls

| Input | Action |
|---|---|
| `SPACE` | Pause / resume live processing (the 3D view can still be orbited) |
| `R` | Reset the session: clears trajectory, map and keyframe; restarts the feed |
| `O` | Toggle automatic 3D orbit |
| `S` | Save the current 1600 × 1000 dashboard as a **PNG** in `snapshots/` |
| `+` / `-` | Zoom the 3D view |
| `Q` / `Esc` | Quit |
| Drag inside the 3D view | Orbit the point cloud (switches to manual view) |
| Mouse wheel | Zoom the 3D view where the platform delivers wheel events |

The default demo window is **1600 × 1000** when the display fits; it scales to
fit smaller desktops, while `S` and `--preview` always write the full-size PNG.

## What you are looking at

| Area | Meaning |
|---|---|
| **01 / Tracked correspondences** | ORB descriptors are matched between the current keyframe (left) and the live frame (right). A **bright** line is a geometric inlier: its triangulated point reprojects within 2.4 px in both frames under the SE(3) pose L.E.P.A.U.T.E. just estimated. A **dim** line is a descriptor match that failed that test. |
| **Line and point colour** | The same near→far depth ramp is used for lines and landmarks, so a correspondence and its reconstructed point share a colour. It is scaled to the last stable observations. |
| **02 / 3D reconstruction** | World-frame sparse landmarks triangulated from inliers with at least 0.45° parallax. The cyan frustum is the live camera pose, the cyan ribbon is its path, and the small RGB axes are the view orientation gizmo. |
| **Track quality** | Percentage of current descriptor matches that are geometric inliers, plus the raw C-LM alignment score and the `POSE LOCKED` state. |
| **Camera motion** | Per-accepted-frame camera displacement and rotation in the previous camera frame (metres / degrees), integrated from ξ on SE(3). |
| **Session / Track history** | Frames, live tracking rate, path length, landmarks and the last 180 frames of inlier ratio. |

The important honesty boundary: **the lines and 3D points are an observation
layer over the real tracker**, not a neural depth network and not pre-recorded
data.  L.E.P.A.U.T.E. itself remains a monocular direct pose tracker:

- pose increments come from `MonocularDirectTracker.track` (the shared native
  photometric Levenberg–Marquardt solver);
- ORB correspondences are only used to *show* which observations support that
  pose and to triangulate a sparse cloud;
- every plotted frame, match, inlier and landmark is computed from the current
  input frames and the current pose, in real time;
- the **procedural feed** is explicitly labelled `PROCEDURAL FEED`: its images
  are rendered from a moving virtual camera, not a recording. The tracker does
  not see the ground-truth path. The source in `visualization/scene.py` shows
  the generated gallery.

This is not metric ground truth.  A monocular tracker has no absolute scale:
depth and path length are expressed in the units of `--scale-prior`, and both
drift over time. There is no loop closure, global bundle adjustment, dense map,
or learned matcher in this demo. Moving objects are usually rejected as
inliers; severe motion blur or a textureless view can show `LOST`, after which
the window holds the last good pose and starts a fresh anchor. The old
`main.py --mode detailedgui` path is untouched and still shows its HUD and
top-down map.

## Useful demo options

| Flag | Default | Purpose |
|---|---|---|
| `--source demo\|camera\|video` | `demo` | Zero-setup procedural feed, webcam, or a clip as input |
| `--camera N` | `0` | Camera index for `--source camera` |
| `--video PATH` | — | Clip for `--source video` |
| `--loop / --no-loop` | `--loop` | Loop a video input |
| `--fps N` | `30` | Worker / window rate ceiling; a slow machine simply runs slower |
| `--scale-prior M` | `2.0` | Assumed scene depth in metres |
| `--fx PX` | `0.78 × 360 = 280.8` | Focal length; override if you know the camera calibration |
| `--auto-orbit / --no-auto-orbit` | on | Start/leave the 3D view in automatic orbit |
| `--snapshot-dir DIR` | `snapshots` | Where `S` writes PNG stills |
| `--device cpu\|mps\|cuda` | `cpu` | Device for the PyTorch fallback path |
| `--headless SECONDS` | off | Run the same pipeline without a window, print JSON, exit |
| `--preview PATH` | — | With `--headless`, save the final 1600 × 1000 PNG |
| `--verbose` | off | Show per-frame tracker logs |

### Reproducible still / CI check

```bash
# 8 simulated seconds of the live feed → one PNG + a JSON summary
.venv/bin/python visualize.py --headless 8 --preview snapshots/lepaute_live_geometry.png

# Visualiser acceptance tests (does not open a window)
.venv/bin/python -m unittest tests.test_visualization -v
```

The only file written by `visualize.py` is a PNG (when you press `S`, or pass
`--preview`).  There is no `VideoWriter` and no MP4 output.

### Suggested 60-second talk track

1. Run `.venv/bin/python visualize.py`; let the 3D view orbit. Point out: *the
   lines are matches the tracker's own pose agrees with, not a decorative
   animation.*
2. Drag in the 3D view to manually orbit; press `O` to hand it back to auto-orbit.
3. Switch to `--source camera --camera 0` (or a phone clip) and move the camera.
   The correspondences, frustum, path and cloud update live.
4. Press `SPACE` to freeze and inspect, `S` to save a still, `R` to reset.

## Measured locally

On the development Apple-silicon Mac (native C-LM at 360 × 270, 1600 × 1000
window) the headless pipeline measured roughly **31 ms per tracked frame** and
**12 ms per rasterised dashboard**; the threaded window ran at roughly **20–23
tracked updates/s** and **29 presented frames/s**.  The tracker and GUI overlap
in separate threads.  These numbers are machine-dependent and are not a
real-time guarantee; the status pill and the live-rate card always show the
actual rate.

## Files

| Path | Role |
|---|---|
| `visualize.py` | Entry point, CLI, checks |
| `visualization/reconstruction.py` | Real tracker wrapper, ORB observation layer, SE(3) composition, triangulation, landmarks |
| `visualization/renderer.py` | PIL dashboard (1600 × 1000), depth ramp, 3D projection, typography |
| `visualization/app.py` | Threaded OpenCV HighGUI window, input events, headless harness |
| `visualization/scene.py` | Live procedural gallery feed for a camera-free demo |
| `visualization/sources.py` | Procedural, webcam and video-file frame sources |
| `tests/test_visualization.py` | Pipeline, renderer, controls and CLI acceptance tests |
