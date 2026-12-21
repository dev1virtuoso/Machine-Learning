# Live demo: PDL on OpenArm + Galbot gripper in MuJoCo

One command opens the arm, closes the Galbot gripper on a standing block, lifts it,
and puts the model's **grip-force reading** on screen next to what the simulator
actually measured. There are two ways to run it, and the same command can do either.

```bash
./demo.sh                  # auto: trained model if you have one, else train on screen
./demo.sh --mode train     # watch it learn, then demo the checkpoint it just saved
./demo.sh --mode trained   # load artifacts/runs/<variant>/checkpoint.pt and demo it
```

`./demo.sh` creates the virtualenv and installs `mujoco` / `torch` the first time;
after that it starts immediately. Everything after the script name is forwarded to
`pdl-openarm demo`, so `./demo.sh --help` lists every option.

---

## 1. What is on screen

```
+-------------------------------+---------------------------------+
|  cam_grasp 560x560            |  PDL - OpenArm                  |
|  Galbot gripper closing on    |  mode / variant / device / tpl  |
|  the block; the two pink      |                                 |
|  silicone pads squeeze        |  GRIP FORCE      target         |
|                               |                  measured (env) |
|  [MODEL INPUT 128x128]        |                  model F_hat    |
|  inset: literally the         |  contact p      [CONTACT]       |
|  encoder's input              |  u^T z = ...                    |
|                               |  FORCE vs TIME    14 s window   |
|                               |  TRAINING  epoch/loss/L_DEL/R2  |
|                               |  LIVE SCORE  R2 / MAE / onset   |
+-------------------------------+---------------------------------+
```

* **measured (env)** is the grip force from the pad–object contact wrench (the force
  a wrist F/T sensor would report). The model never sees it.
* **model F̂** is `exp(probe(uᵀz))`, computed from two 128×128 camera frames of
  `cam_grasp`.
* **uᵀz** is the dimensional coordinate itself: the scalar PDL trains to be a
  log-linear coordinate of grip force.
* **R² in-scene** is the linearity of `uᵀz` on the calibration set (hold frames of 3
  training templates) — the quantity the live demo exercises. **R² val** is the
  cross-template validation probe used for checkpoint selection and is typically lower.
* **LIVE SCORE** is computed against the simulator on the fly, on the phases the
  dataset stores (`approach`/`close`/`hold`), so it is comparable with the offline
  benchmark in [07_evaluation.md](07_evaluation.md).

Keys: `q` quit, `space` pause, `w` switch camera (`cam_grasp` ↔ `cam_side`).

---

## 2. `--mode trained` — use the model

```bash
./demo.sh --mode trained
./demo.sh --mode trained --checkpoint artifacts/runs/oracle/checkpoint.pt
./demo.sh --mode trained --setpoints 4 8 16 31 45 --episodes 5
```

Loads the checkpoint once, fits the calibration once, then repeats grasp episodes at
the setpoints (4 → 45 N) until you quit. The gripper closes on the block, holds the
setpoint, lifts 40 mm, lowers, releases and retracts. The model is frozen: every
reading on screen comes from pixels.

---

## 3. `--mode train` — train on screen, then demo the result

```bash
./demo.sh --mode train
./demo.sh --mode train --epochs 8 --max-steps-per-epoch 100 --variant pdl_full
```

The window opens first and grasps start immediately. Training runs in a background
thread (MPS/CUDA if available) and publishes a calibrated snapshot every epoch, which
the demo loop swaps in between inferences:

1. **epoch −1**: the untrained encoder is already on the arm — predictions are
   visibly off, `calib R²` near 0.
2. **each epoch**: `loss`, `L_DEL`, `val R²` and `calib R²` move, and `model F̂`
   settles onto the measured curve in the chart.
3. **training done**: the demo loads the best checkpoint it just saved and continues
   with it. That checkpoint is a normal run artifact.

A live training demo writes to `artifacts/runs/demo_<variant>/`, never to the
evaluated `artifacts/runs/<variant>/`, so it cannot clobber the study's checkpoints.
`--mode trained` looks for `--checkpoint`, then `<variant>` (the evaluated run), then
`demo_<variant>`; pass `--tag demo_<variant>` to demo the checkpoint a live training
demo just produced.

`--max-steps-per-epoch` caps batches per epoch so a live epoch takes ~20-30 s
instead of ~50 s; the objective, losses and data are unchanged. The defaults
(`8 epochs x 100 steps`) are ~3 minutes of on-screen training and land at about
**2.5% median error** on the calibration scene, versus the fully trained 24-epoch
run. Note that the model swap uses the *saved* checkpoint (selected by best
validation R²), not the last epoch.

---

## 4. Recording without a window

`--headless` runs exactly the same loop and writes a gif (no display needed):

```bash
./demo.sh --mode trained --headless --episodes 5 --record artifacts/demo/demo.gif
./demo.sh --mode train --headless --record pdl_train.gif --out artifacts/demo/summary.json
```

---

## 5. What the model is actually doing

```
camera frames (128x128, 2 stacked)  ->  encoder  ->  z (64)
z  ->  p = u^T z                        dimensional coordinate
   ->  ln F = a p + b                   scalar ridge, fitted once
   ->  F_hat = exp(ln F)
z  ->  onset head  ->  contact probability
```

The calibration `(a, b)` is fitted once on a fixed set of hold frames from the
dataset, using `uᵀz` for PDL variants and the full latent for baselines
(`task_only`, `oracle`, `force_inject`) — the same distinction `eval/runner.py`
makes. Nothing about the calibration is fitted on live data.

Two details make the live numbers trustworthy:

* **the demo replays a real template.** Object offset/width, camera jitter,
  lighting and distractor are regenerated from the collection seed
  (`data.seed`, `data.seed + 7`), so a demo episode is the same scene as the data,
  differing only in grip force — the Tier-1 condition PDL is defined on. The HUD
  shows which template is on the arm.
* **the demo runs the scene the data was collected in.** `cfg.env` is rebuilt from
  `artifacts/data/tier1/manifest.json` (gripper, silicone pad stiffness, object,
  cameras, render size) instead of the YAML, so a drifted YAML cannot silently
  change the pad compression and shift every force reading.

Because the template is fixed, the demo shows an in-distribution estimate: the same
scene and camera context the calibration was fitted on. Point `--setpoints` at
held-out templates and the *offset* of `uᵀz` shifts — the residual context
sensitivity reported in [08_results.md](08_results.md).

---

## 6. Options worth knowing

| Option | Default | Meaning |
|---|---|---|
| `--mode` | `auto` | `auto` / `train` / `trained` |
| `--variant` | `pdl_full` | which checkpoint to demo or train live |
| `--episodes` | `0` | stop after N episodes (`0` = until `q`) |
| `--speed` | `1.0` | `1.0` = real time; `4` = fast rehearsal; `<1` = slow motion |
| `--setpoints` | `4 8 16 31 45` | grip-force sweep in newtons |
| `--epochs`, `--max-steps-per-epoch` | `8`, `100` | length of the live training demo |
| `--camera` | `cam_grasp` | camera fed to the encoder (do not change for a trained model) |
| `--display-camera` | `cam_grasp` | camera shown in the window |
| `--infer-hz` | `15` | model evaluations per second |
| `--display-fps` | `20` | UI refresh target (auto-degrades if rendering is slow) |
| `--record`, `--headless` | off | write a gif / run without a window |
| `--renderer` | `auto` | window backend: `gl` (OpenGL, fast) or `tk` (portable fallback) |
| `--train-device` | `auto` | training device (`mps`/`cuda`/`cpu`) |

Live inference deliberately runs on the CPU (≈1.3 ms per frame) even when
training uses the GPU, so the two never contend for the same accelerator.

Performance notes, since they shaped the design:

* the window is an OpenGL textured quad (GLFW + PyOpenGL, both already shipped
  with MuJoCo). Tk's pixel path costs ~30 ms per 960×560 frame on macOS, which
  would cap the demo at ~10 fps; the GL path costs ~3 ms and falls back to Tk
  automatically if no context can be created.
* the encoder view is rendered natively at 128×128 rather than downscaled from
  the 560×560 view: downscaling shifts the estimate by ~5%, because the
  encoder was trained on native 128px renders.
* physics is cheap (the whole episode runs >10× faster than real time); the demo
  is bound by rendering, so it typically runs at ~0.85× real time at 15-20 fps,
  and the display cadence self-adjusts instead of letting the simulation fall
  further behind.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no window available (...)` | no GUI session (ssh, CI). Use `--headless --record out.gif`. |
| window opens but the arm is static | you are paused (`space`) or an episode's IK failed; press `space`, watch stderr |
| `model F̂` is a flat, wrong number | the encoder is seeing a different scene than its data — check you did not change `--camera` or the silicone stiffness |
| demo slower than real time | lower `--display-fps`, or use `--headless`; rendering, not physics, is the cost |
| training demo epoch takes minutes | lower `--max-steps-per-epoch` (default 100) |
| episode logs `valid False … lift=…` | the pads slipped; the default geometry (60 mm wide block, 105 mm grasp height) is tested — check `env.scene.object` / `env.scene.silicone` |

---

## 8. Files

```
src/pdl_openarm/demo/
  estimator.py   checkpoint -> calibrated camera->force predictor (ModelState handoff)
  trainer.py     background training, publishes a snapshot per epoch
  session.py     real-time MuJoCo loop, inference cadence, pacing, live score
  viewer.py      composited HUD + GL/Tk window + gif recorder
  runner.py      mode resolution, wiring, summary
demo.sh          one command (venv + deps + run)
tests/test_demo.py
```

---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
