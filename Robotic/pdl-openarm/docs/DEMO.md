# Live demo: PDL on OpenArm in MuJoCo

One command opens the arm in MuJoCo on your laptop and puts the model's reading
on screen next to what the simulator actually measured. There are two ways to
run it, and the same command can do either.

```bash
./demo.sh                  # auto: trained model if you have one, else train on screen
./demo.sh --mode train     # watch it learn, then demo the checkpoint it just saved
./demo.sh --mode trained   # load artifacts/runs/<variant>/checkpoint.pt and demo it
```

`./demo.sh` creates the virtualenv and installs `mujoco` / `torch` the first
time; after that it starts immediately. Everything after the script name is
forwarded to `pdl-openarm demo`, so `./demo.sh --help` lists every option.

---

## 1. What is on screen

```
+-------------------------------+---------------------------------+
|  cam_side 560x560             |  PDL - OpenArm                  |
|  the arm pressing the force   |  mode / variant / device / tpl  |
|  plate; the yellow foam       |                                 |
|  visibly compresses           |  CONTACT FORCE   target         |
|                               |                  measured (env) |
|  [MODEL INPUT 128x128]        |                  model F_hat    |
|  inset: literally the         |  onset p        [CONTACT]       |
|  encoder's input              |  u^T z = ...                    |
|                               |  FORCE vs TIME    14 s window   |
|                               |  TRAINING  epoch/loss/L_DEL/R2  |
|                               |  LIVE SCORE  R2 / MAE / onset   |
+-------------------------------+---------------------------------+
```

* **measured (env)** is the axial contact wrench from MuJoCo — the ground truth
  a wrist F/T sensor would report. The model never sees it.
* **model F̂** is `exp(probe(u^T z))`, computed from two 128x128 camera frames.
* **u^T z** is the dimensional coordinate itself: the scalar PDL trains to be a
  log-linear coordinate of force.
* **R² in-scene** is the linearity of `u^T z` on the calibration set — the
  quantity the live demo exercises. **R² val** is the cross-template validation
  probe the trainer uses for checkpoint selection, so it moves separately (and
  is usually much lower; see §5).
* **LIVE SCORE** is computed against the simulator on the fly, on the same
  phase window the dataset stores (`advance`/`press`/`hold`), so it is
  comparable with the offline benchmark in [07_evaluation.md](07_evaluation.md).

Keys: `q` quit, `space` pause, `w` switch camera (`cam_side` ↔ `cam_above`).

---

## 2. `--mode trained` — use the model

```bash
./demo.sh --mode trained
./demo.sh --mode trained --checkpoint artifacts/runs/oracle/checkpoint.pt
./demo.sh --mode trained --setpoints 4 8 16 31 45 --episodes 5
```

Loads the checkpoint once, fits the calibration once, then cycles force
setpoints (4 → 45 N) forever until you quit. The model is frozen: every reading
on screen comes from pixels.

Typical output on the shipped `pdl_full` checkpoint:

```
[demo] ep 01 tpl 00  target   4.0 N  hold  4.01 N  model  4.01 N  R2 +0.187
[demo] ep 02 tpl 00  target   8.0 N  hold  8.01 N  model  7.98 N  R2 +0.831
[demo] ep 03 tpl 00  target  16.0 N  hold 16.00 N  model 16.03 N  R2 +0.798
[demo] ep 04 tpl 00  target  31.0 N  hold 31.00 N  model 30.90 N  R2 +0.793
[demo] ep 05 tpl 01  target  45.0 N  hold 45.00 N  model 45.05 N  R2 +0.492

  demo finished: 5 episodes, 102 scored estimates
  R2 (log force) : 0.932        onset accuracy : 97.1%
  per setpoint   :  |F_hat - target| 0.01 - 0.15 N at every setpoint
```

(A single episode's R2 only covers that episode's ramp, so it is noisy; the
cumulative `R2 (log force)` and the per-setpoint hold error are the numbers to
read.)

---

## 3. `--mode train` — train on screen, then demo the result

```bash
./demo.sh --mode train
./demo.sh --mode train --epochs 6 --max-steps-per-epoch 6 --variant pdl_full
```

The window opens first and the arm starts pressing immediately. Training runs
in a background thread (MPS/CUDA if available) and publishes a calibrated
snapshot every epoch, which the demo loop swaps in between inferences:

1. **epoch −1**: the untrained encoder is already on the arm — predictions are
   visibly off, `calib R²` near 0.
2. **each epoch**: `loss`, `L_DEL`, `val R²` and `calib R²` move, and `model F̂`
   settles onto the measured curve in the chart.
3. **training done**: the demo loads the best checkpoint it just saved and
   continues with it. That checkpoint is a normal run artifact, so the next
   `./demo.sh --mode trained` starts from it.

A live training demo writes to `artifacts/runs/demo_<variant>/`, never to the
evaluated `artifacts/runs/<variant>/`, so it cannot clobber the study's
checkpoints. `--mode trained` looks for `--checkpoint`, then `<variant>` (the
evaluated run), then `demo_<variant>`; pass `--tag demo_<variant>` to demo the
checkpoint a live training demo just produced.

`--max-steps-per-epoch` caps batches per epoch so a live epoch takes ~20-30 s
instead of ~50 s; the objective, losses and data are unchanged, there are just
fewer gradient steps. The defaults (`8 epochs x 100 steps`) are ~3 minutes of
on-screen training and land at about **2.5% median error** on the calibration
scene, versus 0.4% for the fully trained 24-epoch run -- enough to be
convincing live, not the published model. Note that the model swap uses the
*saved* checkpoint (selected by best validation R²), not the last epoch.

---

## 4. Recording without a window

`--headless` runs exactly the same loop and writes a gif (no display needed —
for a projector, a CI job or a README):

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
z  ->  onset head  ->  p(contact)
```

The calibration `(a, b)` is fitted once on a fixed set of hold frames from the
dataset, using `u^T z` for PDL variants and the full latent for baselines
(`task_only`, `oracle`, `force_inject`) — the same distinction
`eval/runner.py` makes. Nothing about the calibration is fitted on live data.

Two details make the live numbers trustworthy:

* **the demo replays a real template.** Plate offset, camera jitter, lighting
  and distractor are regenerated from the collection seed
  (`data.seed`, `data.seed + 7`), so a demo episode is the same scene as the
  data, differing only in force — the Tier-1 condition PDL is defined on. The
  HUD shows which template is on the arm.
* **the demo runs the scene the data was collected in.** `cfg.env` is rebuilt
  from `artifacts/data/tier1/manifest.json` instead of the YAML, because the
  shipped dataset was collected with `ToolSpec.stiffness = 2500` while
  `configs/default.yaml` sets 1500. With 1500 the foam would compress 1.67x
  too far for the same force and every reading would come out ~1.6x high —
  a good reminder that a model is only valid inside its own data-generating
  scene.

Because the template is fixed, the demo shows an in-distribution estimate: the
same scene and camera context the calibration was fitted on. That is the fair
"deployed on a known cell" setting. Point `--setpoints`/templates at held-out
scenes and the *offset* of `u^T z` shifts — which is exactly the residual
context sensitivity reported in [08_results.md](08_results.md) (R² 1.00 inside
a context, 0.89 across contexts).

---

## 6. Options worth knowing

| Option | Default | Meaning |
|---|---|---|
| `--mode` | `auto` | `auto` / `train` / `trained` |
| `--variant` | `pdl_full` | which checkpoint to demo or train live |
| `--episodes` | `0` | stop after N episodes (`0` = until `q`) |
| `--speed` | `1.0` | `1.0` = real time; `4` = fast rehearsal; `<1` = slow motion |
| `--setpoints` | `4 8 16 31 45` | force sweep in newtons |
| `--epochs`, `--max-steps-per-epoch` | `8`, `6` | length of the live training demo |
| `--camera` | `cam_side` | camera fed to the encoder (do not change for a trained model) |
| `--display-camera` | `cam_side` | camera shown in the window |
| `--infer-hz` | `15` | model evaluations per second |
| `--display-fps` | `20` | UI refresh target (auto-degrades if rendering is slow) |
| `--record`, `--headless` | off | write a gif / run without a window |
| `--renderer` | `auto` | window backend: `gl` (OpenGL, fast) or `tk` (portable fallback) |
| `--train-device` | `auto` | training device (`mps`/`cuda`/`cpu`) |

Live inference deliberately runs on the CPU (≈1.3 ms per frame) even when
training uses the GPU, so the two never contend for the same accelerator.

Performance notes, since they shaped the design:

* the window is an OpenGL textured quad (GLFW + PyOpenGL, both already shipped
  with MuJoCo). Tk's pixel path costs ~30 ms per 960x560 frame on macOS, which
  would cap the demo at ~10 fps; the GL path costs ~3 ms and falls back to Tk
  automatically if no context can be created.
* the encoder view is rendered natively at 128x128 rather than downscaled from
  the 560x560 view: downscaling shifts the estimate by ~5%, because the
  encoder was trained on native 128px renders.
* physics is cheap (the whole episode runs 14x faster than real time); the demo
  is bound by rendering, so it typically runs at ~0.85x real time at 15-20 fps,
  and the display cadence self-adjusts instead of letting the simulation fall
  further behind.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no window available (...)` | no GUI session (ssh, CI). Use `--headless --record out.gif`. |
| window opens but the arm is static | you are paused (`space`) or an episode's IK failed; press `space`, watch stderr |
| `model F̂` is a flat, wrong number | the encoder is seeing a different scene than its data — check you did not change `--camera` or the tool stiffness |
| predictions ~1.6x too high/low | the env config disagrees with the manifest; delete nothing, the demo rebuilds `cfg.env` from the manifest automatically |
| `no checkpoint at ...` | run `./demo.sh --mode train` first, or pass `--checkpoint` |
| demo slower than real time | lower `--display-fps`, or use `--headless`; rendering, not physics, is the cost (physics runs ~14x real time) |
| training demo epoch takes minutes | lower `--max-steps-per-epoch` (default 6) |

---

## 8. Files

```
src/pdl_openarm/demo/
  estimator.py   checkpoint -> calibrated camera->force predictor (ModelState handoff)
  trainer.py     background training, publishes a snapshot per epoch
  session.py     real-time MuJoCo loop, inference cadence, pacing, live score
  viewer.py      composited HUD + Tk window + gif recorder
  runner.py      mode resolution, wiring, summary
demo.sh          one command (venv + deps + run)
tests/test_demo.py
```

---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
