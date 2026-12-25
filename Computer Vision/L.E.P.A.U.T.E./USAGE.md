# Usage Guide

## 1. Overview

L.E.P.A.U.T.E. is one framework with two deployment paths that share the same C geometry and photometric optimisation core:

- **Standard version** (`main/`): Python pipeline with dense direct tracking (SE(3), Sim(3) and Lie-groupoid-partitioned), a Clifford / LieBN / soft-equivariant residual refiner, flow-equivariant forecasting, scale-consistent synthetic training, equivariance-aware structured pruning and optional GUI. Suitable for research and desktop use.
- **MCU version** (`mcu/`): pure-C thin wrapper around the shared core, designed for static-memory embedded targets. It exposes a reduced but numerically correct subset of every real-geometry kernel family (Sim(3), LieBN, Clifford, groupoid/algebroid, flow, soft equivariance) plus an on-device self-test.

Both versions call the identical SE(3)/Sim(3) and Levenberg-Marquardt kernels. The standard version loads the shared library through ctypes; the MCU version links it at compile time under the `LEPAUTE_STATIC_MEM` flag.

## 2. Install Requirements

### Shared C Core

Build the core library once; both front-ends consume it.

```bash
cd core
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

The resulting shared object (`liblepaute_core.so` / `.dylib` / `.dll`) is expected under `core/build/` or `core/`. The Python geometry module searches these locations automatically.

> If an existing `core/build/CMakeCache.txt` was created in a different checkout (a stale `CMAKE_HOME_DIRECTORY`), reconfigure once with
> `cmake -S core -B core/build --fresh -DCMAKE_BUILD_TYPE=Release`.

### Standard Version (Python)

```bash
# Recommended Python 3.13+ (see .python-version)
uv venv
source .venv/bin/activate          # Unix / macOS
# .venv\Scripts\activate           # Windows

uv sync                            # from the lockfile (preferred)
# uv pip install -r requirements.txt
```

Optional but recommended for accelerated tracking:

- CUDA-capable GPU or Apple Silicon (MPS)
- Compiled `liblepaute_core` (see above)

Place a trained residual-refiner checkpoint at `main/checkpoints/best_model.pth` if residual refinement is required. YOLO weights (`yolov8n.pt`) are loaded automatically by the classification module. No extra Python dependency is required for the real-geometry layer — it is NumPy/Torch + ctypes only.

### MCU Version (C)

```bash
cd mcu
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/lepaute_mcu               # demo + on-device real-geometry self-test
ctest --test-dir build --output-on-failure
```

The MCU build requires only a C99 compiler, `libm`, and the shared core sources. No dynamic allocation is performed when `LEPAUTE_STATIC_MEM` is defined.

### One-command acceptance gate

```bash
./scripts/run_all_tests.sh
```

builds the C core and the MCU target, runs the C/C++ unit tests, the MCU real-geometry test and all four Python suites.

## 3. Parameters That Must Be Set Manually

### Camera Intrinsics

| Parameter | Location | Description |
|---|---|---|
| `fx`, `fy` | `camera_config.json` or `LepauteConfig` / `lepaute_cfg_t.K` | Focal lengths in pixels |
| `cx`, `cy` | same | Principal-point offsets |

If `camera_config.json` is absent, the framework falls back to defaults (`fx=fy=250`, `cx=160`, `cy=120`). For production use, supply calibrated values matching the actual sensor resolution.

### Object Scale Priors

| Parameter | Location | Description |
|---|---|---|
| `object_scales` | `object_config.json` or `LepauteConfig.object_scales` | Metric depth priors (metres) keyed by object class |

Monocular tracking uses these priors to resolve absolute scale. Incorrect values produce systematic translation bias. They remain essential: the Sim(3) photometric solver is **scale-gauge-pinned** (global pose scale is an exact gauge direction of the constant-depth photometric model), so absolute scale still comes from the prior and/or the learned scale head.

### Photometric Optimizer Settings

| Parameter | Default (standard) | Default (MCU) | Notes |
|---|---|---|---|
| `num_levels` / `pyramid_levels` | 3 | 2-3 | Higher levels improve convergence but increase cost |
| `max_iters_per_level` / `gn_max_iter` | 15 | 5-6 | Reduce on constrained devices |
| `huber_delta` | 10.0 | 10.0 | Robust loss threshold |
| `min_grad_thresh` | 25.0 (Python) / 5.0 (C) | 4.0-5.0 | Lower for low-texture scenes |
| `initial_lm_lambda` | 1e-3 | 1e-3 | LM damping start value |
| `scale_prior` | per-object | 1.0-1.2 | Constant depth used when no depth map is supplied |

### Equivariance and Manifold-Normalisation Settings (`LepauteConfig`)

| Parameter | Default | Capability | Meaning |
|---|---|---|---|
| `enable_real_geometry` | `True` | all | Master switch; `False` restores the baseline (strict global-group) behaviour exactly |
| `soft_equivariance_alpha` | `0.5` | soft equivariance | Strict `1.0` <-> off `0.0`; interacts with the tracker/refiner gates |
| `soft_equivariance_threshold` | `0.1` | soft equivariance | Truncation threshold `b` of the weight projection (`err <= alpha * b * L`) |
| `liebn_momentum` | `0.1` | LieBN | Running-stat momentum of `LieBatchNorm` on the refiner's rotation path |
| `groupoid_max_objects` | `32` | groupoid | Cap on base objects in a partitioned / truncated symmetry field |
| `flow_dt` | `1/30` | flow | Nominal time step of flow-equivariant propagation |
| `enable_sim3_tracking` | `False` | Sim(3) | Use the 7-DoF Sim(3) pyramid LM for the per-frame relative pose |
| `sim3_consistency_weight` | `0.0` | synthetic training | Weight of closure/inverse/continuity loss during training |
| `equivariant_prune_ratio` | `0.0` | pruning | Post-training structured-pruning ratio (`0` = disabled) |
| `synthetic_sim3` | `False` | synthetic training | Switch the training data path to synthetic Sim(3) pairs |

### Static-Memory Limits (MCU only)

| Macro | Default | Purpose |
|---|---|---|
| `LEPAUTE_MAX_PYRAMID_LEVELS` | 8 | Maximum pyramid depth |
| `LEPAUTE_MAX_IMAGE_PIXELS` | 320x240 | Maximum pixels per image in the static pool |

Note: the shared real-geometry kernel keeps a ~64 KB static Jacobi workspace for the soft-equivariance weight projection; the C implementation uses no heap and no VLAs.

### Performance Mode (standard only)

| Mode | Effect |
|---|---|
| `low` | Fewer pyramid levels, reduced iterations, frame-rate throttle |
| `medium` | Default balance |
| `high` | Extra pyramid level and more iterations |

Set via `--perf low|medium|high` or by assigning `LepauteConfig.performance_mode`.

## 4. Standard Version Usage

### Running the Live Pipeline

```bash
cd main
python main.py --mode realtime --perf medium
```

Common flags:

| Flag | Description |
|---|---|
| `--mode headless\|gui\|realtime\|json\|detailedgui` | Output style |
| `--perf low\|medium\|high` | Performance profile |
| `--db PATH` | SQLite database path for transition storage |
| `--limit` | Restrict run to 50 frames |
| `--no_save` | Disable database writes |
| `--log_level general\|detailed` | Logging verbosity |
| `--mock` | Use synthetic frames instead of a physical camera |
| `--device auto\|cpu\|cuda\|mps` | Compute device (default `auto`: CUDA -> MPS -> CPU) |
| `--real-geometry / --no-real-geometry` | Enable/disable the real-geometry layer (soft equivariance, pruning hooks, Sim(3) summary) |
| `--sim3-tracking` | Use the 7-DoF Sim(3) photometric solver per frame |
| `--sim3-consistency W` | Weight of the Sim(3) closure/inverse/continuity loss when training |
| `--prune-ratio R` | Apply equivariance-aware structured pruning after training (0 = off) |

Examples:

```bash
# Full pipeline on synthetic frames, headless, one-shot metrics
python main.py --mode json --mock --limit --real-geometry --sim3-tracking

# Real-time run with a 30% pruning budget
python main.py --mode realtime --prune-ratio 0.3
```

### Detailed GUI (`detailedgui`)

`--mode detailedgui` overlays a HUD (frame id, FPS, object/confidence, active scale, tracking score, uncertainty and the SE(3) state) plus a **top-right camera trajectory map**. The trajectory map is drawn in a fixed world frame with equal aspect ratio and a monotonic zoom-out, so the drawn path stays stable as the camera moves.

Keyboard shortcuts in the GUI window:

| Key | Action |
|---|---|
| `q` | Quit the pipeline |
| `p` | Pause / resume frame processing |
| `r` | Reset (clear) the trajectory map |
| `s` | Save a screenshot (`lepaute_frame_<id>.png`) |

On shutdown the camera trajectory is written to `trajectory.csv` (`frame_id,x,z`).

### Live Geometry visualiser (`visualize.py`)

For a demo-focused view that makes the tracker's geometry immediately visible,
run the standalone entry point from the repository root:

```bash
.venv/bin/python visualize.py
.venv/bin/python visualize.py --source camera --camera 0
.venv/bin/python visualize.py --source video --video ~/Movies/my_clip.mp4
```

The first command uses a live, procedurally generated feed (no camera or clip
required); the others use your webcam or a clip as **input**. The window shows
keyframe→live ORB correspondences verified by L.E.P.A.U.T.E.'s SE(3) pose,
triangulated world-frame landmarks, the live camera frustum and trajectory,
plus the current pose increment and inlier ratio. Drag inside the 3D view to
orbit, scroll to zoom, `SPACE` to pause, `R` to reset, `O` for auto-orbit, `S`
to save a PNG and `Q`/`Esc` to quit. It never writes an MP4. See
[`VISUALIZATION.md`](VISUALIZATION.md) for the full panel guide, limitations
and headless/preview commands used in CI.

### Using the Geometry and Equivariance Primitives

**Lie-group tracking (SE(3) and Sim(3))**

```python
from vision_tracking import MonocularDirectTracker

tracker = MonocularDirectTracker(cfg)
xi, score = tracker.track(img_a, img_b, scale_prior=1.5)          # SE(3)
xi, log_scale, score = tracker.track_sim3(img_a, img_b, 1.5)      # 7-DoF Sim(3)
```

`track_sim3` uses the native Sim(3) pyramid LM when available and falls back to the SE(3) tracker otherwise. The scale gauge is preserved during refinement; absolute scale comes from the size prior / learned scale head.

**Partial and local symmetry (Lie groupoid)**

```python
groupoid = tracker.build_partition_groupoid(gray_a)                # gravity-anchored cells
xi, score, info = tracker.track_groupoid(img_a, img_b, groupoid, scale_prior=1.5)
print(info["partial_gain"], info["global_leak"], info["per_object"])
```

**Tunable soft equivariance**

```python
from real_geometry import soft_equivariance_blend, soft_equivariance_bound

xi_soft = tracker.apply_soft_equivariance(xi_strict, alpha=0.5)
err_bound = soft_equivariance_bound(alpha=0.5,
                                    b=cfg.soft_equivariance_threshold,
                                    lipschitz=1.0)
```

**Flow-equivariant forecasting**

```python
from vision_tracking import ManifoldKinematicForecaster

forecaster = ManifoldKinematicForecaster()
pose, scale = forecaster.predict_flow(timestamp=2.0)
pose_next = forecaster.propagate(twist_6d, dt=1.0 / 30.0)
print(forecaster.flow_equivariance_residual())     # ~0 by construction
```

**Clifford refiner and manifold normalisation**

```python
from models import SE3ResidualRefiner

refiner = SE3ResidualRefiner(cfg)
print(refiner.real_geometry_report())   # clifford / liebn / soft_equivariance / ...
```

**Scale-consistent synthetic training**

```python
from pipeline_and_config import (LepauteConfig, build_sim3_training_datasets,
                                 train_sequence_loop)
from models import SE3ResidualRefiner

cfg = LepauteConfig(device="cpu", synthetic_sim3=True, sim3_consistency_weight=0.5)
train_ds, val_ds = build_sim3_training_datasets(cfg, length=64)
train_sequence_loop(SE3ResidualRefiner(cfg), train_ds, val_ds, cfg,
                    epochs=5, checkpoint_dir="checkpoints")
```

`Sim3SyntheticDataset` renders each pair with the exact planar homography `H = K (sR + t n^T / Z0) K^-1` and returns the ground-truth Sim(3) pose, the SE(3) tangent, the log-scale and a scale prior. The consistency loss enforces composability, invertibility and temporal continuity, so the refiner can learn metric scale from simulation alone.

**Equivariance-aware pruning (edge deployment)**

```python
report = refiner.apply_equivariant_pruning(0.3)   # keeps whole channel groups
print(report["reduction"], report["pruned_params"], report["total_params"])
```

### Benchmarking

```bash
python benchmark.py -d both -p high -db lepaute_data.db -s 1.5 -n 200
```

### Unit Tests

```bash
python -m unittest test_module.py          # regression suite
python -m unittest test_real_geometry.py   # Sim(3)/LieBN/Clifford/groupoid/flow/soft-equivariance/pruning math
python -m unittest test_real_nets.py       # network modules + refiner integration
python -m unittest test_integration.py     # tracker/forecaster/training/pipeline wiring
python -m unittest test_module.py test_real_geometry.py test_real_nets.py test_integration.py
```

## 5. MCU Version Usage

### Demo Binary

After building:

```bash
./mcu/build/lepaute_mcu
```

The demo runs the SE(3) photometric refinement, then a **real-geometry** block: capability flags, the on-device self-test, a Sim(3) refinement, and one-line checks of the Clifford product/chirality, the groupoid partial gain, the flow equivariance residual, the soft-equivariance blend/bound, the pruning mask and LieBN.

### Unit Test

```bash
ctest --test-dir mcu/build --output-on-failure     # MCURealGeometry
```

### Integrating into Application Code

```c
#include "lepaute.h"
#include "lepaute_realgeom.h"     /* real-geometry layer */

lepaute_cfg_t cfg;
lepaute_default_cfg(&cfg);

/* Override for actual sensor */
cfg.K.fx = 320.0f; cfg.K.fy = 320.0f;
cfg.K.cx = 160.0f; cfg.K.cy = 120.0f;
cfg.scale_prior = 1.0f;
cfg.gn.num_levels = 2;
cfg.gn.max_iters_per_level = 5;

/* --- SE(3) photometric refinement --- */
lepaute_se3_t T;
lepaute_se3_identity(&T);
double cost = lepaute_refine(ref_gray, cur_gray, width, height, &cfg, &T);
double xi[6];
lepaute_xi_from_se3(&T, xi);

/* --- Sim(3) 7-DoF refinement (scale gauge-pinned) --- */
lepaute_sim3_t S;
lepaute_sim3_identity(&S);
double sim3_cost = lepaute_mcu_refine_sim3(ref_gray, cur_gray, width, height, &cfg, &S);
double log_scale = log(lepaute_sim3_scale(&S));

/* --- on-device verification of every real-geometry capability --- */
if (lepaute_mcu_realgeom_selftest() != 0) {
    /* a real-geometry kernel failed its numerical check */
}

/* --- LieBN on a batch of rotation matrices (row-major 3x3 per sample) --- */
lepaute_liebn_state_t bn;
lepaute_liebn_init(&bn, 0.1);
lepaute_liebn_so3_normalize(R_batch, n, 1e-6, &bn);

/* --- Clifford geometric product --- */
lepaute_multivector_t a, b, ab;
lepaute_multivector_vector(v, &a);
lepaute_multivector_vector(w, &b);
lepaute_clifford_product(&a, &b, &ab);

/* --- Lie groupoid: partial symmetry --- */
lepaute_groupoid_t G;
lepaute_groupoid_init(&G);
int o0 = lepaute_groupoid_add_object(&G, &anchor0, 1.0f);
int o1 = lepaute_groupoid_add_object(&G, &anchor1, 0.5f);
int ar = lepaute_groupoid_add_arrow(&G, o0, o1, &g01, 0.8);
lepaute_se3_t g_c, g_inv;
double adm;
lepaute_groupoid_compose(&G, ar, ar, &g_c, &adm);   /* only when composable */
double gain = lepaute_groupoid_partial_gain(&G);    /* mean admissibility */

/* --- flow equivariance --- */
lepaute_se3_t T_flow;
lepaute_flow_propagate(&T, twist, dt, &T_flow);
double resid = lepaute_flow_equivariance_residual(&T, &g, twist, dt);  /* ~0 */

/* --- capability flags exposed by the MCU build --- */
#if LEPAUTE_MCU_HAS_SIM3 && LEPAUTE_MCU_HAS_CLIFFORD && LEPAUTE_MCU_HAS_GROUPOID
/* all real-geometry families are available in this build */
#endif
```

`ref_gray` and `cur_gray` must be contiguous uint8 grayscale buffers of size `width * height`. The pose matrix `T` / `S` is updated in-place.

The MCU build keeps `lepaute_mcu_core` as a small static library (`se3.c`, `optimization.c`, `realgeom.c`) shared by the demo and the test, so the real-geometry kernels do not duplicate object code in flash.

## 6. Troubleshooting

### C Library Not Found (Python)

Symptom: log message "Native library not found - using pure PyTorch fallback".

- Confirm `liblepaute_core` exists under `core/build/` or `core/`.
- Rebuild the core with the correct platform extension (`.so`, `.dylib`, `.dll`).
- Verify the search paths listed in `geometry.py` match the actual location.
- `python -c "from geometry import _HAS_REALGEOM, has_c_sim3_optimization; print(_HAS_REALGEOM, has_c_sim3_optimization())"` should print `True True` when the real-geometry kernels are loaded. If `_HAS_REALGEOM` is `False` the NumPy/Torch fallbacks are used (all tests still pass).

### Stale CMake Cache

Symptom: `CMake Error: The current CMakeCache.txt directory ... is different than the directory ... where CMakeCache.txt was created`.

Action: reconfigure once with `cmake -S core -B core/build --fresh ...` (same for `mcu/build`).

### High Final Cost / Tracking Failure

- Lower `min_grad_thresh` for low-texture environments.
- Increase pyramid levels or iterations if motion is large.
- Ensure camera intrinsics match the image resolution.
- Supply a realistic `scale_prior` (or object-scale entry) for the scene.

### Sim(3) Tracking Returns log_scale ~ 0

Expected. In the constant-depth photometric model the global pose scale is an exact gauge direction (`d(image) / d(sigma) == 0`), so the solver preserves the scale supplied in `S_init` and refines pose only. Absolute scale is provided by the object-size prior and/or the learned Sim(3) scale head trained with `Sim3SyntheticDataset`.

### Groupoid Tracking Returns partial_gain < 1

Expected for partial symmetry: `partial_gain` is the mean arrow admissibility of the local morphism field (1 = full symmetry). `global_leak = 1 - partial_gain` quantifies how much a global-group model would be wrong on that frame.

### MCU Static-Memory Errors

- Return codes `-2` / `-3` from pyramid creation indicate the static pool is exhausted or already occupied.
- Reduce image resolution or lower `LEPAUTE_MAX_IMAGE_PIXELS` / `LEPAUTE_MAX_PYRAMID_LEVELS` and recompile.
- Ensure only one pair of pyramids is live at a time (the pool supports two concurrent slots).

### YOLO or Refiner Initialization Failure

- Confirm `yolov8n.pt` is reachable and network access is available on first download.
- Place a valid checkpoint at `main/checkpoints/best_model.pth`; absence falls back to random weights.
- On Apple Silicon, ensure `PYTORCH_ENABLE_MPS_FALLBACK=1` is set (handled automatically by the config loader).

### Equivariant Pruning Degrades Accuracy

`apply_equivariant_pruning()` keeps whole representation blocks, so it preserves equivariance exactly, but it does not retrain. Apply a short adaptive fine-tune after pruning (the training loop can be resumed with a small learning rate) and start from `--prune-ratio 0.2` before trying 0.3-0.35.

### Process Hang on Shutdown

- The pipeline uses a multi-stage signal handler. Press Ctrl+C once for graceful exit; repeated presses force `os._exit` if a native extension is blocked.
- Verify the InferenceWorker heartbeat; a stalled worker triggers an automatic halt after the health-check interval.

### Database Lock or Corruption

- `SequenceDataCollector` uses SQLite WAL mode. On abnormal termination, run a manual checkpoint:
  ```sql
  PRAGMA wal_checkpoint(TRUNCATE);
  ```
- Avoid concurrent writers from external processes while the collector is active.
