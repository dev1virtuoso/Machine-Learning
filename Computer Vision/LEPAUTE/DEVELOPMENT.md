# Development and Integration Guide

## 1. Overview

L.E.P.A.U.T.E. is organised in three layers that share one numerical contract:

| Layer | Path | Contents |
|---|---|---|
| Shared C core | `core/` | SE(3) and Sim(3) Lie-group primitives; photometric pyramid LM (SE(3) and 7-DoF Sim(3)); real-geometry kernels: LieBN, Clifford Cl(3,0), Lie groupoid/algebroid, flow, soft equivariance, pruning mask |
| Standard (Python) | `main/` | full monocular pipeline, geometry/equivariance math layer (`real_geometry.py`), network layer (`real_nets.py`), training, pruning, GUI, CLI |
| MCU (pure C) | `mcu/` | minimal static-memory wrapper that calls the same core under `LEPAUTE_STATIC_MEM`, plus a reduced-but-correct subset of every real-geometry capability and an on-device self-test |

Both front-ends share identical mathematical behaviour. The Python layer binds the native kernels through ctypes and falls back to NumPy/Torch only when a symbol is unavailable, so the code is testable on machines without a compiler.

### 1.1 Source map

| File | Responsibility |
|---|---|
| `core/include/se3.h`, `core/src/se3.c` | SE(3) exp/log/adjoint, SO(3) left Jacobians |
| `core/include/optimization.h`, `core/src/optimization.c` | pyramid photometric LM; SE(3) 8x8 and Sim(3) 7x7 solvers |
| `core/include/realgeom.h`, `core/src/realgeom.c` | real-geometry kernels (Sim(3), LieBN, Clifford, groupoid/algebroid, flow, soft equivariance, pruning mask) |
| `core/tests/` | GoogleTest suites for SE(3), optimisation, Sim(3) refinement and real geometry |
| `main/geometry.py` | ctypes bindings + Torch fallbacks for the core |
| `main/real_geometry.py` | real-geometry math/utility layer (torch + numpy) |
| `main/real_nets.py` | network building blocks (Clifford, LieBN, soft equivariance, groupoid convolution, flow RNN/LSTM/ODE) |
| `main/models.py` | `SE3ResidualRefiner` (Clifford/LieBN/soft-equivariance/Sim(3) wired in), ONNX/quantisation, pruning/report API |
| `main/vision_tracking.py` | direct tracker (SE(3)/Sim(3)/groupoid), YOLO, flow-equivariant forecaster |
| `main/pipeline_and_config.py` | config, camera stream, dataset, collector, training loop (Sim(3) consistency), synthetic data |
| `main/main.py` | CLI, fusion pipeline, GUI/trajectory map, inference worker |
| `mcu/include/lepaute.h`, `mcu/include/lepaute_realgeom.h` | MCU API |
| `mcu/src/*.c`, `mcu/tests/test_realgeom_mcu.c` | demo, real-geometry self-test, MCU unit test |

## 2. Parameters That Must Be Set Manually

### Shared core / MCU (`lepaute_cfg_t` / `lepaute_gn_config_t`)

| Parameter | Type | Typical range | Description |
|---|---|---|---|
| `K.fx`, `K.fy` | float | camera focal length | Horizontal / vertical focal length in pixels |
| `K.cx`, `K.cy` | float | image centre | Principal point |
| `gn.num_levels` | int | 2-4 | Pyramid levels (lower = faster, less accurate) |
| `gn.max_iters_per_level` | int | 4-10 | LM iterations per level |
| `gn.huber_delta` | double | 5-15 | Huber robust threshold |
| `gn.min_grad_thresh` | double | 4-25 | Minimum squared gradient magnitude to accept a pixel |
| `scale_prior` | float | object size in metres | Constant depth prior used when no depth map is supplied |

### Standard Python layer (`LepauteConfig`)

| Parameter | Source | Notes |
|---|---|---|
| `fx/fy/cx/cy` | `camera_config.json` or env `LEPAUTE_CAMERA_CONFIG_PATH` | Falls back to 250/250/160/120 |
| `object_scales` | `object_config.json` or env `LEPAUTE_OBJECT_CONFIG_PATH` | Metric scale priors per class |
| `pyramid_levels` / `gn_max_iter` | constructor or `--perf` flag | Overridden by LOW/MEDIUM/HIGH profiles |
| `device` | auto-detected (CUDA -> MPS -> CPU) | Can be forced via environment |
| `data_store` | path to SQLite file | Default `lepaute_data.db` |
| `enable_real_geometry` | constructor / `--real-geometry` | Master switch (default `True`) |
| `soft_equivariance_alpha` / `soft_equivariance_threshold` | constructor | Equivariance knob `alpha` and projection truncation `b` (default 0.5 / 0.1) |
| `liebn_momentum` | constructor | LieBN running-stat momentum (default 0.1) |
| `groupoid_max_objects` | constructor | Groupoid object cap (default 32) |
| `flow_dt` | constructor | Nominal time step of flow propagation (default 1/30 s) |
| `enable_sim3_tracking` | constructor / `--sim3-tracking` | 7-DoF Sim(3) pyramid LM per frame |
| `sim3_consistency_weight` | constructor / `--sim3-consistency` | Closure/inverse/continuity loss weight |
| `equivariant_prune_ratio` | constructor / `--prune-ratio` | Post-training structured-pruning ratio |
| `synthetic_sim3` | constructor | Synthetic-only training switch |

Any of these values left at the compiled-in defaults will produce incorrect metric scale or poor convergence on a real camera.

## 3. High-Level Integration Tutorial

### 3.1 Linking the shared C core

```cmake
# In your project's CMakeLists.txt
add_subdirectory(path/to/lepaute/core)
target_link_libraries(your_target PRIVATE lepaute_core)
target_include_directories(your_target PRIVATE
    path/to/lepaute/core/include)
```

For a pure MCU build that must not use the heap:

```cmake
target_compile_definitions(your_target PRIVATE LEPAUTE_STATIC_MEM)
# Optionally tighten the static pool size
target_compile_definitions(your_target PRIVATE
    LEPAUTE_MAX_IMAGE_PIXELS=19200)   # e.g. 160x120
```

`core/src/realgeom.c` is allocation-free and VLA-free, so it links under `LEPAUTE_STATIC_MEM` as-is. It keeps a ~64 KB static Jacobi workspace used only by `lepaute_soft_equivariance_project`; budget that RAM on a deeply embedded target (the rest of the kernels are stack-only).

### 3.2 Calling the MCU API from C/C++

```c
#include "lepaute.h"
#include "lepaute_realgeom.h"

lepaute_cfg_t cfg;
lepaute_default_cfg(&cfg);

cfg.K.fx = 320.0f; cfg.K.fy = 320.0f;
cfg.K.cx = 160.0f; cfg.K.cy = 120.0f;
cfg.scale_prior = 1.5f;
cfg.gn.num_levels          = 2;
cfg.gn.max_iters_per_level = 6;
cfg.gn.min_grad_thresh     = 5.0;

/* SE(3) path */
lepaute_se3_t T;
lepaute_se3_identity(&T);
double cost = lepaute_refine(ref_gray, cur_gray, width, height, &cfg, &T);
double xi[6];
lepaute_xi_from_se3(&T, xi);          /* xi = [tx, ty, tz, wx, wy, wz] */

/* Sim(3) path (scale gauge-pinned; supply the metric scale yourself) */
lepaute_sim3_t S;
lepaute_sim3_identity(&S);
double sim3_cost = lepaute_mcu_refine_sim3(ref_gray, cur_gray, width, height, &cfg, &S);
double log_scale = log(lepaute_sim3_scale(&S));

/* on-device verification of every real-geometry capability */
if (lepaute_mcu_realgeom_selftest() != 0) { /* a kernel check failed */ }
```

The function returns the final average photometric cost. Values below approximately 80 indicate good alignment for typical 8-bit imagery.

### 3.3 Calling the core from Python (standard layer)

```python
from geometry import lm_refine_pose_pyramid, lm_refine_sim3_pose_pyramid
from geometry import has_c_optimization, has_c_sim3_optimization
import numpy as np

assert has_c_optimization(), "C core not loaded"

# SE(3)
xi, score = lm_refine_pose_pyramid(
    ref_gray, cur_gray,
    fx=320.0, fy=320.0, cx=160.0, cy=120.0,
    num_levels=3, max_iters=10, scale_prior=1.5, min_grad_thresh=5.0
)

# Sim(3) 7-DoF (returns the refined matrix, its tangent, log-scale, score)
if has_c_sim3_optimization():
    S, xi6, log_scale, score = lm_refine_sim3_pose_pyramid(
        ref_gray, cur_gray, 320.0, 320.0, 160.0, 120.0,
        num_levels=3, max_iters=10
    )
```

### 3.4 Using the real-geometry kernels directly

```python
import torch
from real_geometry import (
    sim3_exp, sim3_log, sim3_mul, sim3_inv, sim3_adjoint, sim3_consistency_residual,
    so3_geodesic_mean, liebn_normalize_so3, LieBNStats,
    clifford_product, clifford_rotate, clifford_pool, clifford_chirality,
    LieGroupoid, build_groupoid_from_partitions,
    flow_propagate, flow_equivariance_residual, flow_equivariant_update,
    soft_equivariance_blend, soft_equivariance_bound,
    project_weights_onto_equivariant_subspace,
    Sim3SyntheticDataset, sim3_consistency_loss,
    structured_prune_equivariant, HAS_C_REALGEOM,
)

# Sim(3): true matrix exponential, exp(Ad_S xi) == S exp(xi) S^-1
xi = torch.zeros(1, 7); S = sim3_exp(xi)
Ad_xi = torch.bmm(sim3_adjoint(S), xi.unsqueeze(-1)).squeeze(-1)
lhs = sim3_exp(Ad_xi)
rhs = S @ sim3_exp(xi) @ torch.linalg.inv(S)
assert torch.allclose(lhs, rhs, atol=1e-6)

# LieBN on manifold-valued features
R = so3_geodesic_mean(torch.eye(3).expand(8, 3, 3))      # (3,3) Karcher mean
R_norm, mean, var = liebn_normalize_so3(R_batch)          # tangent mean ~0, var ~1

# Clifford: orientation-preserving aggregation
mv = clifford_pool(clifford_batch, dim=0)                 # (8,) every grade survives
chirality = clifford_chirality(clifford_batch)            # signed (0 for achiral)

# Flow: T(t) = T0 * exp(twist t) commutes with the global group action
T_t = flow_propagate(T0, twist, dt)
print(flow_equivariance_residual(T0, g, twist, dt))       # <= 1e-12

# Soft equivariance: project a weight matrix onto the commutant of a generator
W_proj, residual = project_weights_onto_equivariant_subspace(W, [G], threshold=0.1)
```

### 3.5 Embedding the full Python pipeline

```python
from pipeline_and_config import LepauteConfig, DisplayMode
from main import run_pipeline

cfg = LepauteConfig(
    data_store="/path/to/your.db",
    enable_real_geometry=True,
    soft_equivariance_alpha=0.5,
    # fx/fy/cx/cy from camera_config.json or set explicitly
)
cfg.performance_mode = "medium"   # or "low" / "high"

results = run_pipeline(
    cfg,
    display_mode=DisplayMode.HEADLESS,
    unlimited=True,
    save_json=True,
    mock=False          # True = synthetic frames, no camera needed
)
```

### 3.6 Scale-consistent synthetic training

```python
from pipeline_and_config import LepauteConfig, build_sim3_training_datasets, train_sequence_loop
from models import SE3ResidualRefiner

cfg = LepauteConfig(device="cpu", synthetic_sim3=True,
                    sim3_consistency_weight=0.5, equivariant_prune_ratio=0.3)
train_ds, val_ds = build_sim3_training_datasets(cfg, length=128, seed=0)

model = SE3ResidualRefiner(cfg)
train_loss, val_loss = train_sequence_loop(
    model, train_ds, val_ds, cfg, epochs=10, checkpoint_dir="checkpoints"
)
print(model.last_prune_report)          # filled when equivariant_prune_ratio > 0
```

`Sim3SyntheticDataset` renders each pair with the exact planar homography `H = K (sR + t n^T / Z0) K^-1` and returns the ground-truth Sim(3) pose, the SE(3) tangent, the log-scale and a scale prior. The consistency loss enforces composability `S_pred S_gt^-1 ~ I`, invertibility and temporal continuity, so the refiner learns metric scale from simulation alone. `train_sequence_loop` also accepts ordinary 6-tuple batches and mixed dict batches.

### 3.7 Equivariance-aware structured pruning (edge deployment)

```python
report = model.apply_equivariant_pruning(0.3)
# {"total_params": ..., "pruned_params": ..., "reduction": 0.3, "groups_kept": ...}
```

Whole channel groups are removed, so the group action stays block structured and equivariance is preserved by construction. Apply a short fine-tune afterwards (the training loop can be resumed from the checkpoint). The acceptance suite demonstrates ~34% parameter reduction on the refiner's pruneable chains and >50% on the `CliffordEquivariantNet` benchmark at ratio 0.5.

### 3.8 Building and testing both paths

```bash
# C core + C/C++ unit tests
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release
cmake --build core/build -j4
ctest --test-dir core/build --output-on-failure

# MCU static-memory target + unit test + demo
cmake -S mcu -B mcu/build -DCMAKE_BUILD_TYPE=Release
cmake --build mcu/build -j4
ctest --test-dir mcu/build --output-on-failure
./mcu/build/lepaute_mcu

# Python standard layer (four suites)
cd main
python -m unittest test_module.py test_real_geometry.py test_real_nets.py test_integration.py
```

`./scripts/run_all_tests.sh` wraps all of the above in one command.

### 3.9 Reference MCU demo build

```bash
cd mcu
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/lepaute_mcu
```

On macOS the linker flag `--gc-sections` is automatically omitted; on other platforms it is applied for size reduction. The MCU CMake target builds a small static library `lepaute_mcu_core` (`se3.c`, `optimization.c`, `realgeom.c`) shared by the demo and the test binary.

## 4. Extending the Framework

- **New Lie-group kernel** - add the declaration to `core/include/realgeom.h`, the C implementation to `core/src/realgeom.c` (no heap/VLAs), a GoogleTest case in `core/tests/test_realgeom.cpp`, the ctypes binding in `main/geometry.py` (guarded by `_HAS_REALGEOM`) and a NumPy/Torch fallback + test in `main/real_geometry.py`. The MCU self-test exercises every kernel family, so keep the reduced scalar path in `mcu/src/lepaute_realgeom.c` in sync.
- **New equivariant layer** - add the `nn.Module` to `main/real_nets.py`, a test to `main/test_real_nets.py`, and wire it into `SE3ResidualRefiner` behind a `getattr(config, ...)` knob so the baseline behaviour is recoverable with `enable_real_geometry=False`.
- **New partial-symmetry task** - build a `LieGroupoid` with `build_groupoid_from_partitions`, feed it to `LieGroupoidConv2d` (batched arrow messages) or `MonocularDirectTracker.track_groupoid`, and report `partial_gain` / `global_leak` alongside the metric.
- **Numerical conventions** - SE(3) tangent `[tx, ty, tz, wx, wy, wz]`, Sim(3) tangent `[rho_x, rho_y, rho_z, phi_x, phi_y, phi_z, sigma]`, radians everywhere in the kernels, `float32` batch-first tensors in Python, `double` in C. Keep the public Python/C contracts stable (the full C API is declared in `core/include/realgeom.h` and documented in the module docstrings).

## 5. High-Level Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `ld: unknown options: --gc-sections` | AppleClang does not accept the flag | Ensure CMakeLists.txt contains `if(NOT APPLE)` around the flag (already present in the shipped file) |
| `CMakeCache.txt directory ... is different` | Stale build cache from another checkout | Reconfigure once with `--fresh` (e.g. `cmake -S core -B core/build --fresh ...`) |
| Final cost remains > 250 | Incorrect intrinsics or scale_prior | Verify `fx/fy/cx/cy` match the real camera; set `scale_prior` to the approximate object distance in metres |
| `C optimization symbols not available` | `liblepaute_core` not found by `geometry.py` | Build the core first and ensure the resulting shared library is on the search path |
| `_HAS_REALGEOM == False` in Python | Shared library predates the real-geometry kernels | Rebuild `core/build`; the NumPy/Torch fallbacks keep every test green meanwhile |
| `has_c_sim3_optimization() == False` | `optimization.c` Sim(3) solver not in the loaded library | Rebuild the core after pulling the Sim(3) solver |
| Sim(3) `log_scale` stays 0 | Constant-depth scale gauge | Expected; supply the metric scale via the object prior or the learned scale head |
| `partial_gain < 1` from groupoid tracking | The scene really has partial symmetry | Expected; this is the signal that a global-group model would leak |
| Pruned model accuracy drops | No fine-tune after pruning | Resume training for a few epochs at a small LR; start from ratio 0.2 |
| Static-memory pyramid allocation returns -2 / -3 | Image larger than `LEPAUTE_MAX_IMAGE_PIXELS` or two pyramids already allocated | Increase the compile-time constant or free the previous pyramid before allocating another |
| Tracking score collapses after a few frames | Scale drift or illumination change | Enable photo-affine parameters (default) and keep `scale_prior` updated via the kinematic forecaster |
| Python process hangs on Ctrl+C | InferenceWorker still running | Press Ctrl+C three times; the third press forces `os._exit` |
| MPS / CUDA out-of-memory | High-resolution frames + large pyramid | Switch to `PerformanceMode.LOW` or reduce `orig_h` / `orig_w` |

When integrating into a production system, always validate the photometric cost on a short recorded sequence before enabling live camera input. A sudden jump in cost usually indicates a change in lighting or an incorrect depth prior rather than a failure of the SE(3)/Sim(3) solver itself. For the real-geometry components, validate in this order: (1) `ctest` on the C core and MCU, (2) the four Python suites, (3) a mock `run_pipeline` run with `--real-geometry`, (4) the same run with `--sim3-tracking`, and only then a recorded real sequence.
