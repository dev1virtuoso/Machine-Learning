# Lie Equivariant Perception Algebraic Unified Transform Embedding Framework (L.E.P.A.U.T.E. Framework)

## Abstract

L.E.P.A.U.T.E. is a monocular visual pose-estimation framework that combines Lie-group geometry, photometric Levenberg-Marquardt optimisation and equivariant perception in a single system. It provides a high-performance C core for manifold algebra and dense direct alignment, a full Python research pipeline with residual-refinement networks, multi-modal fusion, scale-consistent synthetic training and deployment tooling, and a lightweight pure-C implementation suitable for resource-constrained embedded targets.

The framework models geometric structure at several levels at once rather than assuming a single idealised global symmetry:

- **global group transformations** — SE(3) and Sim(3) exponential/logarithm, adjoints and Jacobians;
- **partial and local symmetry** — Lie groupoid/algebroid structure, where the admissible transformation depends on the object or region it acts on;
- **controllable equivariance** — a tunable soft-equivariance knob with a proven error bound, replacing all-or-nothing strict equivariance;
- **continuous-time geometry** — flow equivariance on one-parameter Lie subgroups for motion, tracking and forecasting;
- **graded geometric representations** — Clifford algebra Cl(3,0) multivectors whose pooling retains orientation and chirality;
- **scale-consistent learning** — Sim(3)-consistent synthetic supervision, manifold batch normalisation and equivariance-aware structured pruning.

Both deployment paths share the identical geometric and optimisation kernels, ensuring numerical consistency across platforms. The standard path implements every capability end-to-end; the MCU path provides a reduced but numerically correct subset of each real-geometry kernel under compile-time static memory, verified by an on-device self-test.

## System Overview

```mermaid
flowchart TB
    subgraph Input
        CAM["Camera Stream / Image Pair / Sim(3) Synthetic Pairs"]
    end

    subgraph Core["Shared C Core (liblepaute_core)"]
        SE3["SE(3) / Sim(3) exp, log, adjoint, Jacobians"]
        LM["Photometric LM Pyramid Solver<br/>SE(3) 8-DoF · Sim(3) 7-DoF"]
        RG["Real-Geometry Kernels<br/>LieBN · Clifford Cl(3,0) · groupoid / algebroid<br/>flow · soft equivariance · pruning mask"]
        SE3 --> LM
        SE3 --> RG
    end

    subgraph Standard["Standard Version (main/)"]
        TRACK["MonocularDirectTracker<br/>direct · Sim(3) · groupoid-partitioned"]
        NET["SE3ResidualRefiner<br/>Clifford + LieBN + soft equivariance"]
        FORE["ManifoldKinematicForecaster<br/>flow-equivariant propagation"]
        FUSE["Pose Fusion + Equivariance Gating"]
        TRAIN["Sim(3)-consistent synthetic training<br/>+ equivariance-aware pruning"]
        TRACK --> FUSE
        NET --> FUSE
        FORE --> FUSE
        TRAIN --> NET
    end

    subgraph MCU["MCU Version (mcu/)"]
        WRAP["Thin C Wrapper + Static Memory"]
        DEMO["Embedded Demo + Real-Geometry Self-Test"]
        WRAP --> DEMO
    end

    CAM --> TRACK
    CAM --> WRAP
    TRACK --> Core
    WRAP --> Core
    Core --> FUSE
    Core --> DEMO
```

The architecture centres on a single shared C library that implements the manifold algebra, the multi-scale photometric Gauss-Newton / Levenberg-Marquardt solver (SE(3) and 7-DoF Sim(3)) and the real-geometry kernels. The standard version builds the complete tracking/refinement/training pipeline on top of this core, while the MCU version exposes a minimal C API that links the same kernels under static memory constraints.

## Geometric Modelling

| Capability | Implementation | Verification |
|---|---|---|
| Manifold algebra and photometric optimisation | SE(3) and true one-parameter-subgroup Sim(3) exp/log/adjoint in the C core; Huber-weighted pyramid LM with diagonal preconditioning and optional photo-affine illumination | `SE3Test`, `OptimizationTest`, `Sim3RefineTest` |
| Partial and local symmetry | Lie groupoid/algebroid kernels (objects, arrows, partial composition, anchor map, admissibility); groupoid-equivariant convolution and gravity-anchored frame partitioning in the tracker | `GroupoidTest`, tracker integration tests |
| Controllable equivariance | Truncated commutant projection of linear maps with threshold `b`, an `alpha` knob, and a proven bound `err <= alpha * b * L`; per-position gating and multi-Lie-group kernel gating | `SoftEquivarianceTest`, module and pipeline tests |
| Continuous-time geometry | Body-frame flow `T(t) = T0 exp(twist t)` with adjoint transport of the generator; flow-equivariant RNN, conv-LSTM and neural ODE | `FlowTest`, forecaster and module tests |
| Graded geometric representations | Clifford Cl(3,0) geometric product, reverse, grade projection, rotor conjugation and chirality-preserving pooling; graded feature lifting in the refiner | `CliffordTest`, module tests |
| Scale-consistent learning | Sim(3)-consistent synthetic pairs from exact planar homographies, closure/inverse/continuity losses, and a 7-DoF photometric refinement solver | `Sim3Test`, training-loop tests |
| Manifold-native training and deployment | LieBN (Karcher mean, tangent-space statistics, geodesic running mean) and equivariance-aware structured pruning of whole channel groups | `LieBNTest`, `PruneTest`, MCU self-test |

## Features and Capabilities

- SE(3) and Sim(3) Lie-group primitives: exponential and logarithmic maps, adjoint representations, SO(3) left Jacobians and a true one-parameter-subgroup Sim(3) exponential with numerically stable small-scale / small-angle branches.
- Real-geometry kernels in the shared C core: Lie groupoid/algebroid, flow propagation, Clifford Cl(3,0), LieBN, truncated soft-equivariance projection and equivariant pruning masks.
- Photometric pose refinement on image pyramids with Huber robust loss, optional photo-affine illumination parameters, diagonal preconditioning of the (SE(3) 8x8 / Sim(3) 7x7) Hessian.
- Dual memory models in the shared core: dynamic allocation for desktop use and compile-time static buffers (`LEPAUTE_STATIC_MEM`) for embedded targets.
- Standard pipeline: dense direct tracking with ORB+PnP fallback, Sim(3) tracking, groupoid-partitioned tracking, asynchronous deep residual refinement (Clifford + LieBN + soft equivariance), object-scale priors and manifold kinematic forecasting with flow-equivariant propagation.
- Scale-consistent synthetic training with closure/inverse/continuity losses and optional post-training equivariant pruning.
- Live visualisation: `detailedgui` keeps the original HUD + trajectory map, while [`visualize.py`](visualize.py) is a realtime **Live Geometry** demo that draws pose-verified feature correspondences, a triangulated 3D landmark cloud and the SE(3) camera path/pose with orbit, pause, reset and PNG-snapshot controls. It supports a zero-setup procedural feed, webcam input and a clip as input, and never records an MP4. See [`VISUALIZATION.md`](VISUALIZATION.md).
- MCU pipeline: pure C, zero heap allocation, reduced pyramid depth and iteration counts, a constant-depth monocular prior and an on-device self-test covering every real-geometry capability family.
- Cross-language consistency: Python ctypes bindings and the embedded C API call the identical geometric and optimisation routines; the Python test suite cross-checks the Torch/NumPy fallbacks against the native kernels.

## Verification

The complete acceptance gate for both deployment paths is one command:

```bash
./scripts/run_all_tests.sh
```

It builds the shared C core and the MCU target and runs:

- **C core** — 52 GoogleTest cases covering the SE(3) algebra, the photometric solvers, Sim(3) refinement and every real-geometry kernel family;
- **MCU** — the static-memory build, the on-device real-geometry self-test and the MCU unit test;
- **standard Python layer** — 101 unittest cases across the regression, real-geometry, network and integration suites.

## Getting Started

See [`USAGE.md`](USAGE.md) for installation, CLI flags, the Python/C APIs and the MCU flow, and [`DEVELOPMENT.md`](DEVELOPMENT.md) for the integration/extension guide and parameter reference.

For an instant visual demo, run `.venv/bin/python visualize.py` from this
directory; see [`VISUALIZATION.md`](VISUALIZATION.md) for camera/video sources
and controls.

## Repository Layout

```text
L.E.P.A.U.T.E./
├── README.md · USAGE.md · DEVELOPMENT.md · VISUALIZATION.md   project documentation (English)
├── core/                                  shared C core (SE(3)/Sim(3) + real-geometry kernels) and GoogleTest suite
├── main/                                  standard Python pipeline (tracking, refiner, training, CLI, tests)
├── visualize.py · visualization/          realtime correspondence + 3D geometry demo (OpenCV HighGUI + PIL)
├── tests/test_visualization.py            visualiser acceptance tests
├── mcu/                                   pure-C static-memory target, demo and on-device self-test
├── assets/                                dataset conversion and Hugging Face Hub helpers
├── scripts/run_all_tests.sh               one-command acceptance gate for both deployment paths
├── src/lepaute/                           installable package shim (uv_build)
├── pyproject.toml · requirements.txt · uv.lock
└── LICENSE                                MIT
```

Generated artifacts (`.venv/`, `core/build/`, `mcu/build/`, `*.db`, `*.pt`, checkpoints, `trajectory.csv`, `__pycache__/`) are covered by `.gitignore` and never need to be committed; the acceptance script rebuilds everything from source.

## License

MIT License.

## Contributors

### PyCon HK 2025

* Primary contributor: [shz2](https://twitter.com/shivvor2)
* Special thanks to: [BenBenCHAK](https://github.com/BenBenCHAK), [usertam](https://github.com/usertam)

## References

This project is an implementation of [Wu, C. (2025). Lie Equivariant Perception Algebraic Unified Transform Embedding Framework (L.E.P.A.U.T.E. Framework): Achieving Precise Modeling of Geometric Transformations. Document Identification Code: 20250501_01.](https://github.com/dev1virtuoso/Documentation/blob/main/dev1virtuoso/Research/2025/05_2025/20250501/20250501_01.md)

The research directions implemented here follow the equivariance literature: Lie groupoid / Lie algebroid equivariant networks, tunable soft equivariance with projection-based bounds, flow-equivariant recurrent models and steerable neural ODEs, Clifford-algebra / geometric-algebra networks with chirality-preserving pooling, Sim(3)-consistent synthetic category-level 6D pose estimation, Lie-group batch normalisation, and equivariance-aware structured pruning for edge deployment. Mathematical conventions, the C/Python API contract and the numerical guarantees are described in [`USAGE.md`](USAGE.md) and [`DEVELOPMENT.md`](DEVELOPMENT.md) and in the module docstrings.

[Dataset](https://huggingface.co/datasets/dev1virtuoso/lepaute-dataset)
