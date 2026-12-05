# PDL on OpenArm

**A runnable implementation of Physical-Dimensional Latent Space Learning (PDL)** —
turning the PDL method from the accompanying research report into a robot system that
actually runs, reproduces in MuJoCo, and can be measured.

The platform is **OpenArm**, a 7-DOF humanoid arm with open hardware and an official
MuJoCo v2 cell. The repository contains the complete stack: a MuJoCo contact-task
simulator, a Tier-1 physically paired dataset, PDL training with the Dimensional
Equivariance Loss (DEL), a Dimensional Probing Benchmark, a zero-shot force
extrapolation protocol, the full experiment matrix, automated report generation, and
tests.

```
Research report (PDL)  ──►  runnable system  ──►  real data (MuJoCo simulation)
                                             ──►  measurable results (R², selectivity, extrapolation error)
                                             ──►  reproducible documentation (docs/)
```

---

## 1. Why OpenArm

| Candidate platform | Assessment |
|---|---|
| **OpenArm (selected)** | 7-DOF redundant arm, official MuJoCo v2 cell (bimanual + lifter + workbench + cameras), open hardware with torque-control support — exactly the "contact force controllable, measurable, and simulatable" platform PDL needs |
| Galbot S1/G1, RealMan RS-02, Nori L2, Bracket bot | Closed hardware, no public MuJoCo description, impossible to reproduce faithfully |
| Unitree G1/R1, Booster K1, EngineAI PM01 | Full-body humanoid models exist, but 29+ DOF whole-body balance drowns the force-control signal, and force/torque sensing is not modelled |
| Unitree Go2-W, UBTECH Ugot | Wheeled-legged platforms are a poor fit for tabletop contact-force tasks (PDL's target quantity is manipulation contact force) |
| PadBot X3/W3, TurtleBot3, ROSbot 2 | Service/mobile bases with no force-control interface |
| DJI Tello | A drone, unrelated to contact force |
| Custom wheeled tower / trolley | No public kinematics or dynamics model, so third parties cannot reproduce it |

OpenArm's decisive advantage is that **the official MJCF already exists**
(`openarm-mujoco` 2.3.0, Apache-2.0). This project vendors it directly into
`src/pdl_openarm/vendor/openarm_v2/`, so the same model and the same scene can be
rebuilt bit-for-bit on any machine.

---

## 2. System overview

```mermaid
flowchart LR
    subgraph SIM["MuJoCo (OpenArm cell)"]
        A["Force plate<br/>(vertical plate + post)"] --> B["Series-elastic tool (SEA)<br/>k = 2500 N/m, 45 mm stroke"]
        B --> C["Right arm, 7-DOF<br/>computed-torque PD"]
        C --> D["Admittance force control<br/>500 Hz"]
        D --> E["Render cam_side 128×128"]
    end
    E --> F["Tier-1 dataset<br/>24 templates × 8 force setpoints"]
    F --> G["PDL training<br/>L = L_task + β·L_DEL + γ·L_reg"]
    F --> H["Baseline training<br/>task_only / oracle / force_inject"]
    G --> I["Dimensional Probing Benchmark<br/>R²_log, selectivity, p-value"]
    H --> I
    I --> J["Zero-shot extrapolation<br/>Δ_ext, β̂"]
    J --> K["docs/RESULTS.md + figures"]
```

Runtime: 500 Hz control, 1 kHz physics, 30 Hz video, 3.55 s per episode
(1775 control steps, about 44 frames).

---

## 3. Quick start

```bash
cd pdl-openarm
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # or: pip install mujoco torch numpy scipy scikit-learn matplotlib pyyaml pillow

pdl-openarm scene --preview artifacts/scene/preview.png      # build scene + preview
pdl-openarm sim-check --out artifacts/sim/sim_check.json     # force-tracking validation
pdl-openarm collect --out artifacts/data/tier1               # collect data (~8 min)
pdl-openarm train --variant task_only --tag task_only        # baseline
pdl-openarm train --variant pdl_full  --tag pdl_full         # full PDL
pdl-openarm eval --runs artifacts/runs --out artifacts/results
pdl-openarm report --results artifacts/results --out docs/RESULTS.md
```

One-command reproduction (12 variants and ablations):

```bash
python scripts/run_experiments.py
```

---

## 3b. Live demo on this machine

One command opens the OpenArm cell in MuJoCo and puts the model's force reading
next to the simulator's own measurement:

```bash
./demo.sh                  # trained model if a checkpoint exists, else train on screen
./demo.sh --mode train     # watch it learn, then demo the checkpoint it just saved
./demo.sh --mode trained   # demo artifacts/runs/<variant>/checkpoint.pt
./demo.sh --mode trained --headless --record demo.gif    # no display needed
```

`./demo.sh` bootstraps the virtualenv on first use. In `--mode train` the window
opens immediately, training runs in a background thread, and a calibrated
snapshot is swapped into the loop every epoch — so you watch `F_hat` converge
onto the measured force; when training ends the demo continues with the saved
checkpoint. Measured accuracy on the shipped `pdl_full` checkpoint: **within
0.15 N at every setpoint from 4 to 45 N** (0.01-0.15 N), live R² 0.88-0.93,
onset accuracy 97%.

Keys: `q` quit, `space` pause, `w` camera. Full details, options and
troubleshooting: [docs/DEMO.md](docs/DEMO.md).

The repository ships the evaluated results and figures under `artifacts/results/` and
`artifacts/figures/`. The dataset and checkpoints are intentionally not committed;
regenerate them with `collect` and `train`.

---

## 4. Repository layout

```
pdl-openarm/
├── src/pdl_openarm/
│   ├── config.py            # frozen dataclasses for all settings + YAML loading
│   ├── sim/                 # MuJoCo: scene / kinematics / controller / env
│   ├── data/                # schema / collect / pairs / dataset
│   ├── pdl/                 # directions / loss / train / synthetic
│   ├── models/              # encoders / heads
│   ├── demo/                # live MuJoCo demo: estimator / trainer / session / viewer
│   ├── eval/                # probe / benchmark / extrapolate / runner / report
│   ├── vendor/openarm_v2/   # official OpenArm MJCF (Apache-2.0, unmodified)
│   └── cli.py               # pdl-openarm command line
├── demo.sh                  # one-command live MuJoCo demo
├── configs/default.yaml
├── scripts/                 # collect_tier1.py / run_experiments.py / run_pipeline.py
├── tests/                   # unit tests (DEL math, IK, scene, probe, data)
├── docs/                    # full documentation (see below)
└── artifacts/               # generated datasets, checkpoints, results, figures
```

---

## 5. Documentation

| Document | Contents |
|---|---|
| [docs/01_platform.md](docs/01_platform.md) | Platform choice, OpenArm specifications, scene and tool design, reachability analysis |
| [docs/02_architecture.md](docs/02_architecture.md) | Module architecture, data flow, interface contracts |
| [docs/03_method.md](docs/03_method.md) | Section-by-section PDL-to-report mapping (formulas, algorithms, implementation choices) |
| [docs/04_simulation.md](docs/04_simulation.md) | Physics, controller, sensor models, validity criteria |
| [docs/05_data.md](docs/05_data.md) | Data format, Tier-1 pairing, splits, statistics |
| [docs/06_training.md](docs/06_training.md) | Five variants, hyperparameters, checkpoint selection |
| [docs/07_evaluation.md](docs/07_evaluation.md) | Probing benchmark, extrapolation protocol, statistical tests |
| [docs/08_results.md](docs/08_results.md) | Experimental results and interpretation |
| [docs/09_operations.md](docs/09_operations.md) | Installation, reproduction, debugging, performance, real-robot path |
| [docs/DEMO.md](docs/DEMO.md) | Live demo: one-command MuJoCo run, training-on-screen, recording |
| [docs/10_reference.md](docs/10_reference.md) | API and CLI reference |

---

## 6. Results summary (test templates, unseen templates)

| Variant | $R^2_{\log}$ | selectivity (context-calibrated) | $\Delta_{ext}$ | onset acc. |
|---|---|---|---|---|
| `task_only` (baseline, contact detection only) | 0.970 | 0.769 | 0.131 | 1.000 |
| `pdl_posthoc` (frozen encoder, learn $u$ only) | 0.970 | 0.777 | 0.131 | 1.000 |
| `pdl_full` (encoder + $u$) | 0.888 | 0.921 | 0.435 | 1.000 |
| `pdl_null` (+ equal-force cross-context pairs) | 0.879 | **0.932** | 0.455 | 1.000 |
| `oracle` (absolute force labels) | 0.953 | 0.888 | 0.242 | 0.989 |
| `force_inject` (force as input) | **0.999** | 0.798 | **0.040** | 0.989 |

* Simulation layer: force-tracking error **0.12%**, 192/192 episodes valid, SEA and
  contact force agree.
* DEL converges to $10^{-3}$ on the training set: **the representation really does
  become a single log-linear direction within each context**.
* But $R^2$ is already at the ceiling (baseline 0.970). PDL's gain shows up in
  **geometric purity** (selectivity 0.77 → 0.93), not in decodability; extrapolation
  gets *worse* because the visual cue saturates at 31–45 N (report §5.5 failure
  condition 2).
* `force_inject` is strongest, but it needs a force sensor at inference time.

The full analysis is in [docs/08_results.md](docs/08_results.md) and the
automatically generated [docs/RESULTS.md](docs/RESULTS.md).

---

## 7. License

This project's code is Apache-2.0. `src/pdl_openarm/vendor/openarm_v2/` is the
OpenArm MJCF from Enactic, Inc. (Apache-2.0); see
[`src/pdl_openarm/vendor/NOTICE.md`](src/pdl_openarm/vendor/NOTICE.md).

---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
