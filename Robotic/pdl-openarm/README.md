# PDL on OpenArm + Galbot gripper

**A runnable implementation of Physical-Dimensional Latent Space Learning (PDL)** —
turning the PDL method from the accompanying research report into a robot system that
actually runs, reproduces in MuJoCo, and can be measured.

The platform is an **OpenArm** 7-DOF arm carrying a **Galbot parallel-jaw gripper**.
Two soft **silicone pads** bonded to the inner faces of the gripper fingers are the
compliant force transducer: the gripper closes on a standing block, the pads compress,
and a camera sees the deformation. The same gripper still grasps normally — measuring
force no longer needs a dedicated probe or a pushed force plate. The repository
contains the complete stack: a MuJoCo grasp-task simulator, a Tier-1 physically
paired dataset, PDL training with the Dimensional Equivariance Loss (DEL), a
Dimensional Probing Benchmark, a zero-shot force extrapolation protocol, the
experiment matrix, automated report generation, a live demo, and tests.

```
Research report (PDL)  ──►  runnable system  ──►  real data (MuJoCo simulation)
                                             ──►  measurable results (R², selectivity, extrapolation error)
                                             ──►  reproducible documentation (docs/)
```

---

## 1. Why this platform

| Candidate platform | Assessment |
|---|---|
| **OpenArm (selected arm)** | 7-DOF redundant arm, official MuJoCo v2 cell (bimanual + lifter + workbench + cameras), open hardware with torque-control support — exactly the "contact force controllable, measurable, and simulatable" platform PDL needs |
| **Galbot gripper (selected end-effector)** | official public MJCF/URDF description (Apache-2.0) with a driven hinge, four-bar finger coupling and real collision meshes; the fingers have flat inner faces that take the silicone pads, and the 0–0.12 m opening is enough for a 60 mm object |
| Galbot S1/G1 whole robot, RealMan RS-02, Nori L2 | closed hardware or no public MuJoCo description; a full-body humanoid's 29+ DOF balance drowns the force signal |
| Unitree G1/R1, Booster K1, EngineAI PM01 | full-body humanoid models exist, but force/torque sensing is not modelled |
| PadBot X3/W3, TurtleBot3, ROSbot 2 | service/mobile bases with no force-control interface |
| Dedicated SEA probe + force plate (previous version) | accurate, but the probe occupies the flange: the arm cannot grasp. Replaced by the silicone-on-gripper design |

The OpenArm cell is vendored (`openarm-mujoco` 2.3.0, Apache-2.0) and the Galbot
gripper is vendored from
[GalaxyGeneralRobotics/galbot_one_golf_description](https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description)
(Apache-2.0), both under `src/pdl_openarm/vendor/`, so the same scene can be rebuilt
bit-for-bit on any machine.

---

## 2. System overview

```mermaid
flowchart LR
    subgraph SIM["MuJoCo (OpenArm cell + Galbot gripper)"]
        A["Standing block<br/>(rigid, free joint)"] --> B["Silicone pads on the<br/>inner finger faces<br/>k = 4.7 kN/m per pad"]
        B --> C["Galbot parallel-jaw gripper<br/>(official MJCF, hinge 0-1.703 rad)"]
        C --> D["OpenArm right arm, 7-DOF<br/>computed-torque PD"]
        D --> E["Grip-force servo<br/>500 Hz"]
        E --> F["Render cam_grasp 128×128"]
    end
    F --> G["Tier-1 dataset<br/>24 templates × 8 grip-force setpoints"]
    G --> H["PDL training<br/>L = L_task + β·L_DEL + γ·L_reg"]
    G --> I["Baseline training<br/>task_only / oracle / force_inject"]
    H --> J["Dimensional Probing Benchmark<br/>R²_log, selectivity, p-value"]
    I --> J
    J --> K["Zero-shot extrapolation<br/>Δ_ext, β̂"]
    K --> L["docs/RESULTS.md + figures"]
```

Episode: `settle → traverse → approach (pre-close) → close (force ramp) → hold →
lift → lower → release → retract`. Runtime: 500 Hz control, 1 kHz physics,
~4.25 s per episode, 30 Hz frame recording.

---

## 3. Quick start

```bash
cd pdl-openarm
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # or: pip install mujoco torch numpy scipy scikit-learn matplotlib pyyaml pillow

pdl-openarm scene --preview artifacts/scene/preview.png      # build scene + preview
pdl-openarm sim-check --out artifacts/sim/sim_check.json     # grip-force tracking validation
pdl-openarm collect --out artifacts/data/tier1               # collect data
pdl-openarm train --variant task_only --tag task_only        # baseline
pdl-openarm train --variant pdl_full  --tag pdl_full         # full PDL
pdl-openarm eval --runs artifacts/runs --out artifacts/results
pdl-openarm report --results artifacts/results --out docs/RESULTS.md
```

One-command reproduction (variants and ablations):

```bash
python scripts/run_experiments.py
```

---

## 3b. Live demo on this machine

One command opens the OpenArm + Galbot gripper in MuJoCo, grasps the block, lifts
it, and shows the model's grip-force reading next to the simulator's own measurement:

```bash
./demo.sh                  # trained model if a checkpoint exists, else train on screen
./demo.sh --mode train     # watch it learn, then demo the checkpoint it just saved
./demo.sh --mode trained   # demo artifacts/runs/<variant>/checkpoint.pt
./demo.sh --mode trained --headless --record demo.gif    # no display needed
```

`./demo.sh` bootstraps the virtualenv on first use. Keys: `q` quit, `space` pause,
`w` camera. Full details: [docs/DEMO.md](docs/DEMO.md).

---

## 4. Hardware: Galbot gripper + silicone pads

| Item | Value | Source |
|---|---|---|
| Gripper | Galbot two-finger parallel jaw, drive hinge 0–1.703 rad, opening 0–0.12 m, TCP 0.1465 m | official description, vendored |
| Gripper servo | position, kp 200, kv 0.35; torque limit raised to 12 N·m so 45 N grip is reachable | vendored + config |
| Silicone pad | 26 × 18 × 12 mm, Shore 00-30, k = 4.7 kN/m per pad, stroke 6.5 mm | `docs/SILICONE.md` |
| Grip force | F = k·(x_left + x_right); 4–45 N setpoints → 0.43–4.8 mm per pad | measured in sim |
| Grasp object | rigid block 60 × 30 × 160 mm, 0.12 kg, standing on the cell table | `env.scene.object` |

Concrete Taobao-available silicone products (shop/listing names, hardness grades,
12 mm custom thickness, 3M backing) are listed in
[docs/SILICONE.md](docs/SILICONE.md).

---

## 5. Repository layout

```
pdl-openarm/
├── src/pdl_openarm/
│   ├── config.py            # frozen dataclasses for all settings + YAML loading
│   ├── sim/                 # MuJoCo: scene / kinematics / controller / env
│   ├── data/                # schema / collect / pairs / dataset
│   ├── pdl/                 # directions / loss / train / synthetic
│   ├── models/              # encoders / heads
│   ├── eval/                # probe / benchmark / extrapolate / runner / report
│   ├── demo/                # live MuJoCo demo: estimator / trainer / session / viewer
│   ├── vendor/openarm_v2/   # official OpenArm MJCF (Apache-2.0, unmodified)
│   ├── vendor/galbot_gripper/  # official Galbot gripper MJCF + meshes (Apache-2.0)
│   └── cli.py               # pdl-openarm command line
├── configs/default.yaml
├── scripts/                 # collect_tier1.py / run_experiments.py / run_pipeline.py / vendor_galbot_gripper.py
├── tests/                   # unit tests (DEL math, IK, scene, probe, data, demo)
├── docs/                    # full documentation (see below)
└── artifacts/               # generated datasets, checkpoints, results, figures
```

---

## 6. Documentation

| Document | Contents |
|---|---|
| [docs/01_platform.md](docs/01_platform.md) | Platform choice, Galbot gripper, silicone pads, scene and task design |
| [docs/02_architecture.md](docs/02_architecture.md) | Module architecture, data flow, interface contracts |
| [docs/03_method.md](docs/03_method.md) | Section-by-section PDL-to-report mapping (formulas, algorithms, implementation choices) |
| [docs/04_simulation.md](docs/04_simulation.md) | Physics, grip-force servo, sensor model, validity criteria, real-time replay |
| [docs/05_data.md](docs/05_data.md) | Data format, Tier-1 pairing, splits, statistics |
| [docs/06_training.md](docs/06_training.md) | Variants, hyperparameters, checkpoint selection |
| [docs/07_evaluation.md](docs/07_evaluation.md) | Probing benchmark, extrapolation protocol, live scoring |
| [docs/08_results.md](docs/08_results.md) | Experimental results and interpretation |
| [docs/09_operations.md](docs/09_operations.md) | Installation, reproduction, debugging, performance, real-robot path |
| [docs/10_reference.md](docs/10_reference.md) | API and CLI reference |
| [docs/DEMO.md](docs/DEMO.md) | Live demo: one-command MuJoCo run, training-on-screen, recording |
| [docs/SILICONE.md](docs/SILICONE.md) | Silicone pad specification, stiffness, Taobao purchasing guide |

---

## 7. Results (Galbot gripper + silicone pads, 24 epochs + ablations)

`python scripts/run_experiments.py` trains 5 variants and 7 ablations for 24 epochs
and evaluates all 12 on the test templates (unseen). Full tables and discussion:
[docs/08_results.md](docs/08_results.md), machine-generated
[docs/RESULTS.md](docs/RESULTS.md).

| Variant | R²_log | R²(uᵀz) | Δ_ext | onset acc. |
|---|---|---|---|---|
| `task_only` | 0.827 | −0.258 | 0.745 | 0.644 |
| `pdl_posthoc` | 0.827 | −0.172 | 0.745 | 0.644 |
| `pdl_full` | 0.755 | −0.141 | 0.680 | 0.633 |
| `oracle` | 0.748 | −0.028 | 0.301 | 0.700 |
| `force_inject` | **0.999** | **0.205** | **0.027** | 0.700 |
| `pdl_dim2` (ablation) | 0.895 | −0.148 | 0.630 | 0.644 |
| `pdl_beta_1.0` (ablation) | 0.873 | −0.071 | 0.446 | 0.633 |
| `pdl_beta_0.03` (ablation) | 0.462 | −0.020 | 1.152 | 0.633 |

Grip force is decodable from pixels (full-latent probe R²_log ≈ 0.75–0.90), but the
PDL single direction does not transfer across templates on this softer visual cue:
projection R² is negative for every vision-only variant. `force_inject` remains the
ceiling and still needs a force sensor. Details and next steps in
[docs/08_results.md](docs/08_results.md).

---

## 8. License

This project's code is Apache-2.0. `src/pdl_openarm/vendor/openarm_v2/` is the
OpenArm MJCF from Enactic, Inc. (Apache-2.0); `src/pdl_openarm/vendor/galbot_gripper/`
is the Galbot gripper description from GalaxyGeneralRobotics (Apache-2.0); see the
`NOTICE.md` files in each vendor directory.

---

[![](https://img.shields.io/badge/powered_by-dsh-4D6BFE?style=flat-square&logo=deepseek&logoColor=white)](https://github.com/deepseek-ai/deepseek-harness)
