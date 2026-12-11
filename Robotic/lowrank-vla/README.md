# LowRank-VLA

**Low-rank action linearization and LoRA rank budgets for cross-embodiment VLA
adaptation — evaluated on the OpenArm v2 MuJoCo digital twin and shipped with a
real-robot deployment path.**

[![CI](.github/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![OpenArm v2](https://img.shields.io/badge/embodiment-OpenArm%20v2-orange.svg)](docs/OPENARM.md)
[![MuJoCo](https://img.shields.io/badge/sim-MuJoCo%203.8-purple.svg)](docs/OPENARM.md)

A frozen vision-language-action model, a **rank-`r_p` linear projection** into a
new robot's joint space, and a **rank-`r_l` LoRA residual**. This repository
contains the theory of how the two ranks trade off, a **real-embodiment backend
on the official OpenArm v2 MJCF** (real joint limits, inertias, collision
geometry, actuator force limits, official OpenArm Cell camera), the full
adaptation pipeline, a **deployable TorchScript bundle + OpenArm CAN runner**,
and the scripts that reproduce every number below.

```bash
pip install -e ".[dev,openarm]" && lvla openarm-check && make quickstart
```

---

## TL;DR

- **Theory.** The adapted action head is `P W_c + B A`, so its rank is at most
  `r_p + r_l`. That gives a hard rank-budget lower bound (Eckart–Young) and an
  *irreducible floor*: whatever part of the embodiment operator is not a
  function of the canonical action can never be absorbed by the projection and
  must be paid for in LoRA rank.
- **Diagnostic.** The floor is measurable *before* adaptation through a single
  scalar, `rho = ||M(I-Q)||²/||M||²`, the fraction of the ideal map outside the
  6-D canonical row space.
- **Real embodiment.** On the official OpenArm v2 MuJoCo twin (7-DoF, real
  limits/inertias/collisions/actuators, OpenArm Cell camera), `rho` is measured
  to be **0.962** — the same regime as the analytic source arm
  (**0.931**) — so the bottleneck is structural, not an artifact of
  idealised kinematics.
- **Projector baseline.** The zero-learning analytic projection
  `a = J†(q_home) z` reaches **1.00** on `S6` with its original low-gain
  controller (0.625 with the OpenArm-tuned controller) and **0.688** on the
  OpenArm Jacobian, versus an expert oracle of 0.906. The projector survives
  the real joint limits and actuator envelope; what it loses is visible in the
  limit-hit/saturation diagnostics.
- **Frozen-trunk frontier.** With `rho` this large the diagnostic selects
  large-`r_l` cells; head-only LoRA stays at **3.1 %** across all four cells
  (zero-shot 0 %). Block LoRA reaches **6.2 %**, full fine-tuning **87.5 %**.
  The measured success is *worse* than the predicted floor implies is reachable
  at `r_l = 4–8`: the floor is a necessary lower bound, not a guarantee that a
  186k-parameter frozen trunk can attain it on this visual gap. The bottleneck
  is real; the low-rank head is not the remedy at this scale.
- **Vision path.** With the privileged target pose removed and the standard
  OpenArm Cell camera, the head-only path reaches **3.1 %** and the full-trunk
  ablation **4.2 %**; the vision-only *source* policy itself only reaches
  4.2 %, i.e. the failure is perceptual/capacity, not the rank budget. The
  failure modes and the deployment workaround (calibrated colour perception +
  pose-conditioned policy) are documented below.
- **Deployment.** The 87.5 % full-trunk policy exports to a TorchScript bundle;
  on hardware it is driven by a calibrated colour-blob target-pose estimator
  (the objects are colour-coded), and `deploy-selftest` runs the complete loop
  without hardware and reaches the target (final distance < 2 cm). This is a
  working deployment path on the twin, not a hardware claim.
- **System.** ~186k-parameter reference VLA (source policy reaches 0.42 on the
  source task with the 300-episode laptop budget), two embodiment backends (analytic
  `S6` + OpenArm v2 MuJoCo), official Cell rendering with a NumPy fallback, the
  full adaptation pipeline, a diagnostic-selected rank frontier, a TorchScript
  deployment bundle, a safety-checked OpenArm CAN runner, and generated
  figures. Runs end-to-end on a laptop CPU.

---

## What changed relative to the abstract-simulation version

| Area | Before | Now |
|---|---|---|
| Target embodiment | idealised 7-DoF serial chain | **official OpenArm v2 MJCF**, real limits/inertias/collisions/actuators |
| Jacobian | symbolic screw Jacobian | **`mj_jacSite`** at the real grasp point |
| Environment | NumPy top-down rasteriser | **OpenArm Cell** with the official `camera_ceiling`, native MuJoCo renderer + NumPy fallback |
| Diagnostic | `||M(I-Q)||²/||M||²` reported implicitly | explicit **`rho`**, cross-embodiment comparison, `rho`-driven grid |
| Baseline | analytic projection on the abstract arm | analytic projection on `J†(q_home)` of **both** arms, with limit/collision/saturation diagnostics |
| Vision | oracle target pose only | **`use_target_pose: false`** path + Cell camera + photometric DR + full-trunk ablation |
| Frontier | one cell / blind 9-cell grid | **3–4 diagnostic-selected cells** + Pareto output |
| Deployment | — | **TorchScript bundle, safety layer, mock + real OpenArm CAN runner** |
| Scope statement | "abstract simulation" | "**OpenArm digital twin**", explicit sim-to-real boundaries |

---

## The question

A pretrained VLA emits a general 6-D end-effector twist. Each robot has a
different Jacobian, joint limits and actuator envelope. Standard LoRA adapts
*everything at once*, and the capacity spent aligning the action interface is
indistinguishable from the capacity spent on the task. Can a **low-rank linear
map absorb the embodiment difference**, and if so, **how much LoRA rank is left
over for the residual**?

This repo answers it with a controlled experiment in which the only systematic
difference between source and target is the embodiment operator `J†(q)` — now
computed from the real OpenArm description instead of an idealised chain.

---

## Theory in four lines

Let `φ` be the frozen feature, `W_c` the frozen 6-D canonical head
(`z = W_c φ`), `M` the ideal linear map from `φ` to the target action, `Q` the
projector onto `row(W_c)`, and `N = M W_c^T (W_c W_c^T)^{-1}`.

1. **Rank budget.** `rank(P W_c + BA) ≤ r_p + r_l`, so
   `err ≥ Σ_{i > r_p+r_l} σ_i(M)²`.
2. **Exact collapse (no bottleneck).** If `W_c = I`, only `r_p + r_l` matters.
3. **Bottleneck.** `M − P W_c = M(I−Q) + (N−P)W_c`, orthogonal terms; the first
   is invisible to *any* projection.
4. **Irreducible floor.** `err(r_p, r_l) ≥ Σ_{i > r_l} σ_i(M(I−Q))²`, with
   equality as `r_p → ∞`.

The bottleneck diagnostic used to choose the experiment is

$$
\rho = \frac{\|M(I-Q)\|_F^2}{\|M\|_F^2}.
$$

The full statements, proofs and the Rademacher bound are in
**[docs/THEORY.md](docs/THEORY.md)**. Every constant is computable from the
frozen features; `lowrank_vla.theory` implements all of them.

---

## The OpenArm v2 digital twin

The target arm is the official OpenArm v2 model from
[`enactic/openarm_mujoco`](https://github.com/enactic/openarm_mujoco) (pinned by
the `openarm-mujoco` dependency): 7-DoF right arm with the real joint ranges,
CAD inertia tensors, convex-hull collision meshes, official position actuators
with their `kp`/`kv` gains and `±40/±27/±7 N·m` force limits, inside the
official OpenArm Cell (table, white sheet, lighting, cameras). The other arm is
held at its home keyframe.

- observations come from the official `camera_ceiling` (fixed crop, 96 px);
- the grasp point is a site 9 cm along the EE local −z axis, between the fingers;
- the task is reach-to-pre-grasp: two 4 cm objects (target + distractor), a
  language instruction, success = 2 cm from a point 5 cm above the target **and**
  a closed gripper;
- every rollout reports joint-limit hits, table contacts, unintended object
  contacts, actuator saturation and the render backend.

See **[docs/OPENARM.md](docs/OPENARM.md)** for the model construction, control
modes (official position actuators or torque/MIT mode) and verification.

---

## Results (measured in this repository)

All numbers are produced by [`docs/REPRODUCE.md`](docs/REPRODUCE.md) on an Apple
M2 CPU. The snapshot lives in [`results/`](results), and
[`results/REPORT.md`](results/REPORT.md) is generated from the raw JSON, never
hand-written.

### Bottleneck diagnostic on the twin

| embodiment | `rho` | `rank(M)` @99% | `rank(N)` @99% | `rank(M(I−Q))` @99% | linear-fit `R²` |
|---|---|---|---|---|---|
| `S6` (analytic source) | 0.931 | 6 | 5 | 6 | 0.863 |
| `OPENARM_RIGHT` (MuJoCo twin) | 0.962 | 7 | 5 | 7 | 0.668 |

![spectra](results/fig_spectra.png)

### Zero-learning analytic projection baseline

`a = TSVD_r(J†(q_home)) · z_expert`, closed-loop, no learning. The OpenArm
Jacobian is the real MuJoCo site Jacobian at the home pose.

| embodiment | rank | success | reach | terminal error (m) | limit hits | collisions | saturation |
|---|---|---|---|---|---|---|---|
| `S6` | 6 | 0.625 | 0.625 | 0.0145 | 0.00 | 0.00 | 0.00 |
| `S6` (original low-gain controller) | 6 | **1.00** | 1.00 | 0.0005 | 0.00 | 0.00 | 0.00 |
| `OPENARM_RIGHT` | 6 | 0.688 | 0.688 | 0.0106 | 0.33 | 0.02 | 0.34 |
| `OPENARM_RIGHT` | 7 | 0.688 | 0.688 | 0.0106 | 0.33 | 0.02 | 0.34 |
| `OPENARM_RIGHT` oracle | — | 0.906 | 0.906 | 0.0061 | — | — | — |

### Adapted frontier (diagnostic-selected cells)

| `(r_p, r_l)` | scope | success | zero-shot | params | terminal error (m) |
|---|---|---|---|---|---|
| (0, 0) | head | 0.031 | 0.000 | 65 | 0.162 |
| (2, 8) | head | 0.031 | 0.000 | 659 | 0.140 |
| (4, 8) | head | 0.031 | 0.000 | 685 | 0.145 |
| (6, 4) | head | 0.000 | 0.000 | 427 | 0.138 |
| (6, 8) | head+blocks | 0.062 | 0.000 | 25,287 | 0.117 |
| (6, 8) | full fine-tune | **0.875** | 0.000 | 206,445 | 0.012 |

![frontier](results/fig_frontier.png)
![pareto](results/fig_pareto.png)

### Vision-only path (deployable setting)

| path | scope | best success | zero-shot |
|---|---|---|---|
| pose-conditioned (oracle target pose) | head LoRA | 0.031 | 0.000 |
| pose-conditioned (oracle target pose) | full trunk | **0.875** | 0.000 |
| vision-only (Cell camera) | head LoRA | 0.031 | 0.000 |
| vision-only | full trunk (ablation) | 0.042 | 0.000 |

The vision-only path is the one with no privileged input. The full-trunk
ablation is deliberately outside the rank-budget theorem: it answers "is a
vision failure the camera or the low-rank action interface?". Here the answer is
**the perception/capacity**: the vision-only source policy itself only reaches
4.2 % on its own source task, so the target failure cannot be attributed to the
rank budget. The practical deployment route used below is therefore a
colour-coded object + calibrated perception front-end feeding the pose-conditioned
policy.

---

## What the negative result means

The theory predicted a large irreducible LoRA floor (`rho = 0.96`, floor RMSE
0.041 at `r_l=0`). The frozen-trunk frontier is even worse than that bound:
head-only LoRA never leaves 3 %, so the bottleneck is *at least* as severe as
predicted. The honest reading is:

- the **projection** is not the problem: the zero-learning analytic projection
  still reaches 69 % on the OpenArm twin (and 100 % on the source arm with its
  original controller gains);
- the **frozen 6-D canonical command + 186k-parameter features** cannot carry the
  transfer for a 7-DoF real-description arm, and the missing capacity is more
  than `r_l = 8` can buy;
- capacity does solve it: block LoRA 6 %, full fine-tuning 88 %. The
  rank-budget theorem is a statement about the frozen-trunk class, and the
  measured collapse of that class is exactly what it predicts qualitatively.

This is the same conclusion as the original abstract-simulation study, now on the
real OpenArm description data.

---

## Deployment

A checkpoint + adapter cell exports to a self-contained bundle:

```
runs/openarm_vision/bundle/
├── policy.ts        # TorchScript, CPU, no training code required
├── manifest.json    # joint order/limits, gripper mapping, camera crop, versions, git commit
├── deploy.yaml      # CAN interface, camera, safety limits
└── README.md
```

```bash
# no hardware: mock arm + simulated camera + the OpenArm renderer
lvla export --config configs/openarm_cell.yaml \
  --ckpt runs/openarm_pose/adapt_full40/best.pt --rp 6 --rl 8 --scope full \
  --out runs/openarm_pose/bundle
lvla deploy-selftest --bundle runs/openarm_pose/bundle --steps 250

# real arm: read CAN state + real frames, send nothing
lvla deploy --bundle runs/openarm_pose/bundle --backend openarm_can --dry-run

# real closed loop (Ctrl-C = controlled stop)
lvla deploy --bundle runs/openarm_pose/bundle --backend openarm_can --duration 30
```

`deploy-selftest` runs the same bundle against a mock arm and the MuJoCo
renderer **with colour perception** (no oracle pose) and reaches the target
(`success: true`, final distance below 2 cm). On hardware the target pose comes
from the same calibrated colour-blob estimator (the objects are colour-coded),
not from the simulator: the policy still runs on the real camera frame and the
real joint state. The runner enforces joint
limits, per-tick delta, velocity, workspace bounds, motor temperature, tracking
error and a watchdog, and logs every tick. The real backend wraps the official
Enactic
[`openarm_driver`](https://github.com/enactic/openarm_driver) (`SingleArmDriver`
over CAN); `scripts/openarm_can_check.py` verifies the CAN link read-only.
See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

> **Honest scope:** this is a validated deployment *path* on the OpenArm digital
> twin, not a hardware success-rate claim. No physical OpenArm was available.
> The sim-to-real gap (CAN latency, motor compliance, camera calibration,
> contact) is documented in **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,openarm]"
pytest -q                       # unit + OpenArm + deployment tests
lvla openarm-check              # validate MJCF, Jacobian, renderer, expert
make quickstart                 # fast 64 px reproduction, ≈ 15-25 min
```

Scientific configuration (96 px, OpenArm target, 4 diagnostic-selected cells):

```bash
make pretrain diagnose baseline sweep analyze
# or the full pose + vision + deployment pipeline:
bash scripts/run_openarm_experiment.sh
```

Individual stages:

```bash
lvla pretrain  --config configs/openarm_cell.yaml --out runs/openarm_pose/pretrain
lvla diagnose  --config configs/openarm_cell.yaml --ckpt runs/openarm_pose/pretrain/best.pt --out results
lvla baseline  --config configs/openarm_cell.yaml --out results/baseline.json --arms S6,OPENARM
lvla sweep     --config configs/openarm_cell.yaml --ckpt runs/openarm_pose/pretrain/best.pt --out runs/openarm_pose/sweep
lvla analyze   --config configs/openarm_cell.yaml --sweep runs/openarm_pose/sweep --ckpt runs/openarm_pose/pretrain/best.pt --out results
```

Override any config field without editing YAML:

```bash
lvla sweep --ckpt runs/openarm_pose/pretrain/best.pt --out runs/openarm_pose/sweep \
  --cells "0,0;2,8;4,8;6,4" --set sweep.epochs=12
lvla openarm-check --set openarm.control_mode=effort --set openarm.render=numpy
```

---

## Repository map

| Path | What it is |
|---|---|
| [`src/lowrank_vla/sim/openarm/`](src/lowrank_vla/sim/openarm) | OpenArm v2 MuJoCo backend: MJCF scene, kinematics, physics env, Cell renderer, goal pools |
| [`src/lowrank_vla/sim/`](src/lowrank_vla/sim) | analytic serial arms, task-space expert, NumPy renderer, goal pools |
| [`src/lowrank_vla/models/`](src/lowrank_vla/models) | reference VLA, `LowRankProjection`, LoRA layers |
| [`src/lowrank_vla/theory/`](src/lowrank_vla/theory) | spectra, bounds, floors, allocation solver |
| [`src/lowrank_vla/deploy/`](src/lowrank_vla/deploy) | bundle export, safety layer, camera/robot backends, deployment runner |
| [`src/lowrank_vla/{train,evaluate,sweep,analyze}.py`](src/lowrank_vla) | pretraining, adaptation, frontier, theory instantiation |
| [`docs/OPENARM.md`](docs/OPENARM.md) | real-embodiment backend |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | hardware deployment procedure |
| [`docs/THEORY.md`](docs/THEORY.md) | statements + proofs + `rho` |
| [`docs/METHOD.md`](docs/METHOD.md) | architecture and design rationale |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | protocol, diagnostic-driven grid, decision rules |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | exact commands and artefacts |
| [`docs/INTEGRATION.md`](docs/INTEGRATION.md) | plugging in OpenVLA / PaliGemma / π0-style VLAs |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | threats to validity and the digital-twin boundary |
| [`scripts/openarm_can_check.py`](scripts/openarm_can_check.py) | read-only CAN verification on the real arm |
| [`scripts/run_openarm_experiment.sh`](scripts/run_openarm_experiment.sh) | full pose + vision + deployment pipeline |

---

## Configuration

| file | purpose |
|---|---|
| `configs/openarm_cell.yaml` | scientific pose-path config (96 px, OpenArm target, 4 cells) |
| `configs/openarm_cell_vision.yaml` | deployable vision-only config (`use_target_pose: false`) |
| `configs/quick_cpu.yaml` | fast laptop / CI reproduction |
| `configs/ci_smoke.yaml` | seconds-long analytic-arm CI smoke |

---

## Design notes you should know before reading the numbers

1. **The pose path is a controlled experiment**, not a deployment claim: the
   policy receives the object pose (`model.use_target_pose: true`), isolating the
   action-interface question from perception. The vision path removes it.
2. **The projection is frozen during pre-training** and initialised from
   `J†(q_home)`; adaptation trains only `P`, the LoRA residual and the gripper.
3. **Head LoRA is the theory; block LoRA and full fine-tuning are extensions.**
   They are reported separately and never mixed into the rank-budget claim.
4. **Success is not action error.** The report shows both, plus the OpenArm
   physics diagnostics.
5. **Render backend matters.** Native MuJoCo rendering is used when a GL context
   is available; the NumPy projector fallback uses the same camera matrices and
   is recorded in every run (`render_backend`). Do not compare runs across
   backends without saying so.

## License

MIT — see [LICENSE](LICENSE). The OpenArm MJCF assets are Apache-2.0, © Enactic,
Inc.; they are installed as the `openarm-mujoco` dependency and never vendored.

## Citation

See [CITATION.cff](CITATION.cff).
