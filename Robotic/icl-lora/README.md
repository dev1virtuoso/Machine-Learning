# ICL-LoRA Control

**Closed-form rank-`r` LoRA adaptation for a robot action head — verified against
the closed form, and deployed on a 7-DOF OpenArm arm.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1%2B-orange)](https://pytorch.org/)
[![MuJoCo](https://img.shields.io/badge/mujoco-3.2%2B-green)](https://mujoco.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/OWNER/icl-lora-control/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

Two demonstrations and a frozen action head are enough to compute a rank-`r`
LoRA update in closed form:

```
H, A, W0  ──►  S = HᵀH + λI,  G = (A − H W0ᵀ)ᵀH
          ──►  Δ_r = SVD_r(G S^{−1/2}) S^{−1/2}
          ──►  B A = Δ_r,   W_eff = W0 + Δ_r
          ──►  one matvec per control step
```

No iterative optimisation at adaptation time. `Δ_r` is the exact minimiser of the
rank-constrained ridge problem, and this repository carries that statement end to
end: from a unit test that checks it against the normal equations, to a torque
command on a simulated OpenArm arm, to a safety-gated runtime that can drive the
physical arm through ROS 2.

The second part is the point. The original release was a planar proof of
concept; this release is a complete system: a numerically verified 7-DOF model,
gravity-compensated control, a closed-loop benchmark, a deployment layer with
backends and safety, and an honest phase-2 study of whether the same closed form
is useful as a LoRA **initialiser** for a vision-language-action policy.

> **Status.** Everything up to the ROS 2 topic boundary is verified in this
> repository (unit tests, MuJoCo, mock end-to-end). Moving a physical arm is a
> commissioning step documented in [`docs/verification.md`](docs/verification.md);
> no hardware run is claimed here. See also [`docs/safety.md`](docs/safety.md).

---

## Results at a glance

Held-out behaviours on OpenArm 2.0 (left arm), paired evaluation: every policy
sees the same 4 references and the same initial offsets, and is compared with the
behaviour of the demonstrated task law (`path_ade_ee`, millimetres; lower is
better). Mean over 8 held-out tasks, 6 demonstrations (≈900 pairs):

| method | EE path ADE | joint path ADE | success | adaptation time |
|---|---|---|---|---|
| zero-shot prior | 10.95 mm | 0.059 rad | 0.62 | — |
| analytic r=1 | 5.91 mm | 0.042 rad | 0.94 | 1.1 ms |
| analytic r=2 | 5.05 mm | 0.032 rad | 0.97 | 0.8 ms |
| **analytic r=4** | **4.35 mm** | **0.024 rad** | **1.00** | **0.8 ms** |
| spectral truncation r=4 | 4.41 mm | 0.028 rad | 0.97 | 0.7 ms |
| Adam LoRA r=2 (1500 steps) | 5.31 mm | 0.036 rad | 0.97 | 1048 ms |
| full-rank ridge (upper bound) | 3.88 mm | 0.021 rad | 1.00 | 0.7 ms |

The analytic rank-4 adapter is 240–704 bytes (Cartesian vs joint head). The
adaptation is 1,300× faster than
the Adam LoRA baseline that reaches the **same demonstration MSE** (0.00303 at
rank 2 for both), and the rank sweep shows the expected monotone improvement
(`results/openarm/rank_sweep.csv`). Figures and raw tables: `results/openarm/`.

![Held-out adaptation](results/openarm/fig_main_ade.png)

The 7-DOF experiment answers the question the planar one could not: the
closed-form projection is still exact when the head is 7×15, the task family has
cross-coupled gains, and the plant is a torque-controlled arm with non-planar
kinematics. The regression-level equivalence and the closed-loop behaviour both
hold (see [`docs/results.md`](docs/results.md) for the full tables, including the
gravity-compensation ablation, the vendor-position parity check, and the v1/v2
comparison).

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,sim]"

pytest -q                     # full suite (CPU, ~3 min)
icl-lora verify               # analytic identities (planar reference system)
icl-lora sim verify           # OpenArm model, dynamics, gravity compensation

# adapt to a held-out behaviour, save a deployment checkpoint, evaluate
icl-lora sim adapt --task joint_curl --rank 4 --out artifacts/checkpoints/joint_curl_r4.npz

# deployment dry runs (no hardware)
icl-lora deploy doctor --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mujoco.yaml

# reproducible experiments
python experiments/run_phase1_openarm.py --quick     # ~2 min
python experiments/run_phase1_openarm.py             # full phase 1
python experiments/run_phase2_vla.py    --quick      # ~1 min
```

Docker (CPU, includes MuJoCo and PyTorch CPU): `docker build -f docker/Dockerfile -t icl-lora .`

---

## The system

```mermaid
flowchart TB
    subgraph adapt["Adaptation (offline, torch)"]
        D[demonstrations<br/>q, q_ref, qd_ref] --> F[features h = [1, e/s, v/s]]
        F --> T[analytical translator<br/>ridge + RRR + LoRA]
        T --> C[AdapterCheckpoint<br/>W0 + Δ, digest, joint order]
    end
    subgraph deploy["Deployment (NumPy only)"]
        C --> P[LinearAdapterPolicy<br/>one matvec per cycle]
        P --> I[VelocityIntegrator<br/>limits, slew, anti-windup]
        I --> PD[PD + gravity feed-forward<br/>or vendor position loop]
        PD --> S[SafetySupervisor<br/>limits, watchdog, e-stop]
        S --> B[RobotBackend<br/>mock | mujoco | ros2]
        B --> L[EpisodeLogger<br/>replay metrics]
    end
    M[MuJoCo model + RNEA<br/>verified against mj_rne] -.-> PD
    S -.-> B
```

| layer | what it does | code |
|---|---|---|
| translation | ridge solve + reduced-rank projection + LoRA factorisation | [`translation.py`](src/icl_lora/translation.py), [`lora.py`](src/icl_lora/lora.py) |
| OpenArm model | v1/v2 left/right parameters, self-contained MJCF, FK/Jacobian/IK, RNEA dynamics verified against `mj_rne` | [`openarm/`](src/icl_lora/openarm/) |
| control | PD + gravity compensation, soft start, velocity→position integration | [`controller.py`](src/icl_lora/openarm/controller.py) |
| simulation | torque scene and vendor-position parity scene, demos, tracking | [`env.py`](src/icl_lora/openarm/env.py), [`tasks.py`](src/icl_lora/openarm/tasks.py) |
| deployment | digest-checked checkpoints, policy, fixed-rate runtime, calibrate/doctor | [`deploy/`](src/icl_lora/deploy/) |
| hardware | mock / MuJoCo / ROS 2 backends, safety supervisor, logging | [`hardware/`](src/icl_lora/hardware/) |
| phase-2 study | MiniVLA (flow matching), LoRA-everywhere, closed-form initialiser | [`vla/`](src/icl_lora/vla/) |
| experiments | phase-1 and phase-2 suites, figures, artefacts | [`experiments/`](experiments/) |

### The idea in four equations

1. **Linear attention is one gradient step.** `o(q) = qᵀ(KᵀV)`, and one full-batch
   gradient step from zero is `W₁ = η VᵀK`. Tested to 1.8e-14.
2. **Ridge is a preconditioned readout.** Insert `P = (XᵀX + λI)⁻¹` and the
   attention readout becomes the closed-form ridge solution.
3. **The rank-`r` projection is RRR, not SVD truncation.** Whitening by
   `S^{−1/2}` is what makes the truncated matrix the exact constrained optimum;
   truncating `Δ*` directly is a documented ablation.
4. **Merging is free.** One `p×d` matvec per query; the adapter is rank-`r`.

Derivations, assumptions, and failure modes: [`docs/theory.md`](docs/theory.md).

---

## OpenArm deployment

The deployment layer is NumPy-only and testable without a robot:

| backend | purpose | requires |
|---|---|---|
| `mock` | CI: deterministic plant, fault injection (stale/duplicate/invalid state, over-current) | numpy |
| `mujoco` | dry run against the verified model, using the vendor position-actuator gains (ros2_control parity) | mujoco |
| `ros2` | the physical arm through `ros2_control`: `/joint_states` in, `Float64MultiArray` position targets out | the robot's ROS 2 environment |

Safety is layered and explicit: joint/velocity/torque limits with margins, a
command jump guard, a watchdog, an over-current trip, a latched emergency stop
that cannot be cleared without an operator acknowledgement, and a hold command on
any fault (gravity feed-forward in torque mode, so the arm does not drop). The
runtime never resumes automatically after a safety abort. Read
[`docs/safety.md`](docs/safety.md) before a powered run.

Commissioning is a three-command procedure (`docs/calibration.md`):

```bash
icl-lora deploy doctor    --config configs/runtime_ros2.yaml
icl-lora deploy calibrate --config configs/runtime_ros2.yaml --out results/deploy/calibration_hw
icl-lora deploy run       --config configs/runtime_ros2.yaml --duration 10
```

Hardware bringup (CAN-FD, `openarm_ros2`, controllers): [`docs/openarm-setup.md`](docs/openarm-setup.md).
Runtime details, logging/replay, systemd, failure modes: [`docs/deployment.md`](docs/deployment.md).

### Gravity compensation is not optional

Without the `g(q)` feed-forward, the arm droops under its own weight and the
tracking measurement is dominated by static sag — millimetres with stiff gains,
tens of millimetres with compliant gains (`results/openarm/gravity_droop.csv`).
The host dynamics model that produces `g(q)` is checked against MuJoCo's
`mj_rne` to **1e-13 N·m**, which is why it is defensible to use it off the
simulator.

![Gravity ablation](results/openarm/fig_gravity.png)

A short clip of the analytic rank-4 policy tracking a held-out behaviour in the
generated MuJoCo model (regenerate with `python experiments/render_openarm.py`):

![OpenArm tracking](results/openarm/tracking.gif)

---

## Phase 2: the closed form as a LoRA *initialiser*, not a gradient replacement

The phase-1 claim is exact for a linear readout. It does **not** transfer for
free to a real VLA: state-of-the-art LoRA adapts all linear layers rather than
the last projection, the ICL→LoRA identity is not proved for deep nonlinear
models with visual shift and multimodal actions, and a 7B model does not fit the
edge story. So phase 2 asks a different, falsifiable question:

> Does a closed-form reduced-rank-regression initialisation make LoRA
> fine-tuning of a VLA more sample-efficient or faster to converge than standard
> zero/Gaussian initialisation?

The repository ships a CPU-runnable surrogate (a 2D manipulation suite, a
1.28 M-parameter MiniVLA with a flow-matching action expert, LoRA rank 8 on
every action-expert linear layer = 8.7 % of parameters) and a study that
compares `zero`, `gaussian`, a forward-only analytic initialiser, and a
per-layer analytic initialiser under the same step and tuning budget. Results,
including the negative and inconclusive parts, are in
[`docs/vla.md`](docs/vla.md); the code is in [`src/icl_lora/vla/`](src/icl_lora/vla/).

---

## What is verified

| claim | evidence |
|---|---|
| attention ≡ one gradient step, ridge ≡ solve, RRR ≡ constrained optimum | `pytest`, `icl-lora verify` |
| host dynamics = simulator dynamics (FK/Jacobian/RNEA/mass matrix) | `pytest` vs MuJoCo, 1e-13 N·m |
| closed-form adapter = Adam LoRA predictions | `pytest`, `results/openarm/equivalence.csv` |
| analytic adaptation improves closed-loop tracking | `results/openarm/main.csv` |
| safety layer, runtime, logging, checkpoint guards | `pytest` (mock + fault injection) |
| ROS 2 command/state path | `pytest` with an injected fake transport |
| real-arm motion | **operator commissioning**, not claimed here |

The full claim-by-claim map is [`docs/verification.md`](docs/verification.md).

---

## Reproducing

```bash
# tests, both experiment programmes, deployment dry runs
bash scripts/run_all.sh

# or individually
python experiments/run_phase1_openarm.py --out results/openarm
python experiments/run_phase2_vla.py     --out results/vla
```

CPU-only; every script seeds its runs. The raw artefacts (CSV/JSON/PNG) are
committed under `results/`. The planar reference system from the original
release is unchanged: `icl-lora verify`, `icl-lora demo`, `icl-lora benchmark`.

---

## Repository layout

```
src/icl_lora/
  translation.py lora.py              analytic ICL → LoRA core (torch)
  linear_attention.py baselines.py    planar reference system
  openarm/                            spec, kinematics, dynamics, model, control,
                                      env, tasks, demos, adapt, evaluation
  hardware/                           backend interface, mock/mujoco/ros2,
                                      safety supervisor, logging
  deploy/                             checkpoint, policy, runtime, config,
                                      calibrate, doctor, CLI
  vla/                                phase-2 surrogate, LoRA, initialiser, study
experiments/                          runnable studies (phase 1, phase 2)
configs/                              robot + runtime + VLA YAML
docs/                                 architecture, theory, setup, deployment,
                                      safety, calibration, experiments, results,
                                      verification, roadmap, FAQ
tests/                                unit + integration (mock, MuJoCo, fake ROS)
results/                              committed experiment artefacts
docker/                               CPU image (tests, replay, dry runs)
```

---

## Provenance and licence

MIT for the code. The OpenArm parameter table and generated model are derived
from the upstream Apache-2.0 description
([`enactic/openarm_mujoco`](https://github.com/enactic/openarm_mujoco) at a pinned
commit); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`tools/extract_openarm_params.py`](tools/extract_openarm_params.py) for the
SHA-256 audit trail. Joint limits come from
[`enactic/openarm_ros2`](https://github.com/enactic/openarm_ros2).

## Citation

If this is useful, cite the repository (see [`CITATION.cff`](CITATION.cff)). The
theoretical references (ICL-as-gradient-descent, LoRA, reduced-rank regression)
are listed in [`docs/theory.md`](docs/theory.md).

## What this is not

- Not a safety-certified controller. It is a supervision layer; hardware E-stops
  and a cell risk assessment remain mandatory.
- Not a hardware demo: the ROS 2 path is tested against a fake transport and
  documented; a physical commissioning run is an operator step.
- Not a new generalisation bound, and not a claim that closed-form adaptation
  replaces gradient training for large VLA models. Phase 2 tests the narrower
  claim that it can serve as a better initialisation.
