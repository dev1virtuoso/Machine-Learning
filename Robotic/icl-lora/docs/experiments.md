# Experiments

Two experiment programmes live here. Both are one command, CPU-only, and write
CSV/JSON/PNG artefacts that the documentation quotes directly.

| programme | command | outputs |
|---|---|---|
| phase 1: OpenArm adaptation | `python experiments/run_phase1_openarm.py --out results/openarm` | `results/openarm/*.csv`, `summary.json`, figures |
| phase 2: VLA LoRA initialisation | `python experiments/run_phase2_vla.py --out results/vla` | `results/vla/adapt.csv`, `summary.json`, checkpoint, figures |

Headline numbers and their interpretation are in `docs/results.md`; the
phase-2 write-up is `docs/vla.md`. This page is the protocol reference.

---

## 1. Phase 1: analytic rank-`r` LoRA on a 7-DOF OpenArm

### 1.1 What is being tested

The translation layer is exact for a linear readout by construction. The open
questions the 7-DOF experiment answers are:

1. Does the closed-form rank-`r` adapter still reproduce what gradient-descent
   LoRA reaches at the same rank, now that the head is 7×15 and the plant is a
   torque-controlled arm?
2. Does the merged adapter improve closed-loop tracking compared with the
   zero-shot prior, and by how much in joint space and end-effector space?
3. How many demonstrations does it need?
4. Does gravity compensation matter for the measurement?
5. Is the behaviour the same through the vendor position loop (hardware parity)
   and on the v1 arm?

### 1.2 Protocol

- **Robot.** OpenArm 2.0 left arm (`v2_left`), 6.13 kg, 7 joints. Control at
  100 Hz, physics at 500 Hz (MuJoCo `implicitfast`). Training/eval at 100 Hz
  keeps the sweeps CPU-friendly; the deployment runtime defaults to 200 Hz and
  a parity run at both rates is included.
- **Tasks.** 9 meta-training and 8 held-out linear control laws (4 joint-space,
  4 Cartesian). Held-out laws are outside the meta-training range: stronger
  coordinated gains, anisotropy, feed-forward mismatch, constant offsets. See
  `src/icl_lora/openarm/tasks.py`.
- **Base prior.** Per-kind pooled ridge fit over the meta-training
  demonstrations (2 episodes each in the committed run; the script default is
  3), `λ = 1e-4`. Separate heads for joint (`7×15`) and Cartesian (`3×7`) tasks.
- **Demonstrations.** Closed-loop oracle rollouts, 1.5 s each (the script
  default is 2.0 s), with a 0.02 rad initial-state offset and 0.05 action noise
  (in action units). The committed main table uses 6 episodes per held-out task
  (906 pairs); the script default is 8, and the scaling experiment varies 2–32.
- **Adaptation.** Reduced-rank regression via
  `ICLToLoRATranslator` (`rrr`), plus `spectral`, `full`, and the Adam LoRA
  baseline (`fit_gd_lora`, 1500 steps, learning rate selected on demonstration
  loss). Rank sweep `r ∈ {0,1,2,3,4,6}`.
- **Evaluation.** Paired: every policy sees the same 4 evaluation episodes
  (same minimum-jerk reference and the same 0.10 rad initial offset) in the
  committed run; the script default is 6. The
  target behaviour is the *oracle task law's closed-loop path*, so the reported
  metric is `path_ade_*`: mean deviation from the oracle rollout. Reference
  tracking (`ref_ade_*`) is reported too. Success requires
  `path_ade_ee < 12 mm` and `path_ade_joint < 0.12 rad` (Cartesian tasks are
  judged on the end-effector only: a redundant arm can move in the null space).

### 1.3 Experiments and files

| experiment | what it varies | file |
|---|---|---|
| `main` | method × held-out task | `main.csv` |
| `scaling` | demonstrations × {rrr, GD} | `demo_scaling.csv` |
| `rank` | rank × {RRR, spectral, GD} | `rank_sweep.csv` |
| `equivalence` | analytic vs GD at the regression level | `equivalence.csv` |
| `gravity` | gravity comp on/off × stiff/compliant gains | `gravity_droop.csv`, `gravity_closed_loop.csv` |
| `parity` | torque vs vendor-position scene × 100/200 Hz | `parity.csv` |
| `versions` | v2 vs v1 arm | `versions.csv` |
| `edge` | rank vs adapter size and NumPy inference latency | `edge.csv` |
| `figures` | — | `.png`, `render_frames.npz` |

`summary.json` contains the full configuration, the aggregated tables, the
figure paths, and the wall-clock time.

### 1.4 Reproducing

```bash
pip install -e ".[all]"
python experiments/run_phase1_openarm.py --out results/openarm

# smoke run (~2 minutes, reduced protocol):
python experiments/run_phase1_openarm.py --quick --out results/openarm_quick
```

Useful flags: `--version v1|v2`, `--side left|right`, `--variant effort|position`,
`--control-dt`, `--physics-dt`, `--eval-episodes`, `--demos`, `--only main,rank`.
Every seed is derived from `--seed`.

### 1.5 Reading the results

`path_ade_ee` is the primary behavioural metric (metres); `path_ade_joint` is
the joint-space analogue (rad), meaningful for joint tasks and for detecting
null-space drift. `zero` is the base prior without adaptation; `full` is the
unconstrained ridge solution (an upper bound on what any rank-`r` adapter can
do); `gd_rN` is Adam LoRA at rank `N`; `rrr_rN` is the closed-form adapter;
`spectral_rN` is the naive SVD truncation ablation.

The equivalence audit reports, per rank, the relative delta difference and the
held-out *prediction* gap between the analytic adapter and Adam LoRA. When the
underlying problem is rank-deficient, two different deltas can make identical
predictions; the prediction gap is therefore the meaningful equivalence number,
and this is stated in the results.

---

## 2. Phase 2: closed-form LoRA initialisation for a VLA

### 2.1 What is being tested

Whether the closed-form reduced-rank-regression solution, used as the
**initialisation** of a LoRA adapter on all linear layers of a small
vision-language-action model, improves fine-tuning relative to zero and
Gaussian initialisation: lower loss immediately after initialisation, fewer
steps to a threshold, better final loss / action error, and better sample
efficiency.

The study is deliberately sized to run on a laptop CPU: a 2D manipulation suite,
a ≈0.6 M-parameter MiniVLA with a flow-matching action expert, LoRA (rank 8) on
every linear layer of the action expert (≈8.7 % of the parameters), and
few-shot adaptation with a fixed step budget. It tests the *mechanism*, not a
7B VLA; `docs/vla.md` is explicit about what that does and does not imply.

### 2.2 Protocol (as implemented)

- **Data.** 2D top-down manipulation scenes rendered at 64×64, instruction
  token sequences from a small colour/shape/verb vocabulary, analytic expert
  actions (end-effector delta + gripper), train/held-out compositions and a
  visual palette shift. Dataset cached as `results/vla/dataset.npz`.
- **Model.** Small conv vision encoder + token encoder + flow-matching action
  expert (self-attention, cross-attention to the vision/language prefix, adaLN).
  Pretrained once; the adaptation study starts from the same frozen weights for
  every strategy.
- **Strategies.** `zero` (standard LoRA, B=0), `gaussian` (small random factors,
  scale tuned on demonstration loss), `analytic_output_only` (forward-only
  closed-form init of the action-output layers), `analytic_all` (per-layer
  closed-form init using one backward pass for layer-local targets), plus
  `pretrained` (no adaptation) as the floor.
- **Budget.** Few-shot episodes `n ∈ {4, 8, 16, 32}`, fixed 60-step budget
  (180 for the `*_extended` variants), 3 seeds; the quick configuration reduces
  the seeds and steps. Every strategy gets the same budget and the same
  demonstration-loss-based tuning budget.
- **Metrics.** Loss at step 0 after initialisation, loss curve, steps to a fixed
  threshold, final loss, held-out action ADE/position ADE, success rate,
  wall-clock, trainable-parameter fraction.

### 2.3 Reproducing

```bash
python experiments/run_phase2_vla.py --out results/vla
python experiments/run_phase2_vla.py --quick --out results/vla_quick   # ~2 min
```

The config is `configs/vla_tiny.yaml`; the CLI equivalent is
`icl-lora vla bench --out results/vla`.

---

## 3. Deployment and hardware experiments

The deployment paths have their own repeatable checks:

```bash
# mock runtime (CI): safety, logging, replay
icl-lora deploy checkpoint --out artifacts/deploy/mock_head.npz
icl-lora deploy doctor --config configs/runtime_mock.yaml
icl-lora deploy run    --config configs/runtime_mock.yaml
icl-lora deploy replay results/deploy/mock/run_*/episode.npz

# MuJoCo parity dry run
icl-lora deploy run --config configs/runtime_mujoco.yaml

# commissioning record
icl-lora deploy calibrate --config configs/runtime_mujoco.yaml --out results/deploy/calibration
```

These write `results/deploy/**`. The ROS 2 path is documented in
`docs/openarm-setup.md` and requires hardware; its command encoding and state
decoding are unit-tested with a fake transport.

---

## 4. Environment and determinism

- CPU-only; no GPU is required for any experiment in this repository.
- Every script seeds `numpy`/`torch` and uses deterministic MuJoCo stepping.
- Wall-clock times quoted in the docs come from a single workstation run; the
  conclusions do not depend on them.
- Artefacts are written with `json.dump(..., default=...)` handling NumPy types;
  no binary blobs other than model/arrays under `results/`.
