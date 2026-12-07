# Method: what is built, and why each piece exists

## System overview

```
            ┌──────────────────────────── frozen after pre-training ───────────────────────────┐
 image ──►  ViT (patch 4, 2 blocks)  ─┐
 text  ──►  token embedding + pool  ──┼──► fusion block ──► φ ∈ R^64 ──► W_c ──► z ∈ R^6
 proprio ─► MLP ──────────────────────┘                                   │
                                                                          ├──► P z ────────────┐
                                                                          │    (rank r_p)       ├──► joint Δq
                                                                          └──► BA φ ────────────┘
                                                                               (rank r_l, head LoRA)
```

| Symbol | Shape | Trainable in pre-training | Trainable in adaptation |
|---|---|---|---|
| ViT + text + proprio + fusion (trunk) | ~120k | yes | **no** |
| `W_c` canonical head | 6 × 64 (+ bias) | yes | **no** |
| gripper head | 64 → 1 | yes | yes (65 params) |
| `P` projection | `r_p × (6 + n)` | 6 × (6+n) | yes |
| `BA` head LoRA | `r_l × (64 + n)` | – | yes |
| block LoRA (optional) | `r_l × Σ(d_in+d_out)` | – | yes (experiment 2 only) |

Adaptation therefore trains **48 + 71·r_l** parameters at `r_p=6` for the
7-DoF arm — three orders of magnitude below the 200k-parameter trunk.

## Object pose input (deliberate simplification)

The reference model receives the target object's `(x, y, z)` as an extra
proprioceptive input (`model.use_target_pose: true`). This is an **oracle
perception** choice: it removes the perception problem so that the measured
transfer is attributable to the action interface rather than to the visual
domain gap between two differently-shaped arms. The image and language inputs
are still present and trained. Set `use_target_pose: false` to force the model
to localise the target from vision alone; in our runs that variant does not
converge on the source task within the CPU budget (see
`docs/LIMITATIONS.md`).

## Why a 6-D task-space twist is the canonical action

The canonical action must be (i) embodiment-agnostic and (ii) low-dimensional
enough that a linear map into any joint space exists. The end-effector twist
`[v; ω]` satisfies both: every arm has a Jacobian `J(q)` with
`Δq = J†(q) · twist`, so the *ideal* cross-embodiment map is the analytic
operator `J†(q)`. That is what makes the low-rank hypothesis falsifiable: the
operator whose spectrum we study is a physical object, not a fitted black box.

Alternatives considered:
- **joint deltas of the source arm** — arbitrary under re-parameterisation, and
  a linear map to a 7-DoF joint space is not meaningful;
- **Gromov–Wasserstein / manifold alignment** — the route taken by LAST; it is
  nonlinear and not rank-parametric, so it cannot answer the rank-budget
  question;
- **discrete action tokens (RT-2 style)** — the low-rank structure of a
  discrete codebook is not comparable across embodiments.

## Simulator

Pure NumPy, no MuJoCo. Each arm is a serial chain of revolute joints with
spherical wrists, so both are 6-DoF task-space arms (the 7-DoF one has a
redundant joint). Forward kinematics is a product of exponentials; the geometric
Jacobian is assembled from world-frame joint axes and is finite-difference
checked in `tests/test_kinematics.py`.

| | `S6` (source) | `T7` (target) |
|---|---|---|
| joints | 6 | 7 (redundant) |
| shoulder height | 0.22 m | 0.31 m |
| link lengths | 0.32 / 0.26 m | 0.26 / 0.24 / 0.20 m |
| base offset | 0 | +0.05 m |
| home EE | (0.41, 0, 0.16) | (0.50, 0, 0.11) |

The arms differ in *both* kinematics and appearance, so adaptation faces a
geometric gap and a small visual domain gap. The visual gap is deliberate: a
frozen trunk that never saw the target arm must still ground the target object.

### Task

- Two objects (target + distractor) on the plane `z = 0.10`, differing in
  colour and shape; the instruction names the target, e.g. *"pick up the blue
  cylinder"*.
- Goal: bring the end-effector to the target object and close the gripper.
- Success: final EE distance `< 2 cm` **and** gripper closed.
- Horizon: 40 control steps, `|Δq|∞ ≤ 0.06 rad` per step.

The goal is always *feasible*: goals are sampled by rolling the expert out from
the home pose and keeping only those it reaches (`sim.scene.build_goal_pool`).
This removes kinematic infeasibility as a confound — the oracle achieves 100%.

### Demonstrations

A rate-limited task-space expert produces `z = [K_p (p*−p); K_R log(R*Rᵀ)]` and
`Δq = J†(q) z`. Episodes are **truncated shortly after convergence**: an
untruncated 40-step rollout is ~66% near-zero actions, and a behaviour-cloning
policy then minimises the loss by predicting zero and never moving. Truncation
plus a mild magnitude weighting keeps the motion phase dominant. This is a
standard imitation-learning detail but it is decisive here; see
`sim/scene.py:generate_episodes`.

The canonical target `z` is also recorded and used as an auxiliary supervision
signal, which anchors the canonical space to a physically meaningful twist
rather than an arbitrary re-parameterisation.

### Rendering

64×64 RGB, top-down with a small height parallax. Objects are composited after
the arm so the target is never occluded — a deliberate learnability choice.
Objects are 9 px wide (≈ 7 cm) and the ViT patch is 4 px, giving 2.25 patches
per object, which is the minimum resolution at which a 2 cm success threshold is
achievable from vision alone.

## Reference VLA

`models/vla.py`. The trunk is a 2-block ViT (patch 4 → 256 tokens, d=64,
4 heads) plus a text encoder (mean-pooled embedding) and a proprioception MLP;
one fusion block over the three tokens produces `φ`. The canonical head `W_c`
maps `φ` to the 6-D twist, and the gripper head is a separate scalar.

It is small on purpose. The claims are about *the geometry of the adaptation*,
not about scale; a 65× smaller model lets the entire sweep run on a laptop while
preserving the structural property that matters (a frozen trunk + a low-rank
action interface). `docs/INTEGRATION.md` explains how to swap in a real VLA.

## Adaptation

`train.build_adapted_policy` and `train.run_adapt`:

1. load the pre-trained trunk, `W_c` and the gripper head;
2. **re-initialise** `P` from the truncated SVD of the *target* arm's
   `J†(q_home)`, with rank `r_p` — the analytic zero-shot projection;
3. attach a rank-`r_l` head residual `BA` (zero-initialised) and optionally
   rank-`r_l` LoRA inside the trunk blocks;
4. freeze everything except `P`, `BA`, block LoRA and the 65-parameter gripper
   head;
5. train on `n_target` target demonstrations with AdamW, cosine schedule,
   gradient clipping and the same loss as pre-training.

The **zero-shot** metric is evaluated *before* any gradient step: it isolates
how much of the transfer the closed-form projection already captures. This is
the quantity the paper's thesis predicts to be large in the low-rank regime.

## Baselines

| Baseline | How |
|---|---|
| zero-shot analytic | `P = SVD_{r_p}(J†(q_home))`, no target training |
| projection-only | `r_l = 0`, train `P` |
| LoRA-only | `r_p = 0`, train `BA` (and blocks) |
| full grid | every `(r_p, r_l)` in the sweep |
| full fine-tuning | `--set` + `run_adapt(..., full_finetune=True)` (reference, not in the grid) |

## Measurement

- **Success** — closed-loop, 48–100 held-out goals, lockstep batched rollout.
- **Action RMSE** — held-out demonstration error, per dimension. This is the
  quantity the theory bounds, and the reason `analyze.py` can compare theory and
  experiment on the same axis (after whitening by the feature covariance).
- **Parameter count** — exact, from the modules.

## Compute

| Config | Hardware | Wall clock |
|---|---|---|
| `quick_cpu.yaml` (pre-train 700 eps, 30 epochs) | M2 CPU / MPS | ~4 min |
| full sweep (30 cells, 16 epochs each) | M2 MPS | ~25 min |
| `gpu8gb.yaml` | 8 GB GPU | ~1 h |

The sweep is embarrassingly parallel across cells; `scripts/run_frontier.sh`
runs it sequentially by default and prints a resume-friendly log.
