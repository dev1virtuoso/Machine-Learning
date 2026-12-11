# Method: what is built, and why each piece exists

## System overview

```
                          frozen after pre-training
 image ──► ViT patches ─┐
 text  ──► embedding  ──┼──► fusion block ──► φ ──► W_c ──► z ∈ R^6
 proprio ─► MLP         ┘                            │
                                                     ├──► P z ────────────┐
                                                     │   (rank r_p)        ├──► joint Δq
                                                     └──► B A φ ──────────┘
                                                         (rank r_l, head LoRA)
```

| Symbol | Shape (`d=64`, `n=7`) | Trainable in pre-training | Trainable in adaptation |
|---|---|---|---|
| ViT + text + proprio + fusion (trunk) | ~186k | yes | **no** (unless `--scope full`, an ablation) |
| `W_c` canonical head | 6 × 64 (+ bias) | yes | **no** |
| gripper head | 64 → 1 | yes | yes |
| `P` projection | `7 × 6`, rank `r_p` | frozen analytic prior | yes |
| `B A` head LoRA | `r_l × (64 + 7)` | – | yes |
| block LoRA (optional) | `r_l × Σ(d_in + d_out)` | – | only in the block-LoRA extension |
| full trunk (ablation) | ~186k | – | only in `--scope full` |

At `r_p=6`, `r_l=8` the adapter has 78 + 568 parameters; the trunk is not
touched. The canonical head is frozen, which is what makes the rank-budget
theorem apply to the adapted policy.

## The two backends

The method is backend-agnostic. Two implementations satisfy the same
`Embodiment` protocol (FK, Jacobian, limits, inverse-Jacobian velocity mapping):

**`S6` — analytic 6-DoF source arm.** Dependency-free NumPy serial chain, screw
data, exact geometric Jacobian. This is the pre-training embodiment. It is
deliberately small and cheap so the whole pipeline runs on a laptop.

**`OPENARM` — OpenArm v2 MuJoCo digital twin.** The official
`enactic/openarm_mujoco` v2 MJCF: 7-DoF right arm with real joint ranges,
CAD inertias, convex-hull collisions, official position actuators and force
limits, inside the official OpenArm Cell (table, white sheet, frame, lighting,
cameras). See [`OPENARM.md`](OPENARM.md) for details.

The cross-embodiment direction is therefore **analytic 6-DoF → real-description
7-DoF**, one-way. There is no second real arm and the project does not pretend
otherwise.

## Why a 6-D task-space twist is the canonical action

The canonical action must be (i) embodiment-agnostic and (ii) low-dimensional
enough that a low-rank linear map into any joint space exists. The end-effector
twist `[v; ω]` satisfies both: every arm has a Jacobian `J(q)` with
`Δq = J†(q) · twist`, so the *ideal* cross-embodiment map is the analytic
operator `J†(q)`. That makes the low-rank hypothesis falsifiable: the operator
whose spectrum is studied is a physical object, not a fitted black box.

The task-space expert produces

$$
z = \big[K_p(p^\star-p);\; K_R \log(R^\star R^\top)\big],
\qquad \Delta q = J^\dagger(q)\,z,
$$

and `z` is recorded as auxiliary supervision so the canonical space is anchored
to a physical twist rather than an arbitrary re-parameterisation. Each
embodiment has its own physical grasp orientation: `S6` reaches with the tool
down, OpenArm reaches with the fingers forward (its natural home orientation).

## Task

Two 4 cm objects (target + distractor) differ in colour and shape; the
instruction names the target by attributes (*"pick up the blue cylinder"*);
success is a final grasp-point distance below 2 cm **and** a closed gripper.

| | `S6` source | OpenArm target |
|---|---|---|
| objects on | table `z=0.10` | OpenArm Cell sheet `z=1.0095` |
| goal height | object centre | 5 cm above object centre (pre-grasp hover) |
| horizon | 60 control steps | 60 control steps |
| per-step limit | `|Δq|∞ ≤ 0.10` | `|Δq|∞ ≤ 0.10`, 20 physics substeps |
| oracle | 100 % | 100 % (with the shipped goal pools) |

Goals are sampled by rolling the expert out and keeping only reachable,
collision-free points, so measured failures are attributable to the learned
policy rather than to impossible tasks.

### Why a hover and not a grasp

At a 2.5 cm offset the finger tips collided with the object and the task became
pushing: the object is a free body and gets displaced, so the fixed goal point
becomes unreachable. At 5 cm the grasp point clears the object and the task is a
clean closed-loop reach-to-grasp-pose. Contact-rich grasping is out of scope
(see [`LIMITATIONS.md`](LIMITATIONS.md)).

## Demonstrations and truncation

Episodes are truncated shortly after convergence: an untruncated rollout is
dominated by near-zero actions after the expert arrives, and a behaviour-
cloning policy then minimises the loss by predicting zero and never moving.
Truncation plus mild magnitude weighting keeps the motion phase dominant.
Episode lengths, collision rate, saturation and the render backend are stored in
the dataset metadata so the report can show them.

## Observations

| | source `S6` | OpenArm twin |
|---|---|---|
| image | NumPy top-down rasteriser, 96×96 | official Cell `camera_ceiling`, cropped and resized to 96×96 |
| proprio | 30-D: 7 joint sin/cos + 7 mask + EE xyz + EE z-axis + EE x-axis | same 30-D, from MuJoCo FK at the grasp site |
| language | 13-token closed vocabulary | same |
| privileged target pose | optional 3-D `(x,y,z)`, `model.use_target_pose` | optional; **unavailable on hardware** |

The target-pose input is an oracle-perception simplification: it removes the
perception problem so the measured transfer is attributable to the action
interface. The deployable configuration sets `use_target_pose: false`, uses the
standard Cell camera, and adds photometric jitter to the source renderer.

## Reference VLA

`models/vla.py`: a 2-block ViT (patch 8, 16×16 tokens, `d=64`, 4 heads), a
mean-pooled text embedding, a proprio MLP and one fusion block producing `φ`.
`W_c` maps `φ` to the 6-D twist; a scalar gripper head and a 2-D auxiliary xy
head are trained but not part of the adaptation claim.

The model is small on purpose: the claims are about the geometry of adaptation,
not scale. It preserves the structural property that matters (a frozen trunk
and a low-rank action interface) while letting the whole sweep run on a laptop.
[`INTEGRATION.md`](INTEGRATION.md) explains how to swap in a real VLA.

## Adaptation

`train.build_adapted_policy` and `train.run_adapt`:

1. load the pretrained trunk, `W_c` and the gripper head;
2. **re-initialise** `P` from the truncated SVD of the *target* arm's
   `J†(q_home)`, with rank `r_p` — the analytic zero-shot projection;
3. attach a rank-`r_l` head residual `BA` (zero-initialised), and optionally
   block LoRA inside the trunk;
4. freeze everything except `P`, `BA`, block LoRA and the gripper head
   (`--scope full` unfreezes the trunk as a *visual-domain ablation*, not as a
   test of the theorem);
5. train on target demonstrations with AdamW, a cosine schedule, gradient
   clipping and the same loss as pre-training.

The **zero-shot** metric is evaluated *before* any gradient step: it isolates
how much of the transfer the closed-form projection already captures.

## Baselines, in increasing order of learning

| Baseline | How | What it tests |
|---|---|---|
| expert oracle | task-space expert in the same physics | upper bound |
| analytic projection | `P = TSVD_r(J†(q_home))`, no learning, closed loop | "is the projector enough?" |
| zero-shot adapted | frozen trunk + fresh analytic `P`, no target gradient | projection + learned canonical head |
| adapted cells | `P` + rank-`r_l` LoRA trained on target | the frontier |
| block LoRA | `--scope head+blocks` | practical extension, outside the theorem |
| full trunk | `--scope full` | visual-domain ablation |

## Measurement

- **Success** — closed-loop, 48 held-out goals, distance + gripper.
- **Reach** — distance only, to separate action failure from gripping.
- **Terminal distance** — mean/median/p90.
- **Action RMSE** — held-out demonstration error, the quantity the theory
  bounds (after whitening by the feature covariance).
- **Parameter counts** — exact, from the modules.
- **OpenArm diagnostics** — joint-limit hits, table contacts, unintended object
  contacts, actuator saturation, render backend.

The last group is what separates "the method failed" from "the embodiment
pushed back"; it is reported next to every baseline.

## Compute

| Config | Hardware | Wall clock |
|---|---|---|
| `quick_cpu.yaml` (64 px, 120 source eps) | M2 CPU | ~15-25 min end-to-end |
| `openarm_cell.yaml` (96 px, 300 source eps, 4 cells) | M2 CPU/MPS | ~45–90 min |
| vision path + full-trunk ablation | M2 CPU/MPS | ~1-2 h additional |

The sweep is embarrassingly parallel across cells; each cell writes its own
`metrics.json`, so a run is resumable.
