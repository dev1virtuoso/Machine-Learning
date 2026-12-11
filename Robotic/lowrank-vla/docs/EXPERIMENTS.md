# Experiments: protocol, diagnostic-driven grid and decision rules

## Research questions

**RQ1 (bottleneck transfer).** Is the "6-D canonical action cannot carry the
ideal map" finding an artifact of idealised kinematics, or does it survive on
the real OpenArm v2 MuJoCo digital twin (real limits, inertias, collision
geometry, actuator force limits, official Cell camera)?

**RQ2 (projection baseline).** Does the zero-learning analytic projection
`P = J†(q_home)` still work closed-loop on the OpenArm twin, with the real
Jacobian and real joint limits?

**RQ3 (frontier).** Given the measured bottleneck `rho`, which `(r_p, r_l)`
region is the informative one — the LoRA floor (large `r_l`) or parameter
efficiency (moderate `r_p`, small `r_l`)?

**RQ4 (vision).** With the privileged target pose removed
(`model.use_target_pose=false`) and the standard OpenArm Cell camera, does the
pure-visual path converge? If not, is the failure the visual domain or the
low-rank action interface?

## Two embodiment paths

| Path | Source | Target | Purpose |
|---|---|---|---|
| **pose** | `S6` analytic 6-DoF arm | `OPENARM` v2 MuJoCo twin, right arm | controlled action-interface experiment; target pose is a privileged input |
| **vision** | `S6` analytic 6-DoF arm, randomized lighting | `OPENARM` v2 MuJoCo twin, Cell `camera_ceiling` | deployable setting; target must come from the image |

Both paths use the same task (reach a named object on the table), the same
language vocabulary, the same 6-D canonical end-effector twist, the same
training code, and the same evaluation protocol. The only differences are the
embodiment backend and `use_target_pose`.

## Protocol

| Item | pose path | vision path |
|---|---|---|
| Source pretraining | 300 S6 episodes, 10 epochs, AdamW 3e-3 | 300 S6 episodes, 30 epochs, auxiliary xy loss |
| Target demonstrations | 240 OpenArm Cell episodes | 240 OpenArm Cell episodes |
| Goal pools | 80 train / 60 eval reachable grasp points | same |
| Adaptation | 12 epochs, AdamW (P 1e-2, LoRA 6e-3, gripper 3e-3) | same; 40 epochs for the full-trunk ablation |
| Held-out evaluation | 32 closed-loop episodes, 60 control steps (16 for per-cell eval) | same |
| Success | final grasp-point distance < 2 cm **and** closed gripper | same |
| Control | position actuators, `dt=0.02 s`, 10 substeps at 2 ms | same |
| Seeds | data seeds fixed; adaptation seed `seed + 17·r_p + r_l` | same |

Every cell re-uses the **same frozen checkpoint**, target data, optimiser budget
and evaluation seeds; only `(r_p, r_l)` changes.

### Diagnostic-driven grid

The 9-cell grid is not filled blindly. `lvla diagnose` measures
`rho = ||M(I-Q)||²/||M||²` on the OpenArm twin and recommends cells:

| measured `rho` | recommended cells | rationale |
|---|---|---|
| `>= 0.5` | `(0,0), (2,8), (4,8), (6,4)` | projection-irreducible map; large `r_l` tests the LoRA floor |
| `0.2 – 0.5` | `(0,0), (2,4), (4,4), (6,0)` | partial bottleneck; compare floor vs parameter efficiency |
| `< 0.2` | `(0,0), (2,1), (4,0), (6,0)` | projection can absorb the map; test small `r_l` and `r_p` |

The zero-shot cell `(0,0)` (projection + head LoRA both rank 0, trained) is not
a no-learning baseline; it is the "no adapter" cell. The **no-learning** control
is `lvla baseline`, which evaluates `a = J†(q_home) z_expert` directly.

## Baselines, in increasing order of learning

1. **Expert oracle** — the task-space expert in the same physics. Upper bound.
2. **Analytic projection, no learning** (`lvla baseline`) — `a = P z_expert`
   with `P = TSVD_r(J†(q_home))`, closed-loop. Rank 6 (full canonical rank) and
   rank 7 (full joint space) on OpenArm.
3. **Zero-shot adapted** — the pretrained trunk + frozen canonical head + a
   *fresh* analytic `P`, before any target gradient step.
4. **Adapted cells** — `P` and rank-`r_l` LoRA trained on target
   demonstrations.
5. **Block LoRA** (`--scope head+blocks`) — practical extension outside the
   linear theorem; always reported separately.
6. **Full-trunk fine-tune** (`--scope full`) — visual-domain ablation; not part
   of the rank-budget claim.

## What is measured

1. success rate (distance + gripper);
2. reach rate (distance only);
3. final distance (mean/median/p90);
4. held-out action RMSE;
5. zero-shot success;
6. parameter counts (projection / head LoRA / block LoRA / trainable);
7. **OpenArm physics diagnostics**: joint-limit hits, table contacts,
   unintended object contacts, actuator saturation.

The last group is what separates "the method failed" from "the embodiment
pushed back": a baseline that loses points because 20 % of steps saturate the
wrist actuators is a different result from one that loses points because the
canonical action cannot express the map.

## Decision rules

| Question | Supported if | Refuted if |
|---|---|---|
| `rho` is structural | `rho_OpenArm` is in the same regime as `rho_S6` (both non-trivial) | `rho_OpenArm ≈ 0` while `rho_S6` is large |
| projector works on the twin | analytic projection reaches close to the expert oracle | it collapses despite a state-aware `z` |
| LoRA floor | even `r_p=6` needs positive `r_l` to match the best cell | `(6,0)` matches the best cell |
| vision path | `(6,4)`–`(6,8)` head LoRA reaches non-trivial success without target pose | success stays at zero; then run the `full` ablation to separate visual domain from action interface |
| deployment relevance | a vision-only bundle passes `deploy-selftest` | only pose-conditioned checkpoints can be exported |

## Known confounds

1. **Visual domain gap.** The source arm is rendered by a NumPy rasteriser; the
   target is the photorealistic Cell. A head-only LoRA cannot change the frozen
   features, so a vision failure must be interpreted with the `full` ablation.
2. **Occlusion.** The Cell ceiling camera looks down at the arm, so the gripper
   can occlude the target near contact. This is realistic but adversarial for a
   186k-parameter model; it is recorded in the failure analysis, not hidden.
3. **Small model.** Absolute success rates are not comparable to a 7B VLA. The
   *shape* of the response to `rho`, and the sim-vs-twin comparison, are the
   claims.
4. **Single seed per cell by default.** `sweep.seeds` accepts a list; the
   default is one seed because each cell costs minutes. Differences below the
   binomial standard error (~7 points at 50 episodes) are not interpreted.
5. **Position actuators.** Training uses the official position actuators; the
   hardware uses MIT mode. `openarm.control_mode=effort` provides the torque
   variant for a robustness check.
