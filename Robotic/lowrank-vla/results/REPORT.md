# Experimental report (generated)

Source embodiment: **S6** &rarr; target embodiment: **OPENARM**. Target demonstrations: **240 episodes**. Frozen-trunk frontier best: **0.031** at `(r_p, r_l) = (0, 0)`; best zero-shot projection: **0.000**. Bottleneck ratio `rho = 0.962`. Best practical adaptation (outside the frozen-trunk theorem): **0.875** (`pose_full`). 

## Frontier (success rate)

| $r_p$ \ $r_l$ | 0 | 4 | 8 |
|---|---|---|---|
| **0** | 0.03 | - | - |
| **2** | - | - | 0.03 |
| **4** | - | - | 0.03 |
| **6** | - | 0.00 | - |

## Minimal LoRA rank per projection rank

| $r_p$ | measured @0.80 | measured @0.90 | within 5 pts of best | theory @ calibrated RMSE |
|---|---|---|---|---|
| 0 | None | None | 0 | 0 |
| 2 | None | None | 8 | 0 |
| 4 | None | None | 8 | 0 |
| 6 | None | None | 4 | 0 |

## Theory vs measurement

- log-log correlation between predicted and measured action RMSE: **nan**
- estimated rank at 99% energy: `rank(M) = 7`, `rank(N) = 5`, `rank(M(I-Q)) = 7`
- energy outside the canonical row space (projection-irreducible): **96.2%** (`rho`)
- linear ideal-map held-out fit: **R^2 = 0.668**
- predicted LoRA floor (RMSE at $r_p\to\infty$): $r_l$=0: 0.0410, $r_l$=1: 0.0331, $r_l$=2: 0.0234, $r_l$=4: 0.0127, $r_l$=8: 0.0000, $r_l$=16: 0.0000

## Analytic projection baseline (zero learning)

| embodiment | rank | success | reach | terminal error (m) | limit hits | collisions | saturation |
|---|---|---|---|---|---|---|---|
| OPENARM_RIGHT_oracle | - | 0.91 | 0.91 | 0.0061 | 0.00 | 0.00 | 0.00 |
| OPENARM_RIGHT_rank6 | 6 | 0.69 | 0.69 | 0.0106 | 0.33 | 0.02 | 0.34 |
| OPENARM_RIGHT_rank7 | 7 | 0.69 | 0.69 | 0.0106 | 0.33 | 0.02 | 0.34 |
| S6_oracle | - | 1.00 | 1.00 | 0.0005 | 0.00 | 0.00 | 0.00 |
| S6_rank6 | 6 | 0.62 | 0.62 | 0.0145 | 0.00 | 0.00 | 0.00 |
| S6_rank6_lowgain_controller | 6 | 1.00 | 1.00 | 0.0000 | 0.00 | 0.00 | 0.00 |

## Practical adaptation beyond the frozen-trunk theorem

These runs are **not** tests of the rank-budget theorem: block LoRA and full fine-tuning change the feature map `phi`. They answer the engineering question: how much capacity does the OpenArm twin actually need?

| run | scope | params trained | success | terminal error (m) | held-out action RMSE |
|---|---|---|---|---|---|
| pose_block | head+blocks | 25287 | 0.062 | 0.1168 | 0.0424 |
| pose_full | full | 206445 | 0.875 | 0.0125 | 0.0200 |
| vision_full | full | 206253 | 0.042 | 0.2245 | 0.0476 |

## Vision-only vs privileged target pose

- `vision_head_only`: best success **0.03**, zero-shot **0.00**, final dist **0.148 m**
- `vision_full_trunk`: best success **0.04**, zero-shot **0.00**, final dist **0.225 m**

## Deployment self-test (no hardware)

- bundle: `runs/openarm_pose/bundle`, pose input: `color` perception
- loop ok: **True**, reached: **True**, final distance 0.0197 m, steps 250, force stop None
The self-test uses a mock arm and the OpenArm MuJoCo renderer; it validates bundle loading, TorchScript inference, calibrated perception, the safety layer and the robot interface. Policy-level success is measured in the frontier above.

## Grid recommendation from `rho`

`rho = 0.962` &rarr; cells [[0, 0], [2, 8], [4, 8], [6, 4]]

## Figures

![fig_frontier](fig_frontier.png)

![fig_rank_budget](fig_rank_budget.png)

![fig_min_lora](fig_min_lora.png)

![fig_theory_scatter](fig_theory_scatter.png)

![fig_spectra](fig_spectra.png)

![fig_pareto](fig_pareto.png)

![fig_compare](fig_compare.png)
