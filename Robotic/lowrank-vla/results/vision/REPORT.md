# Experimental report (generated)

Source embodiment: **S6** &rarr; target embodiment: **OPENARM**. Target demonstrations: **240 episodes**. Best success: **0.031** at `(r_p, r_l) = (0, 0)`; best zero-shot projection: **0.000**. Bottleneck ratio `rho = 0.970`.

## Frontier (success rate)

| $r_p$ \ $r_l$ | 0 | 4 | 8 |
|---|---|---|---|
| **0** | 0.03 | - | - |
| **4** | - | - | 0.03 |
| **6** | - | 0.03 | - |

## Minimal LoRA rank per projection rank

| $r_p$ | measured @0.80 | measured @0.90 | within 5 pts of best | theory @ calibrated RMSE |
|---|---|---|---|---|
| 0 | None | None | 0 | 0 |
| 4 | None | None | 8 | 0 |
| 6 | None | None | 4 | 0 |

## Theory vs measurement

- log-log correlation between predicted and measured action RMSE: **nan**
- estimated rank at 99% energy: `rank(M) = 7`, `rank(N) = 5`, `rank(M(I-Q)) = 7`
- energy outside the canonical row space (projection-irreducible): **97.0%** (`rho`)
- linear ideal-map held-out fit: **R^2 = 0.355**
- predicted LoRA floor (RMSE at $r_p\to\infty$): $r_l$=0: 0.0345, $r_l$=1: 0.0253, $r_l$=2: 0.0198, $r_l$=4: 0.0104, $r_l$=8: 0.0000, $r_l$=16: 0.0000

## Grid recommendation from `rho`

`rho = 0.970` &rarr; cells [[0, 0], [2, 8], [4, 8], [6, 4]]

## Figures

![fig_frontier](fig_frontier.png)

![fig_rank_budget](fig_rank_budget.png)

![fig_min_lora](fig_min_lora.png)

![fig_theory_scatter](fig_theory_scatter.png)

![fig_spectra](fig_spectra.png)

![fig_pareto](fig_pareto.png)

![fig_compare](fig_compare.png)
