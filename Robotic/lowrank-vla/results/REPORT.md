# Experimental report

> Generated summary of the artifacts in this snapshot. Regenerate the full
> frontier with `make sweep && make analyze`; the tables below are filled from
> `runs/sweep/sweep.csv` when available and from the completed single-cell runs
> otherwise.

## Configuration

| Item | Value |
|---|---|
| Source → target | `S6` (6-DoF) → `T7` (7-DoF redundant) |
| Source demonstrations | 700 episodes (truncated at convergence), 14 epochs |
| Target demonstrations | 240 episodes |
| Reference model | 2-block ViT, d=64, 6-D canonical twist head, ~200k parameters |
| Adaptation | frozen trunk + `W_c`; `P` (rank `r_p`) + block LoRA (rank `r_l`) |
| Evaluation | 16–48 held-out goals, 40 steps, deterministic |
| Success | final EE distance < 2 cm **and** gripper closed |

## Baselines

| Policy | Success | Reach | Notes |
|---|---|---|---|
| Oracle expert | **1.00** | 1.00 | upper bound, no learning |
| Analytic `J†(q_home) · z_expert` | **1.00** | 1.00 | rank-6 projection, state-aware command |
| Source policy on `S6` | **0.71** | 0.71 | 48 goals, held-out |
| Zero-shot learned projection on `T7` | 0.00 | 0.00 | `P` only, no target training |
| `(r_p, r_l) = (2, 8)`, 16 epochs | 0.19 | 0.19 | block LoRA, 16 goals |

## Theory instantiation (`results/theory.json`)

| quantity | value |
|---|---|
| samples | 2 791 |
| `dim_feature / dim_canonical / dim_action` | 65 / 6 / 7 |
| `σ(N)` | 5.15, 3.29, 2.06, 0.91, 0.43, 0.24 |
| `σ(M(I−Q))` | 2.00, 1.45, 1.31, 1.00, 0.68, 0.51, 0.36 |
| `rank(M)` @99 % | 7 |
| `rank(N)` @99 % | 4 |
| `rank(M(I−Q))` @99 % | 7 |
| energy outside `row(W_c)` | **98.2 %** |
| predicted RMSE floor, `r_l = 0` | 0.031 |

![spectra](fig_spectra.png)

![predicted surface](fig_theory_surface.png)

**Reading.** The canonical operator `N` is genuinely low-rank (4 of 6), so the
*projection-representable* part of the embodiment gap is small. But it is also
only 1.8 % of the ideal map's energy: the state-dependent residual dominates.
The theory therefore predicts that `P` alone cannot transfer and that LoRA must
carry almost everything — which is what the zero-shot and adaptation numbers
show.

## Status

- Theory instantiation: complete.
- Source pre-training and evaluation: complete.
- Analytic zero-shot check: complete.
- `(r_p, r_l)` frontier: one completed cell in this snapshot; the sweep is
  resumable (`make sweep`) and each cell is independent.

## Reproduce

```bash
make test                      # 26 tests, ~40 s
make pretrain                  # source VLA
make sweep                     # frontier (resumable)
make analyze                   # regenerate this file + figures
```
