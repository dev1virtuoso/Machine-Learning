# Experiments: protocol, grid and what each result means

## Research questions

**RQ1 (frontier).** How does the minimal LoRA rank needed for a target success
rate depend on the projection rank `r_p`? Is there a region where `r_l` can be
reduced substantially without losing performance?

**RQ2 (rank budget).** Is the error governed by `r_p + r_l` (the
bottleneck-free prediction) or does the canonical bottleneck create a floor?

**RQ3 (data/parameter efficiency).** At a fixed target-demonstration budget, how
much parameter-efficient adaptation is enough compared to the analytic
projection alone?

## Protocol

| Item | Value |
|---|---|
| Source pre-training | 700 episodes, 14 epochs, AdamW 3e-3 |
| Target adaptation | 240 episodes, 8–16 epochs, AdamW (P: 1e-2, LoRA: 6e-3) |
| Held-out goals | 100 goals, disjoint seed from training goals |
| Evaluation | 48–100 closed-loop episodes, 40 steps, deterministic policy |
| Success | final EE distance < 2 cm **and** gripper closed |
| Seeds | data seeds fixed; adaptation seed = `seed + 17·r_p + r_l` |
| Grid | `r_p ∈ {2,4,6}`, `r_l ∈ {0,4,8}` (9 cells, block LoRA) |

Every sweep cell re-uses the **same frozen checkpoint**, the same target data,
the same optimiser budget and the same evaluation goals. Only `(r_p, r_l)`
changes. This is the design decision that makes the heat map interpretable.

## What is measured

1. **Success rate** — the headline number.
2. **Reach rate** — success without the gripper condition (diagnostic).
3. **Final distance** — mean / median / p90 over episodes.
4. **Held-out action RMSE** — per-dimension, on demonstrations. This is the
   quantity the theorems bound.
5. **Zero-shot success** — the analytic projection before any gradient step.
6. **Parameter counts** — projection, head LoRA, block LoRA, total trainable.

## Reading the results

- **The frontier** (`fig_frontier.png`): rows are `r_p`, columns `r_l`. A
  decreasing staircase to the right means LoRA substitutes for projection rank;
  a flat row means it does not.
- **Rank-budget collapse** (`fig_rank_budget.png`): success plotted against
  `r_p + r_l`. Perfect collapse is the bottleneck-free prediction (Theorem 2);
  the residual spread is the bottleneck (Theorem 3).
- **Minimal LoRA rank** (`fig_min_lora.png`): the smallest `r_l` that reaches a
  success threshold, per `r_p`, next to the theory's prediction at a
  data-calibrated RMSE tolerance.
- **Theory scatter** (`fig_theory_scatter.png`): measured action RMSE against
  the data-weighted prediction and the rank lower bound, log-log. Points should
  sit above the lower bound and track the prediction.
- **Spectra** (`fig_spectra.png`): where the embodiment energy lives. The gap
  between `σ(N)` and `σ(M(I−Q))` is the part of the gap that only LoRA can buy.

## Hypotheses and decision rules

| Hypothesis | Supported if | Falsified if |
|---|---|---|
| H1: a low-`r_p` region needs much less `r_l` | minimal `r_l` drops by ≥ 2× from `r_p=0` to `r_p=4` | the minimal `r_l` is flat in `r_p` |
| H2: there is a positive LoRA floor | even at `r_p=6`, `r_l=0` is below the best success | `r_p=6, r_l=0` matches the best cell |
| H3: the bottleneck is measurable | `||M(I−Q)||²/||M||²` is non-trivial and predicts the floor | the ratio is ≈ 0 |
| H4: the projection is parameter-efficient | success/parameter dominates LoRA-only at equal parameter count | LoRA-only dominates everywhere |

All four are answered by the generated `results/REPORT.md`, not by hand.

## Baselines

- **Zero-shot analytic projection** — computed before adaptation. This is the
  strongest "no learning" baseline and the one the thesis is really about.
- **Projection-only** (`r_l = 0`) — row of the grid.
- **LoRA-only** (`r_p = 0`) — column of the grid.
- **Block LoRA** (`lora_scope: head+blocks`) — practical extension, outside the
  exact theorem. Run with `--set model.lora_scope=head+blocks`.

## Known confounds

1. **Success saturation.** Closed-loop feedback is forgiving: even a half-gain
   analytic projection converges (see `docs/LIMITATIONS.md`). If success
   saturates at 100% for many cells, use the action-RMSE panel — it is the
   quantity with dynamic range, and it is the one the theory bounds.
2. **Visual domain gap.** Part of the target error is perception, not action
   geometry. The theory only models the linear action interface; the report
   states the residual ridge error so the reader can see how much of the
   action is explained linearly.
3. **Small model.** Absolute success numbers are not comparable to a 7B VLA.
   The *shape* of the frontier is the claim.
