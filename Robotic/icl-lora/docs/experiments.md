# Experiments

The benchmark is designed around one decisive question:

> Does the analytic ICL -> LoRA update produce the same held-out action
> function as an explicit gradient-descent LoRA fit on the same demonstrations,
> and what does it cost on an edge device?

Every experiment answers a narrower version of that question. The runner writes
CSV, JSON and PNG artifacts into `results/`; the generated
`results/README.md` contains the headline numbers from the last run.

## Protocol at a glance

| # | experiment | what varies | primary metric |
|---|---|---|---|
| 1 | ICL pretraining | support size | query MSE vs closed-form ridge |
| 2 | analytic vs GD LoRA | adaptation method | held-out action MSE, latency |
| 3 | rank recovery | LoRA rank | held-out MSE at known true rank |
| 4 | pixels in the loop | frozen CNN encoder | held-out action MSE |
| 5 | closed-loop arm | method | tracking success, path ADE |
| 6 | demo scaling | number of demo trajectories | success, ADE |
| 7 | edge scaling | context length | per-query latency, resident bytes |

## 1. ICL pretraining

A 6-layer linear-attention model is trained on synthetic linear regression:
`w ~ N(0, I)`, `x ~ N(0, I)`, `y = w^T x + 0.05 * noise`, 16 support pairs,
8 query points, 2500 AdamW steps. The learned reader is compared with

- the closed-form ridge reader (best `lambda` from a grid, oracle-tuned);
- one full-batch gradient step (best `eta` from a grid);
- the mean predictor.

The support-size sweep evaluates the same model at `N = 2, 4, 8, 16, 32, 64`.
The expected signature of in-context learning is a curve that improves with
`N` and beats the mean predictor, approaching (but not necessarily reaching)
ridge.

## 2. Analytic LoRA vs GD LoRA

Environment: the state-mode sandbox, three held-out tasks, six i.i.d.
demonstration pairs.

| method | what it does |
|---|---|
| zero-shot | base head only |
| analytic RRR (`r=2`) | this work |
| spectral (`r=2`) | naive SVD truncation ablation |
| full ridge | unconstrained closed form |
| GD LoRA (`r=2`) | Adam, 400 steps, best of three learning rates, standard LoRA init |
| long-context ICL | ridge reader fitted on the full context |

Fairness controls:

- identical demos and identical held-out pairs for every method;
- GD LoRA selects its learning rate on the demonstration loss only;
- all methods see the same frozen prior `W0`;
- the analytic method's ridge is `1e-6`, not tuned on held-out data.

The decisive signal is not that every method reaches zero MSE on a noiseless
linear problem. It is that the analytic update is **functionally
indistinguishable** from the GD fit while costing a single solve instead of
hundreds of Adam steps.

## 3. Rank recovery

A controlled problem with `d=32`, `p=8` and a task residual of exactly rank 2:

```
A = H (W0 + B* A*)^T + 0.01 * noise,   B* in R^{8x2}, A* in R^{2x32}.
```

RRR, spectral truncation, and a tuned one-step gradient are evaluated at
`r = 1, 2, 3, 4, 6, 8`. The expected signature is a sharp drop at `r = 2`,
with both low-rank projections far from the full-rank solution at `r = 1`.
RRR is the exact rank-constrained least-squares solution at `lambda = 0`; the
spectral ablation ignores the demonstration covariance. With ridge and noise
present, the empirical difference at `r = 1` is problem-dependent. The
full-rank ridge is a horizontal reference.

## 4. Pixels in the loop

The same sandbox, but features come from a frozen CNN that regresses
`(target_x, target_y, ee_x, ee_y)` from a 48x48 rendered scene. The encoder is
trained once on 8192 images (12 epochs) and then frozen. This experiment checks
that the translation chain survives a real perception front-end. Because the
encoder error is comparable to the arm's success tolerance, closed-loop success
is not the primary metric here; held-out action MSE and the encoder's
coordinate error are.

## 5. Closed-loop arm

A planar 2-link arm with damped resolved-rate control. A task is a 2x2 gain
`G` applied to the Cartesian error: `v = G (target - ee)`. The oracle produces
the demonstration trajectories. Three held-out tasks:

- strong clockwise curve (`R(-60 deg)`);
- anisotropic approach (`diag(1.25, 0.55)`);
- orbit (`0.9 I + 0.45 J`).

Six demonstration trajectories, 20 pairs each, are used for adaptation. Each
policy is rolled out from 24 random non-singular initial configurations for 80
control steps. Two metrics:

- **reach rate**: final / minimum distance below the success radius;
- **tracking success**: reach *and* mean path ADE against the oracle below
  0.10 world units.

The second metric is the one that tests whether the adapted policy reproduces
the *task's* behaviour, not merely whether it eventually reaches the goal (any
stable positive-definite gain reaches a stationary target).

## 6. Demo scaling

The arm experiment is repeated with 1, 2, 4 and 8 demonstration trajectories.
Each trajectory contributes 8 pairs and the actions carry 0.05 Gaussian noise,
so the number of demos has a measurable effect on estimation error. The
zero-shot policy is a flat reference. The expected signature is monotone
improvement of RRR with more demos and a flat zero-shot curve.

## 6b. Sequential tasks

The arm experiment adapts three held-out tasks in sequence and stores each
rank-2 adapter in a `LoRABank`. Because the translator never mutates the shared
head, task B cannot overwrite task A: the interference is zero by construction,
and the only sequential cost is the adapter swap. The benchmark measures the
swap at 0.020 ms (mean) and reports per-task success 0.96 / 1.00 / 1.00. The
price is `O(r(d+p))` storage per task (40 B in the state sandbox).

This is a deliberate design choice: the system trades a tiny per-task adapter
for interference-free continual use. A single merged adapter across tasks
would be smaller but would forget; that trade-off is not hidden.

## 7. Edge scaling

For `N = 8 ... 512`, `d = 32`, `p = 8`, `r = 2`, 512 queries:

- **ours**: precompute the adapter, merge once, time one `q @ W_eff^T` matmul;
- **long-context**: time `(q @ H^T) @ A` per query (no cached reader);
- **memory**: adapter bytes (`r(d+p) * 4`) vs raw context bytes
  (`N(d+p) * 4`).

This isolates the amortisation argument: the adapter's per-query cost is flat
in `N`, the attention cost is linear in `N`, and the adapter is orders of
magnitude smaller than the context at realistic demo counts.

## Metrics

- **held-out action MSE**: mean squared error on pairs drawn from the same task
  but not used for adaptation.
- **adaptation latency**: wall-clock time of the adaptation call, median of
  repeated calls after warmup. For GD LoRA this includes all Adam steps.
- **adapter bytes**: `A_lora` plus `B_lora`, measured from tensor storage.
- **path ADE**: mean Euclidean distance between the policy's end-effector
  trajectory and the oracle's, starting from the same state.
- **tracking success**: reach and `ADE < 0.10`.
- **peak RSS**: process-wide peak resident memory, reported as a coarse
  secondary metric. The analytical byte counts are the primary memory metric
  because they are hardware-independent.

## Reproduce

```bash
# full suite (trains the vision encoder on first run, then caches it)
python -m icl_lora.cli benchmark --out results

# skip the CNN experiment
python -m icl_lora.cli benchmark --out results --no-vision

# fast smoke run
python -m icl_lora.cli benchmark --out results_quick --quick --no-vision
```

Artifacts:

```
results/
  summary.json
  equivalence.csv
  rank1_ablation.csv
  rank_sweep.csv
  vision.csv
  arm_tracking.csv
  demo_scaling.csv
  edge_scaling.csv
  icl_sweep.csv
  fig_icl_sweep.png
  fig_equivalence.png
  fig_rank_sweep.png
  fig_vision.png
  fig_vision_sample.png
  fig_arm_tracking.png
  fig_trajectories.png
  fig_demo_scaling.png
  fig_edge_scaling.png
  README.md
```

## Honest limitations

- The linear sandbox is noiseless and exactly linear, so the analytic and GD
  fits agree to machine precision. That validates the implementation of the
  translation; it is not evidence about a real VLA.
- The arm is a 2D kinematic toy. The closed-loop success numbers are sensitive
  to the controller, the success radius, and the encoder error. The path-ADE
  metric is more informative than binary success.
- The vision encoder is trained on synthetic renders. A real VLA encoder is
  frozen and much richer; the translation layer does not depend on this
  particular encoder, but the perception error profile does.
- GD LoRA is given 400 Adam steps and three learning rates. That is a strong
  baseline for a linear head, and it converges to the same optimum; on a deep
  network it would not be expected to match the closed-form solve.
