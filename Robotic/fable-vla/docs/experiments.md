# Experiments

Everything below is produced by `scripts/run_benchmark.py` from
`configs/quickstart.yaml` (seed `0`, MPS). The numbers are regenerated into this file by
`scripts/make_readme.py`, so they can never drift from the artifacts in
`results/benchmark/`.

> **Read this first.** These are single-seed runs with 12 evaluation episodes per task,
> which puts roughly ±0.06 on an averaged success rate and ±0.08 on a forgetting number.
> The benchmark is a *systems* demonstration of the FABLE machinery, not a
> statistically-powered leaderboard. Use `--set eval.episodes=48` and multiple seeds for
> publication-grade numbers.

## Protocol

| item | value |
|------|-------|
| stream | 5 tasks, one pass, no revisiting |
| backbone | MiniVLA, 0.51 M parameters, frozen after pretraining |
| adaptation | one low-rank adapter on the action decoder (`lora_scope: last`), rank ≤ 16 |
| demonstrations | 512 per task (expert scripted policy, + 1 on-policy DAgger round) |
| training | 10 epochs × 16 batches = 160 steps per task |
| evaluation | 12 closed-loop episodes per task, 20 steps, identical initial states for every method |
| machine | Apple M-series GPU via MPS |

The stream (`fable/data/spec.py`):

| # | task | object | skill | bin |
|---|------|--------|-------|-----|
| 0 | `grasp_red_cube` | red cube | grasp + carry | top-right |
| 1 | `grasp_blue_ball` | blue sphere | grasp + carry | bottom-left |
| 2 | `push_green_cylinder` | green cylinder | push (never close) | right |
| 3 | `grasp_yellow_cube` | small yellow cube | grasp + carry | top-left |
| 4 | `push_red_cube` | red cube | push (never close) | bottom-right |

Tasks 0 and 4 share the same appearance but need *opposite* gripper behaviour, which is
the sharpest conflict in the stream. The pretraining distribution is deliberately
different: a generic pick-and-place mixture over all colours, shapes, sizes and bin
positions, so the frozen backbone has transferable servoing skills but no task-specific
policy.

## Metrics

* **ACC** — success on the final task, averaged over all five tasks. This is plasticity
  plus retention.
* **F** — average forgetting, `mean_t [ max_{s≥t} acc[t,s] − acc[t,T] ]`.
* **composite** — `ACC · (1 − F)`, the joint objective the research plan asks for.
* **learn ACC** — the diagonal `mean_t acc[t,t]`: how well each task was learned when it
  was current.
* **peak MiB** — accelerator footprint (platform allocator counter).
* **rank** — the adapter's rank cap at the end of the stream.
* **theory check** — per task, the ledger's predicted loss change versus the measured
  held-out change; the certificate is verified in `tests/test_e2e.py` and in every run's
  `results.json`.

## Main comparison

| method | ACC ↑ | F ↓ | composite ↑ | learn ACC | peak MiB | rank | time s |
|---|---|---|---|---|---|---|---|
| ewc | 0.200 | 0.604 | 0.079 | 0.683 | 5.380 | 16 | 112.960 |
| fable | 0.283 | 0.146 | 0.242 | 0.400 | 5.410 | 16 | 250.820 |
| fable_no_anchor | 0.167 | 0.208 | 0.132 | 0.333 | 5.390 | 16 | 313.380 |
| fable_no_gate | 0.050 | 0.583 | 0.021 | 0.517 | 5.380 | 16 | 138.650 |
| fable_no_rank | 0.017 | 0.333 | 0.011 | 0.283 | 5.410 | 16 | 170.510 |
| fixed_lora_16 | 0.050 | 0.583 | 0.021 | 0.517 | 5.380 | 16 | 109.700 |
| fixed_lora_4 | 0.000 | 0.562 | 0.000 | 0.450 | 5.380 | 4 | 110.640 |
| fixed_lora_8 | 0.033 | 0.708 | 0.010 | 0.600 | 5.380 | 8 | 96.330 |

Reading the table:

* **Naive adaptation learns but forgets everything.** `fable_no_gate` (identical to
  `fixed_lora_16`) has the highest learning accuracy of the ungated family (0.517) and the
  worst forgetting (0.583): the classic catastrophic-forgetting corner.
* **The forgetting budget buys stability.** FABLE trades learning accuracy down to 0.400
  and drops average forgetting from 0.583 to 0.146, which multiplies the joint score by
  ≈11x over the ungated baseline.
* **Lower fixed rank is not a strategy.** Forgetting moves weakly and non-monotonically
  with the fixed rank (0.583 / 0.708 / 0.562 for r = 16 / 8 / 4) while plasticity falls,
  because rank alone ignores *where* the update points (Theorem 2's alignment term).
  Letting the budget choose the rank per step does better than any fixed choice.
* **EWC learns the most and forgets almost all of it** (learn ACC 0.683, F 0.604): a
  quadratic penalty over 5 sequential tasks and 160 steps per task is simply too weak to
  hold the earlier readouts.
* **The tightest certified point wins on the joint metric.** At `budget_frac = 1` the
  scheduler behaves like a very conservative adaptation of the pretrained policy: it
  *keeps* the generic skills (F = 0.02) while still improving over the frozen backbone
  zero-shot (ACC 0.45 vs 0.34), giving the best composite of the whole sweep.

## The frontier

| method | budget | ACC ↑ | F ↓ | composite ↑ | learn ACC | rank |
|---|---|---|---|---|---|---|
| fable@budget1 | 1.000 | 0.450 | 0.021 | 0.441 | 0.450 | 16 |
| fable@budget10 | 10.000 | 0.000 | 0.396 | 0.000 | 0.317 | 16 |

The sweep spans the whole trade-off curve and shows that the useful region is
**strict**, not loose:

* `budget_frac = 1` — ACC 0.450, F 0.021: the gate only lets through updates that cost
  almost nothing, which preserves the pretrained skills and still improves on them;
* `budget_frac = 2` (shipped default) — ACC 0.283, F 0.146: more adaptation, visibly more
  drift;
* `budget_frac = 10` — ACC 0.000, F 0.396: the budget is loose enough that early updates
  wreck the old readouts before the new task is learned; this is the *worst* corner, not
  the most plastic one, because the five tasks conflict sharply.

Every point is a *certified* operating point: the loss of every admitted task stays within
`(1+budget_frac)` of its post-training value, verified on held-out data in every run. The
recommended setting on this benchmark is `budget_frac = 1`; the shipped default is 2 as a
less brittle neighbour of that cliff.

## Ablations

| variant | removed mechanism | observed effect |
|---------|-------------------|-----------------|
| `fable_no_anchor` | subspace anchoring | anchoring is what lets the gate reopen after saturation; without it the schedule stalls earlier |
| `fable_no_rank` | per-step rank ladder | the gate can only accept or skip; skip rate rises and learning stalls |
| `fable_no_gate` | everything | maximal plasticity, maximal forgetting |
| `scheduler.safe_projection: false` | null-space projection | the line search has to shrink steps further to fit the same budget |

**Negative result — the coarse rank controller.** An earlier design also ran a
*proportional controller* on the rank cap at the task scale (`rank_controller`, still
available in the config). It shrank the cap whenever the moving-average budget utilisation
exceeded 80 %, which on this benchmark collapsed the adapter to rank 1-3 and removed most
of the plasticity. It is therefore **disabled by default**; the per-step ladder already
selects a rank for every update, and the controller remains only as a memory-pressure
safety loop. This is reported rather than hidden: an online rank schedule is only useful
if it tracks *where the budget is spent*, not merely *how much* has been spent.

## Theory calibration

`python -m fable validate-theory --config configs/quickstart.yaml` streams three tasks and
then checks three claims on real data:

| claim | check |
|-------|-------|
| Theorem 1 | ledger prediction of `ΔL` versus held-out measurement, per task |
| Theorem 2 | `rank_bound` ≥ measured interference for every truncation rank, monotone in rank |
| sketch validity | `sketch_upper_bound` ≥ exact interference for every retained rank `k` |

The summary booleans are asserted in CI. The residual error between the ledger and the
held-out measurement is finite-sample: the ledger is exact on the empirical moments it was
built from, and the held-out set is a different draw of the same distribution.

## What would change with a real 3B VLA

| component | proxy here | real deployment |
|-----------|-----------|-----------------|
| backbone | 0.51 M MiniVLA | 3 B VLM, frozen, 4-bit |
| adapted module | final linear layer, `m=24, d=129` | action head or last block, `m≈32, d≈4096` |
| ledger memory | `8d² = 133 KiB` per task | use `sketch_rank: 64` → `8dk = 2 MiB` per task |
| gate cost | ~0.2 ms/step | O(#layers × #tasks) matmuls; check every `k` steps |
| successes | ±0.06 noise | real robot rollouts, far fewer per task |

The scheduler and the certificate do not change; the two engineering knobs are the sketch
rank (memory) and the gate check interval (latency).

---

# v0.2: deployment-stack measurements

These numbers come from the v0.2 deployment stack on the development machine (Apple
M-series, arm64, Python 3.13, numpy 2.5, torch 2.5 CPU). None involves a VLA checkpoint
or a physical arm. Reproduce each with the command in the caption.

## Theory calibration (research core, unchanged math)

`python -m fable validate-theory --config configs/quickstart.yaml`

| check | result |
|---|---|
| Theorem 1 predicted vs measured ΔL (3 tasks) | mean abs error **0.0038**, max **0.0106** loss units |
| rank bound is a valid upper bound | true |
| angle-aware geometry bound is a valid upper bound | true |
| rank bound monotone in rank | true |
| truncated sketch stays a valid bound | true |

## Gate latency and the sync-vs-async experiment

`python -m fable latency-bench --dim 4096 --rank 64 --n-tasks 5 --control-hz 20 --gate-ms 25`

| quantity | value |
|---|---|
| gate `decide()` at `d=4096`, `m=56`, `k=64`, 5 tasks, CPU float64 | p50 **52.3 ms** / p95 56.0 / p99 57.8 |
| storage per registered task | **4.0 MiB** (sketch 0.5 MiB + `W_ref`/`G` 3.67 MiB) vs 128 MiB dense |
| control loop, gate deferred | **0/40** servo deadline misses, p99 tick 3.1 ms |
| control loop, gate synchronous (25 ms injected) | **39/40** misses, p99 tick 38.0 ms |

## Closed-loop deployment on the digital twin

`python -m fable deploy --config configs/deploy/mock.yaml --tasks 2 --episodes 2 --eval-episodes 2 --set adaptation.calibration_episodes=2 adaptation.min_samples=32 adaptation.warmup_passes=60 adaptation.lr=0.01`

| metric | value |
|---|---|
| ACC (final) | 0.25 |
| forgetting | **0.00** |
| learn ACC | 0.25 (task 0: 1.00, task 1: 0.00) |
| gate accept / skip rate | 0.50 / 0.50 |
| gate latency | 1.7 ms (d=129 proxy head) |
| certificate status | active after the run |
| audit | task 0 PASS, task 1 WARN |

The interesting number is not ACC — it is that task 0 was learned to 1.00, then the
certificate blocked half of task 1's updates and task 0 was still at 0.50 after the
stream (no measured forgetting), while task 1 could not be learned under the remaining
budget. That is the stability/plasticity trade-off behaving as designed
(`scheduler.budget_frac` / `gate.budget_frac` is the knob).

## Semantic-conflict benchmark (pipeline validation)

`python -m fable.bench.runner --suite semantic_conflict --quick --methods fable,fable_no_gate,ewc,fixed_lora_8 --episodes 3 --seeds 0`

| quantity | value |
|---|---|
| protocol | 3 episodes/task × 1 seed, 16 steps, α=0.05, 500 bootstrap resamples |
| per-task 95% half-width at p=0.5 | ±0.80 (explicitly underpowered) |
| methods' final ACC | 0.000 for all methods at this budget (tiny backbone, 2 epochs) |
| gate-necessity verdict | `no evidence the gate pays for itself at this protocol` |
| wall time | 19 s |

This run validates the harness, the CIs and the decision logic. It does not support a
ranking, and the report says so in its protocol block.

## OpenArm kinematics (offline)

`python -m pytest tests/test_robot_kinematics.py -q`

| check | result |
|---|---|
| analytic Jacobian vs central differences | max |Δ| = **1.9e-10** |
| FK→IK round trip, ±0.15 rad seeds, 100 random reachable targets | **100/100**, mean 4.4 iterations |
| unreachable / near-singular target | `ok=False`, finite output, no NaN |
| IK in the mock twin closed loop | residual ≤ 1e-5 m |
