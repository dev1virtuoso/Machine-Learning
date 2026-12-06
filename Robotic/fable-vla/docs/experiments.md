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
