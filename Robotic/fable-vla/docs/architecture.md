# Architecture

FABLE is a small library with one job: run a sequence of tasks through a frozen VLA
backbone while a *forgetting ledger* decides, at every optimiser step, whether the LoRA
update may land.

```
                       ┌──────────────────────────────────────────────────────┐
  task stream          │                    FABLE runtime                     │
  ───────────►         │                                                      │
                       │  ┌────────────┐   ┌─────────────┐   ┌──────────────┐  │
  procedural data ────►│  │  Trainer   │──►│  GatedAdam  │──►│  MiniVLA     │  │
  (renderer + 2-D sim) │  │ (per task) │   │ (per step)  │   │ (frozen back │  │
                       │  └─────┬──────┘   └──────┬──────┘   │  bone + LoRA)│  │
                       │        │                 │          └──────────────┘  │
                       │        │ task summary    │ candidate dW             │
                       │        ▼                 ▼                          │
                       │  ┌────────────┐   ┌─────────────┐                    │
                       │  │ RiskLedger │◄──│  Scheduler  │                    │
                       │  │ (budgets)  │   │ (gate, rank,│                    │
                       │  └────────────┘   │  anchor)    │                    │
                       │                   └─────────────┘                    │
                       └──────────────────────────────────────────────────────┘
```

## Repository map

| path | responsibility |
|------|----------------|
| `fable/theory/linear_regression.py` | Theorem 1-3, `TaskLossMoments`, rank bound, geometry helpers |
| `fable/theory/subspace.py` | covariance sketches, streaming moments, principal angles |
| `fable/theory/risk.py` | `RiskLedger`: per-task budgets, exact evaluation, anchor gradient |
| `fable/models/lora.py` | `ProjectedLoRA` (rank-capped dense delta) + `AdapterStack` |
| `fable/models/encoders.py` | CoordConv vision tower with a spatial descriptor, instruction table |
| `fable/models/minivla.py` | the proxy VLA: frozen backbone + adapted action decoder |
| `fable/data/spec.py` | the five task specifications (+ the pretraining mixture) |
| `fable/data/render.py` | vectorised NumPy rasteriser (table, object, bin, gripper) |
| `fable/data/sim.py` | vectorised 2-D contact simulator + scripted expert |
| `fable/data/tasks.py` | dataset construction from the expert |
| `fable/continual/gated_optim.py` | Adam in weight space + rank/step ladder + admission gate |
| `fable/continual/scheduler.py` | the three control loops (gate, anchor, rank) + trace |
| `fable/continual/trainer.py` | per-task loop, moments collection, task registration |
| `fable/continual/evaluator.py` | closed-loop rollouts, supervised loss, feature dumps |
| `fable/continual/ewc.py` | online EWC baseline |
| `fable/continual/pretrain.py` | backbone pretraining + DAgger |
| `fable/continual/stream.py` | orchestration + artifact writing |
| `fable/baselines/registry.py` | every baseline as a config preset of the same runner |
| `fable/analysis/*` | metrics, figures, markdown report, theory calibration |
| `fable/cli.py` | `pretrain` / `run` / `sweep` / `report` / `validate-theory` / `smoke` |

## The four phases of a run

1. **Pretrain** (`continual/pretrain.py`). Behaviour cloning on a *generic* pick-and-place
   mixture over all colours, shapes, sizes and bin positions, then DAgger rounds: the
   current policy is rolled out, every visited state is relabelled with the scripted
   expert, and the model is retrained. The result is a closed-loop competent, task-agnostic
   VLA whose features are then frozen.
2. **Build the stream** (`data/tasks.py`). Five task datasets are generated procedurally
   from the scripted expert; no downloads, no assets, fully deterministic given the seed.
3. **Adapt** (`continual/stream.py` → `trainer.py` → `gated_optim.py`). For each task in
   order: train, register the task summary with the ledger, evaluate every task seen so
   far in the simulator.
4. **Report** (`analysis/*`). Success matrix, forgetting, composite score, peak memory,
   scheduler trace, theory calibration, figures and a markdown table.

## The per-step control loop

```python
pred, h = model(images, slots)          # forward (h = decoder input features)
loss = mse(pred, actions) + ewc         # task loss (+ optional baseline regulariser)
loss.backward()

g_anchor = scheduler.anchor_gradient()  # exact gradient of sum_t F_t, if anchoring
if g_anchor: delta.grad += g_anchor

outcome = optimizer.step()              # GatedAdam:
#   1. Adam step dW in weight space (no state mutation yet)
#   2. for r in rank_ladder:  dW_r = truncate(dW, r);  if gate(W + dW_r).accepted: commit
#   3. for scale in (0.5, 0.25, 0.1): retry with a smaller step at the lowest rank
#   4. otherwise: skip (parameters and Adam moments untouched)

scheduler.observe(outcome)              # update utilisation window, anchor timer, rank cap
```

`gate()` is a pure function of the candidate delta and the ledger:

```python
def gate(deltas):
    estimates = ledger.evaluate(effective_weights + deltas)   # Theorem 1, all past tasks
    util, worst = ledger.utilisation(estimates)               # max_t F_t / eps_t
    return GateDecision(accepted=ledger.admits(estimates), utilisation=util, ...)
```

## Memory model

For a single adapted layer of shape `m × d`:

| object | bytes | default (`m=24, d=129`) |
|--------|-------|--------------------------|
| dense adapter `D` | `4 m d` | 12 KiB |
| Adam `m` and `v` | `8 m d` | 24 KiB |
| per-task `Σ` (exact) | `8 d²` | 133 KiB |
| per-task `Σ` (sketch, `k` kept) | `8 d k` | configurable |
| per-task `G` | `8 m d` | 25 KiB |
| per-task `W_ref` | `8 m d` | 25 KiB |

`memory.py` tracks the peak footprint of the process on CUDA (exact allocator counter),
MPS (current allocation sampled) or CPU (RSS). The rank controller reads
`memory.utilisation()` and shrinks the adapter when the budget is approached; because the
adapter is dense, shrinking the rank does *not* free memory — what it frees is
*interference budget*, and the guard exists to stop the controller from spending
plasticity when the device is already under pressure.

The 8 GiB profile (`configs/edge_8gb.yaml`) keeps `n = 1024` demonstrations per task,
`d = 193`, `m = 24`; the frozen backbone is ~1.2 M parameters and the whole run peaks well
below 1 GiB, leaving the budget for a real 3B backbone. Swapping in a 3B VLM changes the
backbone term (`4 · params`), not any of the accounting above.

## Why the adapter is a dense delta, not `B A`

Vanilla LoRA stores `(B, A)` with `B ∈ R^{m×r}, A ∈ R^{r×d}`. FABLE stores the update `D`
directly and enforces `rank(D) ≤ r` by an SVD truncation after each committed step. The
reachable functions are identical (a rank-`r` additive update), but three things become
possible that the factorised form cannot do without re-initialisation:

1. the *applied* update is known exactly before it is committed (the gate needs this),
2. the *rank* can be changed online,
3. the accumulated adapter can be projected onto a new rank cap losslessly (Eckart–Young).

The cost is `m·d` floats instead of `r(m+d)`; for an action decoder (`m ≈ 24`) this is
smaller than the factorised form would be for any realistic `d`. For a wide transformer
layer the trade-off flips, and `docs/experiments.md` documents the guidance.

## Device support

`resolve_device("auto")` prefers CUDA, then MPS, then CPU. All gate arithmetic runs in
float64 on the CPU (matrices are `m × d` and `d × k`), so switches between devices cannot
change an admission decision. The simulator and renderer are NumPy only.

## Guardrails

* **No silent fallback**: an unsupported device or an invalid config raises at start-up.
* **Deterministic seeds**: `set_seed` covers Python, NumPy and torch (including MPS).
* **Skip is a no-op**: a rejected step does not advance Adam's step counter, so the next
  step is not biased by a phantom update.
* **Budgets never quietly relax**: `budget_adapt` is off by default and only used by an
  explicitly-labelled ablation; the report shows which runs had it enabled.
