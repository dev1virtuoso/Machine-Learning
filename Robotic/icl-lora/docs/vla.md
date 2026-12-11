# Phase 2: the closed form as a LoRA initialiser for a VLA

The phase-1 claim is exact and narrow: for a **linear** readout, the closed-form
reduced-rank solution is the constrained optimum, so analytic adaptation
reproduces gradient LoRA at a fraction of the cost. This page is about the
different question that has to be asked before any of that is claimed for a real
vision-language-action model.

**Short answer, measured here:** a closed-form reduced-rank initialisation on
the action-expert layers gives a *small and budget-dependent* improvement in
final fine-tuning loss (up to ≈6 % at the smallest demonstration budget with a
3× longer schedule), no measurable convergence-speed gain, and no consistent
closed-loop action-error gain. The forward-only variant degenerated to a no-op
under demonstration-loss scale selection. Standard zero initialisation is a
strong baseline. This is a negative-leaning result, and the repository reports
it as such.

---

## 1. Why phase 1 does not transfer for free

Three independent problems, all of which are real:

1. **Where the adapter has to live.** State-of-the-art practice applies LoRA to
   all linear layers of the action expert (attention, MLP, adaRMS, action
   projections). OpenVLA's own ablations report that fine-tuning only the last
   layer is far weaker than LoRA over all layers; π0-style action experts adapt
   across the whole expert. A closed form for the final projection alone cannot
   reproduce that effect.
2. **The identity is not proved for a deep nonlinear model.** "Linear attention
   ≡ one gradient step" and "ridge ≡ sufficient-statistics readout" are theorems
   about linear models. In a VLA the features are nonlinear, the visual domain
   shift is significant, and the action distribution is multimodal
   (flow matching / diffusion). The least-squares-optimal `Δ_r` is optimal for
   the linear surrogate, not necessarily on the VLA's pretrained manifold.
3. **Compute reality.** OpenVLA-7B needs ≈7 GB of VRAM at 4-bit inference and
   ≈16.8 GB in bf16 (figures reported by the OpenVLA project, not measured
   here). The "edge-runnable" positioning of phase 1 does not survive a real
   VLA; the CPU OpenArm + linear-head path is the deployable baseline.

So the reframing implemented here is:

> use the closed form as a **LoRA initialiser**, then allow a small number of
> gradient steps, and compare against standard zero/Gaussian initialisation.

The honest contribution is then a falsifiable question rather than an
unproven identity.

---

## 2. What is implemented

### 2.1 The surrogate

A CPU-runnable VLA surrogate, deliberately small enough to be auditable:

| component | design |
|---|---|
| observations | 64×64 RGB top-down manipulation scenes, rendered in NumPy |
| language | token sequences from a 20-word colour/shape/verb/direction vocabulary |
| tasks | put/push/move a coloured object to a coloured target pad; held-out colour×target compositions and a shifted palette |
| expert | analytic 2D policy producing `(dx, dy, gripper)` action chunks of length 4 over 8-step episodes |
| model | small conv vision encoder (40,096 params) + token encoder + flow-matching action expert (3 DiT-style blocks, `d=128`, adaLN, cross-attention), 1,284,771 params total |
| action head | conditional flow matching; Euler sampling with 8 steps |
| data | 1500 train episodes, 200 meta-val, 400 held-out (272 test, 128 demo pool) |

This is not OpenVLA and not π0. It is a model with the *structural* properties
that matter for the question: a vision encoder, a language conditioner, a
flow-matching action expert, domain shift, and enough capacity that adaptation
is non-trivial.

### 2.2 LoRA everywhere

`src/icl_lora/vla/lora_all.py` injects rank-8 LoRA into **every** `nn.Linear` of
the action expert:

- trainable LoRA parameters: **98,352** = **7.11 %** of the 1.28 M-parameter
  model (consistent with the ~13 % figure quoted for π0 action-expert LoRA being
  model-size-dependent);
- zero-init (standard, `B = 0`), Gaussian (small random factors, scale selected
  on demo loss), and closed-form initialisation from a dense `Δ` (exact via SVD,
  rank-truncated when needed);
- merge/unmerge is exact and unit-tested, so the initialised state and the final
  state are the same object the phase-1 translator would produce.

### 2.3 The closed-form initialiser

For each target layer `ℓ`, with input activations `H_ℓ` captured by a hook on a
forward pass over demonstration batches:

```
S_ℓ = H_ℓᵀ H_ℓ + λI,     G_ℓ = R_ℓᵀ H_ℓ,
M_ℓ = G_ℓ S_ℓ^{-1/2},     Δ_ℓ = SVD_r(M_ℓ) S_ℓ^{-1/2},
B_ℓ A_ℓ = Δ_ℓ.
```

Two target definitions are implemented:

- **forward-only** (`analytic_output_only`): only the action-output projections
  are initialised, using the direct action residual as the target. No backward
  pass. This is the "no-backprop" limit.
- **per-layer local linear target** (`analytic_all`): one backward pass on the
  demo batch gives `∂L/∂Y_ℓ`; `R_ℓ = −η ∂L/∂Y_ℓ` is a descent-direction target
  in the layer's output space. This uses one backward pass and is documented as
  such: it is an initialisation procedure, not a gradient-free adaptation claim.

The step scale `η` is chosen from `{0, 0.25, 0.5, 1, 2, 4}` on the
*demonstration* loss only; the Gaussian scale is chosen from a comparable grid
on the same probe. `η = 0` means "the initialiser selected itself off", and it is
reported honestly rather than hidden.

---

## 3. Protocol

- Pretrain once (1200 flow-matching steps, batch 64) on the meta-training split;
  every adaptation strategy starts from the same frozen weights.
- Few-shot adaptation with `n ∈ {4, 8, 16, 32}` demonstration episodes.
- Fixed budget: 60 Adam steps at lr 3e-3 with gradient clipping; the
  `*_extended` variant gets 3× (180) steps, because an initialisation that
  needs a few steps to pay off should be allowed to.
- Evaluation on the held-out compositions **and** the shifted palette (the
  domain-shift split), never used for adaptation.
- Metrics: initial loss (step 0, i.e. the effect of the initialiser alone), loss
  curve, steps to a fixed threshold (0.85× the zero-init demo loss), final loss,
  held-out action ADE and position ADE, re-observed closed-loop success rate,
  trainable-parameter fraction, wall-clock.
- 3 adaptation seeds, 87 runs total, CPU, 4 threads, deterministic.
  Wall-clock: 105 s pretrain + 366 s adaptation grid + evaluation ≈ 475 s.

Reference points (`head_only`, `full_last_block`) are *full* fine-tuning of
small parts of the model, not LoRA; they show what "only the last layer"
buys and are not part of the initialiser comparison.

---

## 4. Results

### 4.1 Pretraining

The surrogate trains to a stable flow-matching objective and produces actions
that follow the expert on the training split; under the held-out palette shift
the frozen model is clearly out of distribution (the adaptation problem is
real):

| split | ADE | success |
|---|---|---|
| train | 0.394 | 0.00 |
| meta-val (held-out compositions, base palette) | 0.391 | 0.00 |
| held-out (compositions + palette shift) | 0.348 | 0.00 |

(The `pretrained` row in the adaptation table below uses the study's chunk-level
evaluation and reports ADE 0.326; the two numbers are different evaluation sets,
not a contradiction.)

The success metric (final distance < 0.09 in scene units after a re-observed
rollout) is brutal for this tiny model; the *relative* comparisons below are
what matter.

### 4.2 Does the initialiser change the starting point?

Loss after initialisation at step 0 (mean over seeds):

| strategy | n=4 | n=8 | n=16 | n=32 | uses backward |
|---|---|---|---|---|---|
| zero | 0.5884 | 0.5923 | 0.4229 | 0.4713 | no |
| gaussian | 0.5854 | 0.5923 | 0.4229 | 0.4690 | no |
| analytic_output_only | 0.5884 | 0.5923 | 0.4229 | 0.4713 | **no (η→0)** |
| analytic_all | 0.5820 | 0.5909 | 0.4215 | 0.4684 | yes (1 backward) |
| analytic_all_extended | 0.5820 | 0.5909 | 0.4215 | 0.4684 | yes (1 backward) |

Readings:

- The **per-layer closed-form init lowers the initial loss** by 0.4–1.1 %
  (0.5884→0.5820 at n=4; 0.4713→0.4684 at n=32). Small but consistently in the
  right direction.
- The **forward-only initialiser selected `η = 0` on the demonstration probe at
  every budget**, i.e. its rank-`r` action-residual update did not reduce the
  demo loss under the fair scale grid, so it degenerates to the zero
  initialiser. This is an important negative result for the "no-backprop"
  variant of the idea on this model.
- The Gaussian initialiser's effect is small and seed-dependent (it is tuned on
  the same probe, so this is the fair comparison).

### 4.3 Final loss after the fixed budget

Mean final demonstration loss / held-out ADE (lower is better). `Δ` is the
reduction relative to zero init; bold is the best LoRA strategy per column.

| strategy | n=4 loss (Δ) | n=8 loss (Δ) | n=16 loss (Δ) | n=32 loss (Δ) |
|---|---|---|---|---|
| zero | 0.4511 | 0.5243 | 0.4070 | 0.4631 |
| gaussian | 0.4772 (−5.8 %) | 0.5923 (−13.0 %) | 0.4183 (−2.8 %) | 0.4643 (−0.3 %) |
| analytic_output_only | 0.4499 (+0.3 %) | 0.5300 (−1.1 %) | 0.4104 (−0.8 %) | 0.4600 (+0.7 %) |
| analytic_all | 0.4656 (−3.2 %) | 0.5270 (−0.5 %) | 0.4121 (−1.3 %) | 0.4813 (−3.9 %) |
| **analytic_all_extended** | **0.4245 (+5.9 %)** | 0.5184 (+1.1 %) | **0.4050 (+0.5 %)** | **0.4523 (+2.3 %)** |

Held-out action ADE (lower is better):

| strategy | n=4 | n=8 | n=16 | n=32 |
|---|---|---|---|---|
| pretrained (no adaptation) | 0.326 | 0.326 | 0.326 | 0.326 |
| zero | 0.376 | 0.347 | 0.305 | 0.346 |
| gaussian | 0.388 | 0.326 | 0.322 | 0.326 |
| analytic_output_only | 0.377 | 0.334 | 0.313 | 0.335 |
| analytic_all | 0.375 | 0.343 | 0.319 | 0.344 |
| analytic_all_extended | 0.360 | 0.367 | 0.309 | 0.339 |

![Loss curves](../results/vla/fig_loss_curves.png)

![Sample efficiency](../results/vla/fig_sample_efficiency.png)

Readings:

- The only strategy with a **consistent** final-loss improvement is
  `analytic_all_extended` (≈+0.5 % to +5.9 %, best at the smallest budget),
  which is also the only one given a longer schedule. That confound is real and
  stated: the 3× budget is part of the intervention, and a zero-init run with
  180 steps was not included in this grid (it would be the right next ablation).
- The per-layer analytic init with the *same* 60-step budget is **worse** than
  zero at three of four budgets. Starting closer to a local basin apparently
  costs exploration within a very short schedule.
- ADE does not follow loss consistently: at n=8 the extended variant is worse
  (0.367 vs 0.347), at n=4 it is better (0.360 vs 0.376). The differences are
  comparable to the seed standard deviation (0.06–0.07 at n=4), so they are not
  significant.
- Full fine-tuning of the last layer (`head_only`, 0.03 % of parameters) or the
  last block (`full_last_block`, 29.6 %) is not better than LoRA; the
  "last-layer-only is weak" premise holds in this surrogate.

### 4.4 Convergence speed

The threshold (0.85× zero-init demo loss) is reached only at n=4 and n=8 within
the 60-step budget; at n=16/32 it is not reached at all, so a "steps to
threshold" comparison is not informative there. At n=4: zero 35.3 steps,
gaussian 25.0, analytic_all 36.7, analytic_output_only 35.7. The Gaussian
advantage is an artefact of starting below the threshold (its initialisation
lowers the starting loss), not of faster optimisation. **No convergence-speed
benefit of the analytic initialiser was measured.** The 60-step budget is too
short for this metric in general; a longer-budget study is listed in
`docs/roadmap.md`.

### 4.5 A note on what "success" means here

The re-observed success rate after a full rollout is ≤ 6 % for every strategy.
The tiny surrogate, adapted with 60 steps on 4–32 episodes under a palette
shift, is not a good closed-loop controller. That is why the primary comparison
is the fine-tuning objective and held-out action error, and why this page does
not claim a robotics result.

---

## 5. Interpretation

**What the experiment supports**

1. A closed-form reduced-rank initialisation *does* move a LoRA adapter in the
   right direction: the initial loss is lower, and with a longer schedule the
   final loss is lower at the smallest demonstration budget.
2. The forward-only (no-backprop) variant is not useful on this model: under a
   fair scale selection it switches itself off. The honest version of the
   initialiser needs one backward pass for the layer-local targets.

**What it does not support**

1. No convergence-speed improvement.
2. No consistent held-out action-error improvement; the ADE differences are
   within seed noise.
3. No claim about real 7B VLAs. The surrogate is three orders of magnitude
   smaller than OpenVLA, uses a synthetic 2D domain, and fine-tunes for tens of
   steps rather than thousands.

**Best reading of the data:** the initialisation is a *mild prior*, not a
replacement for gradient training. It is worth testing on a real model at scale
— where the compute budget is large enough for a long schedule and the effect
can be measured with more seeds — but the phase-1 headline ("analytic
adaptation replaces gradient adaptation") must not be attached to a VLA.

---

## 6. Threats to validity

| threat | effect |
|---|---|
| surrogate ≠ real VLA | the mechanism may behave differently at scale; no claim about 7B models |
| 3 seeds | standard deviations at n=4 are of the same order as the effect; the positive result is suggestive, not significant |
| 60-step budget | too short to measure convergence speed and may understate the benefit of an initialisation that needs a few steps |
| extended variant has 3× steps | the "extended" win confounds init with budget; a zero-init 180-step control is the right follow-up |
| η/scale selection on demo loss | fair across strategies by construction, but the demo probe is small (32 chunks) and noisy |
| single dataset seed | the palette shift and instruction compositions are fixed |
| one model size | 1.28 M parameters is small; LoRA-fraction and depth effects are not explored |

---

## 7. How to apply this to a real VLA

The code is deliberately model-agnostic where it matters:

```python
from icl_lora.vla.lora_all import inject_lora, merge_lora, initial_delta_norms

# any nn.Module with Linear layers: OpenVLA's action head, a π0 action expert, ...
wrappers = inject_lora(model, rank=32, target="all_linear", init="zero")
# ... capture per-layer activations with the hooks in analytic_init.py,
# ... compute the closed-form RRR deltas from a demo batch, then:
from icl_lora.vla.lora_all import set_factors_from_delta
for name, delta in per_layer_deltas.items():
    set_factors_from_delta(wrappers[name], delta)   # exact SVD factorisation
# ... fine-tune with a few hundred/thousand gradient steps, compare with zero init.
```

Practical notes for a 7B model: 4-bit inference needs ≈7 GB of VRAM and bf16
≈16.8 GB (OpenVLA project figures); LoRA on all action-expert linear layers is
a few percent of parameters; the per-layer activation capture is the memory
bottleneck (store `H_ℓᵀH_ℓ` accumulators, not the activations, where possible).
None of this was run here, and the repository does not claim it was.

---

## 8. Artifacts

| file | content |
|---|---|
| `results/vla/dataset.npz` | generated dataset (images, tokens, actions, splits); regenerated by the script |
| `results/vla/pretrain.json` | pretrain config, loss history, zero-shot evaluation |
| `results/vla/vla_model.pt` | frozen pretrained weights (2.2 MB); regenerated by the script |
| `results/vla/adapt.csv` | 87 runs: strategy × n_demos × seed × metrics |
| `results/vla/adapt_curves.json` | per-run loss curves |
| `results/vla/summary.json` | aggregates, relative improvements, verification metadata |
| `results/vla/fig_*.png` | loss curves, sample efficiency, steps-to-threshold, ADE |

Reproduce:

```bash
python experiments/run_phase2_vla.py --out results/vla          # ~8 min CPU
python experiments/run_phase2_vla.py --quick --out results/vla_quick   # ~1 min
```

The machine-readable version of the verification block (seeds, sizes,
parameter counts, wall-clock) is in `summary.json["verification"]`.
