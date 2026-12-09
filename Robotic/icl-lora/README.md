# ICL → LoRA Control

**A runnable translation layer from in-context linear regression to a rank-`r` LoRA update for a frozen robot action head.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)](tests/)

The theory says a linear-attention layer can implement an implicit least-squares
readout. This repository turns that statement into a system primitive:

```
instruction + few demos
        │
        ▼
sufficient statistics  G = RᵀH,  S = HᵀH + λI
        │
        ▼
closed-form ridge  Δ* = G S⁻¹
        │
        ▼
reduced-rank projection  Δ_r = SVD_r(G S^{-1/2}) S^{-1/2}
        │
        ▼
LoRA factors  A, B  with  B A = Δ_r
        │
        ▼
merge once:  W_eff = W0 + B A
        │
        ▼
one linear forward per control step — no backprop at adaptation time
```

It is deliberately small enough to audit: a frozen vision encoder, a linear
action head, a planar arm, and an analytic solver. The point is the **bridge**,
not the size of the model.

---

## Why this exists

Two mature literatures do not meet in the middle:

- **ICL theory** proves that transformers can implement gradient descent or
  ridge regression in context, mostly on synthetic linear-regression tasks and
  linear-attention models.
- **Robot LoRA practice** adapts policies with routing, gating, rank
  allocation, and regularization. Its language is interference and forgetting,
  not implicit least squares.

The missing object is a *system translation*: a component that takes the
sufficient statistics of a demonstration context, solves the implicit regression
analytically, projects the solution onto a low-rank LoRA manifold, and runs the
result on edge hardware without a gradient step. This repository is a complete,
executable reference implementation of that component, with item-by-item
verification against the closed form and a measured edge profile.

It is **not** a new generalization bound and **not** a real robot deployment.
It is the missing engineering-theory link, written so that every claim can be
run.

---

## What is in the box

| component | file | what it does |
|---|---|---|
| analytic translator | [`translation.py`](src/icl_lora/translation.py) | ridge solve + RRR projection + LoRA synthesis |
| LoRA primitives | [`lora.py`](src/icl_lora/lora.py) | factorisation, merge/unmerge, adapter bank |
| ICL backbone | [`linear_attention.py`](src/icl_lora/linear_attention.py) | linear attention, sufficient statistics, small ICL transformer |
| offline ICL training | [`icl_pretrain.py`](src/icl_lora/icl_pretrain.py) | the only place that calls `backward()` |
| frozen vision encoder | [`vision.py`](src/icl_lora/vision.py) | rendered 2-link arm → 4-D coordinate readout |
| arm + tasks + demos | [`arm_sim.py`](src/icl_lora/arm_sim.py) | kinematics, oracle, batched rollouts, path ADE |
| sandbox + rank problem | [`sandbox.py`](src/icl_lora/sandbox.py) | base prior, held-out evaluation, controlled rank test |
| baselines | [`baselines.py`](src/icl_lora/baselines.py) | zero-shot, GD LoRA, long-context ICL, full ridge |
| benchmark | [`benchmark.py`](src/icl_lora/benchmark.py) | seven experiments, CSV/JSON/PNG artifacts |
| CLI | [`cli.py`](src/icl_lora/cli.py) | `verify`, `pretrain`, `demo`, `benchmark`, `profile` |

---

## The idea in four equations

### 1. Linear attention is one gradient step

For context `(X, Y)` and query `q`, unnormalized linear attention computes

```
o(q) = qᵀ (XᵀY).
```

One full-batch gradient step on `½‖Y − XWᵀ‖²` from `W = 0` gives
`W₁ = η YᵀX`, hence `qᵀW₁ = η qᵀ(XᵀY)`. At `η = 1` the two computations are
identical. The test suite checks this to `1.8e-14`.

### 2. Ridge is a preconditioned readout

Insert `P = (XᵀX + λI)⁻¹`:

```
ŷ(q) = qᵀ P (XᵀY).
```

The two statistics `XᵀY` and `XᵀX` are what two linear-attention heads
accumulate. The translator is the explicit readout that composes them into a
solve.

### 3. LoRA is reduced-rank regression

Given the frozen head `W0`, residual `R = A − H W0ᵀ`, and demonstration
statistics `G = RᵀH`, `S = HᵀH + λI`, the rank-`r` update is

```
M   = G S^{-1/2}
M_r = SVD_r(M)
Δ_r = M_r S^{-1/2}
```

For `λ = 0` this is the **exact** least-squares optimum among all rank-`r`
weight deltas (Eckart–Young after whitening). Truncating `Δ* = G S⁻¹` directly
is optimal in parameter space, not in the prediction metric; `spectral` is
included as that ablation.

### 4. Merge makes per-query cost independent of context length

```
W_eff = W0 + B A,     a(h) = W_eff h.
```

The adapter is `r(d + p)` numbers; the raw context is `N(d + p)`. At
`N = 512`, the measured adapter is **320 B** vs **80 KiB** of context, and the
per-query latency is **0.011 ms** vs **0.136 ms** for long-context attention.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                 # 25 tests
icl-lora verify           # identity checks, prints PASS/FAIL
icl-lora demo --task rot_cw_strong --demos 24
icl-lora benchmark --out results
```

The first benchmark run trains and caches the vision encoder under
`artifacts/` (about a minute on CPU). Later runs load the cache. Everything is
CPU-runnable; `--device mps` and `--device cuda` are accepted where supported.

### Adapt one instruction from Python

```python
import torch
from icl_lora import LinearActionHead, ICLToLoRATranslator

head = LinearActionHead(d_in=3, d_out=2, weight=w0)        # frozen prior
translator = ICLToLoRATranslator(head, rank=2, ridge=1e-6)

result = translator.adapt(H, A)                            # H:(N,3), A:(N,2)
print(ICLToLoRATranslator.explain(result))
action = translator.predict(h_query, result)               # one matvec
```

No `loss.backward()`. The only gradients in the repository are in offline ICL
pretraining, the one-time vision-encoder fit, and the gradient-descent baseline.

---

## Results

All numbers below are generated by `python -m icl_lora.cli benchmark` on an
Apple M2 Max CPU (8 threads), Torch 2.15, Python 3.13. Full artifacts and the
environment are in [`results/`](results/); the tables are regenerated, never
hand-edited.

### In-context learning emerges

The 6-layer linear-attention backbone is trained on synthetic linear regression
(`w ~ N(0,I)`, 16 support pairs, 5% label noise, 2500 AdamW steps) and evaluated
against closed-form ridge:

| reader | query MSE |
|---|---|
| learned ICL model | **0.0588** |
| closed-form ridge (oracle-tuned λ) | 0.0027 |
| one gradient step (oracle-tuned η) | 0.4025 |
| mean predictor | 1.0718 |

The learned model is 18× better than the mean predictor and improves
monotonically with support size, while the one-step reader saturates and then
degrades. It does not reach ridge — a single linear-attention stack is an
approximation — which is exactly why the system uses the analytic solve at
adaptation time.

![ICL sweep](results/fig_icl_sweep.png)

### Analytic LoRA ≡ gradient-descent LoRA

Three held-out tasks, six demonstration pairs, state features. Mean over tasks:

| method | held-out action MSE | adaptation latency | adapter size |
|---|---|---|---|
| zero-shot | 6.47e-01 | 0 ms | 0 B |
| **analytic RRR (`r=2`)** | **3.9e-12** | **1.7 ms** | **40 B** |
| spectral (`r=2`) | 3.9e-12 | 0.8 ms | 40 B |
| full ridge | 3.9e-12 | 0.5 ms | 40 B |
| GD LoRA (`r=2`, 400 Adam steps) | 2.7e-14 | 793 ms | 40 B |
| long-context ICL | 1.3e-11 | 0.3 ms | 144 B |

The analytic update and the GD fit are **functionally indistinguishable** on
this convex, exactly linear problem. The difference is cost: one solve vs
hundreds of Adam steps, a ~470× latency reduction in this run. That is the
decisive validation signal: the translation reproduces what explicit
fine-tuning finds, without running fine-tuning.

![Equivalence](results/fig_equivalence.png)

### The residual is recovered at its true rank

A controlled problem with `d=32`, `p=8`, true residual rank 2, and 1% label
noise:

| rank | RRR | spectral | one-step (tuned η) |
|---|---|---|---|
| 1 | 6.17 | 6.10 | 20.27 |
| **2** | **1.17e-04** | **1.17e-04** | 16.28 |
| 4 | 1.33e-04 | 1.33e-04 | 16.28 |
| 8 | 1.45e-04 | 1.45e-04 | 16.28 |
| full ridge | 1.45e-04 | — | — |

The sharp drop is at `r = 2`. At `r < 2` both projections are far from full
rank; at `r ≥ 2` RRR and spectral coincide because the true residual is rank 2
and the extra singular directions are noise. RRR is the principled projection
(`λ = 0` exactness); the
empirical gap to spectral at `r = 1` is problem-dependent once ridge and noise
are present. The one-step primitive is insufficient at every rank, which is
why the closed-form solve is the core of the system.

![Rank sweep](results/fig_rank_sweep.png)

### Closed-loop arm: the adapted policy tracks the task

Three held-out tasks, six demonstration trajectories (20 pairs each), 24
episodes, 80 control steps. Tracking success = reach **and** path ADE against
the oracle below 0.10.

| method | tracking success | path ADE | adaptation latency |
|---|---|---|---|
| zero-shot | 0.19 | 0.237 | 0 ms |
| **analytic RRR (`r=2`)** | **0.99** | **< 1e-6** | **0.8 ms** |
| full ridge | 0.99 | < 1e-6 | 0.5 ms |
| GD LoRA (`r=2`) | 0.99 | < 1e-6 | 847 ms |

The zero-shot prior reaches the goal (any stable positive-definite gain does)
but follows the wrong path. The adapted policy reproduces the task's curved
approach almost exactly. The trajectory plot is the clearest single picture:

![Trajectories](results/fig_trajectories.png)

### Data efficiency

Each demo trajectory contributes 8 noisy pairs. Tracking success and path error
vs number of demos (mean over the three held-out tasks):

| demos | zero-shot success | RRR success | zero-shot ADE | RRR ADE |
|---|---|---|---|---|
| 1 | 0.22 | **0.69** | 0.244 | 0.100 |
| 2 | 0.22 | **1.00** | 0.244 | 0.024 |
| 4 | 0.22 | **1.00** | 0.244 | 0.015 |
| 8 | 0.22 | **1.00** | 0.244 | 0.008 |

Two trajectories (16 noisy pairs) are enough for this 2×2 gain family. The
zero-shot curve is flat.

![Demo scaling](results/fig_demo_scaling.png)

### Pixels in the loop

The same pipeline with a frozen CNN over 48×48 rendered scenes (coordinate
readout validation MSE `7.7e-04`). Held-out action MSE:

| task | zero-shot | analytic RRR | improvement |
|---|---|---|---|
| strong clockwise curve | 1.360 | **0.0208** | 65× |
| anisotropic | 0.221 | **0.0176** | 13× |
| orbit | 0.360 | **0.0160** | 23× |

The perception error dominates binary closed-loop success, so action MSE is the
reported metric here. See the [FAQ](docs/faq.md) for why.

![Vision](results/fig_vision.png)

### Edge cost

At context length 512, rank 2, `d=32`, `p=8`:

| | merged adapter | long-context attention |
|---|---|---|
| per-query latency | **0.0112 ms** | 0.1358 ms |
| resident bytes | **320 B** | 81,920 B |
| scaling in `N` | flat | linear |

Adapter hot-swap (merge one, unmerge the previous) costs **0.020 ms** mean on
the same machine, so a small adapter bank is practical for sequential tasks.

### Sequential tasks and memory

Each instruction gets its own rank-2 adapter. Adding task B cannot overwrite
task A's adapter because the translator never touches the shared head; it only
produces a new 40-byte factor pair. The measured per-task tracking success in
the three-task sequence is 0.96 / 1.00 / 1.00 (strong clockwise, anisotropic,
orbit), and switching between them costs 0.020 ms. The price is
`O(r(d+p))` storage per task, not interference.

The benchmark's process peak RSS is 422 MiB on the reference machine,
including PyTorch, the frozen CNN, and the full experiment suite. That is not a
VRAM measurement; the hardware-independent memory numbers are the adapter's
320 B (at `d=32, p=8, r=2`) and the context's 80 KiB at `N=512`. On CUDA,
`torch.cuda.max_memory_allocated()` can be substituted for the RSS meter in
`utils.py`.

![Edge scaling](results/fig_edge_scaling.png)

---

## What is verified

`pytest -q` runs 25 tests. `icl-lora verify` prints the four headline checks:

```
[PASS] linear attention == one gradient step            max err 1.78e-14
[PASS] ridge readout == explicit solve                  max err 0.00e+00
[PASS] rank-2 RRR recovers rank-2 task                  MSE 6.07e-13
[PASS] rank-1 is insufficient for rank-2 task           MSE 2.70e+01
```

The suite covers:

- unnormalized linear attention = one full-batch gradient step;
- ridge readout = explicit normal-equation solve;
- `KᵀV` = negative gradient of the squared loss at zero;
- RRR = the Adam-optimized rank-1 optimum on a small problem (to 1e-6);
- RRR training loss ≤ spectral training loss on random problems;
- rank recovery at the true rank, and rank monotonicity;
- LoRA factorisation/merge/unmerge exactness and adapter-bank switching;
- finite-difference Jacobian, damped resolved-rate tracking, oracle-vs-itself
  ADE = 0;
- end-to-end: demos → translator → adapted head → closed-loop rollouts.

## What this is **not**

- **Not a new theorem.** The ICL/least-squares identity is prior work; the
  contribution is the executable translation, the rank projection, and the
  edge measurement.
- **Not a real VLA or robot.** The head is linear and the arm is a 2-link toy.
  The last-layer interface is the part designed to carry over.
- **Not evidence that binary reach success is solved.** Any stable gain
  reaches; the interesting metric is path fidelity. The pixels-in-the-loop
  success rate is perception-limited and is not used as a headline.
- **Not a claim that RRR always beats spectral truncation.** RRR is exact for
  the rank-constrained least-squares problem at `λ = 0`; with ridge and finite
  data the empirical difference at small ranks is problem-dependent.
- **Not a language-understanding system.** The instruction is a router key in
  this reference implementation; a real tokenizer/retriever replaces it without
  touching the translator.

---

## How it fits together

```mermaid
flowchart LR
    I[instruction] --> R[router]
    D[few demos] --> V[frozen vision encoder]
    O[observation] --> V
    V --> F[features h]
    D --> S[statistics G, S]
    S --> T[ICL → LoRA translator]
    T --> L[LoRA A, B]
    L --> M[merge W_eff]
    F --> M
    M --> A[action]
```

See [`docs/architecture.md`](docs/architecture.md) for the module map, API, and
the real-VLA integration path. See [`docs/theory.md`](docs/theory.md) for the
derivations and assumptions.

---

## Repository layout

```
icl-lora/
├── src/icl_lora/          # the package
├── tests/                 # 25 tests, including the end-to-end chain
├── docs/                  # theory, architecture, experiments, FAQ
├── results/               # generated artifacts + generated README
├── scripts/               # quickstart and full benchmark
├── .github/workflows/     # CI: tests, verify, smoke benchmark
├── pyproject.toml
├── Makefile
└── LICENSE
```

## Edge deployment notes

1. **Merge once per instruction.** `W_eff = W0 + B A` is a single
   `O(pd)` add; the adapter bank's `activate` measured 0.020 ms.
2. **Store adapters, not contexts.** A rank-2 adapter for `d=32, p=8` is
   320 B. The raw context at `N=512` is 80 KiB.
3. **Per-query cost is flat in `N`.** After merging, the action is one
   `p × d` matvec; long-context attention re-reads `N` tokens every step.
4. **Adaptation is a few small matrix products, one eigendecomposition, one
   SVD.** No optimizer state, no backward pass, no gradient buffers.
5. **The solve is float64, the factors are cast to the head dtype.** The
   linear algebra is tiny; numerical stability is cheap.

## Plugging in a real VLA

The translator only needs `(H, A, W0)`. To use it with a real policy:

1. Freeze the vision-language backbone and take the features before the action
   head.
2. Apply the translator to the last linear projection (or one layer at a time).
3. Replace the instruction router with your tokenizer/retriever; the demo
   buffer is the only language-dependent input.
4. Merge, run at control rate, and log held-out action MSE, adaptation latency,
   resident bytes, and path error — the same metrics this repo reports.

The reference code is intentionally dependency-light (NumPy, Torch, Matplotlib)
so it can sit next to an existing inference stack.

## Reproduce

```bash
# full suite (~2.5 min on the reference machine after the vision cache exists)
python -m icl_lora.cli benchmark --out results

# skip the CNN experiment
python -m icl_lora.cli benchmark --out results --no-vision

# fast smoke run (~30 s)
python -m icl_lora.cli benchmark --out results_quick --quick --no-vision
```

The benchmark writes `summary.json`, one CSV per experiment, and the figures
above. `results/README.md` is generated from the same run and contains the
environment and headline numbers. Do not edit those tables by hand.

## Citation

If this reference implementation helps your work, cite the repository via
[`CITATION.cff`](CITATION.cff) and the ICL/LoRA papers listed in
[`docs/theory.md`](docs/theory.md).

## License

MIT. See [`LICENSE`](LICENSE).
