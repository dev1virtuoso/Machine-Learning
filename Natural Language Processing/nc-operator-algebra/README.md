# NCALG — Non-Commutative Operator Algebras for Compositional Language

**Words are operators. A phrase is their ordered product. Order is not a positional encoding; it is the multiplication.**

[![CI](https://github.com/your-org/ncalg/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/ncalg/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.2%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

NCALG is a complete, runnable research system for the thesis that *semantic
composition should be a non-commutative algebraic operation, not a commutative
one with positional information bolted on*. A token is an element of a
finite-dimensional associative algebra `A`; a phrase is its ordered product
`a_1 * a_2 * ... * a_n`; meaning is read out through a faithful representation
(matrix coefficient / GNS state); and the task head is trained on top.

Four algebras are implemented exactly — matrix algebras `M_n(R)`, the real group
algebra `R[S_3]` with its non-commutative Fourier transform, the finite Weyl
algebra (a finite slice of Connes' non-commutative torus), and Hamilton's
quaternions — plus a Qwen-backed operator classifier and prefix generator.

The system runs on a laptop. The headline result is that on an order-sensitive
task where the best *commutative* composition is provably capped, ordered
products reach 100% and generalize to phrases 3× longer than training.

---

## The problem in one paragraph

Every mainstream composition operation is commutative: embedding sums, attention
weighted sums, residual additions. Order is supplied externally by positional
encodings, recurrence or causal masks. But *dog bites man* ≠ *man bites dog*
with the same bag of words. If the semantic carrier itself is non-commutative,
the composition operation encodes order intrinsically and no external positional
signal is needed. NCALG builds that carrier, its representation theory, and the
training/deployment stack around it, then tests the claim against matched
commutative controls and standard sequence baselines.

## What is actually new here

1. **The algebra is the semantic carrier and the inductive bias**, not just a
   parameterization: four exactly-specified algebras, each with faithful
   representations, and a clean composition law `[[w_1...w_n]] = Π [[w_i]]`.
2. **The non-commutative Fourier transform of `R[S_3]` is implemented and
   tested** (Wedderburn decomposition `R × R × M_2(R)`, convolution theorem,
   Plancherel). Order information lives precisely in the non-commutative block.
3. **The finite Weyl algebra** `U V = ω V U` is the computable endpoint of
   non-commutative geometry (Connes' rational rotation algebra); its
   phase-sensitive task is invisible to any commutative composition rule.
4. **An exact commutative ceiling**, computed by dynamic programming rather
   than estimated, bounds what bag-of-words/embedding-sum models can achieve.
   On the long-phrase S₃ task the ceiling is exactly `1/3`; ordered products are
   exact.
5. **Matched ablations**: `nc` and `sum` share the same lexicon, readout, head
   and parameter count; only the composition law differs.
6. **A deployable Qwen integration**: Qwen's hidden states are projected to
   algebra elements, composed by ordered product, and read out by a GNS state —
   trainable on consumer hardware (9.6k trainable parameters on a 494M model).
7. **A real system, not a notebook**: package, CLI, FastAPI service, Dockerfile,
   CI, tests that check the theorems, seeded sweeps, and reproducible reports.

## Headline results

Synthetic order task: tokens are the six elements of `S_3`, labels are the
product permutation; train on lengths 2–5, test on lengths 8/12/16. Chance is
16.7%. The **exact** best accuracy of any multiset-only (commutative composition)
predictor is 60.4% on the training lengths and 33.6% at length 16.

<!-- RESULTS_TABLE_START -->
At 128 examples per class (mean ± std over 3 seeds):

| model | params | IID acc | OOD acc |
| --- | ---: | ---: | ---: |
| bag of words | 5,126 | 48.2 ± 1.9 | 15.8 ± 0.9 |
| NC ordered (learned M3) | 1,120 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| NC ordered (quaternion) | 743 | 88.4 ± 20.2 | 81.7 ± 31.7 |
| NC structured R[S3] | 863 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| commutative sum | 1,120 | 43.9 ± 1.1 | 15.5 ± 0.2 |
| Transformer | 80,262 | 55.2 ± 3.8 | 17.0 ± 1.2 |

Exact commutative ceiling: **60.4%** on lengths 2–5, **33.6%** at
length 16 (chance 16.7%). The structured model is already perfect at
8 examples/class; see [docs/experiments.md](docs/experiments.md).
<!-- RESULTS_TABLE_END -->

![Sample efficiency](docs/assets/sample_efficiency.png)

Two more findings worth stating:

- The **structured algebra model** (`nc_s3`, 863 parameters, fixed regular
  representation, linear readout only) is perfect from **8 examples per class**.
- A **learned** operator lexicon (`nc`, end-to-end through `exp(skew)`) also
  reaches exact length generalization, but needs ~128 examples per class
  (`matrix:3`) — sample efficiency traded for flexibility. With `M_4(R)` it
  sometimes converges to a spurious short-phrase solution: minimal faithful
  dimension matters (reported in `docs/experiments.md`).
- Transformers and GRUs fit the training distribution (up to 90% IID) but stay
  near chance **out of distribution** — order is in their architecture, not in
  the composition law.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"                 # or `pip install -e .` for synthetic-only

ncalg info                              # algebra catalogue
ncalg tour                              # verify Fourier / Weyl / quaternion identities
ncalg train --config configs/perm_s3_nc.yaml
ncalg eval  --run runs/perm_s3_nc
ncalg reproduce                         # both headline sweeps + results/REPORT.md
```

`ncalg tour` output (actual):

```
R[S3]: Wedderburn decomposition R x R x M_2(R)
  dim = 1 + 1 + 2^2 = 6
  ||F(a*b) - F(a).F(b)||_max = 1.91e-06   (non-commutative convolution theorem)
  ||F^-1(F(a)) - a||_max     = 2.38e-07
  ||uv - vu||_HS = 1.414  (order matters)

Weyl algebra W_3:  U V = omega V U,  omega = exp(2 pi i / 3)
  dim = 2*q^2 = 18
  ||UV - VU||_HS = 3.000000  (expected sqrt(q)*|omega-1| = 3.000000)
```

## The formal system

A lexicon is a map `[[·]] : V → A`; it extends uniquely to a monoid
homomorphism on the free monoid `V*`:

```
[[w_1 ... w_n]] = [[w_1]] * ... * [[w_n]].
```

Composition is one multiplication per word, in order — no positional encoding,
no recurrence. A faithful representation `ρ : A → End(R^D)` (the left regular
representation) and a context state `v_0` give the readout

```
x(s) = ρ([[s]]) v_0 = [[s]] * v_0,
```

a GNS/matrix-coefficient semantics: meanings are operators, similarity is a
state expectation, and equivalence is equality of operators. The task head is
trained on `x(s)`.

| algebra | dim | multiplication | why it is here |
| --- | ---: | --- | --- |
| `M_n(R)` | `n²` | matrix product | universal finite-dimensional real algebra; learned operators live in `SO(n)` via `exp(skew)` |
| `R[S_3]` | 6 | group convolution | smallest non-abelian semisimple real group algebra; Wedderburn `R × R × M_2(R)`; exact Fourier |
| Weyl `W_q` | `2q²` | matrices with `UV = ωVU` | finite rational non-commutative torus (Connes); non-commutativity is a phase |
| `H` | 4 | quaternion product | division algebra; unit quaternions `= SU(2)`, double cover of `SO(3)` |

The `sum`/`mean` composition of the same token operators is the matched
commutative control. The **exact ceiling** for any multiset-only predictor is
computed by DP over `(letter counts, group product)` — see
[`docs/theory.md`](docs/theory.md).

## Qwen integration

```bash
pip install -e ".[qwen]"
export HF_HOME="$PWD/.hf-cache"         # keep the ~1 GB model inside the repo

# (a) efficient: cache frozen Qwen features once, train the algebra head in seconds
ncalg qwen-train --cached --model Qwen/Qwen2.5-0.5B-Instruct \
  --algebra matrix:3 --max-train 800 --max-val 300 --epochs 30

# (b) end-to-end head training with live backbone forwards
ncalg qwen-train --model Qwen/Qwen2.5-0.5B-Instruct --max-train 400 --epochs 1

# (c) non-commutativity demo on a real tokenizer/model
ncalg qwen-demo --prompt "dog bites man"
```

Measured on this machine: 55.0% SST-2 validation accuracy at 800 training
examples with 9,638 trainable parameters (chance 50%); the 9-dimensional readout
is the bottleneck. This is a deployability measurement, not a tuned SST-2 result
— see [`docs/experiments.md`](docs/experiments.md).

Architecture: `hidden_states → LayerNorm → Linear → skew → exp → (B,T,D) →
ordered product → GNS readout → head`. With the backbone frozen and hidden states detached, only
the projection/readout/head are trained: **9,638 trainable parameters** for
`Qwen2.5-0.5B`. `save_pretrained` stores only the head (~40 KB), and `ncalg
serve` auto-detects such checkpoints. A `QwenOperatorPrefixLM` variant projects
the phrase operator to soft prompt vectors for generation. Details and measured
timings: [`docs/qwen.md`](docs/qwen.md).

## Deployment

```bash
ncalg serve --checkpoint results/perm_s3/nc__n128__s0 --port 8000

curl -s localhost:8000/v1/classify -H 'content-type: application/json' \
  -d '{"texts":["(012) (01)"],"top_k":2}'

curl -s localhost:8000/v1/compose -H 'content-type: application/json' \
  -d '{"texts":["(012) (01)","(01) (012)"]}'
# -> phrase operators, their norms, and ||P - P_rev|| / ||P|| > 0
```

`GET /health`, `GET /v1/info`, `POST /v1/classify`, `POST /v1/compose`. Docker:

```bash
docker build -t ncalg:0.1.0 .
docker run --rm -p 8000:8000 -v "$PWD/results:/app/results" ncalg:0.1.0 \
  serve --checkpoint results/perm_s3/nc__n128__s0 --host 0.0.0.0
```

See [`docs/deployment.md`](docs/deployment.md).

## Repository layout

```
src/ncalg/
  algebras/     M_n(R), R[S3] + Fourier, Weyl/torus, quaternions, registry
  nn/           operators, ordered/commutative composition, GNS readout, models, Qwen
  data/         permutation and Weyl tasks, exact commutative ceiling, HF text loaders
  train.py      Trainer, evaluation, checkpointing
  sweep.py      variant x size x seed sweeps + aggregation
  qwen_experiments.py  smoke test, SST-2 head training, commutator demo
  serve.py      FastAPI service
  cli.py        `ncalg` CLI
configs/        experiment and sweep YAMLs
docs/           theory, architecture, experiments, Qwen, deployment, API
tests/          algebra theorems, composition, data, training, serving, Qwen
scripts/        reproduce, figures, aggregation, Qwen download
```

## Reproducibility and testing

```bash
pytest tests -q                 # algebra axioms, Fourier identities, composition, end-to-end training, HTTP
ncalg reproduce                 # 3-seed sweeps -> results/REPORT.md
python scripts/make_figures.py results/perm_s3/summary.json docs/assets/sample_efficiency.png
```

Every experiment is seeded; sweeps report mean ± std over 3 seeds; the exact
ceiling is deterministic. CI runs lint + tests on Linux and macOS
(`.github/workflows/ci.yml`). The test suite checks, numerically:

- associativity, unit laws, Hilbert–Schmidt positivity of every algebra;
- the left regular representation is multiplicative and faithful;
- `F(a*b) = F(a)·F(b)`, `F⁻¹F = id`, and Plancherel for `R[S_3]`;
- `UV = ωVU` and `||[U,V]||_HS = |ω−1|√q` for the Weyl algebra;
- `ij = k`, `ji = −k`, and norm multiplicativity for quaternions;
- ordered products match manual multiplication; padding is neutral; sum
  composition is invariant to permutation;
- the exact commutative ceiling values (e.g. 0.75 at length 2, → 1/3);
- training/checkpoint round-trips and the HTTP API.

## Honest limitations

- This is **not** a claim that natural language is an operator algebra. The
  synthetic tasks are controlled probes of the inductive bias; real-text
  evidence is currently limited to the Qwen head experiment.
- Frozen Qwen hidden states already encode order via causal attention, so the
  Qwen experiment demonstrates deployability of the composition head, not that
  the algebra is the only order signal.
- The learned operator models are small and need ~100+ examples/class on the S₃
  task; the structured algebraic lexicon is far more sample-efficient but less
  flexible.
- ListOps/Dyck-style nested structure needs a stack-like algebra (e.g. a
  bicyclic monoid); this is future work, not implemented.
- The finite Weyl algebra is a finite-dimensional *image* of the rational
  rotation algebra, not the infinite-dimensional algebra itself.

## Citation

```bibtex
@software{ncalg2026,
  title  = {NCALG: Non-Commutative Operator Algebras for Compositional Language},
  author = {NCALG contributors},
  year   = {2026},
  url    = {https://github.com/your-org/ncalg},
  note   = {Version 0.1.0}
}
```

## License

MIT. See [LICENSE](LICENSE).
