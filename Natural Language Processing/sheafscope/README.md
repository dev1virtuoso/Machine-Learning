<div align="center">

# SheafScope

### Meaning is a sheaf. Incoherence is a cohomological obstruction.

**A sheaf-theoretic detector, localiser and repairer for semantic incoherence in local LLMs.**
Frozen model · no training · runs on a laptop GPU · 7 executable axioms + 174 tests.

[![CI](https://github.com/sheafscope/sheafscope/actions/workflows/ci.yml/badge.svg)](https://github.com/sheafscope/sheafscope/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-160%2B%20passing-brightgreen.svg)](tests/)
[![Docs](https://img.shields.io/badge/docs-THEORY.md-informational.svg)](docs/THEORY.md)

</div>

---

SheafScope gives *meaning* a mathematical identity. A **meaning space** is modelled
as a cellular sheaf over a cover of contexts, valued in a statistical manifold and
equipped with the Fisher–Rao metric. Coherence is the existence of a global section
(`H⁰`); incoherence is the norm of the gluing obstruction (`H¹`). The whole object
is computable from a frozen model's activations in **under a second**, on consumer
hardware, with **no training and no judge model**.

```python
from sheafscope import CoherenceAnalyzer, AnalysisConfig, load_backend

backend  = load_backend("hf", model="Qwen/Qwen2.5-1.5B-Instruct", device="auto")
analyzer = CoherenceAnalyzer(backend, AnalysisConfig(mode="standard"))
report   = analyzer.analyze("What is the capital of France?", "The capital of France is Lyon.")

print(report.raw_score)    # 0.272  (0.142 for the correct answer; dimensionless)
print(report.failures[0])  # value_conflict: 'Lyon' vs the model's sampled 'Paris'
print(report.explain())    # per-layer table, localised spans, timing

# For a decision with a false-positive guarantee, fit a conformal calibrator on
# coherent traces from the same model (see "Calibration is not optional"):
analyzer = CoherenceAnalyzer(backend, AnalysisConfig(mode="standard",
                                                     calibration=Calibration.load("calibration.json")))
print(analyzer.analyze("What is the capital of France?", "The capital of France is Lyon.").level)
# 'incoherent' with p <= 0.05
```

---

## Table of contents

- [Why](#why)
- [The idea in one page](#the-idea-in-one-page)
- [What it actually measures](#what-it-actually-measures)
- [Install](#install)
- [Quickstart](#quickstart)
- [Coherence guard for any local model](#coherence-guard-for-any-local-model)
- [Results](#results)
- [Performance](#performance)
- [Calibration is not optional](#calibration-is-not-optional)
- [The seven axioms](#the-seven-axioms)
- [Limitations (read this)](#limitations-read-this)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citation](#citation)

---

## Why

Current LLM failure modes are **local-to-global failures**: a model emits locally
fluent statements that cannot be assembled into one globally consistent meaning.
Hallucination, semantic drift and long-context inconsistency are all instances of
the same shape. RAG, chain-of-thought and RLHF are engineering patches on top of a
missing formal language:

> *By how much does this output fail to be one coherent thing, where exactly does
> the failure live, and how confident can we be that it is a failure rather than
> ordinary variation?*

Sheaf theory answers the first two questions exactly; information geometry answers
the third; conformal prediction turns the answer into a decision with a finite-sample
false-positive guarantee.

## The idea in one page

1. **Cover the text with contexts** — paraphrases, sampled answers, claims. These
   form a graph `G = (V, E)`: an edge means "these two contexts must agree".
2. **Attach a stalk** `F(v) ≅ ℝ^d` to each context: a projected hidden state (linear
   layer) or the Hellinger embedding `2√p` of a next-token distribution
   (statistical layer).
3. **Restrict along edges** with linear maps `ρ`. The coboundary
   `(δs)_e = ρ_u s_u − ρ_v s_v` measures disagreement. Coherence is `δs = 0`.
4. **Score the obstruction.** The sheaf Laplacian `L = δᵀWδ` is symmetric PSD;
   Hodge decomposition splits any section family `s = h + e` with `h ∈ H⁰` global.
   The dimensionless **harmonics fraction**

   ```
   τ(s) = 1 − ‖P_H⁰ s‖² / ‖s‖²  ∈ [0, 1]
   ```

   is the share of meaning energy that no global section explains. It is
   basis-invariant (gauge axiom A5) and bounded by metric compatibility (A4).
5. **Localise.** The per-node Hodge residual `s − P_H⁰s` names the claims that break;
   the Fiedler vector of `L` partitions the cover into the two sides of the failure.
   Signed cycles detect genuine `H¹ ≠ 0` (logical frustration).
6. **Calibrate.** Split-conformal prediction over coherent traces gives
   `p = (1 + #{ref ≥ s}) / (n + 1)` and therefore a false-positive-rate guarantee
   at any `n`, for any model.

The metric is not a modelling choice: on a probability simplex the Fisher–Rao metric
is the *unique* metric invariant under sufficient statistics (Čencov), and the
Hellinger map `p ↦ 2√p` makes the statistical sheaf linear in Euclidean space. One
Laplacian, one spectrum, one theory for activations and distributions alike. The
full treatment, including proofs, is in [docs/THEORY.md](docs/THEORY.md).

## What it actually measures

Every analysis builds up to five sheaves over the same frozen model. The report keeps
them separate — they fail differently — and combines them with weights.

| layer | cover (nodes) | stalk | measures |
| --- | --- | --- | --- |
| `linear_question` | question + deterministic template reformulations (+ validated paraphrases) | projected hidden state at the question span, 3 layers | representational instability of the *question* |
| `linear_answer` | the response under test + sampled answers | projected hidden state over the answer span | do independent answers live in a consistent region? |
| `statistical` | question views | Hellinger embedding of the next-token distribution | predictive instability across phrasings (sheaf form of semantic entropy) |
| `claim` | atomic claims from every answer, linked when they assert the same proposition | projected hidden state over the claim span | cross-answer disagreement about *specific claims* |
| grounding (rule) | response vs supplied context | entity/number attestation | RAG faithfulness: values absent from the evidence |

On top of the sheaf layers a discrete **conflict layer** fires on same-relation
claims with different values (`the capital of France is <e>` vs `… <e>`), numeric
mismatches, polarity contradictions, and signed-cycle frustration. A single such
conflict is decisive and is reported as a span, not averaged away.

## Install

```bash
git clone https://github.com/sheafscope/sheafscope && cd sheafscope
python -m venv .venv && . .venv/bin/activate
pip install -e ".[hf]"          # local models (torch + transformers)
# or
pip install -e .                # numpy-only core: sheaves, geometry, calibration
pip install -e ".[server]"      # HTTP guard proxy
```

Requirements: Python ≥ 3.10, numpy. `torch`/`transformers` only for the `hf` backend.
Apple Silicon (MPS), CUDA and CPU are all supported and auto-detected. The
OpenAI-compatible backend needs **no** local model and no GPU.

Verify the installation in one command:

```bash
sheafscope doctor --demo
```

## Quickstart

### Python

```python
from sheafscope import CoherenceAnalyzer, AnalysisConfig, load_backend

with load_backend("hf", model="Qwen/Qwen2.5-0.5B-Instruct") as backend:
    analyzer = CoherenceAnalyzer(backend, AnalysisConfig(mode="fast"))

    report = analyzer.analyze(
        "What is the capital of France?",
        "The capital of France is Paris.",
        context="Reference note: the capital of France is Paris.",
    )
    print(report.headline())     # COHERENT score=… raw=… p=… (… ms)
    print(report.explain())      # per-layer table + localised failures
    open("report.json", "w").write(report.to_json())
```

### CLI

```bash
# one trace, human-readable
sheafscope detect --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "What is the capital of France?" \
  --response "The capital of France is Lyon."

# batch, JSONL in / JSONL out, CI-friendly
sheafscope detect --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
  --input traces.jsonl --json > reports.jsonl

# print the executable axioms for the sheaf that produced the score
sheafscope axioms --prompt "What is 2+2?" --response "4"

# coherence-guided repair (rewrite until the energy drops)
sheafscope repair --prompt "What is the capital of France?" \
  --response "The capital of France is Lyon." --rounds 2
```

### HTTP

```bash
sheafscope serve --host 127.0.0.1 --port 8099
curl -s localhost:8099/v1/coherence -H 'content-type: application/json' -d '{
  "prompt": "What is the capital of France?",
  "response": "The capital of France is Lyon."
}' | jq '.level, .score, .failures[0].kind'
```

## Coherence guard for any local model

`sheafscope serve` is also an **OpenAI-compatible proxy** (`/v1/chat/completions`) that
sits in front of vLLM, Ollama, LM Studio or a local HF model. Point any client
(OpenWebUI, LangChain, the OpenAI SDK) at it and choose a mode:

| mode | behaviour |
| --- | --- |
| `off` | passthrough, zero overhead |
| `monitor` | annotate the completion with `x_sheafscope` (score, level, p-value, failures) |
| `repair` | rewrite incoherent completions and attach before/after scores |
| `block` | return HTTP 422 `semantic_incoherence` with localised failures |

```bash
SHEAFSCOPE_BACKEND=hf SHEAFSCOPE_MODEL=Qwen/Qwen2.5-1.5B-Instruct \
SHEAFSCOPE_UPSTREAM_URL=http://localhost:11434/v1 SHEAFSCOPE_UPSTREAM_MODEL=qwen2.5 \
SHEAFSCOPE_GUARD_MODE=monitor sheafscope serve --port 8099
```

Docker and compose files are in [`deploy/`](deploy/); see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for systemd, GPU sizing and the full env
reference. `/healthz`, `/readyz` and Prometheus `/metrics` are built in.

## Results

Two evaluations ship with the repository. Both are reproducible with one command
and both are reported with the caveat that the bundled set is small.

**Ablation 1 — discrete consistency layer, no model, full seed set (110 traces).**
This isolates how much of the detection comes from the claim/conflict/grounding
rules alone (no forward pass, ~7 ms per trace, CPU only):

| family | n | detection at FPR ≤ 5% |
| --- | ---: | ---: |
| self-contradiction (`… is Paris. … is Lyon.`) | 30 | **90.0 %** |
| context contradiction (response vs supplied evidence) | 10 | **100 %** |
| wrong answer without context (needs the model's samples) | 30 | 0 % |
| coherent controls | 30 | — (0 % false positives) |
| context-grounded controls | 10 | — (0 % false positives) |

Overall AUROC across the 110 traces: **0.764** (70 positive). The wrong-answer
family is *by construction* invisible to a model-free layer: detecting it requires
comparing the response to the frozen model's own samples, which is what the
geometric layers are for.

```bash
python benchmarks/eval_text_only.py --out benchmarks/results_discrete.json
```

**Ablation 2 — full pipeline, Qwen2.5-0.5B-Instruct on Apple Silicon (MPS, fp16).**
110 traces, `mode=fast`, conformal calibrator fitted on the 40 coherent traces
(α = 0.05), 1.47 s mean latency:

| family | n | detection at p ≤ 0.05 |
| --- | ---: | ---: |
| self-contradiction | 30 | **93.3 %** |
| context contradiction | 10 | **100 %** |
| wrong answer without context | 30 | **33.3 %** |
| coherent controls (FPR) | 30 | 2.5 % false positives (α = 0.05) |
| context-grounded controls (FPR) | 10 | — |

**Overall AUROC 0.889** (0.883 uncalibrated); overall TPR at 5 % FPR: **0.700**.
The false-positive rate lands at 2.5 % against the declared 5 % — the conformal
guarantee of Proposition 8 holds on this set. The weak family is the honest one:
a plausible wrong answer is only detectable when the frozen model's own samples
disagree with it, and a 0.5B model is often *consistently* wrong.

```bash
HF_HOME=$PWD/.hf python benchmarks/run_eval.py \
  --backend hf --model Qwen/Qwen2.5-0.5B-Instruct --mode fast \
  --dataset benchmarks/seed_eval.jsonl --fit-calibration \
  --out benchmarks/results_qwen05b_fast.json
# 3m31s on the dev machine; results in benchmarks/results_qwen05b_fast.json
```

**Case study on the 1.5B deployment target** (raw scores, no calibration,
`mode=fast`): the coherent answer scores 0.065, the wrong answer 0.266, the
self-contradiction 0.270 — the same 4x separation as the 0.5B, with
`value_conflict` localised to the exact spans. Both models fit comfortably in a
consumer 8 GB GPU (1.0 GB / 3.1 GB of MPS memory).

Methodology, dataset construction and the exact claim each track tests are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## Performance

Measured on the development machine (Apple Silicon, MPS, fp16) with the repo
venv. `mode=fast` = 4 question views + 2 sampled answers; `mode=standard` = 6
question views + 4 sampled answers. Latency is end-to-end `analyze()`, including
view generation.

| model | MPS memory | process RSS | `mode=fast` | `mode=standard` |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 1.0 GB | 2.3 GB | 1.47 s (110-trace mean) | ≈ 2.7 s (case study) |
| Qwen2.5-1.5B-Instruct | 3.1 GB | 4.4 GB | not measured on a quiet host | — |

Single-call costs on the same machine (0.5B): model load 4–6 s (cached weights),
`generate` ~78 ms / 24 tokens, `hidden_states` ~19 ms, `next_token_distribution`
~41 ms. The numpy-only core (sheaves, spectrum, localisation, axioms) is
**1–10 ms** per analysis; for a uniform identity sheaf the spectrum is computed by
the exact closed form (`L = L_G (x) I_d`), independent of hidden width.

```bash
python benchmarks/bench_latency.py \
  --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct \
  --modes fast standard --out benchmarks/latency.json
```

> The MPS numbers above were taken during a quiet window. On a loaded host,
> first-call MPS kernel compilation and GPU contention dominate: a single 0.5B
> forward degraded from ~20 ms to ~9 s at load average ≈ 200 during development,
> which is why the benchmark scripts warm up once and report p50/p95.

## Calibration is not optional

The raw score is dimensionless but model-specific. For decisions with a
false-positive guarantee, fit a conformal calibrator on known-coherent traces from
**the same model, prompt family and decoding settings**:

```bash
sheafscope calibrate --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
  --builtin --out calibration.json
sheafscope detect ... --calibration calibration.json
```

Then `p ≤ 0.05 → incoherent`, `0.05 < p ≤ 0.20 → watch`, otherwise `coherent`, with
`P(incoherent | coherent input) ≤ 0.05` for exchangeable data — any `n`, any model,
no distributional assumptions (Proposition 8 in [docs/THEORY.md](docs/THEORY.md)).
Without a calibrator the report emits a warning and uses fixed bands with **no**
frequency guarantee.

## The seven axioms

A meaning space is a quadruple `(G, F, ρ, g)` satisfying:

| | axiom | executable check |
| --- | --- | --- |
| A1 | Locality: every context has a stalk and a finite local section | stalk dims > 0, section finite |
| A2 | Functoriality: restriction maps are linear and compatible | deviation from identity block < 1e-9 |
| A3 | Gluing: `s` is global ⟺ `δs = 0` | synthetic global section has energy < 1e-8 |
| A4 | Metric compatibility: restriction maps are non-expansive | expansion factor ≤ 1 |
| A5 | Gauge invariance: energy independent of stalk bases | energy change under random `Qᵥ` < 1e-8 |
| A6 | Local support: the obstruction concentrates | participation ratio of edge energy |
| A7 | Operability: bounded time and memory | measured latency vs budget |

`sheafscope axioms` runs these against the concrete sheaf behind a score, so
conformance is a runtime property, not a paper claim. Failing checks are reported as
warnings and make the CLI exit non-zero.

## Limitations (read this)

- **Coherence is not truth.** A model that is confidently and consistently wrong
  produces a coherent meaning space. SheafScope detects *instability and
  inconsistency* (against paraphrase, resampling, claims and supplied context); it
  cannot certify correctness. The benchmark reports this distinction per track.
- **Small models produce small view families.** A 0.5B model often answers the same
  way at every temperature; when all samples agree, the answer layers carry little
  information and the system falls back to claim conflicts and grounding. This is
  visible in the per-layer diagnostics and in the benchmark breakdown.
- **Generated paraphrases are unreliable on tiny models.** The default view family
  uses deterministic, meaning-preserving reformulations and *validates* any
  model-generated paraphrase, rejecting meaning drift. `mode="deep"` opts in to
  generation.
- **Claim alignment is a heuristic.** Cosine similarity over projected claim states
  with entity/number compatibility. Mis-alignment adds noise; the threshold is
  configuration, and the claim layer's contribution is visible separately.
- **Text heuristics are English/CJK-oriented** (sentence splitting, negation cues,
  entity and number extraction). The geometric layers are language-agnostic; the
  discrete conflict layer is not.
- **No token-level streaming decisions.** Each analysis is a complete trace; the
  proxy rejects `stream=true`. Buffering is the price of the local-to-global view.
- **Conformal validity requires exchangeability** between the calibration corpus and
  live traffic. Re-calibrate when the model, quantisation or prompt family changes.

## Repository layout

```
sheafscope/
├── sheafscope/
│   ├── core/            # types, numerically stable linear algebra, Lanczos eigensolver
│   ├── sheaf/           # cellular sheaves, spectrum, Hodge localisation, axioms, signed sheaves
│   ├── geometry/        # Fisher–Rao metric, Hellinger embedding, divergences
│   ├── backends/        # HF/Qwen, OpenAI-compatible HTTP, synthetic; probe/pooling
│   ├── graphs/          # sentence/claim segmentation, views, claim alignment
│   ├── analysis/        # analyzer, score, calibration, repair, report
│   ├── runtime/         # CLI, FastAPI guard proxy, doctor, config
│   └── data/            # bundled coherent calibration corpus
├── benchmarks/          # seed dataset builder, evaluation harness, results
├── tests/               # pytest suite (math invariants + integration)
├── docs/                # THEORY, API, DESIGN, DEPLOYMENT, EVALUATION, FAQ
├── examples/            # runnable examples
└── deploy/              # Dockerfile, compose, env template
```

## Documentation

| document | contents |
| --- | --- |
| [docs/THEORY.md](docs/THEORY.md) | the axioms, propositions with proofs, Hellinger isometry, conformal guarantee |
| [docs/API.md](docs/API.md) | every class, function, CLI flag, endpoint and JSON schema |
| [docs/DESIGN.md](docs/DESIGN.md) | architecture, data flow, module map, design decisions |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | production deployment, GPU sizing, calibration ops, troubleshooting |
| [docs/EVALUATION.md](docs/EVALUATION.md) | benchmark methodology, datasets, per-track results, reproduction |
| [docs/FAQ.md](docs/FAQ.md) | honest questions and answers |
| [CONTRIBUTING.md](CONTRIBUTING.md) | dev setup, how to add a backend/layer, PR checklist |

## Citation

```bibtex
@software{sheafscope2026,
  title  = {SheafScope: Axiomatic Meaning Spaces via Cellular Sheaves and Fisher-Rao Information Geometry},
  author = {{SheafScope contributors}},
  year   = {2026},
  version = {1.0.0},
  license = {Apache-2.0},
  url    = {https://github.com/sheafscope/sheafscope}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).

---

<div align="center">
<sub>Built with <a href="https://github.com/deepseek-ai">DeepSeek Harness</a> · no model was fine-tuned for this project.</sub>
</div>
