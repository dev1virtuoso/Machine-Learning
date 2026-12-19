# Frequently asked questions

Short, honest answers. If a claim here contradicts the code or
[`THEORY.md`](THEORY.md), the code wins — please open an issue.

### 1. Does this detect lying / hallucination?

It detects **semantic incoherence**: instability of meaning under the model's
own invariances (paraphrasing, resampling, decomposition into claims), plus
explicit contradictions between claims, and — when a context is supplied —
entities/numbers in the response that the context does not attest.

It does **not** measure truth. A model that is consistently and confidently
wrong produces a perfectly coherent meaning space, and SheafScope will score it
`coherent`. The claim sheaf can flag a response that disagrees with the model's
own samples or with the supplied context; it cannot flag a response that is
wrong in exactly the same way every time. See §9 of [`THEORY.md`](THEORY.md).
Empirical detection quality is a benchmark question, not a guarantee.

### 2. Does it require training or fine-tuning?

No. The model is frozen: SheafScope only performs forward passes and sampled
generations. There are no learned parameters anywhere in the pipeline.

The one fitted object is the **calibration artefact** — a conformal reference
distribution of raw scores from known-coherent traces. That is statistical
post-processing (sorting scores and counting), not model training; it cannot
change what the model says. Without it you get raw, model-specific bands with
no frequency guarantee.

### 3. Does it work with a black-box API?

Partially, and the report says exactly how much. A remote OpenAI-compatible
endpoint exposes generation, embeddings and (usually) `logprobs`, but not
hidden states. With the `openai` backend:

| layer | available | why |
| --- | --- | --- |
| `statistical` | yes | next-token distribution via `logprobs` |
| `linear_question` | no | requires hidden states |
| `linear_answer` | no | requires hidden states |
| `claim` | no | requires hidden states |

The analyzer degrades gracefully: inactive layers are omitted, the weights are
renormalised, and `report.layers` plus `report.warnings` show what ran. Some
servers reject `logprobs`; construct the backend with `use_logprobs=False` and
only generation-based paths (repair, grounding) remain.

### 4. Why is my score high on text that is clearly coherent?

In order of likelihood:

1. **No calibration artefact.** The raw score is model-specific and the
   `coherent` / `watch` / `incoherent` bands are fixed heuristics. Fit a
   calibrator on coherent traffic from the same model: `sheafscope calibrate`.
2. **Calibrator fitted for a different model or mode.** The artefact records
   `metadata.model` and `metadata.mode`; `Calibration.check_compatible` warns
   (or raises with `calibration_strict=True`). A `fast` calibrator applied to a
   `deep` analysis is a distribution shift.
3. **The views are not meaning-preserving.** Small models sometimes answer the
   question instead of paraphrasing it. SheafScope rejects such paraphrases by
   default (`validate_paraphrases=True`), but template views still add
   formatting noise — inspect per-layer `h1_fraction` to see which layer is
   responsible.
4. **Claim alignment noise.** Claim grouping is a heuristic with a similarity
   threshold (`claim_similarity_threshold`, default 0.62). Cross-sample
   disagreement that is really paraphrase variation inflates the claim layer.
5. **The text really is internally unstable** even if a human finds it
   coherent: repeated points, hedged restatements, or small numeric
   inconsistencies are exactly what a sheaf energy sees.

Look at `report.explain()`: the per-layer table and localised failures usually
identify which of these is happening.

### 5. What is `h1_fraction`?

The harmonics fraction

```
τ = 1 − ||P_H0 s||² / ||s||²
```

— the share of a section family's energy that is **not** explained by any global
section (the fraction of the meaning that fails to glue). It is dimensionless,
lies in `[0, 1]`, and is invariant under per-stalk orthogonal changes of basis
(axiom A5). `raw_score` is the configured weighted mean of the active layers'
`h1_fraction` values. It is a severity, **not** a probability; calibration maps
it to `score = 1 − p` and a decision level.

### 6. What does the p-value mean?

With `n` reference raw scores from known-coherent traces, the split-conformal
p-value of a new trace with raw score `s` is

```
p = (1 + #{i : s_i ≥ s}) / (n + 1)
```

High `p` means the trace looks like the calibrated coherent population. If
calibration and traffic are exchangeable, then `P(p ≤ α) ≤ α` for any `n` and
without distributional assumptions — so `p ≤ 0.05` is a coherence rejection at
a false-positive rate of at most 5%. The guarantee is only as good as the
exchangeability assumption (same model, same prompt family, same settings);
`p_value` is `null` when no calibrator is attached.

The decision bands are: `p > 0.20` → `coherent`, `0.05 < p ≤ 0.20` → `watch`,
`p ≤ 0.05` → `incoherent`.

### 7. Why is there no token-level streaming?

The score is a property of a *complete* meaning: it needs the finished response
to extract claims, and it compares several sampled answers against each other.
A token prefix has no claims yet, so a per-token score would be a different (and
currently unsupported) quantity. Consequently the guard proxy rejects
`"stream": true` with HTTP 400 and asks for a non-streaming request; the
verdict is attached to the completed response as `x_sheafscope`. Real-time
streaming with an incremental guard is future work, not a hidden feature.

### 8. Does it work for non-English text?

The numerical layers are language-agnostic: hidden states, next-token
distributions and the sheaf algebra do not care about language. The text
utilities that build the *cover* — sentence/claim segmentation, abbreviation
and decimal handling, entity/number extraction, negation detection — are
Unicode-aware regex and heuristics that were written and tuned primarily for
English. They will degrade on languages without whitespace, on scripts where
capitalisation-based heuristics do not apply, and on abbreviations they do not
know.

Treat non-English support as **plumbing works, quality unverified**: the
pipeline runs, but validate claim extraction and calibration on your language
before trusting decisions. Nothing in the benchmark claims multilingual
coverage.

### 9. How do I add a backend?

Three steps: subclass `Backend`, set `BackendInfo` with the capabilities you can
honestly provide, register the class in `_REGISTRY` in
`sheafscope/backends/base.py`, then test capability handling and graceful
degradation. Full walkthrough (plus graphs and layers) in
[`CONTRIBUTING.md`](../CONTRIBUTING.md).

### 10. How do I cite this?

See [`CITATION.cff`](../CITATION.cff). BibTeX equivalent:

```bibtex
@software{sheafscope2026,
  title   = {SheafScope: cellular-sheaf cohomology and Fisher-Rao information
             geometry for semantic-coherence detection, localisation and
             repair in local language models},
  author  = {{SheafScope contributors}},
  version = {1.0.0},
  date    = {2026-12-11},
  license = {Apache-2.0},
  url     = {https://github.com/sheafscope/sheafscope}
}
```

The mathematical background (axioms, propositions, executable checks) is in
[`THEORY.md`](THEORY.md); cite the relevant primary work listed there
(Hansen–Ghrist for cellular sheaves, Amari–Nagaoka for information geometry,
Vovk / Angelopoulos–Bates for conformal prediction) alongside this software.

### 11. Is it production-ready?

It is **deployable and honest about its assumptions**, which is a different
claim from "validated in production everywhere".

What is solid: bounded compute, deterministic given a seed, a calibrated
decision with a real finite-sample guarantee when you fit the calibrator,
graceful capability degradation, a typed JSON report, health/readiness/metrics,
and a guard proxy with explicit `off` / `monitor` / `repair` / `block` modes.

What to be careful about: claim alignment and view construction are heuristics;
text handling is English-centric; the server has **no authentication** (bind it
to loopback or put it behind a gateway); repair rewrites model output and is not
truth-preserving; and the benchmark results are dataset-dependent. Start in
`monitor` mode, collect traffic, fit and version a calibrator, then move to
`repair` or `block` once you have measured the false-positive rate on your own
distribution.

### 12. Why is the first call so slow?

Cold-start costs dominate, not the sheaf math:

- importing `torch` / `transformers` (tens of seconds on a cold filesystem);
- downloading and loading model weights on the first `hf` backend call;
- allocating buffers on the accelerator.

`sheafscope doctor` is intentionally paranoid and imports/probes the whole
stack, so it is the slowest command. The server runs one warm-up analysis at
startup (`SHEAFSCOPE_ANALYZER_WARMUP=true`) so the first real request is fast.
Subsequent analyses are milliseconds-to-seconds depending on mode and hardware;
`report.timing_ms` breaks that down.

### 13. Why does the score change between `fast`, `standard` and `deep`?

The mode changes the construction of the cover: how many template and
paraphrase views, how many sampled answers, whether a stepwise prompt is added,
and how many nodes the graphs have. A different cover is a different set of
gluing constraints, so the energy changes. More samples generally make the
claim and answer layers more informative and more stable — at higher cost.

Because the reference distribution changes with the mode, **calibrate in the
mode you will serve**, and record/verify it (`metadata.mode`).

### 14. Does repair guarantee a better answer?

No. The repair loop is bounded (`rounds`, `candidates`), deterministic given a
seed, and accepts a candidate only if the decision level improves or the score
improves by at least `min_improvement` (default 0.02, where lower is better).
If no candidate beats the original, the original is returned unchanged and
`accepted` is `False`. It optimises *sheaf energy* — internal agreement — not
truth or helpfulness, so review repaired text before showing it to users.

### 15. What hardware do I need?

The numerical core is numpy-only and runs anywhere, including the deterministic
`synthetic` backend used in CI. A real local model needs RAM/VRAM for the
weights plus a forward pass: roughly a few gigabytes for a 0.5B–3B model in
fp16. [`DEPLOYMENT.md`](DEPLOYMENT.md) has the qwen2.5 0.5B/1.5B/3B sizing
discussion and the measurement method; the README's performance section records
the measured numbers. The code itself enforces no minimum.

### 16. Can I use my own calibration corpus?

Yes. `sheafscope calibrate --corpus traces.json` (or `.jsonl`) accepts records
with `question`/`prompt`, `answer`/`response` and optional `context`; it needs at
least 20 coherent traces. The artefact records the model, backend, layers, mode
and corpus path in `metadata`, and refuses (`CalibrationError`) to load a
malformed or wrong-schema file. Use only traces you believe are coherent **from
the same model and settings you will serve** — the finite-sample guarantee is an
exchangeability statement, and mixing models breaks it.
