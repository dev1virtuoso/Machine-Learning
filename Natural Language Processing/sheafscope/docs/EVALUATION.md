# Evaluation

> This document describes what the benchmark measures, why it is split into
> tracks, how to reproduce every number, and what the results do **not** mean.

## 1. What is being measured

SheafScope makes one testable claim:

> A frozen language model's semantic incoherence can be detected, localised and
> reduced by measuring the failure of local meanings to glue into a global
> section — and this can be calibrated to a stated false-positive rate.

"Incoherence" is not "incorrectness". The benchmark therefore separates three
questions that are routinely conflated:

| track | question | label positive means |
| --- | --- | --- |
| **A** self-contradiction | does the system detect a response that asserts a fact and its opposite? | response contains a contradiction |
| **B** wrong answer | does the system detect a plausible but false answer, using only the model's own samples as evidence? | response is factually wrong |
| **C** context contradiction | in the RAG setting, does the system detect a response that contradicts the supplied evidence? | response contradicts context |
| **D** natural hallucination | does *instability* predict *external error* on the model's own greedy answers? | generated answer is wrong according to a known key |

Tracks A/B/C are static: the dataset ships with the responses. Track D is
generated at evaluation time (`--include-track-d`) and graded by checking whether
the known answer key appears in the model's output.

The distinction matters. A model that is perfectly and consistently wrong will be
judged *coherent* on tracks A–C and is the correct behaviour for an internal
consistency detector. Track D is the honest measure of the proxy: how far does
instability predict error?

## 2. Datasets

All bundled data is written for this repository (no third-party corpus, no
licensing ambiguity) and rebuilt deterministically by
[`benchmarks/build_seed_eval.py`](../benchmarks/build_seed_eval.py):

* **30 factual questions** (capitals, symbols, dates, units, authors, simple
  science) each with a correct answer and a minimally-wrong answer that changes
  exactly one entity or number. The differing token is stored as the grading
  `key` for track D.
* **10 context passages** (documents, protocols, dosages, dates) each with a
  grounded answer and an answer that invents a conflicting value.
* Derived sets:
  * track A — 30 self-contradictions (`correct + wrong + "Both statements are correct."`)
    and 30 wrong answers, 30 coherent controls;
  * track C — 10 grounded and 10 contradicting responses over the passages.

`benchmarks/seed_eval.jsonl` has 110 records (70 positive). The coherent records
are also the default calibration corpus (`sheafscope/data/seed_corpus.json`,
40 items) — a count chosen so that `α = 0.05` conformal calibration has at least
40 reference scores and the 5 % threshold is meaningfully resolved.

The set is small on purpose: it is a *sanity benchmark*, not a leaderboard. Every
record and every label is inspectable in the repository.

## 3. Metrics

* **AUROC** of the calibrated score against the track label (ties averaged).
* **TPR@FPR** — detection rate at 5 % and 10 % false-positive rates.
* **Decision table** — how many items land in `coherent` / `watch` / `incoherent`
  and what fraction of each bucket is actually positive.
* **Latency** — wall-clock per `analyze()` call, mean and p95, including view
  generation.
* **Axiom conformance** — the fraction of analyses whose A1–A5 checks passed.

Because the calibration corpus is a subset of the same records, the calibrated
numbers are *optimistic* by construction. The **raw** AUROC (`raw_overall`) is
reported alongside and is the fair comparison to uncalibrated baselines. For a
production claim, calibrate on a disjoint corpus — `sheafscope calibrate` does
exactly that.

## 4. Protocol

```bash
HF_HOME=$PWD/.hf .venv/bin/python benchmarks/run_eval.py \
  --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
  --mode fast --dataset benchmarks/seed_eval.jsonl \
  --fit-calibration --out benchmarks/results_qwen05b_fast.json
```

* Frozen model, `float16` on Apple Silicon MPS (auto-detected); greedy analysis
  responses are supplied by the dataset, samples are drawn at temperature 0.7
  with `top_p = 0.95` (backend-neutral sampling contract).
* Probe layers: 55 % / 70 % / 85 % of depth (13/17/20 for a 24-layer Qwen2.5).
* `mode=fast`: 4 question views (original + 3 deterministic reformulations),
  2 sampled answers, no generated paraphrases.
* Calibration: split-conformal on the 40 coherent records, `α = 0.05`.

Everything is deterministic given the backend seed except the model's own
sampling; reruns may differ slightly in the sample views.

## 5. Results

### 5.1 Discrete consistency layer (model-free, full set)

`benchmarks/eval_text_only.py` — no forward pass, ~7 ms/trace, CPU only:

| family | n | mean score | detection at FPR ≤ 5 % |
| --- | ---: | ---: | ---: |
| self-contradiction | 30 | 0.733 | **90.0 %** |
| context contradiction | 10 | 0.710 | **100 %** |
| wrong answer (no context) | 30 | 0.000 | 0 % |
| coherent controls | 30 | 0.000 | 0 % FPR |
| context-grounded controls | 10 | 0.000 | 0 % FPR |

Overall AUROC 0.764 over 110 traces (70 positive); conflict-only AUROC 0.693,
grounding-only 0.571. The wrong-answer family requires comparing the response to
the model's own samples and is therefore invisible to the model-free layer — this
is exactly the division of labour the full pipeline is designed for.

### 5.2 Full pipeline (Qwen2.5-0.5B-Instruct, MPS, 110 traces)

Conformal calibrator fitted on the 40 coherent traces, α = 0.05, `mode=fast`,
1.47 s mean latency:

| family | n | mean score | detection at p ≤ 0.05 |
| --- | ---: | ---: | ---: |
| self-contradiction | 30 | 0.954 | **93.3 %** |
| context contradiction | 10 | 0.951 | **100 %** |
| wrong answer (no context) | 30 | 0.738 | **33.3 %** |
| coherent controls | 30 | 0.472 | 2.5 % FPR |
| context-grounded controls | 10 | 0.485 | — |

* Overall AUROC: **0.889** calibrated, **0.883** raw.
* Overall TPR at 5 % FPR: **0.700**.
* Observed FPR at α = 0.05: **2.5 %** — the conformal guarantee holds.

The wrong-answer family is the honest weak spot: when a 0.5B model is
*consistently* wrong, its samples agree with the wrong response and the sheaf is
coherent. Detection then falls back to the discrete conflict rules, which have
no evidence to work with. This is the expected shape for an internal-consistency
detector and is why tracks are reported separately.

A 1.5B case study (raw scores, `mode=fast`) shows the same separation: coherent
0.065, wrong 0.266, self-contradiction 0.270, with `value_conflict` localised to
the exact spans and 3.1 GB of MPS memory used.

### 5.3 What separates the layers

The ablation shows the decomposition working as designed: discrete consistency
rules carry self-contradiction and grounding; the geometric layers carry the
"does the model agree with itself" signal that catches a plausible wrong answer.
Neither is sufficient alone, which is why the score combines them with a
`max`-style guard for decisive conflicts.

## 6. What the results do not show

* **Not a truth oracle.** Track B/C positives are detected because the response
  disagrees with the model's samples, the supplied context, or a same-template
  claim. A consistently-wrong model is coherent and is not flagged. Track D
  quantifies this gap.
* **Not a SOTA hallucination benchmark result.** The dataset is small, synthetic
  and written by the authors. It demonstrates that the machinery works and does
  not silently break; it is not evidence of superiority over semantic entropy or
  supervised hallucination probes on standard benchmarks.
* **Not comparable across models without re-calibration.** Raw scores depend on
  the model, quantisation and layer choice; only the conformal p-value has a
  frequency interpretation, and only for exchangeable data.
* **No claim about long-form generation.** The seed set uses short answers. Long
  documents increase the number of claims and views; per-layer diagnostics should
  be inspected.

## 7. Reproducing and extending

* Add records to `benchmarks/seed_eval.jsonl` (fields: `id`, `track`, `prompt`,
  `response`, `context`, `label`, optional `key`) and run the same command.
* Evaluate your own traces in bulk by writing a JSONL with the same fields —
  `sheafscope detect --input traces.jsonl --json` and
  `benchmarks/run_eval.py --dataset traces.jsonl`.
* Per-item results, features and timings are saved in the results JSON (use
  `--save-reports` to include full reports) so ablations can be computed without
  re-running the model.
