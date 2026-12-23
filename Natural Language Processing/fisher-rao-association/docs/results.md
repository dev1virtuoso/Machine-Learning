# Results

This document records the runs executed while developing FRAD. Every number below is copied
from the artifacts under [`results/`](../results) — the JSON is the source of truth, the Markdown
reports were rendered from it. The demo is a **pipeline fixture**, not scientific evidence; the
CLAP/ESC-50 and Qwen2-Audio runs are the empirical tests of Experiment 1.

Reproduce with:

```bash
# pipeline fixture (~1 s, no downloads)
frad demo --out results

# CLAP / ESC-50 (downloads ESC-50 once; ~2.5 min on the machine below)
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend clap --per-class 25 --out results --n-trials 300

# Qwen2-Audio / ESC-50 core50 subset (~9 min on the machine below)
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend qwen --per-class 6 --out results --n-trials 200
```

---

## Environment

| Item | Value |
|---|---|
| Date (UTC) | 2026-12-13 |
| Version | `frad 1.0.0` (no git commit recorded; repository intentionally not initialised) |
| Machine | Apple M2 Max, 12 cores, 64 GB unified memory (Mac14,6) |
| OS / Python | macOS 27.2.1 (arm64) / CPython 3.12.11 |
| Backends | `synthetic` (NumPy simulator), `clap` = `laion/clap-htsat-unfused` (MPS, float32), `qwen_audio` = `Qwen/Qwen2-Audio-7B-Instruct` (MPS, bfloat16) |
| Concept vocabulary | `data/concepts/core50.yaml`, 50 concepts, fingerprint `8b81830591750727` (see `frad concepts`) |
| Epistemic smoothing | `0.0` for synthetic/CLAP; `0.15` for Qwen (near-deterministic head) |
| Seeds / config | `seed: 0`, `train_fraction: 0.5`, `alpha: 0.05`, 2000 bootstrap resamples (1000 for Qwen) |

---

## Demo (synthetic pipeline check)

**Purpose:** end-to-end plumbing check on the synthetic backend. It validates the pipeline, not
the theory: the synthetic simulator is constructed, so its verdict carries no semantic weight.
Artifacts: [`results/demo.json`](../results/demo.json), [`results/demo.md`](../results/demo.md),
[`results/demo_trials.csv`](../results/demo_trials.csv).

| Quantity | Value |
|---|---|
| Command | `frad demo --out results` |
| Concepts × clips | 50 concepts × 8 clips = 400 (200 train / 200 test) |
| Verdict / evidence | **SUPPORTED** via the pairwise distractor endpoint |
| Accuracy: Fisher–Rao / Euclidean-in-*q* | 0.890 / 0.815 (Δ = +0.075) |
| McNemar p (pairwise), α | 2.75 × 10⁻⁴, α = 0.05 |
| Bootstrap 95% CI of Δ | [+0.035, +0.120] |
| Full-ranking top-1 (Fisher) | 0.645 (ranking endpoint *not* significant here, p = 0.42) |
| Calibration usable | true |
| Holonomy/area (expected 0.25) | 0.2500 (max Gauss–Bonnet rel. error 2.7 × 10⁻¹⁶) |
| Wall clock | 0.9 s |

The two co-primary endpoints disagree on the synthetic fixture (pairwise significant, ranking
not), which is expected: with 8 clips per class the simulator's class structure dominates and the
all-class ranking has little headroom. It is a useful reminder that endpoints are not
interchangeable — the real tests below report both.

---

## CLAP / ESC-50

**Protocol:** frozen CLAP (`laion/clap-htsat-unfused`), ESC-50 with 25 clips per class sampled
deterministically (1250 clips, 50 classes), stratified train/test split (600 / 650), prototype
anchors on the train split, temperature calibration, baseline = **embedding cosine** (flat
audio–text space). Primary setting: 1 distractor; hard setting: 5 distractors; 300 trials.
Artifacts: `results/exp1_clap_esc50_20261213_124821_{primary,hard}.{json,md}` and
`results/summary_clap_20261213_124821.json`.

| Quantity | Primary (1 distractor) | Hard (5 distractors) |
|---|---|---|
| Command | `… --backend clap --per-class 25 --n-trials 300` | same run, `n_distractors = 5` |
| Clips / concepts / train / test | 1250 / 50 / 600 / 650 | 1250 / 50 / 600 / 650 |
| Verdict (`supported`) | **true** (evidence: full-ranking endpoint) | **true** (evidence: full-ranking endpoint) |
| Accuracy: Fisher–Rao | 0.9967 | 0.9967 |
| Accuracy: embedding-cosine baseline | 1.0000 | 0.9833 |
| Difference (Fisher − baseline) | −0.0033 | +0.0133 |
| 95% bootstrap CI of difference | [−0.0100, 0.0000] | [+0.0033, +0.0267] |
| McNemar p, discordant b/c, odds ratio (distractor endpoint) | p = 1.000, b/c = 0/1, OR = 0 | p = 0.125, b/c = 4/0, OR = ∞ |
| Full-ranking top-1: Fisher / baseline / Δ | 0.9262 / 0.8523 / +0.0738 | 0.9262 / 0.8523 / +0.0738 |
| Full-ranking McNemar p, b/c | **6.1 × 10⁻¹³**, 50/2 (OR = 25) | **6.1 × 10⁻¹³**, 50/2 |
| Co-primary evidence | full-ranking endpoint | full-ranking endpoint |
| Cohen's *h* | −0.116 (pairwise), +0.394 (ranking) | +0.143 (pairwise) |
| Top-1 / top-3 / MRR (Fisher) | 0.926 / 0.992 / 0.959 | 0.926 / 0.992 / 0.959 |
| Top-1 / top-3 / MRR (baseline) | 0.852 / 0.978 / 0.917 | 0.852 / 0.978 / 0.917 |
| Temperature, NLL, ECE, usable | T = 0.05, NLL 3.496 → 0.491, ECE 0.813 → 0.049, usable = true | same fit |
| Mean directionality, fraction positive | 0.0020, 0.523 | 0.0088, 0.520 |
| Holonomy: mean \|angle\|, angle/area, max GB rel. error | 26.76°, 0.2500, 1.4 × 10⁻¹⁶ | same anchors |

**Interpretation.** The verdict is SUPPORTED, and the evidence comes from the full-ranking
endpoint, not from the 1-distractor trials: CLAP classifies ESC-50 so accurately (≈99.7%
pairwise, all 50 classes) that the pairwise endpoint has almost no headroom (1 discordant pair in
300 trials). The all-class ranking endpoint has power and shows a large, consistent effect:
Fisher–Rao top-1 is **+7.4 points** over embedding cosine (95% CI +5.4 to +9.7 points,
McNemar p = 6.1 × 10⁻¹³, 50 vs 2 discordant pairs). Calibration was flagged `usable` but the
fitted temperature hit the lower clip (0.05) — the head is extremely confident, so association
*strengths* are compressed even though *rankings* are stable; this is exactly the kind of
diagnostic the calibration report exists to surface.

**Why the baseline is embedding cosine.** Chordal distance in √*q* coordinates is a monotone
transform of the Fisher–Rao distance (both are functions of the Bhattacharyya coefficient), so it
can never disagree with Fisher–Rao on ranking; it is not a valid competitor and is kept only as a
diagnostic. The flat baselines are Euclidean in probability space and cosine in the embedding
space. See [theory.md §10](theory.md#10-why-the-obvious-flat-baseline-is-not-a-baseline).

**Threats to validity.** One corpus (ESC-50, 50 environmental classes), one model, one
train/test split, and class-balanced sampling. This is not a universal claim about audio–text
models; it is the first closed loop of the theory. See [limitations.md](limitations.md).

---

## Qwen2-Audio smoke test

**Protocol:** `Qwen/Qwen2-Audio-7B-Instruct` (bf16, MPS), the 30 ESC-50 categories that map
onto the `core50` vocabulary, 6 clips per class (180 clips, 30 concepts), text anchors, epistemic
smoothing 0.15, 90 train / 90 test, 200 requested trials (capped at the 90 test clips), primary
1 distractor and hard 5 distractors. Artifacts:
`results/exp1_qwen_esc50-core50map_20261213_130332_{primary,hard}.{json,md}` and
`results/summary_qwen_20261213_130332.json`. This is the most faithful backend — the manifold
point is the model's own next-concept-token distribution — and the most expensive.

| Quantity | Primary (1 distractor) | Hard (5 distractors) |
|---|---|---|
| Command | `… --backend qwen --per-class 6 --n-trials 200` | same run |
| Device / dtype | MPS, bfloat16 | MPS, bfloat16 |
| Clips / concepts / train / test | 180 / 30 / 90 / 90 | 180 / 30 / 90 / 90 |
| Model load + concept preparation | 8.6 s (warm filesystem cache) | same |
| Inference latency p50 per clip | 1971 ms (2013 ms p95) | 3867 ms (sustained load, thermal throttling) |
| Verdict (`supported`) | **false** (neither endpoint) | **false** (neither endpoint) |
| Fisher / Euclidean accuracy | 0.9778 / 0.9667 (Δ = +0.0111, 95% CI [0.0000, 0.0333]) | 0.9333 / 0.8889 (Δ = +0.0444, 95% CI [−0.0222, 0.1111]) |
| McNemar p, discordant b/c (pairwise endpoint) | 1.000, 1/0 | 0.289, 6/2 |
| Full-ranking top-1: Fisher / baseline / Δ | 0.7778 / 0.7222 / +0.0556 | 0.7778 / 0.7222 / +0.0556 |
| Full-ranking McNemar p, b/c (95% CI of Δ) | **0.0625**, 5/0 ([+0.0111, +0.1000]) | **0.0625**, 5/0 |
| Calibration usable, temperature | true, T = 1.21 (NLL 0.687 → 0.666; ECE 0.082 → 0.096) | same fit |
| Tokenisation collisions | none (all 30 tokens are single-token and unique) | same |
| Mean directionality, fraction positive | −0.012, 0.556 | −0.017, 0.489 |
| Holonomy: mean \|angle\|, angle/area, max GB rel. error | 12.78°, 0.2500, 2.1 × 10⁻¹⁵ | same anchors |

**Interpretation — a negative result at this scale, reported as such.** Qwen is the most faithful
backend but only 90 clips were held out, so the test is underpowered: the direction is consistent
with the theory (full-ranking +5.6 points, all 5 discordant pairs favour Fisher–Rao, 95% CI of
the difference excludes zero at the lower bound 0.011) but the exact McNemar p = 0.0625 does not
cross α = 0.05 on either endpoint. The honest conclusion is **not supported at n = 90**; with a
larger Qwen evaluation this is the first place to re-test. Qwen inference is ~2–4 s per clip on
an M2 Max, so it is an offline validation backend; the real-time backend is CLAP. First-token
scoring is an approximation, the epistemic smoothing is reported, and no shared embedding
baseline exists for Qwen, so only the probability-space baseline is used.

## Latency

Measured with `frad benchmark` on the same machine; inference times bypass both the model-level
cache and the backend embedding cache. Hardware: Apple M2 Max, 64 GB, MPS. Model ids as above.

| Operation | p50 (ms) | p95 (ms) | Notes |
|---|---|---|---|
| `distance` | 0.016 | 0.021 | one clip to one anchor (CLAP run) |
| `distance_to_all_concepts` | 0.008 | 0.008 | one clip to all 50 anchors |
| `geodesic_path` (17 points) | 0.323 | 0.352 | closed-form geodesic |
| `holonomy_triangle` | 0.316 | 0.349 | transport + Gauss–Bonnet |
| relaxation flow | 37.8 | — | RK4 to KL < 1e-7 |
| CLAP inference | 37.7 | 37.7 | uncached forward, one clip |
| Qwen2-Audio inference | 1971 | 2013 | uncached forward, one clip (2.0–3.9 s under sustained load) |

`within_budget` flags are `true` for `distance`, `distance_to_all_concepts` and `geodesic_path`
at the 50 ms interactive budget. The natural-gradient relaxation flow (38–59 ms) is an offline
diagnostic, not an interactive primitive; it is reported as such in
[deployment.md](deployment.md).

---

## Human annotation

No human-subject study was run for this repository. The protocol and the import path are
implemented and documented ([experiment1.md §7](experiment1.md#7-human-annotation-protocol));
`frad exp1 --human-labels annotations.jsonl` scores human choices against both metrics. This
section remains empty until such a study exists.

---

## Notes and negative results

- **Ceiling effect on the pairwise endpoint (CLAP).** With 1 distractor both methods are within
  0.4 points of 100%; the trial-level endpoint is uninformative for a strong model. This is why
  the full-ranking endpoint is co-primary. A pre-registered protocol should always state both and
  their decision rule.
- **Extreme CLAP temperature (0.05).** Temperature scaling improved NLL (3.50 → 0.49) and ECE
  (0.81 → 0.05) but hit the clip. Association strengths derived from geodesic length are therefore
  compressed (values ~10⁻³); rankings and distances remain well defined, but downstream
  applications that threshold on absolute strength should recalibrate or use rank-based strength.
- **Directionality is near-neutral in both real runs** (mean ≈ 0.002 and 0.009; positive fraction
  ≈ 52%). This does not support the typicality-drift prediction P3 at the concept level for these
  datasets; the ESC-50 concept frequencies are close to uniform, so the prior has little dynamic
  range. A dataset with a skewed concept prior is needed to test P3 properly.
- **Holonomy is exact but currently a consistency check, not a behavioural result.** The measured
  angle/area ratio is 0.2500 with machine-precision Gauss–Bonnet agreement in every run, which
  validates the connection; predicting an *independent* order-dependence observable (P4) requires
  a sequential-conditioning backend and is left to future work.
- **Qwen is underpowered and returned a negative result (n = 90).** The full-ranking effect is
  +5.6 points with all discordant pairs favouring Fisher–Rao but p = 0.0625; it is recorded as
  NOT SUPPORTED rather than re-run until significant. A larger Qwen sample is the obvious
  next experiment.
- **Qwen first-token scoring and smoothing.** The next-token distribution is extremely peaked
  (rain ≈ 0.999); without `geometry.smoothing = 0.15` the manifold collapses towards the simplex
  vertices. The smoothing is stated explicitly and is part of the configuration, not hidden.
- **Protocol deviations.** The Qwen run requested `n_trials = 200` but the trial builder caps at
  the number of test clips (90); this is recorded in `primary.n_trials`. The CLAP run sampled 25
  of 40 clips per ESC-50 class to keep the run inside a few minutes; sampling is deterministic
  (seed 0) and stratified. Two Qwen categories were initially omitted by a mapping typo
  (`thunderstorm`, `door_wood_knock`); the reported run uses the corrected 30-category mapping.
