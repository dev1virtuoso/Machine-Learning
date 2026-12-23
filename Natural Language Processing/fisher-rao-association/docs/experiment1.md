# Experiment 1 — Geodesic association vs a flat baseline

Experiment 1 is the pre-registered-shaped test of the framework's central empirical claim:
**the Fisher–Rao geometry of the model's predictive distribution ranks concepts better than a
flat metric on the same distribution.** It is implemented in
`src/frad/experiment/exp1.py` and can be run offline (synthetic backend) or on real audio
(CLAP or Qwen2-Audio).

This document specifies the protocol as implemented, the statistics, the artifact format, the
human-annotation interface, power guidance and the threats to validity. The theory behind the
scores is in [theory.md](theory.md); the CLI options are in the [README](../README.md#experiment-1-geodesic-association-vs-a-flat-baseline).

---

## 1. Inputs

An experiment needs:

1. a configured concept vocabulary (`concepts.path`, default `data/concepts/core50.yaml`);
2. a list of labelled clips — every clip's `label` must be one of the concept ids;
3. a prepared backend (`AssociationSpace.from_parts(config, concepts, prepare=True)`);
4. an `ExperimentConfig` block (`n_trials`, `n_distractors`, `bootstrap_samples`, `alpha`,
   `seed`, `latency_repeats`, `train_fraction`, `min_train_per_concept`).

The CLI `frad exp1` builds these from one of three dataset modes:

| `--dataset` | Required option | How clips are produced |
|---|---|---|
| `manifest` (default) | `--manifest path.jsonl` | `load_manifest` → `materialize_clips`; concept ids must be in the configured vocabulary |
| `esc50` | `--data-root DIR` | `load_esc50(ROOT)` (all folds) → `materialize_clips` |
| `speech_commands` | `--data-root DIR` | `load_speech_commands(ROOT)` → `materialize_clips` |

`--limit N` caps the number of clips, `--train-fraction` overrides the split fraction and
`--backend` overrides the backend name. `--name` sets the dataset label used in artifacts.

Two protocol facts matter:

- **The experiment computes its own split.** Even when a manifest carries
  `split: "train"`/`"test"` (ESC-50 fold 5, Speech Commands `testing_list.txt`), Experiment 1
  ignores those fields and performs the deterministic stratified split below. Use the Python
  API if you need fold-defined splits.
- **`--state` is not accepted by `frad exp1`.** The experiment always fits its calibration and
  anchors on its own train split; a pre-fitted state would be overwritten. `frad
  analyze`/`associate`/`geometry`/`benchmark` do honour `--state`.

For real-audio runs, `scripts/run_real_experiment.py` builds balanced ESC-50 subsets (CLAP over
all 50 classes; Qwen over the 30 ESC-50 categories that map onto the `core50` vocabulary) and
runs both the primary setting (1 distractor) and a "hard" setting (5 distractors) with one
model load.

---

## 2. Train/test split

`stratified_split(clips, labels, train_fraction, seed, min_train_per_concept)`:

- Group clip indices by label.
- For each label, sort indices, shuffle with `np.random.default_rng(seed)`, and take

```math
n_{\text{train}} = \min\!\bigl(\max(m,\ \operatorname{round}(f \cdot n)),\ n-1\bigr),
```

  where `n` is the number of clips for that concept, `f = train_fraction` and `m =
  min_train_per_concept`.
- Concepts with exactly one clip go entirely to train (they cannot be split); if the resulting
  test set is empty the run raises `ExperimentError`.

The split is a pure function of the clip multiset, `f` and the seed; re-running reproduces it
exactly, and no clip appears in both splits. The fit (temperature, prototype anchors, prior) is
computed on the train split only; all distances, trials, rankings and calibration diagnostics
in the primary result are evaluated on held-out clips.

---

## 3. Fit

On the train split, `AssociationSpace.fit`:

1. fits temperature scaling by minimising NLL (`geometry.calibration: temperature`; a manual
   `geometry.temperature` overrides it; `none` uses the backend's native temperature) and
   applies epistemic smoothing `q ← (1−s)q + s/C` when `geometry.smoothing > 0`,
2. builds per-concept anchors according to `geometry.anchor_mode` (`prototype` by default —
   the normalised mean of `√q` over the concept's train clips, with text-anchor fallback for
   concepts that have no train clips),
3. estimates the concept prior as the mean train distribution.

The calibration report (temperature, NLL/ECE before and after, accuracy, mean confidence,
`usable` flag, notes) is included verbatim in the result under `fit.calibration`. An in-sample
caveat applies: the temperature is both fitted and diagnosed on the same train split. See
[threats](#10-threats-to-validity).

---

## 4. Distractor trials

`_build_trials`, seeded with `config.seed + 1`:

- The number of trials is `min(n_trials, len(test_labels))` — trials are drawn **with
  replacement** from the test set, but the count is capped by the size of the test split.
- Each trial picks one test clip uniformly, its true concept index `t`, and
  `K = n_distractors` other concepts sampled without replacement from all concepts except `t`
  (`K` is clipped to at most `C − 1`).
- The candidate set `{t} ∪ distractors` is shuffled.
- For each metric, the prediction is the candidate with the **smallest distance** to the clip's
  distribution. Ties are broken by `np.argmin` (first occurrence in the shuffled candidate
  order).

The primary protocol uses `K = 1` (`n_distractors: 1` in the YAML presets), i.e. a forced
binary choice with chance level `1/(K+1) = 0.5`; the real-audio script additionally runs
`K = 5` (chance `1/6`) as a difficulty check.

Distances are computed for the whole test split once per metric (`fisher`, the configured
`baseline`, plus `embedding` when the backend exposes a shared audio–text space).

---

## 5. Statistics

All statistics are implemented in `src/frad/experiment/metrics.py` with NumPy/SciPy only.
The experiment has **two co-primary endpoints**; both are paired comparisons of Fisher–Rao
against the configured flat baseline, and both use the exact McNemar test.

### 5.1 Endpoint 1: paired distractor trials

For paired binary correctness `F_i` (Fisher) and `B_i` (baseline) on the distractor trials:

```math
b = \#\{i : F_i \wedge \neg B_i\}, \qquad
c = \#\{i : \neg F_i \wedge B_i\}, \qquad
n_d = b + c .
```

The two-sided p-value is `scipy.stats.binomtest(min(b, c), n_d, 0.5)`. If `n_d = 0` the
p-value is `1.0`. The report also contains the discordant counts, the odds ratio `b/c` and the
`(b−c)²/n_d` statistic (reported for continuity with the asymptotic test, but the p-value is
exact).

### 5.2 Endpoint 2: full-ranking top-1

Each held-out clip is ranked against **all** `C` concepts, not just a distractor subset.
Let `fisher_top1_i` and `baseline_top1_i` indicate whether the true concept is the nearest
anchor under each metric. The same exact McNemar test is applied to this paired vector, and
a paired bootstrap CI (seed `config.seed + 2`) is reported. This endpoint does not saturate
when the model is accurate on an easy distractor task, so it retains power at 50 concepts. The
per-metric top-1 accuracies here are the same numbers as `ranking[*].top1_accuracy`.

### 5.3 Paired bootstrap

`paired_bootstrap_ci` resamples trial indices with replacement `n_boot` times and reports the
percentile 95% CI of the paired accuracy difference `mean(F) − mean(B)`, plus its bootstrap
standard error. `bootstrap_mean_ci` does the same for each method's accuracy. These intervals
are descriptive; the decision rule is the two McNemar tests.

### 5.4 Ranking metrics

`ranking_metrics` evaluates the full distance matrix `(N_test, C)` against the true concept:
top-1 accuracy, top-3 accuracy, mean/median rank, MRR and normalised MRR (rescaled so that
chance is 0 and perfect ranking is 1). Ranks are 1-based and computed as
`1 + #{concepts strictly closer than the true one}`. Both the Fisher and the baseline rankings
are reported, plus `chordal`/`embedding` diagnostics when available.

### 5.5 Effect size and other summaries

- Cohen's *h* for the difference of proportions (arcsine transform).
- Mean strength margin: `exp(−d_true/τ) − max_distractor exp(−d_distractor/τ)` using
  `τ = geometry.strength_temperature`.
- Directionality: per-trial `D(a, true concept)` mean, standard deviation and fraction positive.
- Holonomy: for up to the first 10 test clips, the top-3 associated concept ids form a triple;
  the result records the transport angle, area, curvature ratio and Gauss–Bonnet relative
  error, with summary `n_triples`, `mean_abs_angle_deg`, `mean_curvature_ratio`,
  `max_gauss_bonnet_relative_error` and `theory_curvature`.
- Latency: `benchmark_geometry` on one representative clip with
  `max(10, latency_repeats)` repetitions (`--no-latency` skips it), plus
  `benchmark_inference` with 3 uncached forward passes.

### 5.6 Decision rule

The machine-readable verdict records the two endpoint results separately and combines them:

```text
primary_supported = (mcnemar.pvalue < alpha) and (difference > 0)
ranking_supported = (ranking_mcnemar.pvalue < alpha) and (ranking_difference > 0)
supported         = primary_supported or ranking_supported
evidence          = "both co-primary endpoints" | "pairwise distractor endpoint"
                    | "full-ranking endpoint" | "neither endpoint"
```

The verdict also records both accuracies and their difference, the bootstrap CI, Cohen's *h*
and a fixed textual statement. **A `supported: false` verdict is a valid scientific outcome**
and must be reported as such; it is not an error to be tuned away. The falsification conditions
are enumerated in [theory §11](theory.md#11-falsifiable-predictions).

**Multiplicity caveat.** Because the verdict is an OR over two endpoint tests, the actual
family-wise false-positive rate is larger than `alpha` (no correction is applied). Treat a
single-endpoint significant result as weaker evidence than a result supported by both
endpoints, and report `verdict.evidence` alongside `supported`.

## 6. Result schema and artifacts

`run_experiment1` returns an `ExperimentResult` (a `dict`) with these top-level keys:

| Key | Content |
|---|---|
| `experiment`, `created_utc`, `dataset`, `backend`, `baseline` | identification |
| `platform` | Python, OS, machine, processor |
| `config` | serialised `ExperimentConfig` and `GeometryConfig` |
| `data` | `n_clips`, `n_train`, `n_test`, `n_concepts`, `n_concepts_in_test` |
| `fit` | `FitReport` including the calibration report |
| `ranking` | ranking metrics per metric |
| `ranking_test` | co-primary endpoint 2: full-ranking top-1 accuracies, difference, McNemar, paired bootstrap |
| `primary` | accuracies + CIs, McNemar, paired bootstrap, mean strength margin |
| `directionality` | mean, standard deviation, fraction positive |
| `holonomy` | triple-level holonomy and summary |
| `latency` | geometry and inference benchmarks (empty with `--no-latency`) |
| `examples` | for the first 3 test clips, the top-5 Fisher and baseline associations |
| `human_choices` | human-annotation summary (`n`, mean ranks, top-1 rates), or `null` |
| `verdict` | decision rule, per-endpoint flags (`primary_endpoint_supported`, `ranking_endpoint_supported`), `evidence`, p-values and statement |
| `trials` | one row per paired trial (also written to CSV) |
| `artifacts` | paths of written files (only if `output_dir` was given) |

`ExperimentResult.save(output_dir, stem)` writes:

- `<stem>.json` — the full result including `trials`,
- `<stem>.md` — the report rendered by `experiment/report.py`,
- `<stem>_trials.csv` — `trial,clip_id,true_concept,fisher_choice,baseline_choice,fisher_correct,baseline_correct`.

`frad exp1 --out results/` uses the stem `exp1_<backend>_<dataset>_<YYYYmmdd_HHMMSS>` based on
**local** time for the file name (`created_utc` inside the JSON is UTC).

`frad demo --out DIR` writes `DIR/demo.json`, `DIR/demo.md` and `DIR/demo_trials.csv`.

The Markdown report contains the verdict (including which co-primary endpoint(s) carried it),
calibration table, pairwise primary result table with CIs and discordant-pair counts, a
full-ranking top-1 endpoint section, full-ranking metrics, latency (with the 50 ms interactive
budget flags), association observables, example associations and a reproducibility footer with
the exact `frad exp1 …` command.

---

## 7. Human annotation protocol

The framework treats human association choices as an optional external criterion. The intended
workflow is:

1. Export the held-out clips and their candidate concepts (the test split is recorded in the
   artifact; `<stem>_trials.csv` lists the sampled trial clips and both methods' choices, and
   the full ranking can be recomputed from the distance matrices in code). For a full
   annotation sheet, use the test clips in the artifact's examples/indices and list the
   configured vocabulary as candidates.
2. For each clip, a human picks the concept the sound most strongly evokes.
3. Save one JSON object per line (JSONL), with exactly this schema:

```json
{"clip_id": "1-100032-A-0", "concept_id": "barking"}
{"clip_id": "1-100032-A-1", "concept_id": "engine"}
```

   `clip_id` must match the `AudioClip.id` used in the run (for manifests this is the manifest
   `id`; for ESC-50 it is the WAV file stem). `concept_id` must be in the configured
   vocabulary. Annotations for clips outside the run's **test split** are ignored.

4. Pass the file with `--human-labels human.jsonl`:

```bash
frad exp1 --config configs/clap.yaml --dataset manifest \
    --manifest esc50.jsonl --human-labels human.jsonl --out results/
```

If at least one annotated test clip matches, the result gains a `human_choices` block with
`n`, `fisher_mean_rank`, `baseline_mean_rank`, `fisher_top1` and `baseline_top1`: lower mean
rank (higher top-1) means the metric agrees better with the human ordering. The ranks are
computed from the correct test-clip distance row, over the full vocabulary.

---

## 8. Sample size and power guidance

The exact McNemar test is driven by the number of **discordant** pairs `n_d = b + c`, not by
the total number of trials. Let `π = b/(b+c)` be the proportion of discordant pairs on which
Fisher is correct. Under the alternative, the two-sided test at level `α` has approximate power

```math
\text{power} \approx \Phi\!\left(\sqrt{n_d}\,(2\pi - 1) - z_{1-\alpha/2}\right),
```

so to reach power `1 − β` you need roughly

```math
n_d \gtrsim \left(\frac{z_{1-\alpha/2} + z_{1-\beta}}{2\pi - 1}\right)^{2}.
```

For `α = 0.05` (two-sided) and power `0.8`, `z_{0.975} + z_{0.8} = 2.802`, giving:

| `π` (Fisher's share of discordant pairs) | required discordant pairs ≈ |
|---|---|
| 0.60 | 197 |
| 0.65 | 88 |
| 0.70 | 50 |
| 0.75 | 32 |
| 0.80 | 22 |

If methods disagree on a fraction `q_d` of trials, the number of paired trials should be about
`n_d / q_d`. For example, with `π = 0.65` and 20% discordance, plan for ≈ 440 trials. The
normal approximation ignores continuity and is slightly anti-conservative; the exact test is
slightly more conservative, so treat these numbers as a lower bound. The bootstrap CI has its
own Monte-Carlo error and does not substitute for power.

The same reasoning applies to the **full-ranking endpoint**, whose sample size is the whole
test split (`n = n_test`, one paired observation per test clip, no distractor trials); its
discordant count is the number of clips where exactly one of the two metrics has the true
concept at top-1. Because the decision rule is an OR over the two endpoints, the power to
declare SUPPORTED is at least the power of the better-powered endpoint, but so is the
false-positive rate (the tests are not α-corrected).

The CLI caps distractor trials at the test-split size (`min(n_trials, len(test_labels))`); plan
the number of test clips accordingly. Default settings (`n_trials: 200`, `n_distractors: 1`) are
adequate only for large effects; the real-audio scripts use `n_trials: 300`.

---

## 9. Reproducing the runs

```bash
# offline pipeline check (synthetic backend, 50 concepts, 400 clips)
frad demo --out results/

# real audio with CLAP (after downloading ESC-50)
PYTHONPATH=src .venv/bin/python -c \
  "from frad.data.loaders import ensure_esc50; ensure_esc50('data/esc50')"
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend clap --per-class 25 --out results/

# Qwen2-Audio on the core50-mapped ESC-50 subset (offline; seconds per clip)
PYTHONPATH=src .venv/bin/python scripts/run_real_experiment.py \
    --backend qwen --per-class 6 --out results/

# generic manifest run
frad exp1 --config configs/clap.yaml --dataset manifest \
    --manifest path/to/manifest.jsonl --out results/

# synthetic-only run with a fixed seed and JSON output
frad exp1 --dataset manifest --manifest my_manifest.jsonl --name my-run --json
```

Every run records the platform, configuration, seeds, split sizes, fit report and artifact
paths. To reproduce a number, reuse the same config, manifest, seed and backend model id. See
[results.md](results.md) for where actual numbers belong.

---

## 10. Threats to validity

The following limitations are inherent to the current protocol; report them with any result.

1. **Model dependence.** `q(a)` comes from one frozen model. A ranking advantage of Fisher–Rao
   over a flat metric is a statement about *that* model's predictive distribution (and its
   calibration), not about concepts or audio in general. Swap the model and the geometry may
   change.
2. **Calibration is in-sample.** The temperature is fitted and diagnosed on the same train
   split, so the reported NLL/ECE improvement is optimistic. A separate calibration holdout
   would be better; the `usable` flag is a guard, not a proof.
3. **Single split.** One deterministic stratified split per run; no cross-validation or
   repeated splits, so split-to-split variance is not quantified. This is why the bootstrap CI
   is reported alongside the exact test, but it only reflects sampling of trials, not of data.
4. **Dependent trials.** Trials are drawn with replacement, so the same clip can appear in
   several trials; McNemar assumes independent pairs, and repeated clips induce dependence that
   can make p-values optimistic. The number of trials is also capped by the test-set size.
5. **Easy distractor sampling.** Distractors are sampled uniformly from the vocabulary, not
   from confusable alternatives. A `K = 1` uniform-distractor trial is much easier than
   open-set retrieval; the "hard" setting (`K = 5`) is a partial remedy.
6. **Baseline choice.** `euclidean` (L2 in probability coordinates) is the honest flat
   baseline; `chordal` is monotone in Bhattacharyya and therefore ranking-equivalent to
   Fisher–Rao by construction — it cannot falsify anything. `embedding` (cosine) uses the same
   model and is a stronger, representation-level baseline; it is available for CLAP and the
   synthetic simulator, not for Qwen2-Audio.
7. **Vocabulary dependence.** The 50-concept `core50` vocabulary and the three prompt templates
   define the coordinate system and the text anchors. Different prompts, labels or vocabulary
   sizes change `q` and can change the outcome.
8. **Qwen first-token approximation.** Qwen scores one token per concept and refuses
   vocabularies with colliding first tokens; multi-token concept phrases are truncated to their
   first token (with a warning). Full-sequence scoring is not implemented.
9. **CLAP text pooling.** CLAP concept vectors are the mean of the prompt-template embeddings,
   then L2-normalised; different template sets will shift the results.
10. **Synthetic fixtures are not evidence.** `frad demo` and the 12-concept fixture are
    pipeline tests. On class-balanced synthetic data the prior is nearly uniform (so
    directionality is ~0 by construction) and the task is trivially separable (so ties at
    100% accuracy produce a NOT SUPPORTED verdict). Report them as plumbing checks only.
11. **Human annotation is optional.** No human study ships with the repository, and
    annotations for clips outside the test split are ignored; the human summary is therefore
    based on a small, self-selected subset unless a full study is run.
12. **Two co-primary endpoints without multiplicity correction.** The verdict is an OR over
    two McNemar tests (distractor trials and full-ranking top-1), so the family-wise
    false-positive rate exceeds `alpha`; a single-endpoint win is weaker evidence than a win on
    both. Secondary metrics (directionality, holonomy, ranking values) must not be promoted to
    the primary claim after looking at the data; the decision rule is fixed in code.
13. **Ranking-endpoint dependence.** The full-ranking endpoint uses one observation per test
    clip, but the same test clips are also reused in the distractor trials, so the two
    endpoints are correlated (which is why an OR rule is not equivalent to a single test on
    doubled data).
