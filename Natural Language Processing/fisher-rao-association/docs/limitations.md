# Limitations

FRAD is a research framework, and its claims are deliberately narrow. This page collects the
limitations that a reader, reviewer or user should carry alongside any result. Where a claim is
derived mathematically it is marked as such; everything else is empirical, model-dependent, or
an explicit design choice.

---

## 1. Everything depends on the model

The state variable is the frozen audio–text model's calibrated predictive distribution
`q(a)`. Consequences:

- A ranking or holonomy result describes *that model's* concept geometry, not audio semantics
  in general. A different checkpoint, prompt set or fine-tune can move the distributions and
  change the outcome.
- CLAP produces `q(a)` by cosine similarity in a shared embedding space; Qwen2-Audio produces
  it from next-token logits. These are different objects even when both are called
  "predictive distributions", and results should not be pooled across backends.
- The synthetic backend is a simulator; its "results" say nothing about audio. It exists to
  test the pipeline.

## 2. Calibration is an assumption, and its diagnostics are in-sample

The Fisher–Rao geometry is applied at face value to `q(a)`. If the head is over-confident the
distribution collapses towards a vertex (distances shrink and strengths inflate); if it is
under-confident everything collapses towards the uniform distribution. The framework therefore
treats calibration as first-class — but:

- Only a single temperature is fitted. This cannot fix class-conditional miscalibration or
  distribution shift.
- Experiment 1 fits the temperature and diagnoses it on the same train split, so NLL/ECE
  improvements are optimistic. The `usable` flag (chance accuracy, mean confidence > 0.995,
  post-calibration ECE > 0.2) is a guard, not a guarantee.
- Serving without a fitted state uses the backend's native temperature and text anchors;
  results are uncalibrated and should be labelled diagnostic.
- Epistemic smoothing (`geometry.smoothing`, applied after calibration) stabilises nearly
  deterministic heads (the Qwen preset uses `0.15`) but biases `q` away from the raw
  predictive distribution; it is not a calibration method and must be reported with the
  config.

## 3. The concept vocabulary fixes the coordinate system

`q(a)` lives on a simplex whose coordinates are the configured concepts. Changing the
vocabulary changes the manifold, the prior, the anchors and therefore every observable.
Issues include:

- Coverage: a sound whose best description is not in the vocabulary is forced onto the
  existing axes.
- Granularity: `core50` is a 50-concept environmental-audio vocabulary; it mixes categories at
  different levels of abstraction, and some labels overlap (e.g. `clapping`/`applause`).
- Prompt sensitivity: CLAP concept vectors are the mean of the prompt-template embeddings.
  Different templates shift the anchors; Qwen anchors use a hard-coded prompt.
- Label and translation issues in any corpus used for the fit.

## 4. Local evidence vs global geometry

The *mathematics* is global and exact: on the full probability simplex, geodesics, transport,
curvature `K = 1/4` and the Gauss–Bonnet identity hold everywhere. The *empirical* evidence is
local:

- Anchors are prototype distributions estimated from a handful of training clips per concept;
  they are noisy points, and holonomy is measured on the triangle they span.
- `holonomy_stability` perturbs the anchors with Dirichlet noise and reports the spread of
  `angle/area`; a large spread means the recovered geometry is noise-dominated at the current
  sample size and should not be interpreted.
- Experiment 1 tests pairwise ranking among the configured concepts, not a global claim about
  all sounds or all concepts.

## 5. No human-subject study is shipped

The repository contains no human behavioural data. The optional human-annotation interface
(JSONL + `--human-labels`) is provided for future studies, but:

- no human data, IRB/consent material or analysis is included;
- the JSONL interface only scores annotated clips that are in the run's test split, and the
  human summary is based on however many clips were actually annotated;
- therefore the "association" observable is validated against dataset labels (e.g. ESC-50
  categories), not against human association judgements.

## 6. Qwen2-Audio's first-token approximation

Qwen scoring reads the logit of a single token per concept at the final position:

- Multi-token concept phrases are truncated to their first token (with a warning), which can
  merge or distort meanings.
- Vocabularies with colliding first tokens are rejected rather than silently scored; the fix is
  a unique `token:` per concept.
- The decision prompt matters; the shipped Qwen preset uses
  `"Complete with one word. The sound is"`, while the built-in default is
  `"The sound most strongly evokes the concept"`.
- The full sequence-scoring mode is not implemented (`backend.concept_scoring: sequence` is
  accepted by the config but ignored).
- Qwen2-Audio is an offline backend (seconds per clip); its latency makes it unsuitable for
  interactive serving without measurement.

## 7. Single-model, single-sample protocol

Each experiment run uses one backend, one model checkpoint, one deterministic train/test split
and one set of prompt templates. There is no cross-validation, no repeated-split analysis and
no model ensemble. Trial resampling is *with replacement*, so trials are not independent, and
the number of trials is capped by the test-split size. These are protocol simplifications that
make results cheap and reproducible but reduce external validity; see
[experiment1.md §10](experiment1.md#10-threats-to-validity).

## 8. Statistical power is limited

The exact McNemar test is driven by *discordant* pairs, not by the total number of trials. With
the default `n_trials: 200` and `n_distractors: 1`, the protocol can only detect moderate to
large differences in the discordant-pair split; see the power table in
[experiment1.md §8](experiment1.md#8-sample-size-and-power-guidance). An under-powered null
result is weak evidence against the framework, just as a significant result from a single
corpus is weak evidence for it.

Experiment 1 has **two co-primary endpoints** (paired distractor trials and full-ranking
top-1) and declares SUPPORTED if *either* passes. No multiplicity correction is applied, so the
family-wise false-positive rate is larger than `alpha`; a single-endpoint win is weaker
evidence than a win on both. Secondary metrics (ranking values, directionality, holonomy) are
reported and are not corrected for multiplicity; they must not be promoted to the primary
claim after the fact.

## 9. Interpreting a negative result

A `NOT SUPPORTED` verdict means: *at this scale, on this model and vocabulary, the geodesic
ranking was not significantly better than the chosen flat baseline.* It is a valid scientific
outcome and must be reported, not hidden or tuned away. When interpreting it, check:

1. **Power.** Was the number of discordant pairs large enough (see the power guidance)? A null
   with `n_d ≈ 5` is uninformative.
2. **Baseline strength.** Was the baseline `euclidean` (a genuine flat metric on `q`) or a
   weaker/stronger alternative such as `embedding` cosine? `chordal` cannot produce a
   difference by construction.
3. **Calibration usability.** Was the calibration report `usable`, or was the head nearly
   degenerate/uninformative? Geometry on an unusable head is diagnostic only.
4. **Saturation.** If both methods score 100% (easy distractors, trivially separable fixtures),
   there is no room for a difference; this is common for the synthetic demo and says nothing
   about the theory.
5. **Task construction.** Uniformly sampled distractors make the task easier than open-set
   retrieval; the `K = 5` hard setting and confusable distractors would be a stronger test.

A negative result should be reported together with these diagnostics; the artifact JSON already
contains them.

## 10. Other known limitations and code-level caveats

- **Probability floor.** Every distribution is clipped at `geometry.floor` (default `1e-8`) and
  renormalised before geometric operations. This is numerically necessary but slightly
  distorts very peaked or very flat distributions.
- **Anchor approximation.** `prototype` anchors use the normalised mean of `√q` as a fast
  approximation to the Karcher mean; it is exact only for small spreads.
- **Epistemic smoothing.** With `geometry.smoothing = s > 0`, `q` is replaced by
  `(1−s)q + s/C`. This keeps near-deterministic heads (Qwen) on a non-degenerate manifold but
  biases distances, strength and directionality; compare runs only at equal smoothing.
- **Prior dependence.** Directionality and path surprise depend on the prior estimated from the
  fit split. A (nearly) uniform prior makes directionality ≈ 0; class-balanced synthetic
  fixtures therefore cannot test the directionality prediction.
- **Chordal is not evidence.** The chordal distance is monotone in the Bhattacharyya
  coefficient and is therefore ranking-equivalent to Fisher–Rao; it is a diagnostic, not a
  baseline that could falsify the geometry.
- **Latency is hardware- and model-dependent.** Geometry is cheap once `q(a)` exists; model
  inference dominates. Numbers in [results.md](results.md) must state the hardware and model
  id; Docker deployments are CPU-only unless built with CUDA/MPS support.
- **No auth, no rate limiting, no persistent storage.** The HTTP service is a single-process
  model server; it is not a production-grade multi-tenant service.
- **No licence file yet.** Redistribution terms are undefined until a licence is added.
