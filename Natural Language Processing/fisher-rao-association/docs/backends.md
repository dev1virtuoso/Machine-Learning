# Backends

A backend is a frozen audio–text model plus a small adapter that exposes exactly the
quantities the geometry needs. Backends never calibrate and never touch the geometry:
they produce raw concept logits, `ConceptModel` turns them into the calibrated distribution
`q(a)`, and `SimplexGeometry` takes over from there.

The abstraction lives in `src/frad/models/backends/base.py`; the concrete implementations are
`SyntheticBackend`, `ClapBackend` and `QwenAudioBackend`, selected through
`frad.models.backends.registry.BACKEND_REGISTRY`.

| Backend | `backend.name` | Model | Regime | Shared audio–text space (embedding baseline) |
|---|---|---|---|---|
| Synthetic simulator | `synthetic` | none (NumPy simulator) | < 1 ms, deterministic | yes (simulated) |
| CLAP | `clap` | `laion/clap-htsat-unfused` | real-time after load | yes |
| Qwen2-Audio | `qwen_audio` | `Qwen/Qwen2-Audio-7B-Instruct` | offline, seconds/clip | no |

---

## 1. The backend interface

`AudioConceptBackend` (`backends/base.py`) requires:

| Member | Contract |
|---|---|
| `name` (class attribute) | registry key, also recorded in results |
| `default_temperature` (class attribute) | temperature that reproduces the model's native logit scale; used when calibration is disabled |
| `is_available()` (classmethod) | `(bool, reason)` availability probe; must not download weights |
| `load()` | load weights; idempotent |
| `prepare_concepts(concepts)` | precompute concept-side tensors (text embeddings, token ids, centroids); must validate the vocabulary |
| `embed_audio(clips)` | `(N, d)` audio embeddings, used for the embedding baseline and diagnostics |
| `concept_logits(clips)` | `(N, C)` raw scores; `softmax(logits / T)` is `q(a)` |
| `anchor_logits()` | `(C, C)` text-only / neighbourhood scores; `softmax(·/T)` gives text anchors |

Optional members:

- `embed_text(texts)` — `(N, d)` or `None`; needed only for embedding-space diagnostics.
- `concept_embeddings()` — `(C, d)` or `None`; when it returns an array **and** `embed_audio`
  works, `AssociationSpace.distances(metric="embedding")` is available. Returning `None`
  disables the embedding baseline with a clear `GeometryError`.
- `info()` — `BackendInfo` (name, model id, device, dtype, embedding dim, concept count,
  loaded flag, backend-specific extras), surfaced by `/info` and `frad info`.

The base class also provides `ensure_loaded()`/`ensure_concepts()` (prepares concepts when the
concept-set fingerprint changes), `_prepare_clip()` (resample to `backend.target_sample_rate`
and pad/trim to `backend.max_audio_seconds`) and `_check_loaded()`.

Calibration is deliberately *not* a backend responsibility. The chain is always
`logits → softmax(·/T) → floor/renormalise → q`, with `T` owned by `ConceptModel`.

---

## 2. Synthetic simulator (`synthetic`)

Purpose: run the entire pipeline, including Experiment 1, on any machine in about a second,
with no model download. It is also the reference backend of the test suite.

Mechanics (`backends/synthetic.py`):

- Each concept gets a fixed random centroid in `R^d` seeded by
  `stable_hash(f"{seed}:{concept_id}")`.
- `embed_audio(clips)`: a labelled clip (`metadata.concept_id` or `clip.label` known) is
  embedded at its centroid plus Gaussian noise; a clip with a `synthetic_embedding` metadata
  field uses that vector; any other clip gets a deterministic pseudo-embedding derived from the
  content fingerprint.
- `concept_logits(clips)` is an RBF head: `−½‖x − μ_c‖² / σ²`. The resulting `q(a)` is a
  curved statistical manifold, so geodesic and Euclidean rankings genuinely differ.
- `anchor_logits()` is the pairwise centroid similarity matrix; `concept_embeddings()` is the
  normalised centroid matrix (so the embedding baseline exists for this backend).
- `default_temperature = 1.0`; `is_available()` is always true.

Configuration (`backend.synthetic_*`):

| Key | Default | Effect |
|---|---|---|
| `synthetic_dim` | 32 | embedding dimension `d` |
| `synthetic_noise` | 1.5 | per-dimension noise on labelled clip embeddings |
| `synthetic_separation` | 1.0 | spread of concept centroids |
| `synthetic_sigma` | 3.0 | RBF width; larger = softer concept head |

**It is not a semantic audio model.** For unlabelled audio, clip content only produces a
deterministic pseudo-embedding; it does not "hear" anything. `frad demo` uses the synthetic
backend with tighter settings and a known concept assignment, which makes it a pipeline check,
not evidence for or against the theory.

---

## 3. CLAP (`clap`)

Purpose: real audio semantics at interactive latency, with a shared audio–text embedding
space.

- Model id: `laion/clap-htsat-unfused` (configurable via `backend.model_id`); 512-dimensional
  joint embedding (`projection_dim` from the checkpoint).
- Download: performed by `transformers` on first `load()`; the checkpoint is roughly 0.6 GB.
- Device: `backend.device = auto` resolves to MPS, then CUDA, then CPU
  (`resolve_device`). On CPU, non-float32 dtypes are forced to float32 with a warning;
  `float32` is the recommended dtype on all devices.
- Audio: resampled to `backend.target_sample_rate` (48 kHz in `configs/clap.yaml`), trimmed to
  `max_audio_seconds` (10 s), batched by `backend.batch_size`.
- **Concept side:** for each concept, all prompt templates from the concept set are embedded
  as text, averaged, and L2-normalised. The concept set fingerprint invalidates this cache
  when the vocabulary or templates change.
- **Logits:** cosine similarity between the normalised audio embedding and each normalised
  concept embedding, i.e. `concept_logits = audio_features @ concept_embeddings.T`.
- **Anchors:** `anchor_logits = concept_embeddings @ concept_embeddings.T` (text-side
  concept-neighbourhood scores) when `anchor_mode=text`.
- **Native temperature:** starts at `1/18.66 ≈ 0.0536` (the checkpoint's native `logit_scale`
  for this model) and is replaced by `1/exp(logit_scale_a)` when the loaded checkpoint exposes
  that parameter. Calibration on labelled data overrides it via `ConceptModel`.
- **Embedding baseline:** available (`embed_text` and `concept_embeddings` are implemented), so
  experiment 1 can compare against cosine in the shared space.
- **Caching:** audio embeddings are cached by clip content fingerprint for the lifetime of the
  backend, so repeated analysis of the same clip skips the forward pass.

Latency: CLAP is the real-time backend — tens of milliseconds per clip on CPU/MPS after the
first load. The exact numbers belong in [results.md](results.md#latency), populated from
`frad benchmark`/experiment artifacts, not guessed here.

Availability probe: `torch` and `transformers` importable. Weights are *not* checked by the
probe (no download); `frad info` reports the dependency status, and the first `load()` will
download the checkpoint.

---

## 4. Qwen2-Audio (`qwen_audio`)

Purpose: read the model's **own** next-concept-token distribution rather than a cosine score.
This is the most faithful realisation of the theory: the manifold point is the model's
predictive distribution over the concept vocabulary, conditioned on audio.

- Model id: `Qwen/Qwen2-Audio-7B-Instruct`; 7B parameters, roughly 14–16 GB of weights in
  bf16 (plus activations). `configs/qwen_audio.yaml` pins `dtype: bfloat16`, `batch_size: 1`,
  `max_audio_seconds: 10`, the decision prompt `"The sound is"`, and
  `geometry.smoothing: 0.15` (epistemic smoothing `q ← (1−s)q + s/C`, because the 7B
  next-token head is often nearly deterministic and would otherwise collapse `q` onto a
  simplex vertex).
- Device: `auto` → MPS/CUDA/CPU; on CPU, non-float32 dtypes are forced to float32.
- **Scoring.** For each clip: one chat turn containing the audio, then `decision_prompt`, then
  `apply_chat_template(..., add_generation_prompt=True)`; run one forward pass (no cache) and
  read the logits at the last non-padding position; gather the logit of the first token of
  every concept. The softmax (then temperature scaling) over those `C` gathered logits is
  `q(a)`. This is a single forward pass per clip, not autoregressive generation.
- **Concept tokens.** `Concept.lm_token` is the explicit `token:` field if present, otherwise
  the first word of the label. For each concept the tokenizer tries `" label"` and `"label"`;
  a single-token encoding is required, otherwise the first token of `" label"` is used with a
  warning (multi-token concept phrases are truncated).
- **Token-collision behaviour.** After tokenisation, if two concepts map to the same first
  token id, `prepare_concepts` raises `BackendNotAvailableError` listing the collisions and the
  backend refuses to build an ambiguous manifold. Fix the vocabulary by giving each concept a
  unique `token:` in the concept YAML (the `core50` vocabulary already does this).
- **Anchors.** Text-only anchor scoring uses the hard-coded prompt
  `"A sound of {label} most strongly evokes the concept"` per concept, gathering the same
  concept-token logits; the `(C, C)` matrix is cached until the vocabulary changes.
- **Embedding baseline:** unavailable. `embed_audio` returns mean-pooled audio-tower features
  for diagnostics only (they are not a shared text space), and `concept_embeddings()` returns
  `None`, so `metric="embedding"` raises `GeometryError`. Use `euclidean` (default) or
  `chordal` as the baseline in `configs/qwen_audio.yaml`.
- **Caching:** audio-tower features are cached by clip fingerprint for `embed_audio`;
  batched forward passes fall back to per-clip on failure, and `batch_size: 1` is the safe
  setting on memory-constrained devices.
- **Latency:** Qwen2-Audio is an **offline** backend. The module docstring quotes roughly one
  forward pass every 1–6 s on Apple Silicon MPS; the actual number depends on the machine and
  must be measured (`frad benchmark`, `run_inference` block of the experiment artifacts). Do
  not deploy it behind an interactive HTTP timeout without measuring first.
- **Limitations:** first-token approximation (no full-sequence scoring; the
  `concept_scoring: sequence` config value is accepted but not implemented), the model is
  sensitive to the decision prompt, and the smoothing value biases the distribution slightly
  away from the raw predictive distribution (report it with the results).

Availability probe: `torch` and `transformers` importable; the 7B weights must be downloaded
separately (the probe reports this).

---

## 5. Calibration requirements

The geometry is only meaningful if `q(a)` is calibrated, so the intended workflow is:

1. **Offline fit with labels** (recommended):

   ```bash
   frad fit --config configs/clap.yaml --manifest labelled.jsonl --state state/clap.npz
   ```

   `frad fit` runs temperature scaling (`TemperatureCalibrator.fit`: at least 10 samples and
   two distinct classes, otherwise `CalibrationError`), builds anchors according to
   `geometry.anchor_mode` (`prototype` by default, using the labelled train clips) and estimates
   the concept prior, then persists anchors + prior + temperature. The fit report is printed
   and stored in the state metadata.

2. **Serve with the state:**

   ```bash
   frad serve --config configs/clap.yaml --state state/clap.npz
   # or
   FRAD_CONFIG=configs/clap.yaml FRAD_STATE=state/clap.npz \
     uvicorn "frad.api.app:app_factory" --factory
   ```

3. **Uncalibrated serving** is allowed as a zero-shot fallback: text/one-hot anchors and the
   backend's native temperature are used, and `frad analyze`/`/analyze` work. The calibration
   report is `null`; geometry results are then *diagnostic*, not calibrated measurements.
   `frad fit` is the only path that produces a usable calibration report.

Epistemic smoothing (`geometry.smoothing`) is separate from calibration: it is applied after
the temperature-scaled softmax, defaults to `0`, and is `0.15` in the Qwen preset. It is a
variance-reduction trick, not a correctness guarantee, and must be reported.

The `usable` flag in `CalibrationReport` is the gate: it is `False` when train accuracy is
below chance, when mean confidence exceeds `0.995` (a nearly degenerate distribution), or when
post-calibration ECE exceeds `0.2`. Experiment 1 logs a warning when the report is not usable.

---

## 6. Adding a backend

1. **Implement the adapter** in `src/frad/models/backends/<name>.py`, subclassing
   `AudioConceptBackend`. Minimum: `is_available`, `load`, `prepare_concepts`,
   `embed_audio`, `concept_logits`, `anchor_logits`. Add `embed_text`/`concept_embeddings` if
   the model has a shared audio–text space, so the embedding baseline is available.
2. **Register it**: add the class to `BACKEND_REGISTRY` in `backends/registry.py`, add the name
   to the `BackendConfig.name` literal in `src/frad/config.py`, add it to the `--backend`
   choices of `frad exp1` in `src/frad/cli.py`, and add a YAML preset under `configs/`.
3. **Validate the contract**: logits must be `(N, C)` and anchors `(C, C)`;
   `ConceptModel.raw_logits`/`raw_anchor_logits` raise `CalibrationError` on shape mismatches.
   Concept preparation must reject ambiguous vocabularies rather than silently building them.
4. **Probe availability without downloading**: `is_available()` should only check imports and
   local caches; `frad info` and `frad doctor` rely on it.
5. **Add tests**: a tiny in-memory fake clip set that exercises `prepare/fit/q/rank`, without
   network access. See `tests/test_synthetic_backend.py` for the pattern.
6. **Document latency and calibration** expectations in this file and fill
   [results.md](results.md) from actual runs.

The interface is intentionally small: if the backend can produce calibrated concept logits for
audio and text-side anchor logits, the rest of FRAD works unchanged. Note that two configuration
keys are currently accepted but unused: `backend.max_concepts` (the cap on concepts per forward
pass is not implemented) and `backend.concept_scoring` (Qwen always uses first-token scoring).
