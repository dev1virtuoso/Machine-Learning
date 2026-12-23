# Architecture

FRAD is a layered Python package (`src/frad/`) with thin CLI and HTTP front ends over one
shared engine. The same `AssociationSpace` object backs the command line, the FastAPI service
and Experiment 1, so all three produce identical numbers for a given configuration and state.

This document describes the layers, the data flow, the module map, the extension points, and
the places where state or randomness enters. It complements the [theory](theory.md) and the
[API reference](api.md).

---

## 1. Layers

```mermaid
flowchart TB
    subgraph L0["L0 — foundations"]
        T[types.py<br/>AudioClip · AssociationPath · HolonomyResult · ConceptScore]
        C[config.py<br/>typed config · YAML · env overrides]
        E[errors.py · utils.py · logging_utils.py · version.py]
    end

    subgraph L1["L1 — exact geometry"]
        S[geometry/simplex.py<br/>SimplexGeometry: closed form]
        R[geometry/riemannian.py<br/>numerical pullback diagnostics]
    end

    subgraph L2["L2 — data"]
        M[data/manifest.py<br/>JSONL manifest · splits]
        D[data/loaders.py · data/demo.py<br/>ESC-50 · Speech Commands · demo fixture]
    end

    subgraph L3["L3 — models"]
        CS[models/concepts.py<br/>ConceptSet vocabulary]
        CAL[models/calibration.py<br/>TemperatureCalibrator · ECE]
        B[models/backends/<br/>base · registry · synthetic · clap · qwen_audio]
        CM[models/concept_model.py<br/>logits → q(a), anchors, prior]
    end

    subgraph L4["L4 — association"]
        O[manifold/observables.py<br/>strength · potential · directionality · holonomy]
        DY[dynamics.py<br/>natural-gradient replicator flow]
        SP[manifold/space.py<br/>AssociationSpace: distances · paths · ranking]
    end

    subgraph L5["L5 — experiments & interfaces"]
        X[experiment/<br/>exp1 · metrics · benchmark · report]
        CLI[cli.py — frad]
        API[api/<br/>app · service · schemas]
    end

    L0 --> L1
    L0 --> L2
    T --> L3
    C --> L3
    L1 --> L3
    CS --> B
    B --> CM
    CAL --> CM
    CM --> SP
    L1 --> DY
    DY --> SP
    O --> SP
    SP --> X
    SP --> CLI
    SP --> API
    L2 --> X
    L2 --> CLI
```

Layer rules that the code follows:

1. **Foundations are dependency-light.** `types.py`, `errors.py`, `utils.py` depend only on
   NumPy/SciPy/stdlib. The geometry core can be imported without torch, FastAPI or soundfile.
2. **The geometry layer knows nothing about models.** `SimplexGeometry` operates on
   probability vectors only; backends live in `models/backends/`.
3. **Backends never calibrate.** They expose raw logits; temperature scaling and anchor
   construction happen in `ConceptModel`, so the geometry layer sees one consistent object
   (`q`) regardless of the backend.
4. **One executable theory object.** `AssociationSpace` owns the fitted `ConceptModel`, the
   `SimplexGeometry` and the `NaturalGradientFlow`, and is the only entry point used by the
   CLI, API and experiments.
5. **Front ends are thin.** `cli.py` and `api/service.py` parse input, call
   `AssociationSpace`, and serialise results; they contain no geometry.

---

## 2. Data flow

```mermaid
sequenceDiagram
    participant U as User (CLI / HTTP)
    participant Cfg as AppConfig
    participant CS as ConceptSet
    participant B as Backend
    participant CM as ConceptModel
    participant G as SimplexGeometry
    participant SP as AssociationSpace
    participant X as Experiment / report

    U->>Cfg: --config YAML (+ FRAD_* env)
    Cfg->>CS: data/concepts/core50.yaml (include/exclude)
    Cfg->>B: backend.name → registry.create_backend
    SP->>B: load() + prepare_concepts(CS)
    B-->>CM: raw concept logits f(a) (N × C)
    CM->>CM: temperature calibration (NLL)
    CM->>G: q(a) = (1-s)·softmax(f(a)/T) + s/C, floored
    CM->>CM: anchors q_c (prototype / text / onehot) + prior π
    U->>SP: audio clip / manifest
    SP->>G: distance matrix (fisher / euclidean / chordal / embedding)
    SP->>G: geodesic, exp/log, transport, holonomy
    SP->>SP: associate() ranking, strength, paths, directionality
    SP->>X: experiment statistics, artifacts
```

For a single `analyze` request the chain is:
`AudioClip` (decode, resample, pad/trim) → backend logits → calibrated `q(a)` (cached by clip
content fingerprint) → distances to anchors → ranked `ConceptScore` list. For an experiment,
the same chain runs over a train/test split, then `experiment/exp1.py` adds trials, tests,
calibration diagnostics, holonomy and latency reporting.

---

## 3. Module reference

| Module | Responsibility | Key public objects |
|---|---|---|
| `src/frad/types.py` | Dependency-light value types | `AudioClip`, `AssociationPath`, `HolonomyResult`, `ConceptScore` |
| `src/frad/config.py` | Typed configuration, YAML + env loading, path resolution | `AppConfig`, `load_config`, `default_config` |
| `src/frad/errors.py` | Exception hierarchy rooted at `FradError` | `ConfigError`, `DataError`, `GeometryError`, `BackendNotAvailableError`, `CalibrationError`, `ExperimentError` |
| `src/frad/utils.py` | Numerics and small helpers | `softmax`, `log_softmax`, `stable_hash`, `chunked`, `timer` |
| `src/frad/geometry/simplex.py` | Exact Fisher–Rao geometry on the simplex | `SimplexGeometry`, `simplex_floor` |
| `src/frad/geometry/riemannian.py` | Numerical Riemannian diagnostics for small charts | `RiemannianManifold`, `SimplexPullbackManifold`, `numerical_jacobian` |
| `src/frad/models/concepts.py` | Concept vocabulary, YAML loading, fingerprinting | `Concept`, `ConceptSet` |
| `src/frad/models/calibration.py` | Temperature scaling, NLL/ECE, usability gate | `TemperatureCalibrator`, `CalibrationReport` |
| `src/frad/models/backends/base.py` | Backend interface | `AudioConceptBackend`, `BackendInfo`, `resolve_device` |
| `src/frad/models/backends/registry.py` | Name → backend factory and availability probes | `BACKEND_REGISTRY`, `create_backend`, `backend_status` |
| `src/frad/models/backends/synthetic.py` | Deterministic simulator backend | `SyntheticBackend` |
| `src/frad/models/backends/clap.py` | LAION-CLAP audio–text encoder | `ClapBackend` |
| `src/frad/models/backends/qwen_audio.py` | Qwen2-Audio next-token oracle | `QwenAudioBackend` |
| `src/frad/models/concept_model.py` | Backend → calibrated `q`, anchors, prior | `ConceptModel`, `FitReport` |
| `src/frad/dynamics.py` | Natural-gradient (replicator) relaxation | `NaturalGradientFlow`, `FlowResult` |
| `src/frad/manifold/observables.py` | Association observables as pure functions | `association_strength`, `semantic_potential`, `directionality`, `path_surprise`, `holonomy_stability` |
| `src/frad/manifold/space.py` | Executable theory: distances, ranking, paths, state | `AssociationSpace` |
| `src/frad/experiment/exp1.py` | Experiment 1 harness (two co-primary endpoints) and artifact writer | `run_experiment1`, `stratified_split`, `ExperimentResult` |
| `src/frad/experiment/metrics.py` | Paired statistics without scikit-learn | `mcnemar_exact`, `paired_bootstrap_ci`, `ranking_metrics`, `cohens_h` |
| `src/frad/experiment/benchmark.py` | Geometry vs inference latency | `benchmark_geometry`, `benchmark_inference` |
| `src/frad/experiment/report.py` | Markdown report rendering | `render_markdown` |
| `src/frad/data/manifest.py` | JSONL manifest schema and deterministic splits | `ManifestItem`, `load_manifest`, `save_manifest`, `split_train_test` |
| `src/frad/data/loaders.py` | Corpus adapters and the explicit ESC-50 downloader | `load_esc50`, `load_speech_commands`, `materialize_clips`, `ensure_esc50` |
| `src/frad/data/demo.py` | Deterministic 12-concept pipeline fixture | `demo_concept_set`, `generate_demo_dataset`, `load_demo_manifest` |
| `src/frad/api/app.py` | FastAPI app factory and routes | `create_app`, `app_factory` |
| `src/frad/api/service.py` | Thread-safe facade over one loaded `AssociationSpace` | `AssociationService` |
| `src/frad/api/schemas.py` | Pydantic request models | `AnalyzeRequest`, `AssociateRequest`, `GeodesicRequest`, `HolonomyRequest` |
| `src/frad/cli.py` | `frad` command line | `main`, `build_parser` |

---

## 4. Configuration

`AppConfig` has four blocks plus run-level paths:

| Block | Controls |
|---|---|
| `backend` | backend name, model id, device/dtype, sample rate, clip length, batch size, backend-specific knobs |
| `concepts` | concept YAML path, prompt templates, include/exclude subsets |
| `geometry` | probability floor, epistemic smoothing, geodesic points, calibration mode/temperature, anchor mode, baseline, strength temperature |
| `experiment` | trials, distractors, bootstrap samples, alpha, seed, latency repeats, train fraction |

Precedence, implemented in `config.load_config`:

1. built-in pydantic defaults (`AppConfig()`),
2. YAML file passed with `--config`,
3. `FRAD_*` environment variables (`FRAD_BACKEND`, `FRAD_DEVICE`, `FRAD_MODEL_ID`,
   `FRAD_OUTPUT_DIR`, `FRAD_CACHE_DIR`, `FRAD_LOG_LEVEL`),
4. explicit `overrides` dictionaries passed by code (e.g. `frad demo`).

Unknown keys are rejected (`extra="forbid"`), so a typo in a YAML file fails loudly. Note that
omitting `--config` does **not** load `configs/default.yaml`; it loads the built-in defaults.
The two differ in a few values (for example the synthetic backend's device and sample rate).

---

## 5. Model and geometry lifecycle

```python
space = AssociationSpace.from_config(config)   # ConceptSet -> backend -> ConceptModel
space.prepare_for_inference()                  # build anchors without labels (text/onehot)
space.fit(train_clips, train_labels)           # calibrate temperature + prototype anchors + prior
space.save_state("state/clap.npz")             # anchors + prior + metadata (no weights)
```

- `prepare()` loads the backend and precomputes concept-side tensors (text embeddings, token
  ids or centroids) and validates the vocabulary (e.g. Qwen token collisions).
- `fit()` runs temperature scaling (unless disabled or manually set), builds anchors according
  to `anchor_mode`, and estimates the concept prior from the training distributions. Epistemic
  smoothing (`geometry.smoothing`), when configured, is applied to every `q` computation, not
  just during fitting.
- `prepare_for_inference()` builds anchors without labels; with `anchor_mode=prototype` and no
  training clips it falls back to text anchors and logs a warning.
- `save_state` / `load_state` persist **anchors, prior and metadata only**; model weights are
  reloaded from the backend's normal cache. `load_state` validates that the concept ids and
  anchor count match the current vocabulary and restores the fitted temperature and calibration
  report metadata.

---

## 6. Caching and determinism

### 6.1 Caches (in memory)

| Cache | Location | Key | Eviction |
|---|---|---|---|
| `q(a)` cache | `ConceptModel._q_cache` | composite key: audio fingerprint (SHA-1 of waveform + sample rate) + label + `metadata.concept_id` + hash of any `synthetic_embedding` | FIFO at `cache_size=4096`; cleared on temperature change/calibration |
| CLAP audio embeddings | `ClapBackend._audio_cache` | clip content fingerprint | lifetime of the backend; cleared by `close()` |
| Qwen audio-tower features | `QwenAudioBackend._audio_token_cache` | clip content fingerprint | lifetime of the backend; cleared by `close()` |
| Qwen text anchors | `QwenAudioBackend._anchor_cache` | concept set fingerprint | invalidated by `prepare_concepts` |
| Concept-side tensors | `AudioConceptBackend._concepts` | `ConceptSet.fingerprint()` | reprepared when the fingerprint changes |

The config fields `cache_dir` and `output_dir` are not used to cache model tensors; `cache_dir`
is currently only referenced by the unused `AppConfig.ensure_dirs()` helper, while `output_dir`
is the default directory for Experiment 1 artifacts.

### 6.2 Determinism

- Configuration seeds: `AppConfig.seed` and `ExperimentConfig.seed` default to `0`.
- Vocabulary hashing uses SHA-1; the synthetic backend seeds centroids and clip noise from
  `stable_hash(...)` (BLAKE2b), independent of Python's hash randomisation.
- The train/test split is a pure function of the clip multiset, `train_fraction` and the
  experiment seed; distractor trials use `default_rng(seed + 1)`; bootstrap and accuracy CIs
  use explicit seeds.
- The demo fixture is a pure function of `(seed, concept index, clip index)` and reproduces
  byte-identical WAVs.
- CLAP/Qwen run in `eval()` mode with no sampling, so logits are deterministic for a fixed
  model, device and dtype. Cross-device floating-point differences are possible and are not
  claimed to be bit-identical.

---

## 7. Persistence and artifact formats

- **Serving state:** compressed `.npz` written by `AssociationSpace.save_state`, containing
  `anchors` `(C, C)`, `prior` `(C,)`, and a JSON `metadata` blob with `format`, backend name,
  anchor mode, temperature, concept ids, concept fingerprint and the calibration report.
- **Experiment artifacts:** `ExperimentResult.save(dir, stem)` writes
  `<stem>.json` (full result, excluding nothing), `<stem>.md` (human-readable report via
  `render_markdown`), and `<stem>_trials.csv` (one row per paired trial). Experiment 1 uses a
  stem of the form `exp1_<backend>_<dataset>_<timestamp>`.
- **Demo artifact:** `frad demo --out DIR` writes `DIR/demo.{json,md}` and
  `DIR/demo_trials.csv`.
- **Manifests:** line-oriented JSON (`manifest.jsonl`), with required fields
  `id`, `audio_path`, `concept_id` and optional `split`, `metadata`; relative audio paths
  resolve against the manifest directory.

---

## 8. Extension points

### New backend

1. Subclass `AudioConceptBackend` in `src/frad/models/backends/` and implement:
   `is_available()`, `load()`, `prepare_concepts(concepts)`, `embed_audio(clips)`,
   `concept_logits(clips)`, `anchor_logits()`; optionally `embed_text()` and
   `concept_embeddings()` to enable the `embedding` baseline.
2. Register the class in `BACKEND_REGISTRY` (`backends/registry.py`) and add the name to the
   `BackendConfig.name` literal (`config.py`) and to the CLI `--backend` choices
   (`cli.py`); add a YAML preset under `configs/`.
3. Run `frad info`/`frad doctor` to verify the availability probe, then `frad fit` on labelled
   clips to calibrate the head. See [backends.md](backends.md#6-adding-a-backend).

### New distance metric

Add a vectorised method to `SimplexGeometry` (a `*_distance_matrix` path is required for
ranking), add a branch in `AssociationSpace.distances`, and extend the metric enums in
`cli.py` and `api/schemas.py`. The chordal distance is a warning example: if the new metric is
monotone in `BC`, it is ranking-equivalent to Fisher–Rao and cannot be used as a falsification
baseline (see [theory §10](theory.md#10-flat-baselines-and-ranking-equivalence)).

### New anchor mode or concept representation

Add a branch in `ConceptModel.build_anchors` and extend the `anchor_mode` literal in
`GeometryConfig`. Anchors must be valid probability vectors of length `C`, because the
geometry operates on the simplex.

### New observable

Implement a pure function in `manifold/observables.py` (backend-free), wrap it in
`AssociationSpace` if it needs anchors/prior, expose it in the CLI/API, and add a test with an
analytically known value. Keep the definition stable and documented in the
[observable table](theory.md#8-association-observables).

### New dataset

Implement a `(ConceptSet, list[ManifestItem])` adapter in `src/frad/data/loaders.py` (or write a JSONL
manifest) and wire it into `_build_dataset` in `cli.py`. Audio decoding stays lazy through
`materialize_clips`.

---

## 9. Error model

All intentional failures derive from `FradError`. The CLI catches `FradError`, prints
`error: <message>` to stderr and returns exit code `2`; `frad doctor` returns `1` when a check
fails; an interrupted run returns `130`. The API maps `FradError` to HTTP 400 with
`{"error": <class name>, "detail": <message>}` and lets FastAPI produce 422 for request-model
validation errors. Unexpected exceptions are not swallowed.

---

## 10. Performance split

The design separates two latency regimes:

- **Model inference** (`backend.concept_logits`) — tens of ms for CLAP on CPU/MPS, seconds per
  clip for Qwen2-Audio. It is the only expensive step and is reported separately by
  `benchmark_inference`.
- **Geometry** — distances, geodesics, transport and holonomy are closed-form NumPy and are
  expected to fit a 50 ms interactive budget; `benchmark_geometry` measures each primitive
  and reports `within_budget`. The natural-gradient flow is the slowest geometric primitive
  (hundreds of RK4 steps in the worst case) and is measured as `relaxation_flow_ms`.

Once `q(a)` exists, the geometry scales with the number of concepts (typically 50), not with
the audio duration or the model size.
