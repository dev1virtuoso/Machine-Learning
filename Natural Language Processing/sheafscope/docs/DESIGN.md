# Design

This page explains how SheafScope is put together, why the pieces are shaped the
way they are, and what each one costs. The mathematics is in
[`THEORY.md`](THEORY.md); the callable surface is in [`API.md`](API.md).

## Component diagram

```mermaid
flowchart LR
    subgraph Input
        T["prompt / response / context"]
    end

    subgraph Backends["sheafscope.backends"]
        HF["HFBackend<br/>local transformers LM"]
        OA["OpenAICompatBackend<br/>vLLM / Ollama / LM Studio"]
        SY["SyntheticBackend<br/>deterministic CI double"]
        PROBE["probe<br/>pooling + projection"]
    end

    subgraph Graphs["sheafscope.graphs"]
        VW["views<br/>templates, paraphrases, samples"]
        TX["text<br/>sentences, claims, entities"]
        CL["claims<br/>cross-sample alignment"]
    end

    subgraph Core["sheafscope.core (numpy only)"]
        TYPES["types<br/>Span, Edge, SheafGraph"]
        LIN["linalg + lanczos"]
    end

    subgraph Geometry["sheafscope.geometry"]
        FISHER["fisher<br/>Hellinger, Fisher-Rao"]
    end

    subgraph Sheaf["sheafscope.sheaf"]
        CELL["cellular<br/>CellularSheaf, coboundary"]
        SPEC["spectrum<br/>Hodge decomposition"]
        LOC["localize<br/>edges, nodes, clusters"]
        AX["axioms<br/>executable A1-A7"]
        SIGNED["signed<br/>cycle frustration"]
    end

    subgraph Analysis["sheafscope.analysis"]
        AN["analyzer<br/>CoherenceAnalyzer"]
        SCORE["score<br/>combine + decisions"]
        CAL["calibration<br/>conformal / isotonic"]
        REP["report<br/>CoherenceReport"]
        FIX["repair<br/>CoherenceRepairer"]
    end

    subgraph Runtime["sheafscope.runtime"]
        CLI["cli"]
        SRV["server<br/>OpenAI-compatible guard"]
        CFG["config<br/>RuntimeConfig"]
        DOC["doctor"]
    end

    T --> VW
    VW --> HF
    VW --> OA
    VW --> SY
    CL --> TX
    VW --> CL
    HF --> PROBE
    OA --> PROBE
    SY --> PROBE
    PROBE --> CELL
    PROBE --> FISHER
    CL --> CELL
    CELL --> SPEC
    CELL --> LOC
    CELL --> AX
    CELL --> SIGNED
    FISHER --> CELL
    SPEC --> SCORE
    LOC --> REP
    SCORE --> AN
    CAL --> AN
    AN --> REP
    REP --> CLI
    REP --> SRV
    CFG --> CLI
    CFG --> SRV
    CFG --> DOC
    FIX --> AN
    TYPES --> CELL
    LIN --> CELL
```

## Sequence: one `POST /v1/coherence` request

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as Guard server (FastAPI)
    participant A as CoherenceAnalyzer
    participant B as Backend
    participant H as Sheaf core
    participant R as Report

    C->>S: POST /v1/coherence {prompt, response, context?}
    S->>S: validate body (400 on bad fields)
    S->>S: acquire semaphore + start timeout
    S->>A: analyze(prompt, response, context) in worker thread
    A->>B: generate() for sample views (n = sample_k)
    B-->>A: sampled answers
    A->>B: hidden_states() per question/answer view
    B-->>A: token-aligned states (skipped if unsupported)
    A->>B: next_token_distribution() per question view
    B-->>A: top-k distributions (skipped if unsupported)
    A->>A: build stalks: pool spans, fit one projection, L2-normalise
    A->>H: CellularSheaf.identity + compute_spectrum per layer
    H-->>A: lambda, H0, H1, node obstruction, edge shares
    A->>H: check_axioms on the first active sheaf
    H-->>A: A1-A7 conformance
    A->>A: combine layer h1 fractions (+ conflict / grounding signal)
    A->>A: conformal calibration -> score, p_value, level
    A->>R: CoherenceReport (layers, failures, timings, warnings)
    R-->>S: to_dict()
    S-->>C: 200 JSON report
```

The blocking analysis runs in a worker thread (`asyncio.to_thread`) guarded by
an `asyncio.Semaphore(max_concurrency)` and `asyncio.wait_for(..., request_timeout_s)`,
so a slow model cannot starve the event loop. A timeout maps to HTTP 504 and a
not-yet-loaded analyzer to HTTP 503.

## Sequence: the guard proxy (`/v1/chat/completions`)

```mermaid
sequenceDiagram
    autonumber
    participant C as OpenAI client
    participant S as Guard server
    participant U as Upstream (optional)
    participant A as Analyzer
    participant X as Repairer

    C->>S: POST /v1/chat/completions (stream must be false)
    alt config.upstream is set
        S->>U: forward request unchanged
        U-->>S: OpenAI completion
    else local backend
        S->>A: backend.generate()
        A-->>S: completion
    end
    alt guard_mode = off
        S-->>C: completion unchanged
    else any of monitor / repair / block
        S->>A: analyze(prompt, completion_text)
        A-->>S: report
        alt block and incoherent
            S-->>C: HTTP 422 semantic_incoherence
        else repair and incoherent and accepted
            S->>X: bounded repair loop
            X-->>S: repaired text
            S-->>C: 200 completion with rewritten content + x_sheafscope
        else monitor / coherent / no improvement
            S-->>C: 200 completion + x_sheafscope verdict
        end
    end
```

## Data flow: from text to a score

```mermaid
flowchart TD
    A["prompt + context"] --> B["base_prompt"]
    B --> C["question views:<br/>original + 3 templates<br/>+ validated paraphrases (deep)"]
    B --> D["sampled answers<br/>k = 2 / 4 / 6"]
    D --> E["answer views:<br/>given response + samples"]
    C --> F["hidden states at<br/>pre-answer probe span"]
    C --> G["next-token distribution<br/>at answer position"]
    E --> H["hidden states over<br/>answer span"]
    E --> I["atomic claims<br/>per answer"]
    F --> J["linear_question sheaf<br/>complete graph"]
    G --> K["statistical sheaf<br/>Hellinger embedding"]
    H --> L["linear_answer sheaf<br/>complete graph"]
    I --> M["claim alignment<br/>groups + contradictions"]
    M --> N["claim sheaf +<br/>signed frustration"]
    J --> O["h1_fraction per layer"]
    K --> O
    L --> O
    N --> O
    M --> P["conflict signal<br/>rule-based"]
    P --> O
    B -.-> Q["grounding check<br/>if context given"]
    Q --> P
    O --> R["weighted mean = raw_score"]
    R --> S["conformal calibration"]
    S --> T["score, p_value, level"]
    J --> U["localisation:<br/>spans, nodes, clusters"]
    N --> U
    U --> V["failures"]
```

## Module map

| File | Responsibility | Key types / names |
| --- | --- | --- |
| `sheafscope/core/types.py` | Plain data types shared everywhere; no linear algebra. | `Span`, `Edge`, `Section`, `SheafGraph`, `Generation`, `HiddenStateBatch`, `Trace` |
| `sheafscope/core/linalg.py` | Numerical primitives: projections, Procrustes, PAVA, ranks. | `project_pca`, `project_jl`, `orthogonal_procrustes`, `pava`, `participation_ratio` |
| `sheafscope/core/lanczos.py` | Iterative eigensolver for large `C^0`. | `lanczos_smallest`, `eigen_summary`, `power_iteration` |
| `sheafscope/core/errors.py` | Exception hierarchy rooted at `SheafScopeError`. | `ConfigurationError`, `BackendError`, `CapabilityError`, `CalibrationError`, `NumericalError` |
| `sheafscope/sheaf/cellular.py` | Cellular sheaf, block-sparse coboundary, weighted Laplacian, energy attribution, transport. | `CellularSheaf`, `BlockSparse`, `EnergyBreakdown`, `build_sheaf`, `betti_1` |
| `sheafscope/sheaf/spectrum.py` | Hodge decomposition, zero-mode counting, spectral summaries, Fiedler bisection. | `SheafSpectrum`, `compute_spectrum`, `spectral_bisection` |
| `sheafscope/sheaf/localize.py` | Attributing obstruction to edges, nodes, clusters and spans. | `localize`, `LocalizationResult`, `FailureCluster`, `node_ranking`, `edge_table` |
| `sheafscope/sheaf/axioms.py` | Executable A1–A7 conformance checks. | `check_axioms`, `AxiomReport`, `AxiomCheck` |
| `sheafscope/sheaf/signed.py` | Balance / cycle-frustration of signed claim graphs. | `signed_balance`, `SignedBalance` |
| `sheafscope/geometry/fisher.py` | Fisher–Rao geometry, Hellinger embedding, sparse distributions, divergences. | `SparseDistribution`, `fisher_rao_distance`, `embed_distributions`, `chordal_energy` |
| `sheafscope/backends/base.py` | Backend protocol, capability registry, factory. | `Backend`, `BackendInfo`, `load_backend`, `available_backends`, `register_backend` |
| `sheafscope/backends/hf.py` | Local transformers causal LM with hidden states, distributions, embeddings, tokenisation. | `HFBackend` |
| `sheafscope/backends/openai_compat.py` | OpenAI-compatible HTTP backend (generation, logprobs distributions, embeddings), urllib only. | `OpenAICompatBackend` |
| `sheafscope/backends/synthetic.py` | Deterministic hashing backend for CI/dry runs; explicitly not a semantic model. | `SyntheticBackend` |
| `sheafscope/backends/probe.py` | Span pooling, shared projection fitting, stalk normalisation. | `Projection`, `StalkBatch`, `build_stalks`, `pool_span_vectors`, `pool_answer_vectors` |
| `sheafscope/graphs/text.py` | Stdlib-only sentence/claim segmentation, polarity, entities, numbers with char offsets. | `split_sentences`, `claim_spans`, `extract_entities`, `extract_numbers`, `detect_polarity` |
| `sheafscope/graphs/views.py` | Multi-view construction of the same question. | `ViewConfig`, `ViewNode`, `ViewSet`, `build_views` |
| `sheafscope/graphs/claims.py` | Claim extraction and cross-sample alignment into groups/contradictions. | `Claim`, `ClaimGroup`, `ClaimGraph`, `extract_claims`, `build_claim_graph` |
| `sheafscope/analysis/analyzer.py` | End-to-end pipeline and view/claim layer orchestration. | `CoherenceAnalyzer`, `AnalysisConfig`, `analyze_many`, `grounding_check` |
| `sheafscope/analysis/score.py` | Layer aggregation, fixed bands, severity, feature vector. | `DEFAULT_WEIGHTS`, `combine`, `layer_score_from_spectrum`, `level_from_p_value` |
| `sheafscope/analysis/calibration.py` | Conformal / isotonic calibrators, artefacts, AUROC, TPR@FPR. | `Calibration`, `auroc`, `evaluate_calibration`, `corpus_fingerprint` |
| `sheafscope/analysis/report.py` | Stable JSON contract and human renderings. | `CoherenceReport`, `LayerReport`, `Failure` |
| `sheafscope/analysis/repair.py` | Bounded coherence-guided rewriting. | `CoherenceRepairer`, `RepairConfig`, `RepairResult`, `RepairAttempt` |
| `sheafscope/runtime/config.py` | Layered runtime configuration (defaults, JSON, env) and logging. | `RuntimeConfig`, `DEFAULT_BACKEND`, `GUARD_MODES`, `configure_logging` |
| `sheafscope/runtime/cli.py` | Eight-command argparse CLI with JSON output. | `build_parser`, `main` |
| `sheafscope/runtime/server.py` | FastAPI guard server, metrics, OpenAI-compatible proxy. | `create_app`, `SERVER_EXTRAS_HINT` |
| `sheafscope/runtime/doctor.py` | Installation/hardware/backend/calibration diagnostics. | `run_doctor`, `render_doctor` |

## The three sheaves

The same algebra is instantiated three times. Two of them are *view* sheaves
built on a complete graph of contexts that are supposed to mean the same thing;
one is a *claim* sheaf built on an alignment graph.

| layer name | cover | stalk | restriction maps | what it measures |
| --- | --- | --- | --- | --- |
| `linear_question` | original question + 3 deterministic templates + validated paraphrases | pooled hidden states over the question span, shared PCA/JL projection, L2-normalised, concatenated across probed layers | identity on shared coordinates | representational instability of the question under rephrasing |
| `linear_answer` | given response + sampled answers | pooled hidden states over each answer span, same projection scheme | identity | whether independently produced answers occupy one consistent region |
| `statistical` | question views | Hellinger coordinates `2√p` of the next-token distribution, projected to ≤ `2·stalk_dim` dims, L2-normalised | identity | predictive instability across phrasings — a sheaf-theoretic semantic entropy |
| `claim` | atomic claims extracted from every answer, aligned across samples | pooled hidden states over each claim span | identity for aligned claims; signed edges (`-1`) for contradictions in the frustration sub-sheaf | cross-sample disagreement about specific claims, localised to claim spans |

A rule-based `conflict_signal` is computed from claim groups (numeric
disagreement, polarity conflicts, signed-cycle frustration, and value conflicts
where the same relation template carries different entities/numbers). Inside
`combine`, the claim layer's contribution becomes `max(h1_fraction, signal)`, so
a definite contradiction cannot be averaged away; the per-layer `h1_fraction`
reported in `layers` stays the pure sheaf measurement, and
`features.conflict_signal` records the hard signal. When a context is supplied,
a grounding check for unattested entities/numbers feeds the same channel (and
adds `ungrounded_entity` failures).

## Probing strategy

The probe is *where* a local meaning is read; the projection is *how* it is
reduced. Both are deliberate choices that the report exposes.

- **Question span.** Every question view is wrapped in the same suffix
  (`"\n\nAnswer:"`) so the next-token distribution is read at the same *kind* of
  position across views. The linear probe span excludes the suffix, so it
  measures the question, not the formatting. Template views record exact
  `(probe_start, probe_end)` offsets.
- **Answer span.** Answer views are `base_prompt + "\n" + answer`; the probe
  starts at the recorded `answer_start`, so prompt formatting cannot leak into
  the answer comparison.
- **Template views.** Three deterministic, meaning-preserving reformulations
  (`Question: `, an instruction prefix, an assistant-role prefix) are free and
  give the sheaf something to glue without generation cost. Generated
  paraphrases are **off** in `fast` and `standard` and on in `deep`; small
  instruction-tuned models frequently answer the question instead of
  paraphrasing it, and a rejected paraphrase is better than a wrong one.
- **Paraphrase validation.** A generated paraphrase is accepted only if it is a
  question, has comparable length and shares enough content words (Jaccard
  ≥ 0.34) with the original (`validate_paraphrases=True`).
- **One projection per family, never per node.** A single linear map is fitted
  on all node vectors of a layer and applied to each; identity restriction maps
  are then meaningful. Per-node projection would put every node in a different
  basis and the energy would be arbitrary.
- **Capability degradation.** If the backend cannot return hidden states, the
  linear and claim layers are skipped with a warning; if it cannot return
  distributions, the statistical layer is skipped. The weighted mean is
  renormalised over active layers only, and `report.layers` shows `active`.

## Design decisions and why

**numpy-only core.** `sheafscope.sheaf`, `sheafscope.geometry` and
`sheafscope.core` import only numpy. They are the part that must be reproducible
and testable; keeping torch out means the algebra is testable on any machine and
the package imports instantly. Torch lives only behind `backends.hf`, imported
on demand.

**Identity restriction maps.** The theory allows orthogonal transports, and
`CellularSheaf.from_sections_alignment` / `build_sheaf(..., restriction="procrustes")`
implement them. The analyzer uses identity maps because one shared projection
already puts every stalk in a common basis; identity maps are exact metric
isometries, make A2/A4/A5 trivially checkable, and avoid fitting a map on very
few nodes (the graphs here have 3–14 nodes, so per-edge Procrustes would be
under-determined and noisy). The transport machinery stays available for
settings with genuinely different frames (e.g. different layers treated as
different spaces).

**Projection must be linear.** The gluing energy is a quadratic form, so stalks
must be linear images of the probe vectors. PCA and Johnson–Lindenstrauss are
both linear; the projection quality (captured variance, JL bound) is recorded in
`layer.projection` so a lossy reduction is visible rather than silent. The PCA
projection is **not centred** by default: subtracting a mean is affine, and an
affine map would send constant global sections to non-constant families,
destroying the fixed points that A2/A3 are about. Centring is available for
generic dimensionality reduction but must not be used to build stalks.

**Three/four separate layers, not one giant Laplacian.** The layers answer
different questions (is the question stable? is the answer stable? do claims
agree?) and can fail independently. Collapsing them would hide the failure mode
and make the score less diagnosable. The report keeps per-layer topology and
localisation, and combines only at the end.

**Streaming, lazy imports.** `sheafscope/__init__.py` resolves public names via
PEP 562, `analysis/__init__.py` lazy-loads the analyzer/repairer, and the server
imports FastAPI inside `create_app`. This keeps `import sheafscope` cheap and
lets the numpy-only parts work without the `hf` or `server` extras.

**Graceful capability degradation.** A backend advertises capabilities in
`BackendInfo.capabilities`; every optional method calls `info.require(...)`.
The analyzer checks capabilities once and skips layers it cannot build, rather
than failing the request. This is what makes black-box OpenAI-compatible
endpoints usable at all (statistical layer only).

**Deterministic synthetic backend.** CI, docs and examples must not depend on a
download or a GPU, and a test that cannot be reproduced is not a test. The
synthetic backend is hash-based, deterministic and explicitly documented as
*not* semantic; `info.extra.note` says so in every report.

**Calibration is separate from scoring.** The raw score is a severity in
`[0, 1]`; the decision requires a reference distribution. Keeping them in two
objects (`AnalysisConfig` + `Calibration`) makes it possible to ship the same
code with and without a guarantee, and makes the statistical assumption
(exchangeability) explicit instead of hidden inside a threshold.

**Bounded repair.** Repair optimises the same energy that detection measures,
but a rewrite loop can run forever or drift. `RepairConfig` bounds rounds,
candidates and tokens; acceptance is strictly improvement-based; the original is
returned untouched if nothing improves. This is the conservative default: never
silently degrade a response.

**JSON everywhere.** The report, calibration artefact, runtime config and
metrics are plain JSON/text so deployments can version, diff and audit them
without a schema server or a database.

## Complexity per stage

Let `V` be the number of views, `L` the number of probed layers, `H` the hidden
width, `d` the stalk dimension, `k` the number of retained eigenpairs, and
`N = dim C^0`, `E = |edges|`.

| Stage | Cost | Notes |
| --- | --- | --- |
| View construction | `O(V)` generations + `O(V·H)` bookkeeping | generation dominates wall-clock; templates are free |
| Probing | `O(V·L·H)` per forward pass, plus model cost | one forward per view per capability |
| Projection fitting | economy SVD `O(V²·H)` for `V ≤ H`, else `O(V·H²)` | one shared map per layer family |
| Sheaf assembly | `O(E·d)` blocks; sparse matvec `O(Σ_e d_e·max(d_u,d_v))` | block-sparse, never materialised for large graphs |
| Spectrum | `O(N³)` dense for `N ≤ 512`; else Lanczos `O(k·(N + matvecs))` | `max_modes` capped at `min(N, max(2d+8, 32))` per layer |
| Localisation | `O(E)` energy attribution + `O(N)` Hodge residual; bisection costs one small eigensolve | |
| Claim alignment | `O(C²)` pairs (`C` claims, capped at 32/sample) | pair list capped at 4000; union-find grouping |
| Scoring | `O(#layers)` | |
| Calibration | `O(log n)` per query after sorting `n` reference scores | `n` = calibration corpus size |
| Repair | `O(rounds · candidates · analysis)` generations | bounded by config |

The dominant term is always model inference. The sheaf math is small in the
default configurations: with `v` views, the PCA projection is effectively rank
`min(stalk_dim · L, H, v)`, so `dim C^0 = v²` (e.g. 16–64 for the view layers)
and the dense solver is used. The claim sheaf can exceed 512 dimensions for long
multi-sample answers; `compute_spectrum` switches to Lanczos automatically
(`method="auto"`). Nothing is size-tuned by hand: the same code runs on a
4-node view graph and a 200-claim graph.
