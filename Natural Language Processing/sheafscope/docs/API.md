# API reference

SheafScope **1.0.0** — Python 3.10+.

This page documents the public surface: the Python library, the report schema,
calibration artefacts, the sheaf/geometry API, backends, the CLI and the HTTP
server. Signatures are copied from the code; the `--help` blocks were produced
by actually running each command, and the JSON examples are real captures from
the deterministic `synthetic` backend (trimmed where noted, never invented).

The theory (axioms, propositions, guarantees) is in [`THEORY.md`](THEORY.md);
architecture is in [`DESIGN.md`](DESIGN.md).

## 1. Python library

```python
from sheafscope import (
    CoherenceAnalyzer, AnalysisConfig, CoherenceReport, LayerReport, Failure,
    Span, Section, SheafGraph, CellularSheaf, SheafSpectrum, AxiomReport,
    fisher_rao_distance, fisher_rao_distance_sq, SparseDistribution,
    Backend, BackendInfo, load_backend, available_backends,
    SheafScopeError, BackendError, ConfigurationError,
)
```

Every name in `sheafscope.__all__`, resolved lazily (PEP 562), so importing
`sheafscope.sheaf` does not import torch or the graph builders:

| name | kind | canonical module |
| --- | --- | --- |
| `__version__` | `str` | `sheafscope` |
| `CoherenceAnalyzer`, `AnalysisConfig` | class | `sheafscope.analysis.analyzer` |
| `CoherenceReport`, `LayerReport`, `Failure` | class | `sheafscope.analysis.report` |
| `Span`, `Section`, `SheafGraph` | class | `sheafscope.core.types` |
| `CellularSheaf` | class | `sheafscope.sheaf.cellular` |
| `SheafSpectrum` | class | `sheafscope.sheaf.spectrum` |
| `AxiomReport` | class | `sheafscope.sheaf.axioms` |
| `fisher_rao_distance`, `fisher_rao_distance_sq`, `SparseDistribution` | function / class | `sheafscope.geometry.fisher` |
| `Backend`, `BackendInfo`, `load_backend`, `available_backends` | protocol / dataclass / factory | `sheafscope.backends.base` |
| `SheafScopeError`, `BackendError`, `ConfigurationError` | exception | `sheafscope.core.errors` |

Additional public entry points live in submodules:
`sheafscope.analysis` (`Calibration`, `auroc`, `evaluate_calibration`,
`CoherenceRepairer`, `RepairConfig`, `RepairResult`, `analyze_many`),
`sheafscope.sheaf` (the full sheaf toolkit), `sheafscope.geometry`,
`sheafscope.graphs` (view/claim builders and text utilities),
`sheafscope.backends`, `sheafscope.runtime`.

### `CoherenceAnalyzer`

```python
CoherenceAnalyzer(backend: Backend, config: AnalysisConfig | None = None) -> None
```

| parameter | type | default | meaning |
| --- | --- | --- | --- |
| `backend` | `Backend` | required | any backend from `load_backend` / a `Backend` subclass |
| `config` | `AnalysisConfig \| None` | `None` = standard preset | analysis configuration and calibration |

```python
CoherenceAnalyzer.analyze(
    prompt: str,
    response: str | None = None,
    *,
    context: str | None = None,
    response_is_complete: bool = True,
) -> CoherenceReport
```

| parameter | type | default | meaning |
| --- | --- | --- | --- |
| `prompt` | `str` | required | the question/prompt; must be non-empty (`ConfigurationError`) |
| `response` | `str \| None` | `None` | the answer to audit. `None` is allowed only with `config.generate_missing_response=True`, in which case the analyzer greedily generates it first |
| `context` | `str \| None` | `None` | optional reference passage (RAG); enables the grounding check |
| `response_is_complete` | `bool` | `True` | `False` records a warning that the response was truncated upstream |

Returns a [`CoherenceReport`](#coherencereport). One call runs the whole
pipeline; there is no reader/state to reset between calls.

| member | type | meaning |
| --- | --- | --- |
| `.backend` | `Backend` | the loaded backend |
| `.config` | `AnalysisConfig` | the effective configuration |
| `.layers` | `list[int]` | probed transformer block indices (`0` = embeddings) |
| `.capabilities` | `dict[str, bool]` | `{"linear", "statistical", "claim", "generate"}` availability |
| `.warmup()` | `CoherenceReport` | runs one tiny analysis to allocate buffers |
| `.close()` | `None` | closes the backend (idempotent); also via `with` |

```python
from sheafscope import AnalysisConfig, CoherenceAnalyzer, load_backend

backend = load_backend("synthetic")                 # no model, no GPU
analyzer = CoherenceAnalyzer(backend, AnalysisConfig(mode="fast"))
report = analyzer.analyze("What is the capital of France?",
                          "The capital of France is Paris.")
print(report.level, report.score, len(report.failures))
analyzer.close()
```

### `AnalysisConfig`

```python
AnalysisConfig(
    layers=None, stalk_dim=32, projection="pca", mode="standard",
    paraphrase_k=None, sample_k=None, include_stepwise=None,
    max_question_views=None, sample_temperature=0.7,
    paraphrase_temperature=0.9, max_views=14, max_new_tokens=64,
    top_k_distribution=64, use_templates=True, check_grounding=True,
    validate_paraphrases=True, claim_similarity_threshold=0.62,
    max_claims_per_sample=12, weights=<factory>, calibration=None,
    calibration_strict=False, time_budget_ms=None, seed=0, system=None,
    include_axioms=True, generate_missing_response=False,
)
```

| field | type | default | meaning |
| --- | --- | --- | --- |
| `layers` | `Sequence[int] \| None` | `None` | hidden layers to probe; `None` = backend's 55/70/85 % of depth |
| `stalk_dim` | `int` | `32` | stalk dimension per probed layer (must be ≥ 2) |
| `projection` | `str` | `"pca"` | `pca` / `svd` (data-dependent), `jl` / `random` (random with distortion bound), `identity` / `none` |
| `mode` | `str` | `"standard"` | preset: `fast`, `standard`, `deep` |
| `paraphrase_k` | `int \| None` | preset | generated paraphrases (0 for fast/standard, 3 for deep) |
| `sample_k` | `int \| None` | preset | sampled answers (2 / 4 / 6) |
| `include_stepwise` | `bool \| None` | preset | chain-of-thought view (`deep` only) |
| `max_question_views` | `int \| None` | preset | cap on question views (4 / 6 / 8; must be ≥ 1) |
| `sample_temperature` | `float` | `0.7` | decoding temperature for sampled answers |
| `paraphrase_temperature` | `float` | `0.9` | decoding temperature for paraphrases |
| `max_views` | `int` | `14` | total node budget for view families (must be ≥ 2) |
| `max_new_tokens` | `int` | `64` | generation budget for samples/paraphrases |
| `top_k_distribution` | `int` | `64` | top-k support read from the next-token distribution |
| `use_templates` | `bool` | `True` | include the three deterministic meaning-preserving template views |
| `check_grounding` | `bool` | `True` | when `context` is given, check response entities/numbers against it |
| `validate_paraphrases` | `bool` | `True` | reject generated "paraphrases" that are not meaning-preserving |
| `claim_similarity_threshold` | `float` | `0.62` | cosine threshold for aligning claims across samples |
| `max_claims_per_sample` | `int` | `12` | claims kept per answer before alignment |
| `weights` | `Mapping[str, float]` | `{"linear_question": 0.2, "linear_answer": 0.3, "statistical": 0.3, "claim": 0.2}` | layer weights; keys must be a subset of the four layer names |
| `calibration` | `Calibration \| None` | `None` | fitted calibrator; strongly recommended in production |
| `calibration_strict` | `bool` | `False` | raise `ConfigurationError` instead of warning on model mismatch |
| `time_budget_ms` | `float \| None` | `None` | warn when the analysis exceeds this budget (does not abort) |
| `seed` | `int` | `0` | sampling/projection seed |
| `system` | `str \| None` | `None` | system prompt passed to backends that accept one |
| `include_axioms` | `bool` | `True` | run the executable axiom checks on the first sheaf |
| `generate_missing_response` | `bool` | `False` | allow `analyze(response=None)` by generating greedily |

Validation (`ConfigurationError`): unknown `mode`/`projection`; `stalk_dim < 2`;
weights not a subset of the layer names; negative `paraphrase_k`/`sample_k`;
both zero; `max_views < 2`; `max_question_views < 1`.

Mode presets:

| mode | `paraphrase_k` | `sample_k` | `include_stepwise` | `max_question_views` |
| --- | ---: | ---: | :---: | ---: |
| `fast` | 0 | 2 | no | 4 |
| `standard` | 0 | 4 | no | 6 |
| `deep` | 3 | 6 | yes | 8 |

### `CoherenceReport`

Fields are listed in [§2](#2-report-schema). Renderings:

| method / property | returns | purpose |
| --- | --- | --- |
| `to_dict()` | `dict` | the wire schema (JSON-serialisable) |
| `to_json(*, indent=None)` | `str` | `json.dumps` of `to_dict()` |
| `explain()` | `str` | human diagnosis: layers table, failures, warnings, timing |
| `to_markdown()` | `str` | compact PR-comment table plus localised failures |
| `headline()` | `str` | one line: level, score, raw, p, total ms |
| `summary_line()` | `str` | `score=… level=… failures=… ms=…` |
| `total_ms` | `float` | sum of `timing_ms` |
| `is_incoherent` | `bool` | `level == "incoherent"` |
| `active_layers()` | `list[LayerReport]` | layers with `active=True` |

### Analysis helpers

```python
analyze_many(analyzer: CoherenceAnalyzer,
             traces: Sequence[Mapping[str, str]]) -> list[CoherenceReport]
base_prompt(question: str, context: str | None) -> str
complete_graph(n_nodes: int, *, kind: str = "view", weight: float = 1.0,
               spans=None, labels=None, kinds=None,
               name: str = "complete") -> SheafGraph
grounding_check(question: str, context: str | None, response: str,
                sample_answers: Sequence[str] = ()) -> dict[str, Any]
```

- `analyze_many` iterates `{"prompt", "response", "context"?}` mappings.
- `base_prompt` is `context.strip() + "\n\n" + question.strip()` (or just the
  question when no context).
- `complete_graph` builds the complete graph used by the view layers.
- `grounding_check` returns
  `{"applicable": bool, "signal": float, "ungrounded": list[str], "ungrounded_numbers": list[float]}`;
  the signal is folded into the conflict channel and unattested entities become
  `ungrounded_entity` failures.

### Calibration

`Calibration` lives in `sheafscope.analysis.calibration` (also exported from
`sheafscope.analysis`).

```python
Calibration.conformal(reference_scores: Sequence[float], *,
                      metadata: Mapping[str, Any] | None = None) -> Calibration
Calibration.isotonic(scores: Sequence[float], labels: Sequence[int], *,
                     metadata: Mapping[str, Any] | None = None) -> Calibration
Calibration.load(path: str | Path) -> Calibration
Calibration.from_dict(data: Mapping[str, Any]) -> Calibration
cal.p_value(raw_score: float) -> float | None
cal.transform(raw_score: float) -> float
cal.threshold_for(alpha: float = 0.05) -> float
cal.check_compatible(model: str, *, strict: bool = False) -> tuple[bool, str]
cal.to_dict() -> dict / cal.to_json(*, indent=2) -> str / cal.save(path, *, indent=2) -> Path
cal.fingerprint -> str          # 16 hex chars, content hash of the sorted scores
cal.is_fitted -> bool
```

| method | constraints / behaviour |
| --- | --- |
| `conformal` | at least **20** finite reference scores, else `CalibrationError`; `reference_scores` stored sorted; metadata defaults `created_at`, `n_reference` |
| `isotonic` | at least **20** labelled points; monotone PAVA fit compacted into knots; metadata records `positive_rate`; no finite-sample guarantee |
| `p_value` | conformal only, else `None`; `(1 + #{s_i ≥ s}) / (n + 1)` |
| `transform` | `1 - p_value` for conformal; piecewise-linear interpolation between isotonic knots (flat outside), clipped to `[0, 1]` |
| `threshold_for` | conformal raw-score threshold whose FPR is `alpha`; raises `CalibrationError` for isotonic |
| `check_compatible` | compares `metadata["model"]` with the runtime model; missing metadata is `(not strict, msg)`; mismatch is `(False, msg)` |
| `load` / `from_dict` | reject unknown schema major version, unknown method, or an empty artefact (`CalibrationError`) |

```python
import numpy as np
from sheafscope.analysis.calibration import Calibration

raw = np.random.default_rng(0).uniform(0.15, 0.35, 64)   # would be real raw scores
cal = Calibration.conformal(raw, metadata={"model": "Qwen/Qwen2.5-1.5B-Instruct"})
cal.save("calibration.json")
print(cal.fingerprint, cal.p_value(0.40), cal.transform(0.40), cal.threshold_for())
```

Statistics helpers:

```python
auroc(scores: Sequence[float], labels: Sequence[int]) -> float
tpr_at_fpr(scores, labels, fpr_target: float) -> float
roc_curve(scores, labels) -> dict[str, np.ndarray]
evaluate_calibration(calibrator: Calibration, scores, labels) -> dict[str, float]
corpus_fingerprint(texts: Iterable[str]) -> str
```

`evaluate_calibration` returns `{"auroc", "tpr_at_fpr05", "tpr_at_fpr10", "accuracy_at_0.5"}`.

### Repair

```python
CoherenceRepairer(analyzer: CoherenceAnalyzer, config: RepairConfig | None = None)
CoherenceRepairer.repair(prompt, response, *, context=None, config=None) -> RepairResult
CoherenceRepairer.best_of(prompt, *, n=None, context=None,
                          max_new_tokens=None) -> tuple[str, CoherenceReport, list[CoherenceReport]]
RepairConfig(rounds=2, candidates=3, strategy="targeted", temperature=0.7,
             max_new_tokens=320, min_improvement=0.02,
             stop_when_coherent=True, seed=None)
```

`CoherenceRepairer` requires a backend with the `generate` capability, else
`CapabilityError`. `RepairConfig` validates `strategy ∈ {targeted, regenerate,
best_of}`, `rounds ≥ 1`, `candidates ≥ 1`.

`RepairResult` fields: `accepted: bool`, `original: str`, `repaired: str`,
`before: CoherenceReport`, `after: CoherenceReport`, `attempts: list[RepairAttempt]`,
`strategy: str`, `reason: str`, `elapsed_ms: float`; properties `changed`,
`score_delta`; `to_dict()`, `summary()`. `RepairAttempt`:
`round, strategy, text, score, level, accepted` (+ `to_dict()`).

`repair_many(repairer, traces, *, config=None) -> list[RepairResult]` batches
`{"prompt","response","context"?}` mappings.

## 2. Report schema

Exact constructor signatures of the public data classes (all fields are
keyword-or-positional; mutable defaults are constructed per instance):

```python
CoherenceReport(score, raw_score, level, severity, layers={}, failures=[],
                features={}, timing_ms={}, backend={}, model={}, text={},
                config={}, calibration={}, axioms={}, warnings=[],
                schema_version="1.0", p_value=None)
LayerReport(name, h1_fraction, residual_ratio, weight, active, n_nodes, n_edges,
            h0_dim=0, h1_dim=0, spectral_gap=0.0, lambda_max=0.0, coherence=1.0,
            fr_distance_mean=None, projection={}, localization={},
            axioms_passed=None, extra={})
Failure(kind, energy, share, severity="medium", span=None, text="",
        source="unknown", nodes=[], detail={})
Span(start: int, end: int, text: str = "", unit: str = "char")
Section(node: int, value: numpy.ndarray)
SheafGraph(n_nodes: int, edges: Sequence[Edge], node_spans=(), node_labels=(),
           node_kinds=(), name="graph", meta={})
AxiomReport(checks=[], sheaf_name="", n_nodes=0, n_edges=0)
BackendInfo(name, model, device="cpu", dtype="float32", hidden_dim=None,
            n_layers=None, vocab_size=None, max_context=None,
            capabilities=frozenset({"generate"}), extra={})
```

`CoherenceReport.to_dict()` (schema version `"1.0"`):

| key | type | meaning |
| --- | --- | --- |
| `schema_version` | `str` | `"1.0"` |
| `score` | `float` | calibrated incoherence score in `[0,1]` (higher = more incoherent); equals `raw_score` when no calibrator |
| `raw_score` | `float` | weighted mean of active layers' `h1_fraction`; inside `combine` the claim layer's contribution is `max(h1_fraction, conflict_signal)`, where `conflict_signal` also absorbs the grounding signal when a context is supplied |
| `p_value` | `float \| null` | conformal p-value; `null` without a calibrator |
| `level` | `str` | `coherent` / `watch` / `incoherent` |
| `severity` | `str` | `low` (<0.30) / `medium` (<0.45) / `high` (<0.60) / `critical` (≥0.60), from `score` |
| `layers` | `dict[str, LayerReport]` | per-layer topology, spectrum and localisation |
| `failures` | `list[Failure]` | up to 8 localised failures, sorted by share |
| `features` | `dict[str, float]` | flat feature vector (`<layer>.h1_fraction`, `.residual_ratio`, `.gap_ratio`, `.active`, optional `.fr_distance_mean`, plus `conflict_signal`, `n_views`, `n_claim_conflicts`, …) |
| `timing_ms` | `dict[str, float]` | `views_ms`, `probe_ms`, per-layer ms, `grounding_ms` (when applicable), `scoring_ms`, `localize_ms`, `total_ms` |
| `backend` | `dict` | `BackendInfo.to_dict()` (name, model, device, dtype, dims, capabilities, extra) |
| `model` | `dict` | `backend`, `model`, `device`, `dtype`, `layers` |
| `text` | `dict` | `question`, `context`, `response`, `base_prompt` |
| `config` | `dict` | `AnalysisConfig.to_dict()` plus `combination` (effective weights, total weight, active layers) |
| `calibration` | `dict` | `{"fitted": bool, "method", "fingerprint", "p_value", "metadata"}` when fitted; `{"fitted": false, "method": "none"}` otherwise |
| `axioms` | `dict` | `AxiomReport.to_dict()` for the primary sheaf (empty if axioms were not run) |
| `warnings` | `list[str]` | degraded layers, rejected paraphrases, missing calibration, budget overruns |

`LayerReport`:

| field | type | meaning |
| --- | --- | --- |
| `name` | `str` | `linear_question` / `linear_answer` / `statistical` / `claim` |
| `h1_fraction` | `float` | `τ ∈ [0,1]`: share of energy not explained by a global section |
| `residual_ratio` | `float` | energy normalised by `λ_max`; equals `h1_fraction` when the section is orthogonal to `H^0` |
| `weight` | `float` | configured weight |
| `active` | `bool` | layer contributed (has edges and succeeded) |
| `n_nodes`, `n_edges` | `int` | cover size |
| `h0_dim`, `h1_dim` | `int` | `dim ker L`, `dim C¹ − rank δ` |
| `spectral_gap`, `lambda_max` | `float` | smallest non-zero eigenvalue, largest eigenvalue |
| `coherence` | `float` | `1 − h1_fraction` |
| `fr_distance_mean` | `float \| null` | mean exact Fisher–Rao distance between question-view distributions (statistical layer only) |
| `projection` | `dict` | `method`, `quality` (captured variance), `input_dim`, `output_dim`, `jl_bound` |
| `localization` | `dict` | `edge_energy`, `edge_share`, `edge_rank`, `node_obstruction`, `node_share`, `clusters`, `partition`, `cut_ratio`, `support_size` |
| `axioms_passed` | `bool \| null` | per-layer axiom result; `null` if not run |
| `extra` | `dict` | layer-specific evidence (claim: counts, conflict signal, frustration metrics; linear: `layer_names`) |

`Failure`:

| field | type | meaning |
| --- | --- | --- |
| `kind` | `str` | observed kinds: `claim_disagreement`, `polarity_conflict`, `value_conflict`, `representational_instability`, `predictive_divergence`, `ungrounded_entity` |
| `energy`, `share` | `float` | raw obstruction and its share of the layer total |
| `severity` | `str` | `low` / `medium` / `high` / `critical` |
| `span` | `Span \| null` | character span in the relevant text |
| `text` | `str` | the failing text |
| `source` | `str` | `response`, `sample`, `question`, `claim` (or `unknown`) |
| `nodes` | `list[int]` | graph nodes involved |
| `detail` | `dict` | evidence (`layer`, `view_kind`, `against`, `support`, `members`, `polarity`, …) |

Real capture (synthetic backend, `mode=standard`, no calibration; the
`localization.clusters[].spans` list, one layer's localisation block and the
`axioms.checks` tail are omitted — the values shown are verbatim from one run,
with the last floating-point digits liable to vary across BLAS builds):

```json
{
  "schema_version": "1.0",
  "score": 0.2441140742922786,
  "raw_score": 0.2441140742922786,
  "p_value": null,
  "level": "coherent",
  "severity": "low",
  "layers": {
    "linear_question": {
      "name": "linear_question",
      "h1_fraction": 0.1807648690187541,
      "residual_ratio": 0.18076486901875477,
      "weight": 0.2,
      "active": true,
      "n_nodes": 4,
      "n_edges": 6,
      "h0_dim": 4,
      "h1_dim": 12,
      "spectral_gap": 3.9999999999999973,
      "lambda_max": 4.000000000000007,
      "coherence": 0.8192351309812459,
      "projection": {
        "method": "pca", "quality": 1.0,
        "input_dim": 384, "output_dim": 4, "jl_bound": null
      },
      "localization": {
        "edge_share": [0.09312990128248073, 0.2492369543141733, 0.22562227599015777,
                       0.1818956005808783, 0.15427792292055653, 0.09583734491175344],
        "node_obstruction": [0.4795050102790489, 0.3600653279374656,
                             0.4475105704258386, 0.40400701747214174],
        "cut_ratio": 0.0,
        "support_size": 5.325660603748801
      },
      "axioms_passed": true,
      "extra": {"layer_names": ["L4", "L6", "L7"]}
    },
    "statistical": {
      "name": "statistical",
      "h1_fraction": 0.44053769882164173,
      "residual_ratio": 0.4405376988216409,
      "weight": 0.3,
      "active": true,
      "n_nodes": 4,
      "n_edges": 6,
      "h0_dim": 64,
      "h1_dim": 192,
      "projection": {"method": "hellinger+jl", "support": 64}
    },
    "claim": {
      "name": "claim",
      "h1_fraction": 0.15869825416928707,
      "weight": 0.2,
      "active": true,
      "n_nodes": 7,
      "n_edges": 15,
      "projection": {"method": "pca", "quality": 1.0,
                     "input_dim": 384, "output_dim": 7, "jl_bound": null}
    }
  },
  "failures": [
    {
      "kind": "representational_instability",
      "energy": 0.4795050102790489,
      "share": 0.28354824304184884,
      "severity": "low",
      "span": {"start": 0, "end": 39,
               "text": "What is the capital of France?\n\nAnswer:", "unit": "char"},
      "text": "What is the capital of France?\n\nAnswer:",
      "source": "question",
      "nodes": [0],
      "detail": {"layer": "linear_question", "view_kind": "original"}
    }
  ],
  "features": {
    "linear_question.h1_fraction": 0.1807648690187541,
    "statistical.h1_fraction": 0.44053769882164173,
    "claim.h1_fraction": 0.15869825416928707,
    "conflict_signal": 0.0,
    "n_views": 9.0,
    "n_claims": 7.0
  },
  "timing_ms": {"views_ms": 0.982, "probe_ms": 175.223,
                 "linear_question_ms": 111.119, "linear_answer_ms": 18.77,
                 "statistical_ms": 226.374, "claim_ms": 276.158,
                 "scoring_ms": 10.383, "localize_ms": 0.173, "total_ms": 819.262},
  "backend": {
    "name": "synthetic", "model": "synthetic:blake2b", "device": "cpu",
    "dtype": "float32", "hidden_dim": 128, "n_layers": 8, "vocab_size": 512,
    "max_context": 4096,
    "capabilities": ["distribution", "embed", "generate", "hidden_states", "tokenize"],
    "extra": {"dim": 64, "seed": 0, "max_new_tokens": 64,
              "note": "NOT a semantic model; CI/dry-run only"}
  },
  "model": {"backend": "synthetic", "model": "synthetic:blake2b",
            "device": "cpu", "dtype": "float32", "layers": [4, 6, 7]},
  "text": {"question": "What is the capital of France?", "context": null,
           "response": "The capital of France is Paris.",
           "base_prompt": "What is the capital of France?"},
  "config": {
    "mode": "standard", "stalk_dim": 32, "projection": "pca", "seed": 0,
    "weights": {"linear_question": 0.2, "linear_answer": 0.3,
                "statistical": 0.3, "claim": 0.2},
    "combination": {
      "weights": {"linear_question": 0.2, "linear_answer": 0.3,
                  "statistical": 0.3, "claim": 0.2},
      "total_weight": 1.0,
      "active_layers": ["linear_question", "linear_answer", "statistical", "claim"]
    }
  },
  "calibration": {"fitted": false, "method": "none"},
  "axioms": {
    "sheaf_name": "linear", "n_nodes": 4, "n_edges": 6,
    "passed": true, "n_failed": 0, "n_info": 1,
    "checks": [
      {"id": "A1", "name": "Locality", "status": "PASS", "passed": true,
       "detail": "4 stalks, dims 4..4, finite=True", "value": 4.0},
      {"id": "A2", "name": "Functoriality", "status": "PASS", "passed": true,
       "detail": "max deviation from the identity block 0.000e+00",
       "value": 0.0, "tolerance": 1e-09},
      {"id": "A5", "name": "Gauge invariance", "status": "PASS", "passed": true,
       "detail": "relative energy change 3.071e-16",
       "value": 3.070903739901935e-16, "tolerance": 1e-08}
    ]
  },
  "warnings": [
    "no calibration supplied: the score is raw and model-specific; run `sheafscope calibrate` for finite-sample-valid decisions"
  ]
}
```

Timing values are machine- and load-dependent and are shown only to document the
fields. The full capture can be produced with:

```bash
sheafscope detect --backend synthetic --prompt "What is the capital of France?" \
  --response "The capital of France is Paris." --json
```

## 3. Calibration artefacts

A calibration artefact is plain JSON, schema version `"1.0"`:

| key | type | meaning |
| --- | --- | --- |
| `schema_version` | `str` | `"1.0"`; a different major version is rejected on load |
| `method` | `str` | `"conformal"` or `"isotonic"` |
| `reference_scores` | `list[float]` | sorted raw scores of the reference traces |
| `knots_x`, `knots_y` | `list[float]` | isotonic knots (empty for conformal) |
| `metadata` | `dict` | `created_at`, `n_reference`, `model`, `backend`, `layers`, `mode`, `corpus` (paths are recorded verbatim), isotonic adds `positive_rate` |

Real artefact (produced by `examples/calibrate_then_detect.py` with the
synthetic backend; `reference_scores` shortened from 24 to 4 values, and the
`corpus` path's absolute repository prefix abbreviated, for display):

```json
{
  "schema_version": "1.0",
  "method": "conformal",
  "reference_scores": [0.17759501454808724, 0.18234605971014833,
                       0.18268358162587944, 0.33582442192988216],
  "knots_x": [],
  "knots_y": [],
  "metadata": {
    "backend": "synthetic",
    "corpus": "sheafscope/data/seed_corpus.json",
    "created_at": "2026-12-11T15:49:37Z",
    "mode": "fast",
    "model": "synthetic:blake2b",
    "n_reference": 24
  }
}
```

### How p-values work

Given `n` reference raw scores `s_1…s_n` from known-coherent traces and a new
raw score `s`:

```
p = (1 + #{i : s_i ≥ s}) / (n + 1)
score = 1 - p
```

The p-value is the conservative rank of `s` in the reference population. Under
exchangeability of calibration and test traces, `P(p ≤ α) ≤ α` for any `n` and
without distributional assumptions (split conformal). Therefore `p ≤ 0.05`
rejects coherence at a false-positive rate of at most 5 %. The decision levels
are `p > 0.20` → `coherent`, `0.05 < p ≤ 0.20` → `watch`, `p ≤ 0.05` →
`incoherent`. With no calibrator, `p_value` is `null` and fixed bands on the raw
score are used (`0.20` watch / `0.32` incoherent, `DEFAULT_BANDS` in
`analysis/score.py`), which carry **no** frequency
guarantee.

`threshold_for(alpha)` inverts the same relation in raw-score space: the largest
reference score with at most `alpha` mass above it. `evaluate_calibration` and
`auroc` / `tpr_at_fpr` measure a calibrator on a labelled set.

## 4. Sheaf and geometry API

### `CellularSheaf`

```python
CellularSheaf(graph: SheafGraph, node_dims: Sequence[int],
              restrictions: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
              *, edge_dims=None, weights=None, name="sheaf", restriction_fn=None)
```

| parameter | type | meaning |
| --- | --- | --- |
| `graph` | `SheafGraph` | base space: nodes and edges |
| `node_dims` | `Sequence[int]` | stalk dimension per node (all ≥ 1) |
| `restrictions` | `Sequence[(A_u, A_v)] \| None` | one pair per edge; `A_u` has shape `(edge_dim, node_dim(u))` |
| `edge_dims` | `Sequence[int] \| None` | optional declaration checked against the maps |
| `weights` | `Sequence[float] \| None` | non-negative edge weights (`W`) |
| `name` | `str` | identifier used by the axiom checker and reports |
| `restriction_fn` | `Callable[[int], (A_u, A_v)] \| None` | alternative to `restrictions` |

Class methods:

```python
CellularSheaf.identity(graph, dims, *, weights=None, names=None, name="identity")
CellularSheaf.from_sections_alignment(graph, anchor_u, anchor_v, dims, *,
                                      labels=None, name="alignment", **kwargs)
```

`identity` is the constant sheaf (identity restriction maps on shared
coordinates); `from_sections_alignment` fits orthogonal Procrustes transports
from anchor vectors per edge.

Methods and properties:

| member | returns | meaning |
| --- | --- | --- |
| `.graph`, `.node_dims`, `.edge_dims`, `.weights` | — | structure |
| `.c0_dim`, `.c1_dim` | `int` | `dim C^0`, `dim C^1` |
| `.coboundary()` | `BlockSparse` | `δ^0` as block-sparse matrix |
| `.laplacian_matvec(x, *, weighted=True)` | `ndarray` | `L x` without materialising `L` |
| `.laplacian_dense(*, weighted=True)` | `ndarray` | dense `L` (small graphs) |
| `.pack(sections)` / `.unpack(x)` | `ndarray` / `list[ndarray]` | stack/unstack stalk values |
| `.residues(x)` | `ndarray` | `δ^0 x` |
| `.energy(x, *, normalize=True)` | `EnergyBreakdown` | gluing energy with per-edge/per-node attribution |
| `.restriction(i)` | `(A_u, A_v)` | edge `i` restriction maps |
| `.transport(src, dst, value)` | `ndarray` | transport along a BFS path (`KeyError` if disconnected) |
| `.to_dict()` | `dict` | structure summary |

`EnergyBreakdown`: `total`, `per_edge`, `per_edge_normalized`, `per_node`,
`n_nodes`, `n_edges`, property `edge_share`, `top_edges(k)`, `to_dict()`.

Module helpers: `build_sheaf(graph, node_vectors, *, restriction="identity",
weights=None, name="sheaf")` with `restriction ∈ {"identity", "procrustes"}`;
`connected_components(graph) -> list[list[int]]`; `betti_1(graph) -> int`.

```python
import numpy as np
from sheafscope.core.types import Edge, SheafGraph
from sheafscope.sheaf import CellularSheaf, compute_spectrum, check_axioms

graph = SheafGraph(n_nodes=3, edges=[Edge(0, 1), Edge(1, 2), Edge(0, 2)])
sheaf = CellularSheaf.identity(graph, 4)
x = sheaf.pack([np.array([1.0, 0, 0, 0]),
                np.array([1.0, 0, 0, 0]),
                np.array([0.0, 1, 0, 0])])
spectrum = compute_spectrum(sheaf, x)
print(spectrum.h1_fraction, spectrum.h0_dim, spectrum.h1_dim)
print(check_axioms(sheaf, x, spectrum=spectrum).passed)
```

### `SheafSpectrum` and `compute_spectrum`

```python
compute_spectrum(sheaf: CellularSheaf, sections: np.ndarray, *,
                 tol_scale: float = 1e-8, max_modes: int | None = None,
                 method: str = "auto") -> SheafSpectrum
```

| parameter | default | meaning |
| --- | --- | --- |
| `tol_scale` | `1e-8` | relative tolerance for a zero eigenvalue (`tol_scale · λ_max`) |
| `max_modes` | `None` | retained smallest eigenpairs; default `min(n, 64)` |
| `method` | `"auto"` | `auto` = dense for `dim C^0 ≤ 512`, else Krylov/Lanczos; `dense` forces dense; anything else uses Krylov |

`SheafSpectrum` fields: `c0_dim`, `c1_dim`, `h0_dim`, `h1_dim`, `betti_1`,
`n_components`, `lambda_max`, `spectral_gap`, `smallest_eigenvalues`,
`n_zero_modes`, `residual_energy`, `section_norm_sq`, `residual_ratio`,
`h0_fraction`, `h1_fraction`, `spectral_entropy`, `harmonic_section`,
`node_obstruction`, `edge_energy_share`, `method`, `tolerance`, `extra`;
property `coherence = 1 - h1_fraction`; `to_dict()`.

### Axioms, localisation, bisection

```python
check_axioms(sheaf, sections, *, spectrum=None, seed=0,
             time_budget_ms=None, elapsed_ms=None) -> AxiomReport
localize(sheaf, sections, spectrum, *, spans=None, labels=None,
         quantile=0.75, max_clusters=4, compute_partition=True) -> LocalizationResult
spectral_bisection(sheaf, *, seed=0) -> tuple[np.ndarray, float]
node_ranking(sheaf, sections, spectrum, *, spans=None, labels=None,
             top_k=5) -> list[dict]
edge_table(sheaf, sections, *, labels=None, top_k=10) -> list[dict]
```

`AxiomReport`: `checks` (list of `AxiomCheck` with `id`, `name`, `statement`,
`status`, `passed`, `detail`, `value`, `tolerance`), `sheaf_name`, `n_nodes`,
`n_edges`; properties `passed`, `n_failed`, `n_info`; `summary()`, `to_dict()`,
`by_id(id)`. A1–A5 are hard checks, A6 (support concentration) and A7
(operability) are informational (`passed=None`).

`LocalizationResult`: `edge_energy`, `edge_share`, `edge_rank`,
`node_obstruction`, `node_share`, `clusters`, `partition`, `cut_ratio`,
`support_size`, `to_dict()`. Clusters are `FailureCluster` objects with
`nodes`, `edges`, `energy`, `share`, `spans`, `labels`, `severity`, `detail`.

`spectral_bisection` returns `(+1/-1)` node assignment and the fraction of edge
weight crossing the cut.

### `SparseDistribution` (Fisher–Rao geometry)

```python
SparseDistribution(ids: np.ndarray, probs: np.ndarray, tail_mass: float = 0.0)
SparseDistribution.from_dense(dense, top_k=None) -> SparseDistribution
SparseDistribution.from_logits(logits, top_k=None) -> SparseDistribution
```

The constructor renormalises over its own support, merges duplicate ids and
rejects empty/non-finite/negative/zero-mass input (`NumericalError` for the
numeric cases). `probs` need not sum to one.

| method | returns | meaning |
| --- | --- | --- |
| `.support_size` | `int` | number of ids |
| `.entropy()` | `float` | Shannon entropy (nats) |
| `.top(k)` | `SparseDistribution` | truncate to the `k` largest masses |
| `.to_dense(vocab_size=None)` | `ndarray` | dense probability vector |
| `.merged(other)` | `(support, p, q)` | renormalised on the union support |
| `.hellinger(other)` | `(2√p, 2√q)` | Hellinger coordinates |
| `.fr_distance(other)` | `float` | exact Fisher–Rao geodesic `2·arccos(BC)` |
| `.chordal_distance_sq(other)` | `float` | `8(1−BC)` — the sheaf energy |
| `.kl(other)`, `.js(other)`, `.total_variation(other)` | `float` | divergences |
| `.to_dict()` | `dict` | ids, probs, tail_mass, entropy |

Module functions in `sheafscope.geometry.fisher`:

| function | formula / meaning |
| --- | --- |
| `bhattacharyya_coefficient(p, q)` | `Σ √(p_i q_i)` (shared support required) |
| `fisher_rao_distance(p, q)` | `2·arccos(BC)` |
| `fisher_rao_distance_sq(p, q)` | squared distance |
| `chordal_energy(p, q)` | `8(1−BC)`, the linear-sheaf energy |
| `hellinger_embedding(p)` | `2√p` |
| `kl_divergence`, `symmetric_kl`, `jensen_shannon`, `bregman_divergence` | divergences (`bregman_divergence` is KL, whose Hessian is Fisher information) |
| `fisher_information_categorical(p)` | `diag(1/p_i)` |
| `fisher_information_gaussian(mu, sigma)` | `diag(1/σ², 2/σ²)` |
| `fisher_rao_gaussian(mu1, s1, mu2, s2)` | closed-form Gaussian distance |
| `fisher_rao_matrix(distributions)` | pairwise distance matrix |
| `embed_distributions(distributions, dim)` | Hellinger embedding of sparse distributions on their union support, random projection when larger than `dim` |

### Core data types

| type | fields |
| --- | --- |
| `Span(start, end, text="", unit="char")` | `length`, `overlaps(other)`, `intersection(other)`, `to_dict()` |
| `Edge(u, v, kind="generic", weight=1.0, meta={})` | `key`; rejects self-loops and negative weights |
| `Section(node, value)` | one stalk value; `value` must be 1-D |
| `SheafGraph(n_nodes, edges, node_spans=(), node_labels=(), node_kinds=(), name="graph", meta={})` | `n_edges`, `neighbours()`, `to_dict()`; validates edge endpoints and provenance lengths |
| `Generation(text, token_ids=[], finish_reason="stop", prompt_tokens=0, meta={})` | one completion |
| `HiddenStateBatch(text, tokens, offsets, layers, model="")` | `(T,2)` char offsets; `n_tokens`, `hidden_dim`, `layer_ids()`, `index_span(span)`, `pool(layer, span=None, mode="mean")` |
| `Trace(prompt, response, context=None, system=None, meta={})` | `response_span` |

### Graphs and text utilities (summary)

`sheafscope.graphs`: `build_views(backend, question, *, context=None,
response=None, config=None) -> ViewSet`; `ViewConfig(paraphrase_k=4,
sample_k=4, include_stepwise=False, temperature=0.7,
paraphrase_temperature=0.9, max_new_tokens=96, max_nodes=16, seed=0,
system=None)`; `extract_claims(text, *, sample=0, start_id=0) -> list[Claim]`;
`build_claim_graph(per_sample_claims, embeddings, *, similarity_threshold=0.62,
max_pair_span=2) -> ClaimGraph`.

`sheafscope.graphs.text`: `split_sentences`, `claim_spans(text, *,
max_claims=32)`, `token_estimate`, `detect_polarity`, `extract_entities`,
`extract_numbers`, `normalize_whitespace`, `find_subspan`, `sentence_of` — all
stdlib-only, returning character-offset `Span`s.

## 5. Backends

### The `Backend` protocol

| method | signature | capability |
| --- | --- | --- |
| `generate` | `(prompt, *, max_new_tokens=256, temperature=0.0, n=1, stop=None, seed=None, system=None) -> list[Generation]` | required |
| `hidden_states` | `(text, *, layers=None, system=None) -> HiddenStateBatch` | `hidden_states` |
| `next_token_distribution` | `(prompt, *, top_k=64, system=None) -> SparseDistribution` | `distribution` |
| `embed` | `(texts: Sequence[str]) -> np.ndarray` | `embed` |
| `tokenize` | `(text, *, with_offsets=False)` → ids or `(ids, offsets)` | `tokenize` |
| `count_tokens` | `(text) -> int` | uses `tokenize`, else `len//4` |
| `default_layers` | `() -> list[int]` | 55/70/85 % of depth |
| `close` | `() -> None` | release resources |

`BackendInfo(name, model, device="cpu", dtype="float32", hidden_dim=None,
n_layers=None, vocab_size=None, max_context=None,
capabilities=frozenset({"generate"}), extra={})` with `supports(cap)`,
`require(cap)` (raises `CapabilityError`), `to_dict()`.

### Capability matrix

| capability | `hf` | `openai` (OpenAI-compatible) | `synthetic` |
| --- | :---: | :---: | :---: |
| `generate` | ✓ | ✓ | ✓ |
| `hidden_states` | ✓ | ✗ | ✓ |
| `distribution` | ✓ (forward pass) | ✓ via `logprobs` (needs `use_logprobs=True`) | ✓ |
| `embed` | ✓ | ✓ (`POST /embeddings`) | ✓ |
| `tokenize` | ✓ | ✗ | ✓ |

### Degradation rules

- `BackendInfo.require(cap)` raises `CapabilityError` (a `BackendError`
  subclass) when a method is called without the capability.
- `CoherenceAnalyzer` checks capabilities once at construction: neither
  `hidden_states` nor `distribution` → `ConfigurationError`; only
  `distribution` → the statistical layer runs, linear/claim are skipped; only
  `hidden_states` → statistical is skipped. Skipped layers are absent from
  `report.layers`, renormalised out of the weighted mean, and named in
  `report.warnings`.
- `openai` without `logprobs` → `next_token_distribution` raises
  `CapabilityError`; construct with `use_logprobs=False` to avoid the failing
  call entirely.
- `Repair` additionally requires `generate` (`CapabilityError` otherwise).

### Constructors

**`HFBackend`** (local `transformers` causal LM; requires `.[hf]`)

```python
HFBackend(model="Qwen/Qwen2.5-0.5B-Instruct", *, device="auto", dtype="auto",
          layers=None, revision=None, trust_remote_code=False,
          local_files_only=False, load_in_4bit=False, max_context=None,
          use_chat_template=True, seed=0, attn_implementation=None, hf_home=None)
```

| parameter | default | meaning |
| --- | --- | --- |
| `model` | `Qwen2.5-0.5B-Instruct` | Hub id or local directory |
| `device` | `"auto"` | `auto` = cuda > mps > cpu, or explicit torch device |
| `dtype` | `"auto"` | fp16 on cuda/mps, fp32 on cpu; aliases `fp16/half/bf16/...` |
| `layers` | `None` | default probed layers (0 = embeddings); `None` = 55/70/85 % |
| `revision` | `None` | Hub revision/branch/commit |
| `trust_remote_code` | `False` | forwarded to `from_pretrained` |
| `local_files_only` | `False` | never hit the network |
| `load_in_4bit` | `False` | bitsandbytes NF4; CUDA only |
| `max_context` | `None` | override the model config context length |
| `use_chat_template` | `True` | chat-template generation/distributions; hidden states always raw text |
| `seed` | `0` | default sampling seed |
| `attn_implementation` | `None` | e.g. `"eager"`, `"sdpa"`, `"flash_attention_2"` |
| `hf_home` | `None` | sets `HF_HOME` before importing transformers |

Layer indexing: `hidden_states` tuple index `0` = embeddings, `i` = output of
block `i` for `i=1..n_layers`. Hidden states are token-aligned with character
offsets and require a fast tokenizer. `hidden_states` ignores `system` (to keep
offsets aligned); `generate`/`next_token_distribution` honour it.

**`OpenAICompatBackend`** (uses only the standard library for transport — no
extra dependency; the `server` extra is only needed for the HTTP guard server)

```python
OpenAICompatBackend(*, base_url="http://localhost:11434/v1", model="qwen2.5",
                    api_key=None, timeout=60.0, max_retries=3,
                    use_logprobs=True, seed=0, extra_headers=None)
```

| parameter | default | meaning |
| --- | --- | --- |
| `base_url` | `http://localhost:11434/v1` | API root; must start with `http://`/`https://` |
| `model` | `"qwen2.5"` | server-side model name |
| `api_key` | `None` | `Authorization: Bearer <key>` |
| `timeout` | `60.0` | per-request socket timeout (seconds) |
| `max_retries` | `3` | retries on 429/5xx/timeout; backoff 0.5s, 1s, 2s, 4s (cap 8s) |
| `use_logprobs` | `True` | allow `next_token_distribution` |
| `seed` | `0` | recorded in generation metadata |
| `extra_headers` | `None` | extra HTTP headers |

Distributions come from `chat/completions` `logprobs`/`top_logprobs`; token ids
are stable SHA-1 surrogate ids of token strings, so distributions are comparable
across calls.

**`SyntheticBackend`** (deterministic CI/dry-run double; **not** a semantic
model)

```python
SyntheticBackend(*, dim=64, seed=0, vocab_size=512, n_layers=8,
                 hidden_dim=128, max_new_tokens=64)
```

### Factory and registry

```python
load_backend(name: str = "auto", **kwargs) -> Backend
available_backends() -> list[str]
register_backend(name: str, target: str) -> None      # "package.module:Class"
backend_from_spec(spec: Mapping[str, Any]) -> Backend
```

Registered names: `hf`, `transformers` (alias), `openai`, `openai-compat`
(alias), `synthetic`, `mock` (alias). `name="auto"` chooses `hf` when torch and
transformers are importable and falls back to `synthetic` otherwise. Unknown
names raise `ValueError`; backend constructor errors propagate unchanged.

```python
from sheafscope import load_backend
local = load_backend("hf", model="Qwen/Qwen2.5-1.5B-Instruct", device="auto")
remote = load_backend("openai", base_url="http://localhost:11434/v1", model="qwen2.5")
fake = load_backend("synthetic")
```

## 6. Runtime configuration

`RuntimeConfig` is the single object shared by the CLI, server and deploys.

| field | type | default | environment variable |
| --- | --- | --- | --- |
| `backend` | `dict` | `{"name": "hf", "model": "Qwen/Qwen2.5-1.5B-Instruct", "device": "auto"}` | `SHEAFSCOPE_BACKEND`, `SHEAFSCOPE_MODEL`, `SHEAFSCOPE_DEVICE` (merged) |
| `analysis` | `dict` | `{}` | `SHEAFSCOPE_MODE` (shorthand), also JSON in a config file |
| `calibration_path` | `str \| None` | `None` | `SHEAFSCOPE_CALIBRATION` |
| `host` | `str` | `"127.0.0.1"` | `SHEAFSCOPE_HOST` |
| `port` | `int` | `8099` | `SHEAFSCOPE_PORT` |
| `log_level` | `str` | `"INFO"` | `SHEAFSCOPE_LOG_LEVEL` |
| `log_json` | `bool` | `False` | `SHEAFSCOPE_LOG_JSON` |
| `guard_mode` | `str` | `"monitor"` | `SHEAFSCOPE_GUARD_MODE` |
| `upstream` | `dict \| None` | `None` | `SHEAFSCOPE_UPSTREAM_URL`, `..._API_KEY`, `..._MODEL`, `..._TIMEOUT_S` |
| `request_timeout_s` | `float` | `120.0` | `SHEAFSCOPE_REQUEST_TIMEOUT_S` |
| `max_concurrency` | `int` | `4` | `SHEAFSCOPE_MAX_CONCURRENCY` |
| `metrics_enabled` | `bool` | `True` | `SHEAFSCOPE_METRICS_ENABLED` |
| `analyzer_warmup` | `bool` | `True` | `SHEAFSCOPE_ANALYZER_WARMUP` |

Precedence (lowest → highest): dataclass defaults, JSON file named by
`SHEAFSCOPE_CONFIG`/`--config`, environment variables, CLI flags.
`RuntimeConfig.from_file`, `.from_env`, `.override_backend`,
`.set_calibration`, `.analysis_config()` (loads the calibrator and validates
analysis keys), `.build_backend()`, `.analyzer()`, `.validate()`, `.to_dict()`.
`validate()` enforces: backend spec with a name; `guard_mode ∈ GUARD_MODES`;
port 1–65535; `max_concurrency ≥ 1`; `request_timeout_s > 0`; known log level;
upstream has `base_url`; no unknown analysis keys.

## 7. CLI

Entry points: the `sheafscope` console script, or `python -m sheafscope`.
Exit codes: `0` success, `1` runtime failure (`SheafScopeError`, OSError,
ValueError, RuntimeError; also `doctor` reporting `ok=false`), `2` usage/input
error, `130` interrupt (Ctrl-C).

Global flags, valid before or after the subcommand:

| flag | meaning |
| --- | --- |
| `--log-level LEVEL` | DEBUG/INFO/WARNING/ERROR (default INFO) |
| `--json` | machine-readable output |
| `--config PATH` | JSON `RuntimeConfig` file |
| `--backend NAME`, `--model ID`, `--device DEV` | backend selection |
| `--mode {fast,standard,deep}` | analysis preset |
| `--calibration PATH` | calibration artefact |
| `--max-views N` | view budget |

### Verbatim `--help` output

Root command:

```text
usage: sheafscope [-h] [--version] [--log-level LEVEL] [--json]
                  [--config PATH]
                  COMMAND ...

SheafScope — sheaf-theoretic semantic-coherence detection, localisation and repair for local LLMs.

positional arguments:
  COMMAND
    doctor           check the installation end to end
    detect           score a prompt/response pair or a JSONL file
    calibrate        fit a conformal calibration artefact
    repair           rewrite an incoherent response
    serve            run the OpenAI-compatible HTTP guard server
    axioms           print operator/axiom conformance for one analysis
    bench            evaluate detection on a labelled JSONL set
    version          print version information

options:
  -h, --help         show this help message and exit
  --version          show program's version number and exit
  --log-level LEVEL  logging verbosity (DEBUG, INFO, WARNING, ERROR; default:
                     INFO)
  --json             machine-readable JSON output
  --config PATH      JSON RuntimeConfig file (loaded before SHEAFSCOPE_* env
                     overrides)

examples:
  sheafscope doctor --demo
  sheafscope detect --prompt 'What is 2+2?' --response '4'
  sheafscope calibrate --builtin --out calibration.json
  sheafscope serve --host 0.0.0.0 --port 8099
```

`doctor`:

```text
usage: sheafscope doctor [-h] [--log-level LEVEL] [--json] [--config PATH]
                         [--backend NAME] [--model ID] [--device DEV]
                         [--demo | --no-demo]

options:
  -h, --help         show this help message and exit
  --log-level LEVEL  logging verbosity (DEBUG, INFO, WARNING, ERROR; default:
                     INFO)
  --json             machine-readable JSON output
  --config PATH      JSON RuntimeConfig file (loaded before SHEAFSCOPE_* env
                     overrides)
  --backend NAME     backend: hf | openai | synthetic (default: hf)
  --model ID         model id/name for the backend
  --device DEV       device for the backend (auto, cpu, cuda, cuda:0, mps)
  --demo, --no-demo  run a tiny end-to-end analysis (default: on)
```

`detect`:

```text
usage: sheafscope detect [-h] [--log-level LEVEL] [--json] [--config PATH]
                         [--backend NAME] [--model ID] [--device DEV]
                         [--mode {fast,standard,deep}] [--calibration PATH]
                         [--max-views N] [--prompt TEXT] [--response TEXT]
                         [--context TEXT] [--input PATH] [--no-axioms]
                         [--quiet]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --prompt TEXT         the question/prompt
  --response TEXT       the model response to audit
  --context TEXT        optional reference context (RAG passage)
  --input PATH          JSONL file of {prompt, response, context?} objects
  --no-axioms           skip the axiom conformance checks (faster)
  --quiet               one-line summary instead of the full explanation
```

`calibrate`:

```text
usage: sheafscope calibrate [-h] [--log-level LEVEL] [--json] [--config PATH]
                            [--backend NAME] [--model ID] [--device DEV]
                            [--mode {fast,standard,deep}] [--calibration PATH]
                            [--max-views N] [--corpus PATH | --builtin]
                            [--out PATH] [--alpha A]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --corpus PATH         JSON/JSONL corpus of coherent {question, answer,
                        context?} traces
  --builtin             use the bundled seed corpus (default)
  --out PATH            calibration artefact path (default: calibration.json)
  --alpha A             target false-positive rate for the printed threshold
                        (default: 0.05)
```

`repair`:

```text
usage: sheafscope repair [-h] [--log-level LEVEL] [--json] [--config PATH]
                         [--backend NAME] [--model ID] [--device DEV]
                         [--mode {fast,standard,deep}] [--calibration PATH]
                         [--max-views N] --prompt TEXT --response TEXT
                         [--context TEXT] [--rounds N] [--candidates N]
                         [--strategy {targeted,regenerate,best_of}]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --prompt TEXT         the question/prompt
  --response TEXT       the response to repair
  --context TEXT        optional reference context
  --rounds N            repair rounds (default: 2)
  --candidates N        candidates sampled per round (default: 3)
  --strategy {targeted,regenerate,best_of}
                        repair strategy (default: targeted)
```

`serve`:

```text
usage: sheafscope serve [-h] [--log-level LEVEL] [--json] [--config PATH]
                        [--backend NAME] [--model ID] [--device DEV]
                        [--mode {fast,standard,deep}] [--calibration PATH]
                        [--max-views N] [--host ADDR] [--port PORT]
                        [--guard-mode {off,monitor,repair,block}]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --host ADDR           bind address (default: 127.0.0.1)
  --port PORT           bind port (default: 8099)
  --guard-mode {off,monitor,repair,block}
                        guard behaviour (default: monitor)
```

`axioms`:

```text
usage: sheafscope axioms [-h] [--log-level LEVEL] [--json] [--config PATH]
                         [--backend NAME] [--model ID] [--device DEV]
                         [--mode {fast,standard,deep}] [--calibration PATH]
                         [--max-views N] [--prompt TEXT] [--response TEXT]
                         [--context TEXT]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --prompt TEXT         prompt to analyse (default: 'What is 2 + 2?')
  --response TEXT       response to analyse (default: '4')
  --context TEXT        optional reference context
```

`bench`:

```text
usage: sheafscope bench [-h] [--log-level LEVEL] [--json] [--config PATH]
                        [--backend NAME] [--model ID] [--device DEV]
                        [--mode {fast,standard,deep}] [--calibration PATH]
                        [--max-views N] [--dataset PATH] [--out PATH]
                        [--limit N]

options:
  -h, --help            show this help message and exit
  --log-level LEVEL     logging verbosity (DEBUG, INFO, WARNING, ERROR;
                        default: INFO)
  --json                machine-readable JSON output
  --config PATH         JSON RuntimeConfig file (loaded before SHEAFSCOPE_*
                        env overrides)
  --backend NAME        backend: hf | openai | synthetic (default: hf)
  --model ID            model id/name for the backend
  --device DEV          device for the backend (auto, cpu, cuda, cuda:0, mps)
  --mode {fast,standard,deep}
                        analysis preset (default: standard)
  --calibration PATH    conformal/isotonic calibration artefact to apply
  --max-views N         maximum number of views in the sheaf (>= 2)
  --dataset PATH        labelled JSONL dataset (default:
                        benchmarks/seed_eval.jsonl)
  --out PATH            results JSON path (default: benchmarks/results.json)
  --limit N             only evaluate the first N items
```

`version`:

```text
usage: sheafscope version [-h]

options:
  -h, --help  show this help message and exit
```

### Command behaviour

| command | input | output / side effects |
| --- | --- | --- |
| `doctor` | config/backend flags, `--demo/--no-demo` | human report by default, full nested JSON with `--json`; exit 1 when `ok=false` |
| `detect` | `--prompt`+`--response`(+`--context`) or `--input` JSONL | `explain()` text (or a table for multiple traces), one-line with `--quiet`, one report per line with `--json`; always exit 0 on a successful analysis (use the level, or `examples/detect_batch.py`, for CI gating) |
| `calibrate` | `--builtin` (default) or `--corpus` JSON/JSONL, `--out`, `--alpha` | writes the artefact and prints fingerprint, quantiles and raw threshold; JSON payload with `--json` |
| `repair` | required `--prompt`, `--response`; `--rounds`, `--candidates`, `--strategy` | `RepairResult` text or `--json` |
| `serve` | `--host`, `--port`, `--guard-mode` | runs uvicorn until interrupted |
| `axioms` | defaults prompt `"What is 2 + 2?"`, response `"4"` | per-axiom PASS/INFO/FAIL table and per-layer conformance; JSON with `--json` |
| `bench` | `--dataset` labelled JSONL (fields `prompt`, `response`, `context?`, `label ∈ {0,1}`), `--limit`, `--out` | AUROC, TPR@FPR 5 %/10 %, mean latency; writes `{"summary", "items"}` results JSON |
| `version` | — | version and installed optional packages |

Note: `axioms` currently always exits `0`; axiom failures are visible in the
output (`status: FAIL`, `passed: false`) but are not reflected in the exit code.
`detect` likewise exits `0` for an `incoherent` verdict — it is a reporting
command, not a gate.

## 8. HTTP API

Start the server with:

```bash
sheafscope serve --host 127.0.0.1 --port 8099 --guard-mode monitor
# equivalently
python -m sheafscope serve ...
```

The server is FastAPI/uvicorn (requires the `server` extra) and exposes
interactive OpenAPI docs at `/docs`. **There is no authentication, rate
limiting or TLS**; bind to localhost or front it with a gateway (see
[`DEPLOYMENT.md`](DEPLOYMENT.md#security)).

### Endpoints

| method | path | purpose |
| --- | --- | --- |
| `GET` | `/` | service name, version, guard mode, endpoint list |
| `GET` | `/healthz` | liveness: status, model, backend, uptime, guard mode |
| `GET` | `/readyz` | readiness: 200 when the analyzer is built, 503 while starting |
| `GET` | `/metrics` | Prometheus text exposition |
| `GET` | `/v1/models` | OpenAI-compatible model list |
| `POST` | `/v1/coherence` | full coherence report for a prompt/response |
| `POST` | `/v1/repair` | bounded coherence-guided repair |
| `POST` | `/v1/chat/completions` | OpenAI-compatible completion with guard semantics |

### `GET /`

```json
{"name": "sheafscope", "version": "1.0.0",
 "description": "sheaf-theoretic semantic coherence guard",
 "guard_mode": "monitor", "docs": "/docs",
 "endpoints": ["/healthz", "/readyz", "/metrics", "/v1/coherence",
               "/v1/repair", "/v1/chat/completions", "/v1/models"]}
```

### `GET /healthz`

```json
{"status": "ok", "model": "synthetic:blake2b", "backend": "synthetic",
 "uptime_s": 1.34, "guard_mode": "monitor"}
```

### `GET /readyz`

`200` once the analyzer exists:

```json
{"status": "ready", "analyzer": true}
```

`503` while it is being built (or after a failed build):

```json
{"status": "starting", "detail": "OSError: model weights not found"}
```

### `GET /metrics`

`text/plain; version=0.0.4`. Metric names:
`sheafscope_requests_total{mode,endpoint}`,
`sheafscope_incoherent_total`, `sheafscope_repairs_total`,
`sheafscope_request_duration_seconds_sum` / `_count`,
`sheafscope_last_score`, `sheafscope_score_histogram_bucket{le=...}` / `_sum` /
`_count`. When metrics are disabled the body is
`# sheafscope metrics disabled (metrics_enabled=false)`.

### `GET /v1/models`

```json
{"object": "list",
 "data": [{"id": "synthetic:blake2b", "object": "model",
           "created": 1765470000, "owned_by": "sheafscope"}]}
```

### `POST /v1/coherence`

Request (JSON object):

| field | type | required | meaning |
| --- | --- | --- | --- |
| `prompt` | `str` | yes | non-empty question/prompt |
| `response` | `str` | yes | response to audit (may be empty, but must be a string) |
| `context` | `str \| null` | no | reference passage (RAG) |

```json
{"prompt": "What is the capital of France?",
 "response": "The capital of France is Paris."}
```

`200` returns the full report document (the [§2 schema](#2-report-schema)) —
identical to `CoherenceReport.to_dict()`. Errors use the
[error model](#error-model): `400` malformed body/field type, `422` empty
`prompt`, `503` analyzer not ready, `504` request timeout, `500` unexpected.

### `POST /v1/repair`

Request:

| field | type | default | meaning |
| --- | --- | --- | --- |
| `prompt` | `str` | required | non-empty |
| `response` | `str` | required | response to repair |
| `context` | `str \| null` | `null` | optional reference passage |
| `rounds` | `int ≥ 1` | `2` | repair rounds |
| `candidates` | `int ≥ 1` | `3` | candidates sampled per round |
| `strategy` | `str` | `"targeted"` | `targeted` / `regenerate` / `best_of` |

`200` returns `RepairResult.to_dict()`:

```json
{"accepted": true, "changed": true,
 "original": "...", "repaired": "...",
 "before": {"schema_version": "1.0", "level": "incoherent", "score": 0.97},
 "after": {"schema_version": "1.0", "level": "coherent", "score": 0.12},
 "attempts": [{"round": 0, "strategy": "targeted", "text": "...",
               "score": 0.12, "level": "coherent", "accepted": true}],
 "strategy": "targeted", "reason": "improved_targeted",
 "score_delta": -0.85, "elapsed_ms": 4210.5}
```

(The `before`/`after` objects are full reports, abbreviated here.) Invalid
`rounds`/`candidates`/`strategy` → `400`; `503` when the analyzer is not ready;
`501 not_implemented` only if the repair module cannot be imported.

### `POST /v1/chat/completions`

An OpenAI-compatible chat-completions endpoint. Request fields are the standard
ones; the guard reads:

| field | type | default | meaning |
| --- | --- | --- | --- |
| `messages` | array | required | non-empty; last `user` message is the analysed prompt; all `system` messages are joined with blank lines. Earlier conversation turns are **not** concatenated into the analysed prompt (the upstream, when configured, still receives the full conversation) |
| `model` | `str` | backend model | echoed back (for local generation) |
| `max_tokens` / `max_completion_tokens` | `int` | `256` | local generation budget |
| `temperature` | `number` | `0.0` | local generation temperature |
| `n` | `int` | `1` | number of local choices |
| `stream` | `bool` | `false` | **must be false**; `true` → `400` |

Two serving paths:

1. **Local backend** (no `upstream` configured): the server generates with the
   configured backend and returns an OpenAI-shaped response whose `id` is
   `chatcmpl-sheafscope-<hex>` and whose `system_fingerprint` is
   `sheafscope-1.0.0`.
2. **Upstream proxy** (`SHEAFSCOPE_UPSTREAM_URL` set): the request body is
   forwarded unchanged to `{base_url}/chat/completions` (the URL is used as-is
   if it already ends in `/chat/completions`); the upstream status and body are
   returned except that the completion is analysed first when the guard mode is
   not `off`. Upstream HTTP failures are `502 upstream_error`.

Guard semantics (`SHEAFSCOPE_GUARD_MODE`):

| mode | behaviour on the completion | response |
| --- | --- | --- |
| `off` | no analysis, no `x_sheafscope` | completion unchanged |
| `monitor` (default) | always analyse | `200` completion + `x_sheafscope` with `action: "none"` or `"flagged"` |
| `repair` | analyse; if `incoherent`, run the bounded repair loop | `200` completion (possibly rewritten) + `x_sheafscope` with `action: "repaired"`, `"unchanged"`, or `"repair_unavailable"` |
| `block` | analyse; if `incoherent` | `422` error `type: "semantic_incoherence"`, no completion |

`x_sheafscope` block:

| key | type | meaning |
| --- | --- | --- |
| `score`, `level`, `p_value` | float/str/null | calibrated verdict |
| `failures` | array | localised failure dicts (see `Failure`) |
| `timing_ms`, `total_ms` | dict/float | analysis timing |
| `action` | `str` | `none`, `flagged`, `repaired`, `unchanged`, `repair_unavailable` |
| `accepted`, `before_score`, `after_score`, `after_level`, `repair_ms`, `reason` | — | present when a repair was attempted |

The block is attached both at the top level and at
`choices[0].message.x_sheafscope`. When the upstream returned no extractable
completion text, the guard is skipped (the response is returned unchanged).

`422` block body:

```json
{"error": {
  "type": "semantic_incoherence",
  "score": 0.97,
  "level": "incoherent",
  "p_value": 0.01,
  "failures": [{"kind": "value_conflict", "share": 1.0, "severity": "critical",
                "text": "The capital of France is Lyon."}],
  "message": "the completion was blocked: the guard judged it semantically incoherent"
}}
```

### Error model

Structured errors share one shape:

```json
{"error": {"type": "<error_type>", "message": "<human-readable>", "...": "extra fields"}}
```

| status | `type` | when |
| --- | --- | --- |
| `400` | `invalid_request_error` | body not an object, missing/wrong-typed required field, `stream: true`, bad `rounds`/`candidates`/`strategy`, upstream has no model choices |
| `422` | `validation_error` | empty `prompt`; FastAPI request-validation failures (includes `detail`) |
| `422` | `SheafScopeError` subclass name | analysis error surfaced by the analyzer |
| `422` | `semantic_incoherence` | `guard_mode=block` and the completion was flagged |
| `500` | `generation_error` | local backend returned no completions |
| `500` | `configuration_error` | upstream `base_url` empty |
| `500` | `internal_error` | unexpected exception |
| `501` | `not_implemented` | repair module unavailable |
| `502` | `upstream_error` | upstream request failed (connection, timeout, malformed payload) |
| `503` | `service_unavailable` | analyzer not built yet (includes startup `detail`) |
| `504` | `timeout` | analysis/repair exceeded `request_timeout_s` |

Concurrency is bounded by an `asyncio.Semaphore(max_concurrency)`; requests wait
rather than fail, and only time out after `request_timeout_s`.

## 9. Error types

All library errors derive from `SheafScopeError`
(`sheafscope.core.errors`), so an embedding application can catch one base type
at its boundary. The server maps `SheafScopeError` to HTTP 422.

| exception | parent | raised when |
| --- | --- | --- |
| `SheafScopeError` | `Exception` | base class |
| `ConfigurationError` | `SheafScopeError` | invalid/contradictory config, bad mode/projection/weights, bad prompt, wrong sheaf parameters, strict calibration mismatch |
| `BackendError` | `SheafScopeError` | a backend failed, is unavailable, was closed, or hit a model/load error |
| `CapabilityError` | `BackendError` | the backend lacks a capability the call needs (e.g. `hidden_states` on an HTTP backend) |
| `ModelNotAvailableError` | `BackendError` | reserved for embedders that distinguish "weights missing" from other backend failures; the current `HFBackend` reports load failures as `BackendError` |
| `SheafConstructionError` | `SheafScopeError` | malformed sheaf specification: bad dimensions, malformed restriction maps, dangling edges, unknown restriction family |
| `NumericalError` | `SheafScopeError` | non-finite or zero-mass input to a numerical routine; failed eigendecomposition |
| `CalibrationError` | `SheafScopeError` | calibration artefact missing, unreadable, wrong schema, too few traces, or not fitted |

Raises from the standard library (`ValueError`, `TypeError`, `OSError`) are used
for plain argument validation and are not wrapped, except where the atomicity of
a higher-level operation matters (e.g. `Calibration.from_dict` re-raises as
`CalibrationError`).
