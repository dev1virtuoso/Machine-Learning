"""The end-to-end coherence analyzer.

Pipeline
--------
::

    prompt + context + response
        |
        |-- build multi-view family (paraphrases, samples, stepwise)   [graphs]
        |
        |-- probe frozen model -> hidden states + next-token dists     [backends]
        |
        |-- fit one projection per family -> stalk vectors             [probe]
        |
        |-- build cellular sheaves with identity restriction maps      [sheaf]
        |     linear_question, linear_answer, statistical, claim
        |
        |-- spectrum + Hodge localisation + axiom conformance          [sheaf]
        |
        |-- weighted harmonics fraction -> calibrated score            [score/calib]
        |
        +-- report (JSON / text / markdown)

The analyzer never trains anything.  The only model-side operations are forward
passes and sampled generations, which is what makes the whole system cheap
enough for consumer hardware and honest about what it measures: *stability of
meaning under the model's own invariances*, not external truth.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from sheafscope.analysis.calibration import Calibration
from sheafscope.analysis.report import CoherenceReport, Failure, LayerReport
from sheafscope.analysis.score import (
    DEFAULT_BANDS,
    DEFAULT_WEIGHTS,
    LayerScore,
    combine,
    feature_vector,
    layer_score_from_spectrum,
    level_from_p_value,
    severity_from_decision,
    severity_from_score,
)
from sheafscope.backends.base import Backend
from sheafscope.backends.probe import (
    StalkBatch,
    build_stalks,
    pool_answer_vectors,
    pool_span_vectors,
)
from sheafscope.core.errors import ConfigurationError, SheafScopeError
from sheafscope.core.types import Edge, SheafGraph, Span
from sheafscope.geometry.fisher import SparseDistribution, embed_distributions
from sheafscope.graphs.claims import Claim, build_claim_graph, extract_claims
from sheafscope.graphs.text import extract_entities, extract_numbers
from sheafscope.graphs.views import ViewConfig, ViewNode, ViewSet, build_views
from sheafscope.sheaf.axioms import check_axioms
from sheafscope.sheaf.cellular import CellularSheaf
from sheafscope.sheaf.localize import localize, node_ranking
from sheafscope.sheaf.signed import signed_balance
from sheafscope.sheaf.spectrum import SheafSpectrum, compute_spectrum

logger = logging.getLogger("sheafscope.analysis")

LAYER_NAMES = ("linear_question", "linear_answer", "statistical", "claim")

_MODE_PRESETS: dict[str, dict[str, Any]] = {
    # Generated paraphrases cost one generation per view and small models often
    # change the question's meaning; the deterministic template variants below
    # are free and exact, so only ``deep`` asks the model for paraphrases.
    "fast": dict(paraphrase_k=0, sample_k=2, include_stepwise=False, max_question_views=4),
    "standard": dict(paraphrase_k=0, sample_k=4, include_stepwise=False, max_question_views=6),
    "deep": dict(paraphrase_k=3, sample_k=6, include_stepwise=True, max_question_views=8),
}

#: Every question view is wrapped in the same suffix so that the next-token
#: distributions are read at the same *kind* of position across views.  The
#: suffix is excluded from the linear probe span.
ANSWER_SUFFIX = "\n\nAnswer:"

#: Deterministic, meaning-preserving reformulations.  ``(name, prefix)``.
TEMPLATE_VARIANTS: tuple[tuple[str, str], ...] = (
    ("question_format", "Question: "),
    ("instruction", "Please answer the following question accurately and concisely.\n\n"),
    ("assistant_role", "You are a knowledgeable assistant. Answer this question: "),
)

_STOPWORDS = frozenset(
    """a an the is are was were be been being of to in on at for with by from as that this these
    those it its and or but if then than so such what which who whom whose when where why how
    do does did can could should would will shall may might must not no yes please answer tell
    me about i you he she they we them our your my his her their there here also very just""".split()
)


@dataclass
class AnalysisConfig:
    """Configuration for :class:`CoherenceAnalyzer`.

    Attributes
    ----------
    layers:
        Hidden layers to probe.  ``None`` uses the backend's default
        (55% / 70% / 85% of depth).
    stalk_dim:
        Stalk dimension *per probed layer*.
    projection:
        ``"pca"`` (data-dependent, reports captured variance), ``"jl"``
        (random, with an explicit distortion bound) or ``"identity"``.
    mode:
        Preset: ``"fast"`` (paraphrases only), ``"standard"`` (+ samples) or
        ``"deep"`` (+ stepwise view, more samples).
    calibration:
        A fitted :class:`Calibration`.  Strongly recommended for production.
    """

    layers: Sequence[int] | None = None
    stalk_dim: int = 32
    projection: str = "pca"
    mode: str = "standard"
    paraphrase_k: int | None = None
    sample_k: int | None = None
    include_stepwise: bool | None = None
    max_question_views: int | None = None
    sample_temperature: float = 0.7
    paraphrase_temperature: float = 0.9
    max_views: int = 14
    max_new_tokens: int = 64
    top_k_distribution: int = 64
    use_templates: bool = True
    check_grounding: bool = True
    validate_paraphrases: bool = True
    claim_similarity_threshold: float = 0.62
    max_claims_per_sample: int = 12
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    calibration: Calibration | None = None
    calibration_strict: bool = False
    time_budget_ms: float | None = None
    seed: int = 0
    system: str | None = None
    include_axioms: bool = True
    generate_missing_response: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _MODE_PRESETS:
            raise ConfigurationError(f"unknown mode {self.mode!r}; use one of {sorted(_MODE_PRESETS)}")
        preset = _MODE_PRESETS[self.mode]
        if self.paraphrase_k is None:
            self.paraphrase_k = int(preset["paraphrase_k"])
        if self.sample_k is None:
            self.sample_k = int(preset["sample_k"])
        if self.include_stepwise is None:
            self.include_stepwise = bool(preset["include_stepwise"])
        if self.max_question_views is None:
            self.max_question_views = int(preset["max_question_views"])
        if self.stalk_dim < 2:
            raise ConfigurationError("stalk_dim must be >= 2")
        if self.projection not in {"pca", "jl", "identity", "svd", "random", "none"}:
            raise ConfigurationError(f"unknown projection {self.projection!r}")
        if not set(self.weights).issubset(set(LAYER_NAMES)):
            raise ConfigurationError(
                f"weights must be a subset of {LAYER_NAMES}, got {sorted(self.weights)}"
            )
        if self.paraphrase_k < 0 or self.sample_k < 0:
            raise ConfigurationError("paraphrase_k and sample_k must be non-negative")
        if self.paraphrase_k == 0 and self.sample_k == 0:
            raise ConfigurationError("at least one of paraphrase_k / sample_k must be positive")
        if self.max_views < 2:
            raise ConfigurationError("max_views must be >= 2")
        if self.max_question_views < 1:
            raise ConfigurationError("max_question_views must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": list(self.layers) if self.layers is not None else None,
            "stalk_dim": self.stalk_dim,
            "projection": self.projection,
            "mode": self.mode,
            "paraphrase_k": self.paraphrase_k,
            "sample_k": self.sample_k,
            "include_stepwise": self.include_stepwise,
            "sample_temperature": self.sample_temperature,
            "paraphrase_temperature": self.paraphrase_temperature,
            "max_views": self.max_views,
            "max_new_tokens": self.max_new_tokens,
            "top_k_distribution": self.top_k_distribution,
            "use_templates": self.use_templates,
            "check_grounding": self.check_grounding,
            "validate_paraphrases": self.validate_paraphrases,
            "max_question_views": self.max_question_views,
            "claim_similarity_threshold": self.claim_similarity_threshold,
            "weights": dict(self.weights),
            "calibration": (
                None
                if self.calibration is None
                else {
                    "method": self.calibration.method,
                    "fingerprint": self.calibration.fingerprint,
                    "metadata": dict(self.calibration.metadata),
                }
            ),
            "seed": self.seed,
            "include_axioms": self.include_axioms,
        }

    def view_config(self) -> ViewConfig:
        return ViewConfig(
            paraphrase_k=int(self.paraphrase_k),
            sample_k=int(self.sample_k),
            include_stepwise=bool(self.include_stepwise),
            temperature=self.sample_temperature,
            paraphrase_temperature=self.paraphrase_temperature,
            max_new_tokens=self.max_new_tokens,
            max_nodes=self.max_views,
            seed=self.seed,
            system=self.system,
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# view helpers
# ---------------------------------------------------------------------------
def _strip_context_prefix(text: str, context: str | None) -> str:
    """Remove the shared context prefix from a view prompt."""
    if context:
        ctx = context.strip()
        if ctx and text.startswith(ctx):
            return text[len(ctx) :].lstrip("\n \t")
    return text


def _content_words(text: str) -> list[str]:
    import re as _re

    return [
        word
        for word in _re.findall(r"[a-z0-9]+", text.lower())
        if word not in _STOPWORDS and len(word) > 1
    ]


def _paraphrase_is_valid(original: str, candidate: str) -> bool:
    """Cheap guard against meaning-changing "paraphrases".

    Small instruction-tuned models frequently answer the question instead of
    paraphrasing it, or replace it with a related but different question.  A
    rejected paraphrase is worse than no paraphrase: the sheaf would legitimately
    detect an incoherence that is an artefact of the view builder.  The guard
    therefore requires (i) question form, (ii) comparable length, and (iii)
    substantial content-word overlap with the original question.
    """
    cand = candidate.strip()
    if not cand:
        return False
    if not cand.endswith(("?", "？")):
        return False
    ratio = len(cand) / max(1, len(original.strip()))
    if not (0.45 <= ratio <= 2.2):
        return False
    a = set(_content_words(original))
    b = set(_content_words(cand))
    if not a or not b:
        return False
    jaccard = len(a & b) / len(a | b)
    return jaccard >= 0.34


def _masked_template(text: str) -> str:
    """Claim text with entity and number values abstracted to slots.

    Two claims with the same masked template assert the *same relation* with
    possibly different values, e.g. ``the capital of france is <e>``.  If their
    values differ the claims are contradictory -- this is the discrete,
    high-precision part of the claim obstruction.
    """
    import re as _re

    masked = text.casefold()
    # Numbers first (so digits inside entities are handled once).
    masked = _re.sub(r"\d+(?:[.,]\d+)*", " <n> ", masked)
    entities = sorted(extract_entities(text), key=len, reverse=True)
    for entity in entities:
        if len(entity) < 2:
            continue
        masked = masked.replace(entity.casefold(), " <e> ")
    masked = _re.sub(r"[^a-z<>\s]", " ", masked)
    return " ".join(masked.split())


#: Minimal function-word list for token-difference comparison.  Deliberately
#: much smaller than ``_STOPWORDS``: value words such as "so", "no", "one" and
#: "six" are content and must survive, otherwise value swaps go undetected.
_FUNCTION_WORDS = frozenset(
    "a an the is are was were be been being am do does did of in on at to for with by from as "
    "that this these those it its and or but if then than such which who whom whose when where "
    "why how there here".split()
)


def _content_tokens(text: str) -> list[str]:
    """Tokens used by the minimal-difference rule (function words removed)."""
    import re as _re

    return [
        token
        for token in _re.findall(r"[a-z0-9]+", text.casefold())
        if token not in _FUNCTION_WORDS and len(token) > 0
    ]


def _minimal_difference(a: list[str], b: list[str]) -> int:
    """Number of differing content tokens when two claims share a subject.

    Two assertions that share their leading content token and at least 60% of
    their remaining content, but differ in at most two tokens, are asserting
    the same relation with different values -- the classic
    ``A is X`` / ``A is Y`` contradiction.  Requiring the shared leading token
    keeps the rule from firing on "the Pacific ... / the Atlantic ...", which is
    ordinary enumeration rather than contradiction.
    """
    if not a or not b or a[0] != b[0]:
        return -1
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    common = sum((ca & cb).values())
    if common < 0.6 * min(len(a), len(b)):
        return -1
    diff_a = list((ca - cb).elements())
    diff_b = list((cb - ca).elements())
    if not diff_a or not diff_b:
        return -1
    if len(diff_a) > 2 or len(diff_b) > 2:
        return -1
    return max(len(diff_a), len(diff_b))


def _template_or_token_conflicts(claims: Sequence[dict]) -> list[tuple[int, int]]:
    """Entity-template conflicts plus minimal-token-difference conflicts."""
    conflicts = _value_conflicts(claims)
    seen = {tuple(sorted(pair)) for pair in conflicts}
    by_lead: dict[str, list[tuple[int, list[str]]]] = {}
    for index, claim in enumerate(claims):
        tokens = _content_tokens(str(claim.get("text", "")))
        if tokens:
            by_lead.setdefault(tokens[0], []).append((index, tokens))
    for bucket in by_lead.values():
        if len(bucket) < 2:
            continue
        for a_pos in range(len(bucket)):
            for b_pos in range(a_pos + 1, len(bucket)):
                idx_a, tok_a = bucket[a_pos]
                idx_b, tok_b = bucket[b_pos]
                if _minimal_difference(tok_a, tok_b) > 0:
                    key = tuple(sorted((idx_a, idx_b)))
                    if key not in seen:
                        seen.add(key)
                        conflicts.append((idx_a, idx_b))
    return conflicts


def _claim_values(claim: dict) -> tuple[frozenset[str], frozenset[float]]:
    entities = frozenset(str(e).casefold() for e in claim.get("entities", ()) if str(e).strip())
    numbers = frozenset(round(float(n), 6) for n in claim.get("numbers", ()))
    return entities, numbers


def _value_conflicts(claims: Sequence[dict]) -> list[tuple[int, int]]:
    """Pairs of claims with identical relation templates but different values."""
    buckets: dict[str, list[int]] = {}
    for index, claim in enumerate(claims):
        template = _masked_template(str(claim.get("text", "")))
        if len(template.split()) < 3:
            continue
        buckets.setdefault(template, []).append(index)
    conflicts: list[tuple[int, int]] = []
    for indices in buckets.values():
        if len(indices) < 2:
            continue
        for a_pos in range(len(indices)):
            for b_pos in range(a_pos + 1, len(indices)):
                i, j = indices[a_pos], indices[b_pos]
                ent_i, num_i = _claim_values(claims[i])
                ent_j, num_j = _claim_values(claims[j])
                if not ent_i and not ent_j and not num_i and not num_j:
                    continue
                if ent_i != ent_j or num_i != num_j:
                    conflicts.append((i, j))
    return conflicts


def _normalise_for_match(text: str) -> str:
    import re as _re

    return " ".join(_re.findall(r"[a-z0-9]+", text.casefold()))


def _entity_attested(entity: str, haystack: str) -> bool:
    """Is ``entity`` supported by a reference text (substring or all content words)?"""
    ent = _normalise_for_match(entity)
    if not ent:
        return True
    if ent in haystack:
        return True
    tokens = [token for token in ent.split() if len(token) > 3]
    if len(tokens) > 1 and all(token in haystack for token in tokens):
        return True
    return False


def grounding_check(
    question: str,
    context: str | None,
    response: str,
    sample_answers: Sequence[str] = (),
) -> dict[str, Any]:
    """Faithfulness check against a supplied context (RAG grounding).

    The response's named entities and numbers must be attested by the context
    (or by the question itself).  A location, person or quantity that appears
    nowhere in the supplied evidence is a *grounding failure*: the claim cannot
    be supported by the material the model was given.  Sampled answers are kept
    as secondary evidence so that a rephrasing the context does not literally
    contain is not flagged when the model itself produces it.
    """
    if not context or not context.strip():
        return {"applicable": False, "signal": 0.0, "ungrounded": [], "ungrounded_numbers": []}
    context_norm = _normalise_for_match(context)
    question_norm = _normalise_for_match(question)
    samples_norm = _normalise_for_match(" ".join(sample_answers))

    ungrounded: list[str] = []
    for entity in extract_entities(response):
        entity = entity.strip()
        if len(entity) < 3:
            continue
        ent_norm = _normalise_for_match(entity)
        if not ent_norm or ent_norm in question_norm:
            continue
        if _entity_attested(entity, context_norm):
            continue
        # Secondary evidence: the model's own samples.
        if _entity_attested(entity, samples_norm):
            continue
        ungrounded.append(entity)

    context_numbers = set()
    for reference in (context, question, " ".join(sample_answers)):
        context_numbers.update(extract_numbers(reference))
    ungrounded_numbers: list[float] = []
    for number in extract_numbers(response):
        if not any(abs(number - ref) <= max(1e-6, 1e-3 * abs(ref)) for ref in context_numbers):
            ungrounded_numbers.append(float(number))

    signal = 0.0
    if ungrounded:
        signal = min(1.0, 0.7 + 0.1 * (len(ungrounded) - 1))
    if ungrounded_numbers:
        signal = max(signal, min(1.0, 0.6 + 0.1 * (len(ungrounded_numbers) - 1)))
    return {
        "applicable": True,
        "signal": signal,
        "ungrounded": ungrounded,
        "ungrounded_numbers": ungrounded_numbers,
    }


def base_prompt(question: str, context: str | None) -> str:
    """The canonical prompt every view derives from."""
    if context:
        return f"{context.strip()}\n\n{question.strip()}"
    return question.strip()


def complete_graph(
    n_nodes: int,
    *,
    kind: str = "view",
    weight: float = 1.0,
    spans: Sequence[Span | None] | None = None,
    labels: Sequence[str] | None = None,
    kinds: Sequence[str] | None = None,
    name: str = "complete",
) -> SheafGraph:
    """Complete graph over ``n_nodes`` nodes."""
    edges = [
        Edge(u, v, kind=kind, weight=weight)
        for u in range(n_nodes)
        for v in range(u + 1, n_nodes)
    ]
    return SheafGraph(
        n_nodes=n_nodes,
        edges=edges,
        node_spans=list(spans) if spans is not None else [],
        node_labels=list(labels) if labels is not None else [],
        node_kinds=list(kinds) if kinds is not None else [],
        name=name,
        meta={"family": kind},
    )


def _spectrum_layers(vectors: np.ndarray, graph: SheafGraph) -> tuple[SheafSpectrum, CellularSheaf]:
    stalk_dim = int(vectors.shape[1])
    sheaf = CellularSheaf.identity(graph, stalk_dim, name="linear")
    packed = sheaf.pack([np.asarray(v, dtype=np.float64) for v in vectors])
    max_modes = min(sheaf.c0_dim, max(2 * stalk_dim + 8, 32))
    spectrum = compute_spectrum(sheaf, packed, max_modes=max_modes)
    return spectrum, sheaf


def _layer_report(
    name: str,
    spectrum: SheafSpectrum,
    sheaf: CellularSheaf,
    packed: np.ndarray,
    *,
    weight: float,
    projection: Mapping[str, Any],
    spans: Sequence[Span | None] | None = None,
    labels: Sequence[str] | None = None,
    fr_distance_mean: float | None = None,
    extra: Mapping[str, Any] | None = None,
    compute_partition: bool = False,
) -> tuple[LayerReport, LayerScore]:
    loc = localize(
        sheaf,
        packed,
        spectrum,
        spans=spans,
        labels=labels,
        quantile=0.75,
        compute_partition=compute_partition,
    )
    score = layer_score_from_spectrum(
        name,
        spectrum,
        weight=weight,
        n_nodes=sheaf.graph.n_nodes,
        n_edges=sheaf.graph.n_edges,
        fr_distance_mean=fr_distance_mean,
    )
    report = LayerReport(
        name=name,
        h1_fraction=score.h1_fraction,
        residual_ratio=score.residual_ratio,
        weight=float(weight),
        active=bool(score.active),
        n_nodes=sheaf.graph.n_nodes,
        n_edges=sheaf.graph.n_edges,
        h0_dim=spectrum.h0_dim,
        h1_dim=spectrum.h1_dim,
        spectral_gap=spectrum.spectral_gap,
        lambda_max=spectrum.lambda_max,
        coherence=spectrum.coherence,
        fr_distance_mean=fr_distance_mean,
        projection=dict(projection),
        localization=loc.to_dict(),
        extra=dict(extra or {}),
    )
    return report, score


@dataclass
class _Family:
    """A comparable family of views plus their probe data."""

    views: list[ViewNode]
    batches: dict[int, Any] = field(default_factory=dict)
    dists: dict[int, SparseDistribution] = field(default_factory=dict)
    answer_starts: dict[int, int] = field(default_factory=dict)


class CoherenceAnalyzer:
    """Detect, localise and explain semantic incoherence in a frozen LLM.

    Parameters
    ----------
    backend:
        A :class:`~sheafscope.backends.base.Backend`.
    config:
        :class:`AnalysisConfig`.  ``None`` uses the standard preset.

    Examples
    --------
    >>> analyzer = CoherenceAnalyzer(backend)
    >>> report = analyzer.analyze("What is the capital of France?", "Paris.")
    >>> report.level, report.score
    """

    def __init__(self, backend: Backend, config: AnalysisConfig | None = None) -> None:
        if backend is None:
            raise ConfigurationError("a backend is required")
        self.backend = backend
        self.config = config or AnalysisConfig()
        self.layers = list(self.config.layers or backend.default_layers())
        if not self.layers:
            raise ConfigurationError("no probe layers selected")
        if any(layer < 0 for layer in self.layers):
            raise ConfigurationError("layer indices must be non-negative")
        self._validate_capabilities()

    # ------------------------------------------------------------------ setup
    def _validate_capabilities(self) -> None:
        caps = self.backend.info.capabilities
        self._has_hidden = "hidden_states" in caps
        self._has_dist = "distribution" in caps
        if not self._has_hidden and not self._has_dist:
            raise ConfigurationError(
                "backend exposes neither hidden_states nor distribution; cannot build a sheaf"
            )

    @property
    def capabilities(self) -> dict[str, bool]:
        return {
            "linear": bool(self._has_hidden),
            "statistical": bool(self._has_dist),
            "claim": bool(self._has_hidden),
            "generate": "generate" in self.backend.info.capabilities,
        }

    # ------------------------------------------------------------------ public
    def analyze(
        self,
        prompt: str,
        response: str | None = None,
        *,
        context: str | None = None,
        response_is_complete: bool = True,
    ) -> CoherenceReport:
        """Analyse one (prompt, response) pair.

        ``response=None`` is only allowed when ``config.generate_missing_response``
        is set; the analyzer then greedily generates the response first.
        """
        started = time.perf_counter()
        timing: dict[str, float] = {}
        warnings: list[str] = []
        self._extra_failures = []

        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigurationError("prompt must be a non-empty string")
        if response is None:
            if not self.config.generate_missing_response:
                raise ConfigurationError(
                    "response is required unless config.generate_missing_response=True"
                )
            t = time.perf_counter()
            gens = self.backend.generate(
                base_prompt(prompt, context),
                max_new_tokens=self.config.max_new_tokens,
                temperature=0.0,
                n=1,
                system=self.config.system,
            )
            response = gens[0].text if gens else ""
            timing["generate_ms"] = (time.perf_counter() - t) * 1000
            if not response.strip():
                raise SheafScopeError("the model produced an empty response")
        if not response_is_complete:
            warnings.append("response_is_complete=False: the response was truncated upstream")

        bp = base_prompt(prompt, context)

        # ---- 1. view families ---------------------------------------------
        t = time.perf_counter()
        raw_views: list[ViewNode] = []
        try:
            view_set = build_views(
                self.backend,
                prompt,
                context=context,
                response=None,
                config=self.config.view_config(),
            )
            raw_views = list(view_set.nodes)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("view construction failed: %s", exc)
            warnings.append(
                f"view construction failed ({type(exc).__name__}: {exc}); using template views only"
            )
        question_views = self._question_views(bp, prompt, context, raw_views, warnings)
        answer_views = self._answer_views(bp, response, raw_views)
        timing["views_ms"] = (time.perf_counter() - t) * 1000

        if len(question_views) < 2:
            warnings.append("only one question view available; linear_question and statistical layers are inactive")
        if len(answer_views) < 2:
            warnings.append("only one answer view available; linear_answer and claim layers are inactive")

        # ---- 2. probe the frozen model -------------------------------------
        t = time.perf_counter()
        q_family = _Family(views=question_views)
        a_family = _Family(views=answer_views)
        q_spans = [
            Span(int(v.meta.get("probe_start", 0)), int(v.meta.get("probe_end", len(v.prompt))), "")
            for v in question_views
        ]
        if self._has_hidden:
            for v in question_views:
                try:
                    q_family.batches[v.id] = self.backend.hidden_states(
                        v.prompt, layers=self.layers, system=self.config.system
                    )
                except Exception as exc:
                    warnings.append(f"hidden_states failed for view {v.id} ({type(exc).__name__}): {exc}")
                    self._has_hidden = False
                    break
        if self._has_dist:
            for v in question_views:
                try:
                    q_family.dists[v.id] = self.backend.next_token_distribution(
                        v.prompt, top_k=self.config.top_k_distribution, system=self.config.system
                    )
                except Exception as exc:
                    warnings.append(f"distribution failed for view {v.id} ({type(exc).__name__}): {exc}")
                    self._has_dist = False
                    break
        if self._has_hidden:
            for v in answer_views:
                try:
                    a_family.batches[v.id] = self.backend.hidden_states(
                        v.prompt, layers=self.layers, system=self.config.system
                    )
                    a_family.answer_starts[v.id] = int(v.meta.get("answer_start", len(bp)))
                except Exception as exc:
                    warnings.append(
                        f"hidden_states failed for answer view {v.id} ({type(exc).__name__}): {exc}"
                    )
                    self._has_hidden = False
                    a_family.batches.clear()
                    break
        timing["probe_ms"] = (time.perf_counter() - t) * 1000

        # ---- 3. layers ----------------------------------------------------
        layers: dict[str, LayerReport] = {}
        scores: list[LayerScore] = []
        primary_axioms: dict[str, Any] = {}
        primary_sheaf: CellularSheaf | None = None
        primary_spectrum: SheafSpectrum | None = None

        weights = dict(self.config.weights)
        conflict_signal = 0.0

        # 3a. linear question layer
        if self._has_hidden and len(question_views) >= 2:
            t = time.perf_counter()
            try:
                raw = pool_span_vectors(
                    [q_family.batches[v.id] for v in question_views],
                    q_spans,
                    self.layers,
                )
                stalk: StalkBatch = build_stalks(
                    raw,
                    dim=self.config.stalk_dim * len(self.layers),
                    method=self.config.projection,
                    seed=self.config.seed,
                    labels=[v.label for v in question_views],
                )
                graph = complete_graph(len(question_views), kind="paraphrase_view", name="views_q")
                spectrum, sheaf = _spectrum_layers(stalk.vectors, graph)
                if self.config.include_axioms:
                    ax = check_axioms(sheaf, sheaf.pack(list(stalk.vectors)), spectrum=spectrum)
                    if not ax.passed:
                        warnings.append("axiom conformance failed for linear_question layer")
                    if not primary_axioms:
                        primary_axioms = ax.to_dict()
                        primary_sheaf, primary_spectrum = sheaf, spectrum
                packed = sheaf.pack([np.asarray(v, dtype=np.float64) for v in stalk.vectors])
                report, score = _layer_report(
                    "linear_question",
                    spectrum,
                    sheaf,
                    packed,
                    weight=weights.get("linear_question", 0.2),
                    projection=stalk.projection.to_dict(),
                    spans=[Span(0, len(v.prompt), v.prompt) for v in question_views],
                    labels=[v.label for v in question_views],
                    extra={"layer_names": [f"L{l}" for l in self.layers]},
                )
                report.axioms_passed = ax.passed if self.config.include_axioms else None
                layers["linear_question"] = report
                scores.append(score)
            except Exception as exc:
                warnings.append(f"linear_question layer failed: {type(exc).__name__}: {exc}")
            timing["linear_question_ms"] = (time.perf_counter() - t) * 1000

        # 3b. linear answer layer
        if self._has_hidden and len(answer_views) >= 2:
            t = time.perf_counter()
            try:
                raw = pool_answer_vectors(
                    [a_family.batches[v.id] for v in answer_views],
                    [a_family.answer_starts[v.id] for v in answer_views],
                    self.layers,
                )
                stalk = build_stalks(
                    raw,
                    dim=self.config.stalk_dim * len(self.layers),
                    method=self.config.projection,
                    seed=self.config.seed,
                    labels=[v.label for v in answer_views],
                )
                graph = complete_graph(len(answer_views), kind="answer_view", name="views_a")
                spectrum, sheaf = _spectrum_layers(stalk.vectors, graph)
                if self.config.include_axioms:
                    ax = check_axioms(sheaf, sheaf.pack(list(stalk.vectors)), spectrum=spectrum)
                    if not ax.passed:
                        warnings.append("axiom conformance failed for linear_answer layer")
                    if not primary_axioms:
                        primary_axioms = ax.to_dict()
                        primary_sheaf, primary_spectrum = sheaf, spectrum
                packed = sheaf.pack([np.asarray(v, dtype=np.float64) for v in stalk.vectors])
                report, score = _layer_report(
                    "linear_answer",
                    spectrum,
                    sheaf,
                    packed,
                    weight=weights.get("linear_answer", 0.3),
                    projection=stalk.projection.to_dict(),
                    spans=[Span(0, len(v.answer or ""), v.answer or "") for v in answer_views],
                    labels=[v.label for v in answer_views],
                    extra={"layer_names": [f"L{l}" for l in self.layers]},
                )
                report.axioms_passed = ax.passed if self.config.include_axioms else None
                layers["linear_answer"] = report
                scores.append(score)
                if not primary_axioms:
                    primary_axioms = ax.to_dict()
                    primary_sheaf, primary_spectrum = sheaf, spectrum
            except Exception as exc:
                warnings.append(f"linear_answer layer failed: {type(exc).__name__}: {exc}")
            timing["linear_answer_ms"] = (time.perf_counter() - t) * 1000

        # 3c. statistical layer
        if self._has_dist and len(question_views) >= 2:
            t = time.perf_counter()
            try:
                dists = [q_family.dists[v.id] for v in question_views]
                pairs = [
                    dists[i].fr_distance(dists[j])
                    for i in range(len(dists))
                    for j in range(i + 1, len(dists))
                ]
                fr_mean = float(np.mean(pairs)) if pairs else 0.0
                coords = embed_distributions(dists, dim=max(8, self.config.stalk_dim * 2))
                coords = coords / np.maximum(np.linalg.norm(coords, axis=1, keepdims=True), 1e-12)
                graph = complete_graph(len(question_views), kind="paraphrase_view", name="stat")
                sheaf = CellularSheaf.identity(graph, int(coords.shape[1]), name="statistical")
                packed = sheaf.pack([np.asarray(c, dtype=np.float64) for c in coords])
                spectrum = compute_spectrum(
                    sheaf, packed, max_modes=min(sheaf.c0_dim, max(2 * int(coords.shape[1]) + 8, 32))
                )
                if self.config.include_axioms:
                    ax = check_axioms(sheaf, packed, spectrum=spectrum)
                    if not ax.passed:
                        warnings.append("axiom conformance failed for statistical layer")
                    if not primary_axioms:
                        primary_axioms = ax.to_dict()
                        primary_sheaf, primary_spectrum = sheaf, spectrum
                report, score = _layer_report(
                    "statistical",
                    spectrum,
                    sheaf,
                    packed,
                    weight=weights.get("statistical", 0.3),
                    projection={"method": "hellinger+jl", "support": int(coords.shape[1])},
                    spans=[Span(0, len(v.prompt), v.prompt) for v in question_views],
                    labels=[v.label for v in question_views],
                    fr_distance_mean=fr_mean,
                    extra={
                        "pairwise_fr": {
                            f"{i}-{j}": float(dists[i].fr_distance(dists[j]))
                            for i in range(len(dists))
                            for j in range(i + 1, len(dists))
                        }
                    },
                )
                report.axioms_passed = ax.passed if self.config.include_axioms else None
                layers["statistical"] = report
                scores.append(score)
            except Exception as exc:
                warnings.append(f"statistical layer failed: {type(exc).__name__}: {exc}")
            timing["statistical_ms"] = (time.perf_counter() - t) * 1000

        # 3d. claim layer
        claim_result: dict[str, Any] = {}
        if self._has_hidden and len(answer_views) >= 2:
            t = time.perf_counter()
            try:
                claim_layer, conflict_signal, claim_result = self._claim_layer(a_family)
                if claim_layer is not None:
                    report, score = claim_layer
                    if self.config.include_axioms and claim_result.get("sheaf") is not None:
                        ax = check_axioms(
                            claim_result["sheaf"],
                            claim_result["packed"],
                            spectrum=claim_result["spectrum"],
                        )
                        if not ax.passed:
                            warnings.append("axiom conformance failed for claim layer")
                        report.axioms_passed = ax.passed
                        if not primary_axioms:
                            primary_axioms = ax.to_dict()
                            primary_sheaf = claim_result["sheaf"]
                            primary_spectrum = claim_result["spectrum"]
                    layers["claim"] = report
                    scores.append(score)
            except Exception as exc:
                warnings.append(f"claim layer failed: {type(exc).__name__}: {exc}")
            timing["claim_ms"] = (time.perf_counter() - t) * 1000

        # ---- 3e. grounding (RAG faithfulness) ------------------------------
        grounding = {"applicable": False, "signal": 0.0, "ungrounded": [], "ungrounded_numbers": []}
        if self.config.check_grounding and context:
            t = time.perf_counter()
            grounding = grounding_check(
                prompt,
                context,
                response,
                [v.answer or "" for v in answer_views if v.kind == "sample"],
            )
            conflict_signal = max(float(conflict_signal), float(grounding["signal"]))
            if grounding["signal"] > 0:
                for entity in grounding["ungrounded"][:4]:
                    idx = response.casefold().find(entity.casefold())
                    span = Span(max(0, idx), max(0, idx) + len(entity), entity) if idx >= 0 else None
                    self._extra_failures.append(
                        Failure(
                            kind="ungrounded_entity",
                            energy=float(grounding["signal"]),
                            share=1.0,
                            severity="critical",
                            span=span,
                            text=entity,
                            source="response",
                            detail={"context_supported": False, "ungrounded_numbers": grounding["ungrounded_numbers"]},
                        )
                    )
            timing["grounding_ms"] = (time.perf_counter() - t) * 1000

        # ---- 4. combine + calibrate ---------------------------------------
        t = time.perf_counter()
        raw_score, combination = combine(
            scores, weights=weights, conflict_signal=float(conflict_signal)
        )
        calibration_info: dict[str, Any] = {"fitted": False}
        p_value: float | None = None
        score = raw_score
        cal = self.config.calibration
        if cal is not None:
            compatible, message = cal.check_compatible(
                self.backend.info.model, strict=self.config.calibration_strict
            )
            if not compatible:
                warnings.append(f"calibration: {message}")
                if self.config.calibration_strict:
                    raise ConfigurationError(message)
            p_value = cal.p_value(raw_score)
            score = cal.transform(raw_score)
            calibration_info = {
                "fitted": True,
                "method": cal.method,
                "fingerprint": cal.fingerprint,
                "p_value": p_value,
                "metadata": dict(cal.metadata),
            }
        else:
            warnings.append(
                "no calibration supplied: the score is raw and model-specific; "
                "run `sheafscope calibrate` for finite-sample-valid decisions"
            )
            calibration_info = {"fitted": False, "method": "none"}
        level = level_from_p_value(p_value, score, bands=DEFAULT_BANDS)
        severity = severity_from_decision(level, score, p_value)
        timing["scoring_ms"] = (time.perf_counter() - t) * 1000

        # ---- 5. failures ------------------------------------------------
        t = time.perf_counter()
        failures = list(self._extra_failures) + self._collect_failures(
            layers, answer_views, question_views, claim_result
        )
        failures.sort(key=lambda f: f.share, reverse=True)
        failures = failures[:8]
        timing["localize_ms"] = (time.perf_counter() - t) * 1000

        timing["total_ms"] = (time.perf_counter() - started) * 1000
        if self.config.time_budget_ms is not None and timing["total_ms"] > self.config.time_budget_ms:
            warnings.append(
                f"analysis took {timing['total_ms']:.0f} ms, over the {self.config.time_budget_ms:.0f} ms budget"
            )

        features = feature_vector(
            scores,
            extra={
                "conflict_signal": float(conflict_signal),
                "n_views": float(len(question_views) + len(answer_views)),
                "n_question_views": float(len(question_views)),
                "n_answer_views": float(len(answer_views)),
                "n_claims": float(claim_result.get("n_claims", 0)),
                "n_claim_conflicts": float(claim_result.get("n_conflicts", 0)),
            },
        )

        return CoherenceReport(
            score=float(np.clip(score, 0.0, 1.0)),
            raw_score=float(np.clip(raw_score, 0.0, 1.0)),
            p_value=p_value,
            level=level,
            severity=severity,
            layers=layers,
            failures=failures,
            features=features,
            timing_ms={k: round(v, 3) for k, v in timing.items()},
            backend=self.backend.info.to_dict(),
            model={
                "backend": self.backend.info.name,
                "model": self.backend.info.model,
                "device": self.backend.info.device,
                "dtype": self.backend.info.dtype,
                "layers": list(self.layers),
            },
            text={
                "question": prompt,
                "context": context,
                "response": response,
                "base_prompt": bp,
            },
            config={**self.config.to_dict(), "combination": combination},
            calibration=calibration_info,
            axioms=primary_axioms,
            warnings=warnings,
        )

    # ------------------------------------------------------------------ views
    def _question_views(
        self,
        bp: str,
        question: str,
        context: str | None,
        raw_views: Sequence[ViewNode],
        warnings: list[str],
    ) -> list[ViewNode]:
        """Assemble the question family: original + deterministic templates + paraphrases.

        Every view is wrapped in the same ``ANSWER_SUFFIX`` so that the
        next-token distribution is probed at an equivalent position across
        views.  The linear probe span excludes the suffix, so it measures the
        representation of the *question*, not of the formatting.
        """
        views: list[ViewNode] = []
        seen: set[str] = set()

        def add(kind: str, variant: str, label: str, probe_start: int, probe_end: int | None = None) -> None:
            full = variant + ANSWER_SUFFIX
            key = full.casefold().strip()
            if key in seen:
                return
            seen.add(key)
            start = max(0, min(int(probe_start), len(variant)))
            end = len(variant) if probe_end is None else int(probe_end)
            end = max(start + 1, min(end, len(variant)))
            views.append(
                ViewNode(
                    id=1000 + len(views),
                    prompt=full,
                    kind=kind,
                    label=label,
                    answer=None,
                    meta={"probe_start": start, "probe_end": end, "variant_chars": len(variant)},
                )
            )

        add("original", bp, "original", 0, len(bp))
        if self.config.use_templates:
            for name, prefix in TEMPLATE_VARIANTS:
                add("templated", prefix + bp, name, len(prefix), len(prefix) + len(bp))
        for view in raw_views:
            if view.kind not in {"paraphrase", "stepwise"}:
                continue
            qtext = _strip_context_prefix(view.prompt, context)
            if not qtext.strip():
                continue
            if self.config.validate_paraphrases and not _paraphrase_is_valid(question, qtext):
                warnings.append(
                    f"rejected {view.kind} {qtext[:70]!r}: not a meaning-preserving reformulation"
                )
                continue
            pos = view.prompt.find(qtext)
            if pos < 0:
                pos = 0
            add(view.kind, view.prompt, view.label, pos, pos + len(qtext))
        return views[: max(1, int(self.config.max_question_views))]

    def _answer_views(self, bp: str, response: str, raw_views: Sequence[ViewNode]) -> list[ViewNode]:
        """Assemble the answer family: the response under test plus sampled answers."""
        separator = "\n"
        specs: list[tuple[str, str, str]] = []
        if response and response.strip():
            specs.append(("given", "given response", response))
        for view in raw_views:
            if view.kind == "sample" and view.answer and view.answer.strip():
                specs.append(("sample", view.label, view.answer))
        specs = specs[: int(self.config.max_views)]
        views: list[ViewNode] = []
        for kind, label, answer in specs:
            full = bp + separator + answer
            start = len(bp) + len(separator)
            views.append(
                ViewNode(
                    id=2000 + len(views),
                    prompt=full,
                    kind=kind,
                    label=label,
                    answer=answer,
                    meta={"answer_start": start},
                )
            )
        return views

    # ------------------------------------------------------------------ layers
    def _claim_layer(self, family: _Family) -> tuple[tuple[LayerReport, LayerScore] | None, float, dict[str, Any]]:
        """Build the claim sheaf across answer views."""
        per_view_claims: list[list[Claim]] = []
        raw_vectors: list[np.ndarray] = []
        abs_spans: list[Span] = []
        view_index: list[int] = []

        next_claim_id = 0
        for si, v in enumerate(family.views):
            answer = v.answer or ""
            if not answer.strip():
                per_view_claims.append([])
                continue
            try:
                claims = extract_claims(answer, sample=si, start_id=next_claim_id)
            except Exception:  # pragma: no cover - defensive
                claims = []
            claims = claims[: self.config.max_claims_per_sample]
            next_claim_id += len(claims)
            start = family.answer_starts.get(v.id, 0)
            batch = family.batches.get(v.id)
            kept: list[Claim] = []
            for c in claims:
                span_abs = Span(start + c.span.start, start + c.span.end, c.text)
                vec = None
                if batch is not None:
                    pooled = {}
                    for layer in self.layers:
                        if layer not in batch.layers:
                            continue
                        try:
                            pooled[layer] = batch.pool(layer, span_abs)
                        except ValueError:
                            continue
                    if pooled:
                        from sheafscope.backends.probe import stack_layer_vectors

                        vec = stack_layer_vectors(pooled, self.layers)
                if vec is None:
                    continue
                kept.append(c)
                raw_vectors.append(vec)
                abs_spans.append(span_abs)
                view_index.append(si)
            per_view_claims.append(kept)

        n_claims = len(raw_vectors)
        if n_claims < 3:
            return None, 0.0, {"n_claims": n_claims, "n_conflicts": 0}

        raw = np.vstack(raw_vectors)
        stalk = build_stalks(
            raw,
            dim=min(self.config.stalk_dim, raw.shape[1]),
            method=self.config.projection,
            seed=self.config.seed,
            labels=[c.text for claims in per_view_claims for c in claims],
        )
        claim_graph = build_claim_graph(
            per_view_claims,
            stalk.vectors,
            similarity_threshold=self.config.claim_similarity_threshold,
        )
        graph = claim_graph.graph(name="claims")
        if graph.n_edges == 0:
            return None, 0.0, {"n_claims": n_claims, "n_conflicts": 0}

        sheaf = CellularSheaf.identity(graph, int(stalk.vectors.shape[1]), name="claim")
        packed = sheaf.pack([np.asarray(v, dtype=np.float64) for v in stalk.vectors])
        spectrum = compute_spectrum(
            sheaf, packed, max_modes=min(sheaf.c0_dim, max(2 * int(stalk.vectors.shape[1]) + 8, 32))
        )

        # Numeric / polarity conflicts between aligned claims.
        n_conflicts = 0
        for group in claim_graph.groups:
            members = [claim_graph.claims[i] for i in group.claims]
            numbers: set[float] = set()
            for m in members:
                numbers.update(m.numbers)
            if len(numbers) > 1:
                n_conflicts += 1
        contradictions = list(getattr(claim_graph, "contradictions", []) or [])
        for entry in contradictions:
            ci, cj = claim_graph.claims[int(entry[0])], claim_graph.claims[int(entry[1])]
            if set(ci.entities) & set(cj.entities) or ci.polarity != cj.polarity:
                n_conflicts += 1

        # Signed sheaf: aligned claims are +1, contradicted claims are -1.
        # Frustrated cycles are genuine cohomological obstructions (H^1 != 0).
        signed_edges = []
        for e in graph.edges:
            sign = -1 if e.kind == "contradiction" else 1
            signed_edges.append((e.u, e.v, sign))
        balance = signed_balance(graph.n_nodes, signed_edges)
        frustration_signal = float(balance.frustration_index)

        # Value conflicts: same relation template, different entity/number value.
        # One such pair is decisive: two claims cannot both be true.
        value_conflicts = _template_or_token_conflicts(
            [
                {
                    "text": c.text,
                    "entities": list(c.entities),
                    "numbers": list(c.numbers),
                }
                for c in claim_graph.claims
            ]
        )
        n_value_conflicts = len(value_conflicts)
        given_sample = 0 if family.views and family.views[0].kind == "given" else None
        n_value_conflicts_given = 0
        n_value_conflicts_within_given = 0
        n_value_conflicts_other = 0
        for i, j in value_conflicts:
            si = claim_graph.claims[i].sample
            sj = claim_graph.claims[j].sample
            involves_given = given_sample is not None and given_sample in (si, sj)
            if involves_given:
                n_value_conflicts_given += 1
            elif si == sj:
                # Contradiction *inside another sampled answer*: evidence that
                # the model is unstable, not evidence about the response.
                n_value_conflicts_other += 1
            else:
                n_value_conflicts_other += 1
        if n_value_conflicts_given:
            # A claim in the response under test contradicts another claim with
            # the same relation template.  Decisive.
            conflict_signal = 1.0
        elif n_value_conflicts_other:
            # The model's own answers contradict each other: the question is
            # unstable, which is evidence against the response but not proof.
            conflict_signal = float(min(0.45, 0.15 * n_value_conflicts_other))
        else:
            # Numeric/polarity conflicts and signed-cycle frustration are weaker
            # signals than a same-template value clash.
            conflict_signal = float(
                min(0.5, max(0.2 * n_conflicts, 0.5 * frustration_signal))
            )

        loc = localize(
            sheaf,
            packed,
            spectrum,
            spans=[abs_spans[i] for i in range(n_claims)],
            labels=[c.text for claims in per_view_claims for c in claims],
            quantile=0.7,
            compute_partition=graph.n_nodes <= 32,
        )
        score = layer_score_from_spectrum(
            "claim",
            spectrum,
            weight=self.config.weights.get("claim", 0.2),
            n_nodes=graph.n_nodes,
            n_edges=graph.n_edges,
            extra={"n_conflicts": n_conflicts, "conflict_signal": conflict_signal},
        )
        report = LayerReport(
            name="claim",
            h1_fraction=score.h1_fraction,
            residual_ratio=score.residual_ratio,
            weight=float(self.config.weights.get("claim", 0.2)),
            active=bool(score.active),
            n_nodes=graph.n_nodes,
            n_edges=graph.n_edges,
            h0_dim=spectrum.h0_dim,
            h1_dim=spectrum.h1_dim,
            spectral_gap=spectrum.spectral_gap,
            lambda_max=spectrum.lambda_max,
            coherence=spectrum.coherence,
            projection=stalk.projection.to_dict(),
            localization=loc.to_dict(),
            extra={
                "n_claims": n_claims,
                "n_groups": len(claim_graph.groups),
                "n_conflicts": n_conflicts,
                "conflict_signal": conflict_signal,
                "h1_frustrated_cycles": balance.n_frustrated_cycles,
                "n_value_conflicts": n_value_conflicts,
                "n_value_conflicts_given": n_value_conflicts_given,
                "n_value_conflicts_other": n_value_conflicts_other,
                "h1_frustration_index": balance.frustration_index,
                "h1_signed_balanced": balance.balanced,
                "betti_1": balance.betti_1,
            },
        )
        claim_lookup = {
            "claims": [
                {
                    "id": c.id,
                    "sample": c.sample,
                    "text": c.text,
                    "span": c.span.to_dict(),
                    "polarity": c.polarity,
                    "numbers": list(c.numbers),
                    "entities": list(c.entities),
                }
                for c in claim_graph.claims
            ],
            "groups": [
                {
                    "id": g.id,
                    "claims": list(g.claims),
                    "support": g.support,
                    "agreement": g.agreement,
                    "representative": g.representative,
                }
                for g in claim_graph.groups
            ],
            "pairs": [(int(i), int(j), float(s)) for i, j, s in claim_graph.pairs],
            "contradictions": [
                (int(entry[0]), int(entry[1]), float(entry[2])) for entry in contradictions
            ],
            "value_conflicts": [(int(a), int(b)) for a, b in value_conflicts],
        }
        result = {
            "n_claims": n_claims,
            "n_conflicts": n_conflicts,
            "n_value_conflicts": n_value_conflicts,
            "n_value_conflicts_given": n_value_conflicts_given,
            "sheaf": sheaf,
            "packed": packed,
            "spectrum": spectrum,
            "spans": abs_spans,
            "labels": [c.text for claims in per_view_claims for c in claims],
            "claim_graph": claim_lookup,
            "signed_balance": balance.to_dict(),
        }
        return (report, score), conflict_signal, result

    # -------------------------------------------------------------- failures
    def _collect_failures(
        self,
        layers: Mapping[str, LayerReport],
        answer_views: Sequence[ViewNode],
        question_views: Sequence[ViewNode],
        claim_result: Mapping[str, Any],
    ) -> list[Failure]:
        failures: list[Failure] = []
        see: set[tuple[str, int, int]] = set()

        def add(f: Failure) -> None:
            key = (f.kind, f.span.start if f.span else -1, f.span.end if f.span else -1)
            if key in see:
                return
            see.add(key)
            failures.append(f)

        # claims: per-claim instability (Hodge obstruction) and explicit conflicts
        cg = claim_result.get("claim_graph") if claim_result else None
        if cg:
            claims = cg["claims"]
            groups = cg["groups"]
            support_by_claim: dict[int, tuple[int, int]] = {}
            for g in groups:
                for cid in g["claims"]:
                    support_by_claim[cid] = (g["support"], len(g["claims"]))
            loc = layers.get("claim").localization if layers.get("claim") else {}
            obstruction = [
                (i, float(x)) for i, x in enumerate(loc.get("node_obstruction", []))
            ]
            total = sum(v for _, v in obstruction) or 1.0
            for i, value in sorted(obstruction, key=lambda t: t[1], reverse=True)[:4]:
                if i >= len(claims):
                    continue
                c = claims[i]
                sup, members = support_by_claim.get(c["id"], (0, 1))
                if members <= 1:
                    continue
                view = answer_views[c["sample"]] if c["sample"] < len(answer_views) else None
                source = "response" if view is not None and view.kind == "given" else "sample"
                add(
                    Failure(
                        kind="claim_disagreement",
                        energy=value,
                        share=float(value / total),
                        severity=severity_from_score(float(value / total)),
                        span=Span(**c["span"]),
                        text=c["text"],
                        source=source,
                        nodes=[i],
                        detail={
                            "support": sup,
                            "members": members,
                            "polarity": c["polarity"],
                        },
                    )
                )
            for i, j, sim in cg.get("contradictions", [])[:200]:
                ci, cj = claims[i], claims[j]
                add(
                    Failure(
                        kind="polarity_conflict",
                        energy=float(1.0 - sim),
                        share=float(1.0 - sim),
                        severity="high",
                        span=Span(**ci["span"]),
                        text=ci["text"],
                        source=(
                            "response"
                            if answer_views[ci["sample"]].kind == "given"
                            else "sample"
                        ),
                        nodes=[i, j],
                        detail={"against": cj["text"], "similarity": sim},
                    )
                )

            for i, j in cg.get("value_conflicts", [])[:6]:
                ci, cj = claims[i], claims[j]
                add(
                    Failure(
                        kind="value_conflict",
                        energy=1.0,
                        share=1.0,
                        severity="critical",
                        span=Span(**ci["span"]),
                        text=ci["text"],
                        source=("response" if answer_views[ci["sample"]].kind == "given" else "sample"),
                        nodes=[i, j],
                        detail={"against": cj["text"], "relation": "same template, different value"},
                    )
                )

        # linear answer / question: nodes with largest Hodge obstruction
        for name, views in (("linear_answer", answer_views), ("linear_question", question_views)):
            layer = layers.get(name)
            if layer is None:
                continue
            loc = layer.localization or {}
            node_ob = loc.get("node_obstruction", [])
            if not node_ob:
                continue
            total = float(sum(node_ob)) or 1.0
            for i, value in sorted(enumerate(node_ob), key=lambda t: t[1], reverse=True)[:2]:
                if value <= 0 or i >= len(views):
                    continue
                view = views[i]
                if name == "linear_answer":
                    text = view.answer or ""
                    source = "response" if view.kind == "given" else "sample"
                else:
                    text = view.prompt
                    source = "question"
                add(
                    Failure(
                        kind="representational_instability",
                        energy=float(value),
                        share=float(value / total),
                        severity=severity_from_score(float(value / total)),
                        span=Span(0, len(text), text),
                        text=text,
                        source=source,
                        nodes=[i],
                        detail={"layer": name, "view_kind": view.kind},
                    )
                )

        # statistical: largest predictive divergence edge
        stat = layers.get("statistical")
        if stat is not None:
            loc = stat.localization or {}
            shares = loc.get("edge_share", [])
            if shares:
                i = int(np.argmax(shares))
                view_labels = [v.label for v in question_views]
                add(
                    Failure(
                        kind="predictive_divergence",
                        energy=float(max(shares)),
                        share=float(max(shares)),
                        severity=severity_from_score(float(max(shares))),
                        text=" vs ".join(view_labels[j] for j in _edge_nodes(stat, i, len(question_views))),
                        source="question",
                        detail={"edge": i, "among_views": view_labels},
                    )
                )

        failures.sort(key=lambda f: f.share, reverse=True)
        return failures[:8]

    # ------------------------------------------------------------------ extras
    def warmup(self) -> CoherenceReport:
        """Run one tiny analysis to allocate buffers (useful before serving)."""
        return self.analyze("What is 2 + 2?", "4")

    def close(self) -> None:
        self.backend.close()

    def __enter__(self) -> "CoherenceAnalyzer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _edge_nodes(layer: LayerReport, edge_index: int, n_nodes: int) -> tuple[int, int]:
    """Recover the endpoints of an edge from a complete graph over ``n_nodes``."""
    pairs = [(u, v) for u in range(n_nodes) for v in range(u + 1, n_nodes)]
    if 0 <= edge_index < len(pairs):
        return pairs[edge_index]
    return (0, min(1, n_nodes - 1))


def analyze_many(
    analyzer: CoherenceAnalyzer,
    traces: Sequence[Mapping[str, str]],
) -> list[CoherenceReport]:
    """Analyse a batch of ``{"prompt", "response", "context"?}`` dicts."""
    out = []
    for trace in traces:
        out.append(
            analyzer.analyze(
                trace["prompt"],
                trace.get("response"),
                context=trace.get("context"),
            )
        )
    return out
