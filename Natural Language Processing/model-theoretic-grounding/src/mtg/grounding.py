"""The grounding layer: text -> parse -> model check -> probe comparison -> verdict.

This module is the heart of the system.  For a claim and a finite world it
produces a :class:`GroundingResult` that separates three things that a
next-token model conflates:

* **What the sentence says** -- the logical form, and its exact truth value in
  the world's model (:class:`mtg.model.CheckResult`).  This is exact and
  cannot hallucinate, but it depends on a successful parse and on the model
  covering the sentence's constants.
* **What the model represents** -- a small probe over frozen hidden states
  predicting the claim's status and the semantic type of each constituent.
* **Whether they agree** -- a consistency monitor.  Agreement yields a
  *supported* or *contradicted* verdict; disagreement, an unparseable sentence
  or an undefined constant yields *unverifiable*, which is the correct
  abstention for a system that must not invent truth values.

The type probe additionally acts on the parse forest: candidate derivations
whose constituent types disagree with the probe's predictions are penalised, so
the model-theoretic layer also does disambiguation, not just verification.

Two detectors are exposed for evaluation:

``symbolic_error``
    ``1.0`` if the sentence is false in the model, ``0.0`` if true, ``0.5`` if
    the model cannot decide (undefined constant / presupposition failure).
``neural_error`` and ``combined_error``
    The probe's own estimate and the fused estimate, both in ``[0, 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backends.base import Backend
from .data import build_prompt, spans_from_parse
from .lexicon import Lexicon
from .model import CheckResult, Model
from .parser import ChartParser, Parse, ParseResult
from .probes.bundle import ProbeBundle
from .probes.extract import pool_sentence, pool_span
from .terms import beta_normalize, pretty
from .types import type_class
from .worlds import World

#: Final verdict vocabulary.
STATUSES = ("supported", "contradicted", "unverifiable")


@dataclass
class GroundingConfig:
    """Knobs for the grounding layer."""

    max_parses: int = 8
    use_probes: bool = True
    use_type_probe_for_parse_selection: bool = True
    #: Weight of the type-probe term in parse ranking (0 disables it).
    type_weight: float = 1.0
    #: A probe and the symbolic checker "agree" when the probe's p(true) is on
    #: the same side of this threshold as the symbolically computed truth.
    verity_threshold: float = 0.5
    #: Claims inside this band around the threshold are treated as uncertain.
    uncertainty_band: float = 0.0
    #: What to do when the exact checker and the probe disagree:
    #: ``trust_symbolic`` keeps the exact verdict but lowers confidence and
    #: flags the disagreement; ``abstain`` returns ``unverifiable``.
    disagreement_policy: str = "trust_symbolic"
    max_context_chars: int = 4000

    def to_json(self) -> Dict[str, Any]:
        return {
            "max_parses": self.max_parses,
            "use_probes": self.use_probes,
            "use_type_probe_for_parse_selection": self.use_type_probe_for_parse_selection,
            "type_weight": self.type_weight,
            "verity_threshold": self.verity_threshold,
            "uncertainty_band": self.uncertainty_band,
            "disagreement_policy": self.disagreement_policy,
        }


@dataclass
class SpanAnalysis:
    """Per-constituent diagnostics."""

    text: str
    start: int
    end: int
    type: str
    type_class: str
    cat: str
    gold_symbol: Optional[str] = None
    predicted_class: Optional[str] = None
    type_confidence: Optional[float] = None
    type_compatible: Optional[bool] = None
    denotation: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "type": self.type,
            "type_class": self.type_class,
            "cat": self.cat,
            "predicted_class": self.predicted_class,
            "type_confidence": self.type_confidence,
            "type_compatible": self.type_compatible,
            "denotation": list(self.denotation),
        }


@dataclass
class GroundingResult:
    """Everything the system concluded about one claim."""

    text: str
    world_id: str
    status: str
    reason: str
    confidence: float
    symbolic: CheckResult
    selected_parse: Optional[Parse] = None
    parse_result: Optional[ParseResult] = None
    probe: Dict[str, Any] = field(default_factory=dict)
    spans: List[SpanAnalysis] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    explanation: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def lf(self) -> Optional[str]:
        if self.selected_parse is None:
            return None
        return pretty(beta_normalize(self.selected_parse.term))

    def to_json(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "world_id": self.world_id,
            "status": self.status,
            "reason": self.reason,
            "confidence": self.confidence,
            "lf": self.lf,
            "symbolic": self.symbolic.to_json(),
            "probe": dict(self.probe),
            "scores": dict(self.scores),
            "spans": [s.to_json() for s in self.spans],
            "n_parses": len(self.parse_result.parses) if self.parse_result else 0,
            "parses": [p.to_json() for p in (self.parse_result.parses if self.parse_result else [])][:5],
            "explanation": list(self.explanation),
            "config": dict(self.config),
        }


class Grounder:
    """End-to-end grounding for one lexicon + one (optional) probe bundle."""

    def __init__(
        self,
        lexicon: Lexicon,
        backend: Optional[Backend] = None,
        bundle: Optional[ProbeBundle] = None,
        config: Optional[GroundingConfig] = None,
        parser: Optional[ChartParser] = None,
    ) -> None:
        self.lexicon = lexicon
        self.backend = backend
        self.bundle = bundle
        self.config = config or GroundingConfig()
        self.parser = parser or ChartParser(lexicon, max_parses=self.config.max_parses)
        if bundle is not None and backend is not None:
            if bundle.feature_dim != backend.hidden_size * len(bundle.layers):
                raise ValueError(
                    f"probe bundle expects {bundle.feature_dim} features "
                    f"({len(bundle.layers)} layers x {backend.hidden_size}) but the backend "
                    f"provides {backend.hidden_size * len(backend.layers)}"
                )

    # -- feature helpers ---------------------------------------------------
    def _layer_indices(self) -> List[int]:
        assert self.bundle is not None
        return list(self.bundle.layers)

    def _prompt(self, world: World, text: str) -> str:
        return build_prompt(_PromptItem(world.context_text(), text))  # type: ignore[arg-type]

    def _encode(self, world: World, text: str):
        if self.backend is None:
            return None
        prompt = self._prompt(world, text)
        encoded = self.backend.encode([prompt], keep_tail=True)[0]
        offset = prompt.rfind(text)
        return encoded, offset

    # -- parse selection ---------------------------------------------------
    def _parse_scores(
        self,
        parses: Sequence[Parse],
        encoded,
        offset: int,
    ) -> List[float]:
        """Score each candidate parse by type-probe agreement."""
        assert self.bundle is not None
        layers = self._layer_indices()
        cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        scores: List[float] = []
        for parse in parses:
            total = 0.0
            count = 0
            for span in parse.spans():
                key = (span.start, span.end)
                if key not in cache:
                    cache[key] = pool_span(
                        encoded,
                        offset + parse.tokens[span.start].start,
                        offset + parse.tokens[span.end - 1].end,
                        layers,
                    )
                vector = cache[key]
                if vector is None:
                    continue
                prediction = self.bundle.predict_type(vector[None, :])
                compatible = (
                    prediction["label"] == "other"
                    or prediction["label"] == type_class(span.sem)
                )
                total += (1.0 if compatible else 0.0) * prediction["confidence"]
                count += 1
            scores.append(total / count if count else 0.0)
        return scores

    # -- main entry point --------------------------------------------------
    def ground(
        self,
        text: str,
        world: World,
        use_probes: Optional[bool] = None,
    ) -> GroundingResult:
        """Ground ``text`` against ``world``."""
        config = self.config
        use_probes = config.use_probes if use_probes is None else use_probes
        parse_result = self.parser.parse(text)
        explanation: List[str] = []

        selected: Optional[Parse] = None
        probe_info: Dict[str, Any] = {}
        scores: Dict[str, float] = {}
        spans: List[SpanAnalysis] = []
        encoded = offset = None
        parse_scores: List[float] = []

        if self.backend is not None and self.bundle is not None and use_probes:
            encoded, offset = self._encode(world, text)

        if parse_result.parses and encoded is not None and self.bundle is not None:
            parse_scores = self._parse_scores(parse_result.parses, encoded, offset)
            order = sorted(
                range(len(parse_result.parses)),
                key=lambda i: (-parse_scores[i], i),
            )
            selected = parse_result.parses[order[0]]
            explanation.append(
                f"selected parse {order[0] + 1}/{len(parse_result.parses)} "
                f"(type-probe agreement {parse_scores[order[0]]:.2f})"
            )
        elif parse_result.parses:
            selected = parse_result.parses[0]

        check = CheckResult("ill_typed", None, "no derivation", None)
        if selected is not None:
            term = beta_normalize(selected.term)
            check = world.model.check(term)
            explanation.append(f"logical form: {pretty(term)}")
            explanation.append(
                f"model check: {check.status}"
                + (f" ({check.reason})" if check.reason else "")
            )
        else:
            check = CheckResult(
                "ill_typed", None, f"no derivation ({parse_result.reason})", None
            )
            explanation.append(f"no derivation: {parse_result.reason}")

        # constituent analysis
        if selected is not None:
            spans = self._analyse_spans(selected, world, encoded, offset)

        # probe verdict
        p_true: Optional[float] = None
        if encoded is not None and self.bundle is not None:
            vector = pool_sentence(encoded, self._layer_indices())
            if vector is not None:
                verity = self.bundle.predict_verity(vector[None, :])
                probe_info = verity
                p_true = float(verity["p_true"])

        status, reason, confidence = self._decide(
            check, p_true, selected is not None, parse_result
        )
        scores = self._scores(check, p_true)
        explanation.extend(self._explain_status(status, reason, check, p_true))

        return GroundingResult(
            text=text,
            world_id=world.world_id,
            status=status,
            reason=reason,
            confidence=confidence,
            symbolic=check,
            selected_parse=selected,
            parse_result=parse_result,
            probe=probe_info,
            spans=spans,
            scores=scores,
            explanation=explanation,
            config=config.to_json(),
        )

    # -- pieces ------------------------------------------------------------
    def _analyse_spans(
        self,
        parse: Parse,
        world: World,
        encoded,
        offset: Optional[int],
    ) -> List[SpanAnalysis]:
        analyses: List[SpanAnalysis] = []
        layers = self._layer_indices() if self.bundle else []
        for raw in spans_from_parse(parse, world.model):
            analysis = SpanAnalysis(
                text=raw["text"],
                start=raw["start"],
                end=raw["end"],
                type=raw["type"],
                type_class=raw["type_class"],
                cat=raw["cat"],
                gold_symbol=raw.get("symbol"),
            )
            if encoded is not None and self.bundle is not None and offset is not None:
                vector = pool_span(
                    encoded,
                    offset + parse.tokens[raw["start"]].start,
                    offset + parse.tokens[raw["end"] - 1].end,
                    layers,
                )
                if vector is not None:
                    prediction = self.bundle.predict_type(vector[None, :])
                    analysis.predicted_class = prediction["label"]
                    analysis.type_confidence = prediction["confidence"]
                    analysis.type_compatible = (
                        prediction["label"] == "other"
                        or prediction["label"] == analysis.type_class
                    )
                    candidates = self._candidate_symbols(analysis.type_class, world)
                    analysis.denotation = self.bundle.score_symbols(
                        vector[None, :], candidates
                    )[:3]
            analyses.append(analysis)
        return analyses

    @staticmethod
    def _candidate_symbols(type_class_name: str, world: World) -> List[str]:
        """Symbols of a compatible kind that exist in this world."""
        model: Model = world.model
        entities = [e for e in model.entities if not e.startswith("place_") and model.types.get(e)]
        if type_class_name == "e":
            return entities
        answer: List[str] = []
        for name, type in model.types.items():
            if name in entities:
                continue
            from .types import arity

            n_args = arity(type)
            if type_class_name == "e>t" and n_args == 1:
                answer.append(name)
            elif type_class_name == "e>e>t" and n_args == 2:
                answer.append(name)
        return answer

    def _decide(
        self,
        check: CheckResult,
        p_true: Optional[float],
        has_parse: bool,
        parse_result: ParseResult,
    ) -> Tuple[str, str, float]:
        threshold = self.config.verity_threshold
        band = self.config.uncertainty_band

        if not has_parse:
            return "unverifiable", f"no_parse:{parse_result.reason}", 0.0
        if check.status == "undefined":
            return "unverifiable", f"undefined:{check.reason}", 0.2
        if check.status in ("unsupported", "ill_typed"):
            return "unverifiable", f"not_interpretable:{check.reason}", 0.2

        truth = bool(check.value)
        if p_true is None:
            return (
                ("supported" if truth else "contradicted"),
                "symbolic_only",
                0.6,
            )
        uncertain = abs(p_true - threshold) <= band and band > 0
        if uncertain:
            return "unverifiable", "probe_uncertain", 0.3
        probe_says_true = p_true >= threshold
        if probe_says_true == truth:
            confidence = 0.5 + 0.5 * (abs(p_true - threshold) / max(threshold, 1 - threshold))
            return (
                ("supported" if truth else "contradicted"),
                "symbolic_and_probe_agree",
                round(min(1.0, confidence), 3),
            )
        if self.config.disagreement_policy == "abstain":
            return "unverifiable", "symbolic_neural_disagreement", 0.35
        # Trust the exact checker, but mark the claim as low confidence: the
        # probe disagreement is evidence that the parse or the world model does
        # not match the model's own reading of the text.
        return (
            ("supported" if truth else "contradicted"),
            "symbolic_probe_disagreement",
            0.55,
        )

    @staticmethod
    def _scores(check: CheckResult, p_true: Optional[float]) -> Dict[str, float]:
        if check.status == "true":
            symbolic_error = 0.0
        elif check.status == "false":
            symbolic_error = 1.0
        else:
            symbolic_error = 0.5
        neural_error = 0.5 if p_true is None else float(1.0 - p_true)
        if check.status == "true":
            support = 0.5 + 0.5 * (p_true if p_true is not None else 0.5)
        elif check.status == "false":
            support = 0.5 * (p_true if p_true is not None else 0.5)
        else:
            support = 0.5 * (p_true if p_true is not None else 0.5)
        return {
            "symbolic_error": float(symbolic_error),
            "neural_error": float(neural_error),
            "combined_error": float(1.0 - support),
            "p_true": float(p_true) if p_true is not None else -1.0,
        }

    @staticmethod
    def _explain_status(
        status: str, reason: str, check: CheckResult, p_true: Optional[float]
    ) -> List[str]:
        lines: List[str] = []
        if status == "supported":
            lines.append("the claim is entailed by the world model")
        elif status == "contradicted":
            lines.append("the claim is false in the world model")
        else:
            lines.append(f"no verdict ({reason})")
        if p_true is not None:
            lines.append(f"probe p(true) = {p_true:.3f}")
        return lines


@dataclass
class _PromptItem:
    """Minimal duck-typed dataset item so the prompt format stays in one place."""

    context: str
    claim: str
