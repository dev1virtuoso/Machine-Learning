"""Coherence-guided repair.

Detection alone changes nothing.  The repair loop closes the circle: its
objective *is* the sheaf energy, so "improve the answer" has a precise meaning
instead of a vibes-based self-critique.

Strategy
--------
1.  Analyse the response and extract the localised failures that fall inside it
    (claim disagreement, polarity conflicts, representational instability).
2.  Build a targeted critique prompt naming the conflicting spans.
3.  Sample ``candidates`` rewrites, score every candidate with the same sheaf
    machinery, keep the lowest-energy one.
4.  Accept only if the score improves by ``min_improvement`` (or the decision
    level improves); otherwise fall back to plain regeneration and finally give
    up, returning the original response untouched.

The loop is bounded, deterministic given a seed, and never silently degrades
quality: if no candidate beats the original, the original is returned and
``accepted`` is ``False``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from sheafscope.analysis.analyzer import CoherenceAnalyzer
from sheafscope.analysis.report import CoherenceReport, Failure
from sheafscope.core.errors import CapabilityError, ConfigurationError

logger = logging.getLogger("sheafscope.repair")

TARGETED_TEMPLATE = """You are revising an answer so that it is fully self-consistent.

QUESTION:
{question}

CURRENT ANSWER:
{response}

DETECTED INCONSISTENCIES:
{critique}

Rewrite the answer so that every statement agrees with every other statement and \
with the question. Preserve the answer's information and length. Output only the \
revised answer, with no preamble and no explanation of the changes."""

REGENERATE_TEMPLATE = """Answer the following question accurately and consistently.

QUESTION:
{question}"""

BEST_OF_TEMPLATE = "{prompt}"


@dataclass
class RepairConfig:
    """Bounds and strategy for the repair loop."""

    rounds: int = 2
    candidates: int = 3
    strategy: str = "targeted"  # targeted | regenerate | best_of
    temperature: float = 0.7
    max_new_tokens: int = 320
    min_improvement: float = 0.02
    stop_when_coherent: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.strategy not in {"targeted", "regenerate", "best_of"}:
            raise ConfigurationError(f"unknown repair strategy {self.strategy!r}")
        if self.rounds < 1:
            raise ConfigurationError("rounds must be >= 1")
        if self.candidates < 1:
            raise ConfigurationError("candidates must be >= 1")


@dataclass
class RepairAttempt:
    """One candidate evaluated during the loop."""

    round: int
    strategy: str
    text: str
    score: float
    level: str
    accepted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "strategy": self.strategy,
            "text": self.text,
            "score": self.score,
            "level": self.level,
            "accepted": self.accepted,
        }


@dataclass
class RepairResult:
    """Outcome of a repair run."""

    accepted: bool
    original: str
    repaired: str
    before: CoherenceReport
    after: CoherenceReport
    attempts: list[RepairAttempt] = field(default_factory=list)
    strategy: str = "targeted"
    reason: str = ""
    elapsed_ms: float = 0.0

    @property
    def changed(self) -> bool:
        return self.repaired.strip() != self.original.strip()

    @property
    def score_delta(self) -> float:
        return self.after.score - self.before.score

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "changed": self.changed,
            "original": self.original,
            "repaired": self.repaired,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "attempts": [a.to_dict() for a in self.attempts],
            "strategy": self.strategy,
            "reason": self.reason,
            "score_delta": self.score_delta,
            "elapsed_ms": self.elapsed_ms,
        }

    def summary(self) -> str:
        return (
            f"repair: {self.before.level} {self.before.score:.3f} -> "
            f"{self.after.level} {self.after.score:.3f} "
            f"({'accepted' if self.accepted else 'rejected'}, {len(self.attempts)} candidates, "
            f"{self.elapsed_ms:.0f} ms)"
        )


class CoherenceRepairer:
    """Repair incoherent responses by minimising sheaf energy.

    Parameters
    ----------
    analyzer:
        A configured :class:`~sheafscope.analysis.analyzer.CoherenceAnalyzer`.
    config:
        :class:`RepairConfig`.
    """

    def __init__(self, analyzer: CoherenceAnalyzer, config: RepairConfig | None = None) -> None:
        if analyzer is None:
            raise ConfigurationError("an analyzer is required")
        self.analyzer = analyzer
        self.config = config or RepairConfig()
        if "generate" not in analyzer.backend.info.capabilities:
            raise CapabilityError("repair requires a backend with the 'generate' capability")

    # ------------------------------------------------------------------ public
    def repair(
        self,
        prompt: str,
        response: str,
        *,
        context: str | None = None,
        config: RepairConfig | None = None,
    ) -> RepairResult:
        """Attempt to produce a more coherent response."""
        cfg = config or self.config
        started = time.perf_counter()
        before = self.analyzer.analyze(prompt, response, context=context)

        if before.level == "coherent":
            return RepairResult(
                accepted=True,
                original=response,
                repaired=response,
                before=before,
                after=before,
                strategy=cfg.strategy,
                reason="already_coherent",
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        best_report = before
        best_response = response
        attempts: list[RepairAttempt] = []
        reason = "no_improvement"
        accepted = False

        critique = self._critique(before)
        for round_index in range(cfg.rounds):
            strategies: Sequence[str]
            if cfg.strategy == "targeted":
                strategies = ["targeted", "regenerate"]
            else:
                strategies = [cfg.strategy]
            improved_this_round = False
            for strategy in strategies:
                candidates = self._candidates(
                    prompt, best_response, context, critique, strategy, cfg
                )
                for text in candidates:
                    if not text.strip() or text.strip() == best_response.strip():
                        continue
                    try:
                        report = self.analyzer.analyze(prompt, text, context=context)
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.warning("candidate analysis failed: %s", exc)
                        continue
                    attempt = RepairAttempt(
                        round=round_index,
                        strategy=strategy,
                        text=text,
                        score=report.score,
                        level=report.level,
                    )
                    attempts.append(attempt)
                    if self._is_better(report, best_report, cfg):
                        candidate_before = best_report
                        best_report = report
                        best_response = text
                        attempt.accepted = True
                        improved_this_round = True
                        accepted = True
                        reason = f"improved_{strategy}"
                        logger.info(
                            "round %d %s: %.3f -> %.3f", round_index, strategy,
                            candidate_before.score, report.score,
                        )
            if not improved_this_round:
                reason = "no_improvement"
                break
            if cfg.stop_when_coherent and best_report.level == "coherent":
                reason = "coherent_reached"
                break

        return RepairResult(
            accepted=accepted,
            original=response,
            repaired=best_response,
            before=before,
            after=best_report,
            attempts=attempts,
            strategy=cfg.strategy,
            reason=reason,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    def best_of(
        self,
        prompt: str,
        *,
        n: int | None = None,
        context: str | None = None,
        max_new_tokens: int | None = None,
    ) -> tuple[str, CoherenceReport, list[CoherenceReport]]:
        """Coherence-guided selection over ``n`` fresh samples.

        This is the cheapest useful deployment mode: sample several answers and
        keep the one whose meaning glues together best.  Returns
        ``(best_text, best_report, all_reports)``.
        """
        cfg = self.config
        n = n or cfg.candidates
        gens = self.analyzer.backend.generate(
            prompt,
            max_new_tokens=max_new_tokens or cfg.max_new_tokens,
            temperature=cfg.temperature,
            n=n,
            seed=cfg.seed,
            system=self.analyzer.config.system,
        )
        best_text, best_report, reports = "", None, []
        for gen in gens:
            text = gen.text
            if not text.strip():
                continue
            report = self.analyzer.analyze(prompt, text, context=context)
            reports.append(report)
            if best_report is None or report.score < best_report.score:
                best_text, best_report = text, report
        if best_report is None:
            raise CapabilityError("the backend produced no usable samples")
        return best_text, best_report, reports

    # ------------------------------------------------------------------ internals
    def _is_better(self, candidate: CoherenceReport, current: CoherenceReport, cfg: RepairConfig) -> bool:
        if candidate.level == "coherent" and current.level != "coherent":
            return True
        # Block a clear regression even if the score dips slightly by noise.
        if candidate.level == "incoherent" and current.level == "coherent":
            return False
        return candidate.score <= current.score - cfg.min_improvement

    def _critique(self, report: CoherenceReport) -> str:
        """Turn localised failures into an instruction for the rewriter."""
        points: list[str] = []
        for failure in report.failures:
            if failure.source not in {"response", "sample", "claim"}:
                continue
            where = (failure.span.text if failure.span else failure.text).strip()
            where = " ".join(where.split())
            if not where:
                continue
            if len(where) > 220:
                where = where[:217] + "..."
            against = failure.detail.get("against")
            if against:
                points.append(f'- "{where}" conflicts with "{against}"')
            elif failure.kind.startswith("claim"):
                points.append(
                    f'- the claim "{where}" is not stable across independent answers '
                    f"(support {failure.detail.get('support', '?')}/{failure.detail.get('members', '?')})"
                )
            elif failure.kind == "polarity_conflict":
                points.append(f'- "{where}" asserts the opposite of another statement')
            else:
                points.append(f"- the statement \"{where}\" is inconsistent with the rest")
            if len(points) >= 4:
                break
        if not points:
            points.append("- internal statements disagree with one another")
        return "\n".join(points)

    def _candidates(
        self,
        prompt: str,
        response: str,
        context: str | None,
        critique: str,
        strategy: str,
        cfg: RepairConfig,
    ) -> list[str]:
        question = f"{context.strip()}\n\n{prompt.strip()}" if context else prompt.strip()
        if strategy == "targeted":
            text = TARGETED_TEMPLATE.format(question=question, response=response, critique=critique)
        elif strategy == "regenerate":
            text = REGENERATE_TEMPLATE.format(question=question)
        else:  # best_of
            text = BEST_OF_TEMPLATE.format(prompt=question)
        try:
            gens = self.analyzer.backend.generate(
                text,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature if strategy != "best_of" else 0.8,
                n=cfg.candidates,
                seed=cfg.seed,
                system=self.analyzer.config.system,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("candidate generation failed: %s", exc)
            return []
        return [_clean(g.text) for g in gens if g.text and g.text.strip()]


def _clean(text: str) -> str:
    """Strip common chat-model packaging from a rewrite."""
    out = text.strip()
    for prefix in (
        "Revised answer:",
        "Revised answer",
        "Here is the revised answer:",
        "Answer:",
        "Sure, here is the revised answer:",
    ):
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix) :].strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in {'"', "'"}:
        out = out[1:-1].strip()
    return out


def repair_many(
    repairer: CoherenceRepairer,
    traces: Sequence[Mapping[str, str]],
    *,
    config: RepairConfig | None = None,
) -> list[RepairResult]:
    """Repair a batch of ``{"prompt","response","context"?}`` records."""
    return [
        repairer.repair(
            trace["prompt"], trace["response"], context=trace.get("context"), config=config
        )
        for trace in traces
    ]
