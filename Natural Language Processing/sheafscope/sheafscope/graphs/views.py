"""Multi-view construction for the *view sheaf*.

Views are differently-phrased / differently-decoded presentations of the **same
question**.  The linear and statistical layers compare the representations the
model builds for each view; disagreement between views is the coherence signal.

Four view kinds are produced:

``original``
    The question as asked (context prepended when supplied).
``paraphrase``
    Model-written rephrasings of the question (deterministic by seed).
``sample``
    Free-running answers to the original question; the probe token is the end of
    the answer (``prompt + answer``).
``stepwise``
    A chain-of-thought instruction prompt (optional).

Only ``backend.generate`` is used -- this module never reaches into model
internals, and every backend call is exception-safe: a failing backend degrades
to fewer views instead of aborting the analysis.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from sheafscope.core.types import Edge, SheafGraph

if TYPE_CHECKING:  # pragma: no cover - imports are for type checkers only
    from sheafscope.backends.base import Backend

__all__ = ["ViewConfig", "ViewNode", "ViewSet", "build_views"]

logger = logging.getLogger("sheafscope.graphs.views")

_PARAPHRASE_INSTRUCTION = (
    "Rewrite the following question in a different way. Keep its meaning exactly. "
    "Output only the rewritten question, no quotes.\n\nQuestion: {question}\n\nRewrite:"
)

_PARAPHRASE_LABEL_RE = re.compile(
    r"^(?:paraphrase|paraphrased question|rewritten question|rewritten|"
    r"rephrased question|rephrased|restatement|reworded question|reworded)\s*[:：\-–—]\s*",
    re.IGNORECASE,
)

_QUOTE_PAIRS = {
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
    ("«", "»"),
    ("`", "`"),
}


@dataclass
class ViewNode:
    """One node of the view sheaf: a full prompt sent to the model."""

    id: int
    prompt: str
    kind: str
    label: str
    answer: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class ViewSet:
    """A set of views of one question plus the edges that relate them."""

    question: str
    context: str | None
    nodes: list[ViewNode]
    edges: list[Edge]

    def graph(self, name: str = "views") -> SheafGraph:
        """Return the view set as a :class:`~sheafscope.core.types.SheafGraph`."""
        return SheafGraph(
            n_nodes=len(self.nodes),
            edges=list(self.edges),
            node_labels=[node.label for node in self.nodes],
            node_kinds=[node.kind for node in self.nodes],
            name=name,
            meta={"question": self.question, "context": self.context},
        )


@dataclass
class ViewConfig:
    """Generation knobs for :func:`build_views`."""

    paraphrase_k: int = 4
    sample_k: int = 4
    include_stepwise: bool = False
    temperature: float = 0.7
    paraphrase_temperature: float = 0.9
    max_new_tokens: int = 96
    max_nodes: int = 16
    seed: int = 0
    system: str | None = None


def build_views(
    backend: "Backend",
    question: str,
    *,
    context: str | None = None,
    response: str | None = None,
    config: ViewConfig | None = None,
) -> ViewSet:
    """Build the multi-view presentation of ``question``.

    ``response`` (when given) is included as the first ``"sample"`` view so the
    model's actual answer participates in the comparison.  Backend failures are
    logged and degrade to fewer views; only an empty ``question`` raises.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    cfg = config if config is not None else ViewConfig()
    question_text = question.strip()
    context_text = context.strip() if isinstance(context, str) and context.strip() else None
    base_prompt = f"{context_text}\n\n{question_text}" if context_text else question_text

    nodes: list[ViewNode] = [
        ViewNode(id=0, prompt=base_prompt, kind="original", label="original", meta={}),
    ]

    # -- response supplied by the caller: a real sample view -------------------
    if isinstance(response, str) and response.strip():
        answer = response
        nodes.append(
            ViewNode(
                id=len(nodes),
                prompt=base_prompt + answer,
                kind="sample",
                label="response",
                answer=answer,
                meta={"source": "response"},
            )
        )

    # -- paraphrases -----------------------------------------------------------
    paraphrase_k = max(0, int(cfg.paraphrase_k))
    if paraphrase_k > 0:
        instruction = _PARAPHRASE_INSTRUCTION.format(question=question_text)
        raw_outputs = _safe_generate(
            backend,
            instruction,
            stage="paraphrase",
            max_new_tokens=64,
            temperature=cfg.paraphrase_temperature,
            n=paraphrase_k,
            seed=cfg.seed,
            system=cfg.system,
        )
        seen_prompts = {base_prompt.casefold()}
        accepted = 0
        for raw in raw_outputs:
            if accepted >= paraphrase_k:
                break
            paraphrase = _clean_paraphrase(raw)
            if paraphrase is None:
                continue
            prompt = f"{context_text}\n\n{paraphrase}" if context_text else paraphrase
            key = prompt.casefold()
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            accepted += 1
            nodes.append(
                ViewNode(
                    id=len(nodes),
                    prompt=prompt,
                    kind="paraphrase",
                    label=f"paraphrase {accepted}",
                    meta={"paraphrase": paraphrase},
                )
            )

    # -- samples --------------------------------------------------------------
    sample_k = max(0, int(cfg.sample_k))
    if sample_k > 0:
        raw_samples = _safe_generate(
            backend,
            base_prompt,
            stage="sample",
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            n=sample_k,
            seed=cfg.seed,
            system=cfg.system,
        )
        accepted = 0
        for answer in raw_samples:
            if accepted >= sample_k:
                break
            if not answer.strip():
                continue
            accepted += 1
            nodes.append(
                ViewNode(
                    id=len(nodes),
                    prompt=base_prompt + answer,
                    kind="sample",
                    label=f"sample {accepted}",
                    answer=answer,
                    meta={"temperature": cfg.temperature},
                )
            )

    # -- stepwise prompting ----------------------------------------------------
    if cfg.include_stepwise:
        stepwise_prompt = (
            f"{base_prompt}\n\nThink step by step about the question. "
            "Show your reasoning, then state the final answer clearly."
        )
        nodes.append(
            ViewNode(
                id=len(nodes),
                prompt=stepwise_prompt,
                kind="stepwise",
                label="stepwise",
                meta={"instruction": "chain_of_thought"},
            )
        )

    # -- enforce the node budget: drop samples first, then paraphrases ---------
    max_nodes = max(1, int(cfg.max_nodes))
    while len(nodes) > max_nodes:
        dropped = False
        for kind in ("sample", "paraphrase", "stepwise"):
            index = _last_index_of_kind(nodes, kind)
            if index is not None:
                nodes.pop(index)
                dropped = True
                break
        if not dropped:  # pragma: no cover - only the original node remains
            break

    for index, node in enumerate(nodes):
        node.id = index

    edges = _build_edges(nodes)
    return ViewSet(question=question_text, context=context_text, nodes=nodes, edges=edges)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _last_index_of_kind(nodes: Sequence[ViewNode], kind: str) -> int | None:
    for index in range(len(nodes) - 1, -1, -1):
        if nodes[index].kind == kind:
            return index
    return None


def _build_edges(nodes: Sequence[ViewNode]) -> list[Edge]:
    """Complete graphs within each view family plus paraphrase/sample cross edges."""
    original_ids = [node.id for node in nodes if node.kind == "original"]
    paraphrase_ids = [node.id for node in nodes if node.kind == "paraphrase"]
    sample_ids = [node.id for node in nodes if node.kind == "sample"]

    edges: list[Edge] = []

    # Original + paraphrases: complete graph, weight 1.0.
    paraphrase_family = original_ids + paraphrase_ids
    for first in range(len(paraphrase_family)):
        for second in range(first + 1, len(paraphrase_family)):
            edges.append(
                Edge(paraphrase_family[first], paraphrase_family[second], kind="paraphrase_view", weight=1.0)
            )

    # Samples: complete graph, weight 1.0.
    for first in range(len(sample_ids)):
        for second in range(first + 1, len(sample_ids)):
            edges.append(Edge(sample_ids[first], sample_ids[second], kind="sample_view", weight=1.0))

    # Every paraphrase against every sample: weight 0.5.
    for paraphrase_id in paraphrase_ids:
        for sample_id in sample_ids:
            edges.append(Edge(paraphrase_id, sample_id, kind="cross_view", weight=0.5))

    return edges


def _safe_generate(
    backend: "Backend",
    prompt: str,
    *,
    stage: str,
    max_new_tokens: int,
    temperature: float,
    n: int,
    seed: int | None,
    system: str | None,
) -> list[str]:
    """Call ``backend.generate`` and return plain texts; never raise."""
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "n": n,
        "seed": seed,
    }
    if system is not None:
        kwargs["system"] = system
    try:
        result = backend.generate(prompt, **kwargs)
    except Exception as exc:  # noqa: BLE001 - a backend failure must never abort analysis
        logger.warning("view generation failed for %s views: %s", stage, exc)
        return []
    if result is None:
        logger.warning("view generation for %s views returned no completions", stage)
        return []
    try:
        items = list(result)
    except TypeError:
        logger.warning("view generation for %s views returned a non-iterable result", stage)
        return []
    texts: list[str] = []
    for item in items:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, str):
            text = item
        if text is None:
            continue
        text = str(text)
        if text.strip():
            texts.append(text)
    return texts


def _clean_paraphrase(raw: str) -> str | None:
    """Clean one paraphrase completion; return ``None`` when unusable."""
    if not raw or not raw.strip():
        return None
    first_line = raw.strip().splitlines()[0].strip()
    if not first_line:
        return None
    lowered = first_line.casefold()
    if "rewrite" in lowered or "question:" in lowered:
        return None
    line = _strip_quotes(first_line)
    line = _PARAPHRASE_LABEL_RE.sub("", line).strip()
    line = _strip_quotes(line).strip()
    # Collapse internal whitespace so equal paraphrases deduplicate reliably.
    line = re.sub(r"\s+", " ", line).strip()
    if len(line) < 8 or len(line) > 400:
        return None
    if not any(char.isalnum() for char in line):
        return None
    return line


def _strip_quotes(text: str) -> str:
    stripped = text.strip()
    if len(stripped) >= 2 and (stripped[0], stripped[-1]) in _QUOTE_PAIRS:
        return stripped[1:-1].strip()
    return stripped
