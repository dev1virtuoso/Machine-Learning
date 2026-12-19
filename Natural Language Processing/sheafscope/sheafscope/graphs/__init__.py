"""Text -> graph construction layers.

Two graphs are built here, both as plain :class:`~sheafscope.core.types.SheafGraph`
instances (no linear algebra):

:mod:`sheafscope.graphs.text`
    Stdlib-only segmentation, negation, entity and number utilities returning
    character-offset :class:`~sheafscope.core.types.Span` values.
:mod:`sheafscope.graphs.views`
    The *view sheaf*: one question presented under different paraphrases,
    sampled answers and (optionally) chain-of-thought prompting.
:mod:`sheafscope.graphs.claims`
    The *claim sheaf*: atomic claims extracted per sample, then aligned across
    samples into support groups and contradiction pairs.

Typical use::

    from sheafscope.graphs import build_views, ViewConfig, extract_claims, build_claim_graph

    views = build_views(backend, "What is the capital of France?")
    claims = [extract_claims(s, sample=i) for i, s in enumerate(answers)]
    graph = build_claim_graph(claims, embeddings)
"""

from __future__ import annotations

from sheafscope.core.types import Span
from sheafscope.graphs.claims import (
    Claim,
    ClaimGraph,
    ClaimGroup,
    build_claim_graph,
    extract_claims,
)
from sheafscope.graphs.text import (
    claim_spans,
    detect_polarity,
    extract_entities,
    extract_numbers,
    find_subspan,
    normalize_whitespace,
    sentence_of,
    split_sentences,
    token_estimate,
)
from sheafscope.graphs.views import ViewConfig, ViewNode, ViewSet, build_views

__all__ = [
    # core span type (re-exported for convenience)
    "Span",
    # text utilities
    "split_sentences",
    "claim_spans",
    "token_estimate",
    "detect_polarity",
    "extract_entities",
    "extract_numbers",
    "normalize_whitespace",
    "find_subspan",
    "sentence_of",
    # view sheaf
    "ViewNode",
    "ViewSet",
    "ViewConfig",
    "build_views",
    # claim sheaf
    "Claim",
    "ClaimGroup",
    "ClaimGraph",
    "extract_claims",
    "build_claim_graph",
]
