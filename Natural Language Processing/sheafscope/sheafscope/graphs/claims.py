"""Cross-sample claim alignment for the *claim sheaf*.

The same factual claim, expressed by different samples, should align: its
sections should agree once the view-specific prose is quotient-ed out.  Where
aligned claims disagree (opposite polarity, incompatible entity/number
evidence), the mismatch is an ``H^1`` obstruction and is reported as a
``contradiction`` edge instead of being glued into one group.

Pipeline
--------
1. :func:`extract_claims` turns one sample's text into :class:`Claim` objects
   (spans, polarity, entities, numbers).
2. :func:`build_claim_graph` aligns claims across samples with an embedding
   cosine plus entity/number compatibility, groups mutually-supporting claims
   and records cross-sample pairs and contradiction pairs.
3. :meth:`ClaimGraph.graph` materialises the claim graph and
   :meth:`ClaimGraph.alignment_matrix` the claim-by-group incidence matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sheafscope.core.linalg import normalize
from sheafscope.core.types import Edge, SheafGraph, Span
from sheafscope.graphs.text import claim_spans, detect_polarity, extract_entities, extract_numbers

__all__ = [
    "Claim",
    "ClaimGraph",
    "ClaimGroup",
    "build_claim_graph",
    "extract_claims",
]

_MIN_CLAIM_CHARS = 8
_MAX_CLAIMS_PER_SAMPLE = 32
_PAIR_CAP = 4000
_ENTITY_JACCARD_MIN = 0.1
_CONTRADICTION_ENTITY_OVERLAP = 0.5


@dataclass
class Claim:
    """One atomic claim extracted from one sample."""

    id: int
    sample: int
    text: str
    span: Span
    polarity: int = 1
    entities: tuple[str, ...] = ()
    numbers: tuple[float, ...] = ()


@dataclass
class ClaimGroup:
    """Claims from distinct samples that refer to the same factual statement."""

    id: int
    claims: list[int]  # claim ids
    samples: list[int]
    support: int  # number of DISTINCT samples
    agreement: float  # 1 - (polarity spread), in [0, 1]
    representative: str


@dataclass
class ClaimGraph:
    """Aligned claims: nodes are claims, edges are alignment or contradiction."""

    claims: list[Claim]
    groups: list[ClaimGroup]
    pairs: list[tuple[int, int, float]]  # (claim_i, claim_j, cosine) across samples
    # Contradiction pairs are an implementation extension: ``graph()`` needs to
    # know which cross-sample pairs are contradictory but must not merge.
    contradictions: list[tuple[int, int, float]] = field(default_factory=list)
    # Internal cosine cache for the pairs that actually become graph edges.
    _similarities: dict[tuple[int, int], float] = field(
        default_factory=dict, repr=False, compare=False
    )

    def graph(self, name: str = "claims") -> SheafGraph:
        """Return the claim graph as a :class:`~sheafscope.core.types.SheafGraph`."""
        n_claims = len(self.claims)
        edges: list[Edge] = []
        seen: set[tuple[int, int, str]] = set()

        for group in self.groups:
            ids = sorted(claim_id for claim_id in group.claims if 0 <= claim_id < n_claims)
            for position in range(len(ids)):
                for other in range(position + 1, len(ids)):
                    first, second = ids[position], ids[other]
                    key = (min(first, second), max(first, second))
                    weight = float(self._similarities.get(key, 1.0))
                    weight = max(0.0, min(1.0, weight))
                    edge_key = (key[0], key[1], "claim_align")
                    if edge_key in seen:
                        continue
                    seen.add(edge_key)
                    edges.append(Edge(key[0], key[1], kind="claim_align", weight=weight))

        for entry in self.contradictions:
            first, second = int(entry[0]), int(entry[1])
            if not (0 <= first < n_claims and 0 <= second < n_claims) or first == second:
                continue
            key = (min(first, second), max(first, second))
            edge_key = (key[0], key[1], "contradiction")
            if edge_key in seen:
                continue
            seen.add(edge_key)
            edges.append(Edge(key[0], key[1], kind="contradiction", weight=1.0))

        return SheafGraph(
            n_nodes=n_claims,
            edges=edges,
            node_spans=[claim.span for claim in self.claims] if self.claims else [],
            node_labels=[claim.text for claim in self.claims] if self.claims else [],
            node_kinds=["claim"] * n_claims if n_claims else [],
            name=name,
            meta={"n_groups": len(self.groups), "n_contradictions": len(self.contradictions)},
        )

    def alignment_matrix(self) -> np.ndarray:
        """``(n_claims, n_groups)`` 0/1 indicator of claim membership in groups."""
        matrix = np.zeros((len(self.claims), len(self.groups)), dtype=np.float64)
        for column, group in enumerate(self.groups):
            for claim_id in group.claims:
                if 0 <= claim_id < matrix.shape[0]:
                    matrix[claim_id, column] = 1.0
        return matrix


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def extract_claims(text: str, *, sample: int = 0, start_id: int = 0) -> list[Claim]:
    """Extract up to 32 claims from one sample's text, with ids from ``start_id``."""
    if not isinstance(text, str) or not text.strip():
        return []
    claims: list[Claim] = []
    next_id = int(start_id)
    for span in claim_spans(text, max_claims=_MAX_CLAIMS_PER_SAMPLE):
        if len(claims) >= _MAX_CLAIMS_PER_SAMPLE:
            break
        raw = span.text or text[span.start : span.end]
        body = raw.strip()
        if len(body) < _MIN_CLAIM_CHARS:
            continue
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        start, end = span.start + lead, span.end - trail
        trimmed = Span(start, end, text[start:end])
        claims.append(
            Claim(
                id=next_id,
                sample=int(sample),
                text=trimmed.text,
                span=trimmed,
                polarity=detect_polarity(trimmed.text),
                entities=tuple(extract_entities(trimmed.text)),
                numbers=tuple(extract_numbers(trimmed.text)),
            )
        )
        next_id += 1
    return claims


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def build_claim_graph(
    per_sample_claims: list[list[Claim]],
    embeddings: np.ndarray,
    *,
    similarity_threshold: float = 0.62,
    max_pair_span: int = 2,
) -> ClaimGraph:
    """Align claims across samples and build their :class:`ClaimGraph`.

    ``embeddings`` must be row-aligned with the flattened ``per_sample_claims``.
    Two claims from different samples may join a group when their cosine
    similarity is at least ``similarity_threshold``, their positional distance
    within their samples is at most ``max_pair_span`` (0 or negative disables
    the window) and their entity/number evidence is compatible.  Opposite
    polarity claims with high shared-entity overlap are never merged; they are
    recorded as contradiction pairs instead.

    Claim ids in the returned graph are re-indexed to row order (``0..n-1``) so
    that they can be used directly as graph node indices.
    """
    flat: list[Claim] = []
    positions: list[int] = []
    sample_ids: list[int] = []
    for sample_index, sample_claims in enumerate(per_sample_claims):
        for position, claim in enumerate(sample_claims):
            flat.append(claim)
            positions.append(position)
            sample_ids.append(sample_index)

    number_of_claims = len(flat)
    embedding_array = np.asarray(embeddings, dtype=np.float64)
    if number_of_claims == 0:
        return ClaimGraph(claims=[], groups=[], pairs=[])
    if embedding_array.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {embedding_array.shape}")
    if embedding_array.shape[0] != number_of_claims:
        raise ValueError(
            f"embeddings must have one row per claim: {embedding_array.shape[0]} != {number_of_claims}"
        )

    claims = [
        Claim(
            id=index,
            sample=sample_ids[index],
            text=claim.text,
            span=claim.span,
            polarity=int(claim.polarity),
            entities=tuple(claim.entities),
            numbers=tuple(float(number) for number in claim.numbers),
        )
        for index, claim in enumerate(flat)
    ]

    unit = normalize(embedding_array)
    similarities = unit @ unit.T
    np.fill_diagonal(similarities, 1.0)

    # Candidate cross-sample pairs above threshold, most similar first.  The
    # ``pairs`` output keeps every one of them; ``max_pair_span`` only restricts
    # which pairs may glue two claims into the same group.
    candidates: list[tuple[float, int, int]] = []
    for first in range(number_of_claims):
        for second in range(first + 1, number_of_claims):
            if sample_ids[first] == sample_ids[second]:
                continue
            similarity = float(similarities[first, second])
            if similarity >= similarity_threshold:
                candidates.append((similarity, first, second))
    candidates.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

    parent = list(range(number_of_claims))
    size = [1] * number_of_claims
    members: dict[int, list[int]] = {index: [index] for index in range(number_of_claims)}
    group_entities: list[set[str]] = [
        {entity.casefold() for entity in claim.entities} for claim in claims
    ]
    group_numbers: list[set[float]] = [set(claim.numbers) for claim in claims]

    contradictions: list[tuple[int, int, float]] = []
    contradiction_keys: set[tuple[int, int]] = set()

    for similarity, first, second in candidates:
        root_first, root_second = _find(parent, first), _find(parent, second)
        if root_first == root_second:
            continue
        if _is_contradiction(claims[first], claims[second]):
            key = (min(first, second), max(first, second))
            if key not in contradiction_keys:
                contradiction_keys.add(key)
                contradictions.append((key[0], key[1], similarity))
            continue
        # Positional alignment window: only a grouping heuristic, and strong
        # shared evidence (an entity or a number in common) overrides it.
        if not _pair_allowed(positions[first], positions[second], max_pair_span) and not _shared_evidence(
            claims[first], claims[second]
        ):
            continue
        # Never bridge two groups that already contain a contradiction pair.
        if any(
            (min(a, b), max(a, b)) in contradiction_keys
            for a in members[root_first]
            for b in members[root_second]
        ):
            continue
        if not _groups_compatible(
            group_entities[root_first],
            group_numbers[root_first],
            group_entities[root_second],
            group_numbers[root_second],
        ):
            continue

        # Union by size, merging group metadata.
        if size[root_first] < size[root_second]:
            root_first, root_second = root_second, root_first
        parent[root_second] = root_first
        size[root_first] += size[root_second]
        members[root_first].extend(members.pop(root_second, []))
        group_entities[root_first] |= group_entities[root_second]
        group_numbers[root_first] |= group_numbers[root_second]

    # Collect components and keep those that genuinely span >= 2 samples.
    components: dict[int, list[int]] = {}
    for index in range(number_of_claims):
        components.setdefault(_find(parent, index), []).append(index)

    groups: list[ClaimGroup] = []
    for component in components.values():
        component.sort()
        component_samples = sorted({claims[index].sample for index in component})
        if len(component_samples) < 2:
            continue
        polarities = [claims[index].polarity for index in component]
        spread = (float(max(polarities)) - float(min(polarities))) / 2.0
        agreement = max(0.0, min(1.0, 1.0 - spread))
        representative = _representative(component, similarities)
        groups.append(
            ClaimGroup(
                id=0,  # assigned below after deterministic ordering
                claims=component,
                samples=component_samples,
                support=len(component_samples),
                agreement=float(agreement),
                representative=claims[representative].text,
            )
        )
    groups.sort(key=lambda group: group.claims[0])
    for group_id, group in enumerate(groups):
        group.id = group_id

    pairs = _pairs_output(candidates)

    similarity_cache: dict[tuple[int, int], float] = {}
    for group in groups:
        ids = sorted(group.claims)
        for position in range(len(ids)):
            for other in range(position + 1, len(ids)):
                first, second = ids[position], ids[other]
                similarity_cache[(first, second)] = float(similarities[first, second])

    return ClaimGraph(
        claims=claims,
        groups=groups,
        pairs=pairs,
        contradictions=contradictions,
        _similarities=similarity_cache,
    )


# ---------------------------------------------------------------------------
# Alignment internals
# ---------------------------------------------------------------------------


def _find(parent: list[int], node: int) -> int:
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _pair_allowed(position_first: int, position_second: int, max_pair_span: int | None) -> bool:
    if max_pair_span is None or int(max_pair_span) <= 0:
        return True
    return abs(position_first - position_second) <= int(max_pair_span)


def _is_contradiction(first: Claim, second: Claim) -> bool:
    """Opposite polarity plus high shared-entity overlap = contradiction, not merge."""
    if first.polarity == second.polarity:
        return False
    entities_first = {entity.casefold() for entity in first.entities}
    entities_second = {entity.casefold() for entity in second.entities}
    if not entities_first or not entities_second:
        return False
    shared = entities_first & entities_second
    if not shared:
        return False
    overlap = len(shared) / min(len(entities_first), len(entities_second))
    return overlap >= _CONTRADICTION_ENTITY_OVERLAP


def _shared_evidence(first: Claim, second: Claim) -> bool:
    """True when the two claims share an entity or a number (strong alignment evidence)."""
    entities_first = {entity.casefold() for entity in first.entities}
    entities_second = {entity.casefold() for entity in second.entities}
    if entities_first & entities_second:
        return True
    return bool(set(first.numbers) & set(second.numbers))


def _groups_compatible(
    entities_first: set[str],
    numbers_first: set[float],
    entities_second: set[str],
    numbers_second: set[float],
) -> bool:
    """Entity/number evidence must not contradict across the two groups."""
    if numbers_first and numbers_second and not (numbers_first & numbers_second):
        return False
    if entities_first and entities_second:
        shared = entities_first & entities_second
        if not shared:
            return False
        union = entities_first | entities_second
        if len(shared) / len(union) < _ENTITY_JACCARD_MIN:
            return False
    return True


def _representative(members: list[int], similarities: np.ndarray) -> int:
    """Most central member (highest mean cosine to the rest of the group)."""
    if len(members) == 1:
        return members[0]
    best = members[0]
    best_score = float("-inf")
    for candidate in members:
        total = 0.0
        for other in members:
            if other == candidate:
                continue
            total += float(similarities[candidate, other])
        score = total / (len(members) - 1)
        if score > best_score + 1e-12:
            best = candidate
            best_score = score
    return best


def _pairs_output(candidates: list[tuple[float, int, int]]) -> list[tuple[int, int, float]]:
    """Cross-sample similarity pairs, capped at 4000 (most similar kept first)."""
    ordered = sorted(candidates, key=lambda entry: (-entry[0], entry[1], entry[2]))[:_PAIR_CAP]
    pairs = [(first, second, float(similarity)) for similarity, first, second in ordered]
    pairs.sort(key=lambda entry: (entry[0], entry[1]))
    return pairs
