"""A chart parser for the applicative fragment of the Lambek calculus.

The grammar has exactly two binary rules -- forward and backward application --
plus one unary rule (object type-shift).  By the Curry--Howard--Lambek
correspondence each derivation is a proof of a sequent

    x1:C1, ..., xn:Cn  |-  s

and the proof term is a typed lambda term.  Parsing therefore *is* proof
search: the chart is a memoised decision procedure for the implicational
fragment, and different parses are different proofs.

Design notes
------------
* Complexity is O(n^3 * |G|) in the worst case for sentences of length n, but
  because the only rules are application (no composition, no permutation) the
  chart stays small for the short sentences this system targets.
* A cell stores at most one node per (category, alpha-equivalence class of its
  proof term) pair.  This merges derivations that differ only in how they were
  bracketed but denote the same function, which is exactly the right notion of
  ambiguity for semantics.
* Unary closing (object shift) runs to a fixed point after every combination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .cats import Cat, parse_cat
from .lexicon import LexEntry, Lexicon
from .morph import verb_lemmas
from .terms import App, Lam, Term, Var, alpha_key, beta_normalize, pretty
from .types import E, T, Type, type_class

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*|[0-9]+|[.,!?;:]")

SENTENCE_END = {".", "?", "!"}
SKIPPED = {",", ";", ":"}


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    norm: str


def tokenize_with_offsets(text: str) -> List[Token]:
    """Tokenise ``text`` into words with character offsets.

    Punctuation is dropped from the sequence but kept out of the way of
    offsets, so a word's span always refers to the original string.
    """
    tokens: List[Token] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if piece in SENTENCE_END or piece in SKIPPED:
            continue
        tokens.append(
            Token(
                text=piece,
                start=match.start(),
                end=match.end(),
                norm=piece.lower(),
            )
        )
    return tokens


# ---------------------------------------------------------------------------
# Derivation trees
# ---------------------------------------------------------------------------


@dataclass
class Node:
    """One chart item: a category, its proof term, and the span it covers."""

    cat: Cat
    term: Term
    start: int
    end: int
    rule: str
    children: Tuple["Node", ...] = ()
    unary: int = 0

    @property
    def key(self) -> Tuple[Cat, str]:
        return (self.cat, alpha_key(self.term))

    @property
    def cost(self) -> Tuple[int, int, int]:
        return (self.unary, len(alpha_key(self.term)), self.cat.depth())


@dataclass
class SpanPrediction:
    """A constituent boundary together with its category and semantic type."""

    start: int
    end: int
    text: str
    cat: Cat
    rule: str

    @property
    def sem(self) -> Type:
        return self.cat.sem


@dataclass
class Parse:
    """A complete derivation of the sentence."""

    text: str
    tokens: List[Token]
    root: Node
    rules: Dict[str, int]

    @property
    def term(self) -> Term:
        return self.root.term

    @property
    def sem_type(self) -> Type:
        return self.root.cat.sem

    @property
    def cost(self) -> Tuple[int, int, int]:
        return self.root.cost

    def spans(self) -> List[SpanPrediction]:
        """All constituents of the derivation, largest first."""
        seen: Dict[Tuple[int, int, str], SpanPrediction] = {}

        def walk(node: Node) -> None:
            key = (node.start, node.end, str(node.cat))
            if key not in seen:
                surface = self.surface(node.start, node.end)
                seen[key] = SpanPrediction(
                    start=node.start,
                    end=node.end,
                    text=surface,
                    cat=node.cat,
                    rule=node.rule,
                )
            for child in node.children:
                walk(child)

        walk(self.root)
        return sorted(seen.values(), key=lambda s: (s.start, -(s.end - s.start)))

    def surface(self, start: int, end: int) -> str:
        if start >= end:
            return ""
        return self.text[self.tokens[start].start : self.tokens[end - 1].end]

    def constituents(self) -> List[Dict[str, object]]:
        return [
            {
                "start": span.start,
                "end": span.end,
                "text": span.text,
                "cat": str(span.cat),
                "type": str(span.sem),
                "type_class": type_class(span.sem),
                "rule": span.rule,
            }
            for span in self.spans()
        ]

    def derivation_text(self) -> str:
        """Render the derivation as an indented proof tree."""
        lines: List[str] = []

        def walk(node: Node, depth: int) -> None:
            indent = "  " * depth
            surface = self.surface(node.start, node.end)
            lines.append(
                f"{indent}{node.rule:4s} {surface!r} : {node.cat}  [sem {node.cat.sem}]"
            )
            for child in node.children:
                walk(child, depth + 1)

        walk(self.root, 0)
        return "\n".join(lines)

    def to_json(self) -> Dict[str, object]:
        return {
            "lf": pretty(beta_normalize(self.term)),
            "type": str(self.sem_type),
            "cost": list(self.cost),
            "rules": dict(self.rules),
            "constituents": self.constituents(),
            "tokens": [
                {"text": t.text, "start": t.start, "end": t.end} for t in self.tokens
            ],
        }


@dataclass
class ParseResult:
    """Outcome of parsing one sentence."""

    text: str
    parses: List[Parse] = field(default_factory=list)
    tokens: List[Token] = field(default_factory=list)
    oov: List[str] = field(default_factory=list)
    reason: str = "ok"

    @property
    def ok(self) -> bool:
        return bool(self.parses)

    @property
    def best(self) -> Optional[Parse]:
        return self.parses[0] if self.parses else None

    def to_json(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "tokens": [t.text for t in self.tokens],
            "oov": self.oov,
            "reason": self.reason,
            "n_parses": len(self.parses),
            "parses": [p.to_json() for p in self.parses],
        }


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


class ChartParser:
    """Memoised proof search for the applicative Lambek fragment."""

    def __init__(
        self,
        lexicon: Lexicon,
        max_items_per_cell: int = 48,
        max_parses: int = 8,
        allow_object_shift: bool = True,
    ) -> None:
        self.lexicon = lexicon
        self.max_items_per_cell = max_items_per_cell
        self.max_parses = max_parses
        self.allow_object_shift = allow_object_shift
        self._np = self._category("np")
        self._q = self._category("q")
        self._vp = self._category("vp")
        self._s = self._category("s")

    def _category(self, name: str) -> Cat:
        return parse_cat(name, self.lexicon.atoms, self.lexicon.aliases)

    # -- public API --------------------------------------------------------
    def parse(self, text: str, max_parses: Optional[int] = None) -> ParseResult:
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return ParseResult(text=text, tokens=tokens, reason="empty")
        oov = [t.norm for t in tokens if not self._entries_for(t.norm)]
        if oov:
            return ParseResult(text=text, tokens=tokens, oov=oov, reason="oov")
        kernel = self._chart(tokens)
        root_nodes = kernel.get((0, len(tokens)), {}).values()
        roots = [n for n in root_nodes if n.cat == self._s and n.cat.sem == T]
        if not roots:
            return ParseResult(text=text, tokens=tokens, reason="no_derivation", oov=[])
        roots = sorted(roots, key=lambda n: (n.cost, alpha_key(n.term)))
        limit = max_parses or self.max_parses
        parses: List[Parse] = []
        seen_terms: set[str] = set()
        for root in roots:
            key = alpha_key(root.term)
            if key in seen_terms:
                continue
            seen_terms.add(key)
            parses.append(
                Parse(
                    text=text,
                    tokens=tokens,
                    root=root,
                    rules=self._rule_histogram(root),
                )
            )
            if len(parses) >= limit:
                break
        return ParseResult(text=text, tokens=tokens, parses=parses)

    def _entries_for(self, word: str) -> List[LexEntry]:
        """Lexical entries for a surface word, including verb inflections."""
        entries = list(self.lexicon.lookup(word))
        seen = {(e.cat, alpha_key(e.term)) for e in entries}
        for lemma in verb_lemmas(word):
            for entry in self.lexicon.lookup(lemma):
                if "verb" not in entry.tags:
                    continue
                key = (entry.cat, alpha_key(entry.term))
                if key in seen:
                    continue
                seen.add(key)
                entries.append(entry)
        return entries

    # -- chart construction ------------------------------------------------
    def _chart(self, tokens: Sequence[Token]) -> Dict[Tuple[int, int], Dict[Tuple[Cat, str], Node]]:
        n = len(tokens)
        cells: Dict[Tuple[int, int], Dict[Tuple[Cat, str], Node]] = {}

        def add(i: int, j: int, node: Node) -> bool:
            cell = cells.setdefault((i, j), {})
            if node.key in cell:
                existing = cell[node.key]
                if node.cost < existing.cost:
                    cell[node.key] = node
                    return True
                return False
            cell[node.key] = node
            if len(cell) > self.max_items_per_cell:
                keep = sorted(cell.values(), key=lambda x: (x.cost, alpha_key(x.term)))
                cells[(i, j)] = {k: v for k, v in ((x.key, x) for x in keep[: self.max_items_per_cell])}
            return True

        # lexical seeds
        for idx, token in enumerate(tokens):
            for entry in self._entries_for(token.norm):
                add(
                    idx,
                    idx + 1,
                    Node(
                        cat=entry.cat,
                        term=entry.term,
                        start=idx,
                        end=idx + 1,
                        rule="lex",
                    ),
                )
            self._close(cells, idx, idx + 1)

        # binary combinations
        for width in range(2, n + 1):
            for i in range(0, n - width + 1):
                j = i + width
                for k in range(i + 1, j):
                    left = list(cells.get((i, k), {}).values())
                    right = list(cells.get((k, j), {}).values())
                    if not left or not right:
                        continue
                    for a in left:
                        for b in right:
                            node = self._combine(a, b)
                            if node is not None:
                                add(i, j, node)
                self._close(cells, i, j)
        return cells

    def _combine(self, left: Node, right: Node) -> Optional[Node]:
        """Apply the two binary rules."""
        # Forward application:  X/Y  Y  ->  X
        if left.cat.slash == "/" and left.cat.arg == right.cat:
            return Node(
                cat=left.cat.res,  # type: ignore[arg-type]
                term=App(left.term, right.term),
                start=left.start,
                end=right.end,
                rule="FA",
                children=(left, right),
                unary=left.unary + right.unary,
            )
        # Backward application:  Y  X\Y  ->  X
        if right.cat.slash == "\\" and right.cat.arg == left.cat:
            return Node(
                cat=right.cat.res,  # type: ignore[arg-type]
                term=App(right.term, left.term),
                start=left.start,
                end=right.end,
                rule="BA",
                children=(left, right),
                unary=left.unary + right.unary,
            )
        return None

    def _close(
        self,
        cells: Dict[Tuple[int, int], Dict[Tuple[Cat, str], Node]],
        i: int,
        j: int,
    ) -> None:
        """Apply unary rules until the cell is closed."""
        if not self.allow_object_shift:
            return
        cell = cells.get((i, j))
        if not cell:
            return
        changed = True
        rounds = 0
        while changed and rounds < 4:
            rounds += 1
            changed = False
            for node in list(cell.values()):
                lifted = self._shift_object(node)
                if lifted is None:
                    continue
                if lifted.key not in cell:
                    cell[lifted.key] = lifted
                    changed = True
            if len(cell) > self.max_items_per_cell:
                keep = sorted(cell.values(), key=lambda x: (x.cost, alpha_key(x.term)))
                for key in [k for k in cell if k not in {x.key for x in keep[: self.max_items_per_cell]}]:
                    del cell[key]

    def _shift_object(self, node: Node) -> Optional[Node]:
        """Left-to-right type shift: ``X/np  ->  X/q``.

        A transitive verb that expects an entity object can also take a
        generalised-quantifier object, with the meaning

            lambda Q. lambda x. Q(lambda y. R(x, y))
        """
        cat = node.cat
        if cat.is_atom or cat.slash != "/" or cat.arg != self._np:
            return None
        lifted_cat = Cat.slash_cat(cat.res, "/", self._q)  # type: ignore[arg-type]
        # Avoid re-lifting the same node twice.
        if node.unary > 0:
            return None
        q_var = Var("_Q", self._q.sem)
        x_var = Var("_x", E)
        y_var = Var("_y", E)
        # A transitive verb consumes its *object* first, so the meaning of
        # ``X q`` is  lambda Q. lambda x. Q(lambda y. R(y)(x)).
        body = App(App(node.term, y_var), x_var)
        term = Lam(q_var, Lam(x_var, App(q_var, Lam(y_var, body))))
        return Node(
            cat=lifted_cat,
            term=term,
            start=node.start,
            end=node.end,
            rule="LS",
            children=(node,),
            unary=node.unary + 1,
        )

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _rule_histogram(node: Node) -> Dict[str, int]:
        counts: Dict[str, int] = {}

        def walk(n: Node) -> None:
            counts[n.rule] = counts.get(n.rule, 0) + 1
            for child in n.children:
                walk(child)

        walk(node)
        return counts


def parse_sentence(
    text: str,
    lexicon: Lexicon,
    max_parses: int = 8,
    allow_object_shift: bool = True,
) -> ParseResult:
    """Convenience wrapper around :class:`ChartParser`."""
    return ChartParser(
        lexicon, max_parses=max_parses, allow_object_shift=allow_object_shift
    ).parse(text)
