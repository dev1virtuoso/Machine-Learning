"""Claim generation: templates, exact labels, and constituent supervision.

The dataset is generated from worlds.  For every claim the generator builds

1. a surface sentence,
2. the *intended* logical form (a typed lambda term),
3. the exact truth value in the world's model, computed by model checking,
4. constituent spans with their semantic types and, where the constituent
   denotes a model symbol, the gold symbol.

Step 2 is then verified against the chart parser: a claim is kept only if the
parser's best derivation is beta- and commutativity-equivalent to the intended
logical form.  This round-trip check is what lets us use parser-derived spans
for probe supervision without hand labelling, and it surfaces grammar gaps as a
measurable coverage number instead of silent noise.

Labels are exact by construction: ``true`` and ``false`` come from evaluating
the logical form in the finite model, ``undefined`` from a missing constant or
a failed definiteness presupposition, and ``ill_typed`` from ungrammatical
input that no derivation accepts.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .lexicon import Lexicon
from .model import CheckResult, Model
from .parser import ChartParser, Node, Parse
from .terms import (
    App,
    Bin,
    Const,
    Iota,
    Lam,
    Not,
    Quant,
    Term,
    Var,
    beta_normalize,
    canonical_key,
    pretty,
)
from .types import E, T, Type, type_class
from .worlds import (
    ATTRIBUTES,
    INTRANSITIVE,
    PERSON_NAMES,
    PERSON_NOUNS,
    TRANSITIVE,
    World,
    generate_world,
)

VERDICTS = ("true", "false", "undefined", "ill_typed")


# ---------------------------------------------------------------------------
# Term building helpers
# ---------------------------------------------------------------------------


def var(name: str = "x", type: Type = E) -> Var:
    return Var(name, type)


def const(world: World, symbol: str) -> Const:
    """A constant for ``symbol``; falls back to ``e`` for unknown names."""
    type = world.model.types.get(symbol)
    if type is None:
        type = E
    return Const(symbol, type)


def atom(world: World, symbol: str, *args: Term) -> Term:
    """A first-order atom, with the type inferred from its arity.

    Unknown symbols are allowed: they produce terms that are well typed but
    undefined in the model, which is exactly the ``undefined`` label source.
    """
    type = world.model.types.get(symbol)
    if type is None:
        from .types import arrow

        type = arrow([E] * len(args), T)
    out: Term = Const(symbol, type)
    for arg in args:
        out = App(out, arg)
    return out


def exists(name: str, body: Term, type: Type = E) -> Term:
    return Quant("exists", var(name, type), body)


def forall(name: str, body: Term, type: Type = E) -> Term:
    return Quant("forall", var(name, type), body)


def define(name: str, type: Type, body: Term) -> Term:
    return Lam(var(name, type), body)


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

TemplateFn = Callable[[random.Random, World], Tuple[str, Term]]


def _unknown(rng: random.Random) -> bool:
    """Whether a filler should be out-of-model (used for ``undefined`` items)."""
    return rng.random() < float(getattr(rng, "mtg_unknown", 0.0))


def _name(rng: random.Random, world: World, unknown: Optional[bool] = None) -> str:
    if unknown is None:
        unknown = _unknown(rng)
    if unknown:
        pool = [n for n in PERSON_NAMES if n not in world.entities]
        if not pool:
            pool = list(PERSON_NAMES)
        return rng.choice(pool)
    people = [n for n in world.entities if not n.startswith("place_")]
    return rng.choice(people or list(world.entities))


def _noun(rng: random.Random, world: World, unknown: Optional[bool] = None) -> str:
    if unknown is None:
        unknown = _unknown(rng)
    if unknown:
        pool = [n for n in PERSON_NOUNS if n not in world.nouns]
        return rng.choice(pool or list(PERSON_NOUNS))
    return rng.choice(world.nouns or list(PERSON_NOUNS))


def _attribute(rng: random.Random, world: World, unknown: Optional[bool] = None) -> str:
    if unknown is None:
        unknown = _unknown(rng)
    if unknown:
        pool = [a for a in ATTRIBUTES if a not in world.attributes]
        return rng.choice(pool or list(ATTRIBUTES))
    return rng.choice(world.attributes or list(ATTRIBUTES))


def _intransitive(rng: random.Random, world: World, unknown: Optional[bool] = None) -> str:
    if unknown is None:
        unknown = _unknown(rng)
    if unknown:
        pool = [v for v in INTRANSITIVE if v not in world.intransitives]
        return rng.choice(pool or list(INTRANSITIVE))
    return rng.choice(world.intransitives or list(INTRANSITIVE))


def _transitive(rng: random.Random, world: World, unknown: Optional[bool] = None) -> str:
    if unknown is None:
        unknown = _unknown(rng)
    if unknown:
        pool = [v for v in TRANSITIVE if v not in world.transitives]
        return rng.choice(pool or list(TRANSITIVE))
    return rng.choice(world.transitives or list(TRANSITIVE))


def _cap(word: str) -> str:
    return word[:1].upper() + word[1:]


def _sentence(tokens: Sequence[str]) -> str:
    """Join tokens, capitalising sentence start and proper names."""
    words = [
        (token[:1].upper() + token[1:])
        if token.lower() in PERSON_NAMES
        else token
        for token in tokens
    ]
    text = " ".join(words)
    return text[:1].upper() + text[1:] + "."


def t_name_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    name, verb = _name(rng, world), _intransitive(rng, world)
    return _sentence([name, _third(verb)]), atom(world, verb, const(world, name))


def t_name_is_adj(rng: random.Random, world: World) -> Tuple[str, Term]:
    name, adj = _name(rng, world), _attribute(rng, world)
    return _sentence([name, "is", adj]), atom(world, adj, const(world, name))


def t_name_is_noun(rng: random.Random, world: World) -> Tuple[str, Term]:
    name, noun = _name(rng, world), _noun(rng, world)
    return (
        _sentence([name, "is", "a", noun]),
        atom(world, noun, const(world, name)),
    )


def t_name_vt_name(rng: random.Random, world: World) -> Tuple[str, Term]:
    subject, obj = _name(rng, world), _name(rng, world)
    verb = _transitive(rng, world)
    return (
        _sentence([subject, _third(verb), obj]),
        atom(world, verb, const(world, subject), const(world, obj)),
    )


def t_every_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, verb = _noun(rng, world), _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, _third(verb)]),
        forall("x", Bin("impl", atom(world, noun, x), atom(world, verb, x))),
    )


def t_every_n_is_adj(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, "is", adj]),
        forall("x", Bin("impl", atom(world, noun, x), atom(world, adj, x))),
    )


def t_every_n_vt_name(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, obj = _noun(rng, world), _name(rng, world)
    verb = _transitive(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, _third(verb), obj]),
        forall(
            "x",
            Bin(
                "impl",
                atom(world, noun, x),
                atom(world, verb, x, const(world, obj)),
            ),
        ),
    )


def t_every_n_is_noun(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, other = _noun(rng, world), _noun(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, "is", "a", other]),
        forall("x", Bin("impl", atom(world, noun, x), atom(world, other, x))),
    )


def t_some_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, verb = _noun(rng, world), _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["Some", noun, _third(verb)]),
        exists("x", Bin("and", atom(world, noun, x), atom(world, verb, x))),
    )


def t_some_n_is_adj(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    x = var("x")
    return (
        _sentence(["Some", noun, "is", adj]),
        exists("x", Bin("and", atom(world, noun, x), atom(world, adj, x))),
    )


def t_no_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, verb = _noun(rng, world), _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["No", noun, _third(verb)]),
        Not(exists("x", Bin("and", atom(world, noun, x), atom(world, verb, x)))),
    )


def t_name_not_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    name, verb = _name(rng, world), _intransitive(rng, world)
    return (
        _sentence([name, "does", "not", verb]),
        Not(atom(world, verb, const(world, name))),
    )


def t_name_not_vt_name(rng: random.Random, world: World) -> Tuple[str, Term]:
    subject, obj = _name(rng, world), _name(rng, world)
    verb = _transitive(rng, world)
    return (
        _sentence([subject, "does", "not", verb, obj]),
        Not(atom(world, verb, const(world, subject), const(world, obj))),
    )


def t_name_v_and_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    name = _name(rng, world)
    verb1, verb2 = _intransitive(rng, world), _intransitive(rng, world)
    return (
        _sentence([name, _third(verb1), "and", _third(verb2)]),
        Bin(
            "and",
            atom(world, verb1, const(world, name)),
            atom(world, verb2, const(world, name)),
        ),
    )


def t_every_n_who_v_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun = _noun(rng, world)
    verb1, verb2 = _intransitive(rng, world), _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, "who", _third(verb1), _third(verb2)]),
        forall(
            "x",
            Bin(
                "impl",
                Bin("and", atom(world, noun, x), atom(world, verb1, x)),
                atom(world, verb2, x),
            ),
        ),
    )


def t_every_n_who_is_adj_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    verb = _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["Every", noun, "who", "is", adj, _third(verb)]),
        forall(
            "x",
            Bin(
                "impl",
                Bin("and", atom(world, noun, x), atom(world, adj, x)),
                atom(world, verb, x),
            ),
        ),
    )


def t_every_adj_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    verb = _intransitive(rng, world)
    x = var("x")
    return (
        _sentence(["Every", adj, noun, _third(verb)]),
        forall(
            "x",
            Bin(
                "impl",
                Bin("and", atom(world, noun, x), atom(world, adj, x)),
                atom(world, verb, x),
            ),
        ),
    )


def t_the_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, verb = _noun(rng, world), _intransitive(rng, world)
    return (
        _sentence(["The", noun, _third(verb)]),
        atom(
            world,
            verb,
            Iota(var("x"), atom(world, noun, var("x"))),
        ),
    )


def t_the_adj_n_v(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    verb = _intransitive(rng, world)
    return (
        _sentence(["The", adj, noun, _third(verb)]),
        atom(
            world,
            verb,
            Iota(
                var("x"),
                Bin("and", atom(world, noun, var("x")), atom(world, adj, var("x"))),
            ),
        ),
    )


def t_every_n_vt_every_n(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun1, noun2 = _noun(rng, world), _noun(rng, world)
    verb = _transitive(rng, world)
    x, y = var("x"), var("y")
    return (
        _sentence(["Every", noun1, _third(verb), "every", noun2]),
        forall(
            "x",
            Bin(
                "impl",
                atom(world, noun1, x),
                forall(
                    "y",
                    Bin(
                        "impl",
                        atom(world, noun2, y),
                        atom(world, verb, x, y),
                    ),
                ),
            ),
        ),
    )


def t_name_v_in_the_n(rng: random.Random, world: World) -> Tuple[str, Term]:
    name = _name(rng, world)
    verb = _intransitive(rng, world)
    places = [p for p in ("garden", "market") if p in world.model.types]
    place = rng.choice(places or ["garden"])
    return (
        _sentence([name, _third(verb), "in", "the", place]),
        Bin(
            "and",
            atom(world, verb, const(world, name)),
            atom(
                world,
                "in",
                const(world, name),
                Iota(var("x"), atom(world, place, var("x"))),
            ),
        ),
    )


def t_the_n_is_adj(rng: random.Random, world: World) -> Tuple[str, Term]:
    noun, adj = _noun(rng, world), _attribute(rng, world)
    return (
        _sentence(["The", noun, "is", adj]),
        atom(world, adj, Iota(var("x"), atom(world, noun, var("x")))),
    )


#: Templates that need places only fire when the world has them.
TEMPLATES: Dict[str, TemplateFn] = {
    "name_v": t_name_v,
    "name_is_adj": t_name_is_adj,
    "name_is_noun": t_name_is_noun,
    "name_vt_name": t_name_vt_name,
    "every_n_v": t_every_n_v,
    "every_n_is_adj": t_every_n_is_adj,
    "every_n_vt_name": t_every_n_vt_name,
    "every_n_is_noun": t_every_n_is_noun,
    "some_n_v": t_some_n_v,
    "some_n_is_adj": t_some_n_is_adj,
    "no_n_v": t_no_n_v,
    "name_not_v": t_name_not_v,
    "name_not_vt_name": t_name_not_vt_name,
    "name_v_and_v": t_name_v_and_v,
    "every_n_who_v_v": t_every_n_who_v_v,
    "every_n_who_is_adj_v": t_every_n_who_is_adj_v,
    "every_adj_n_v": t_every_adj_n_v,
    "the_n_v": t_the_n_v,
    "the_adj_n_v": t_the_adj_n_v,
    "every_n_vt_every_n": t_every_n_vt_every_n,
    "name_v_in_the_n": t_name_v_in_the_n,
    "the_n_is_adj": t_the_n_is_adj,
}


def _third(verb: str) -> str:
    from .morph import third_person

    return third_person(verb)


#: Deliberately ungrammatical strings, used to evaluate the "no derivation"
#: path.  They are ill typed in the categorial sense: no sequent closes.
ILL_TYPED: Tuple[str, ...] = (
    "Anna likes runs.",
    "Every man like Ben.",
    "The runs sleeps.",
    "Anna does not likes Ben.",
    "Every tall runs.",
    "Ben is a run.",
    "Some sleeps.",
    "Anna is tall quickly.",
)


# ---------------------------------------------------------------------------
# Constituent supervision
# ---------------------------------------------------------------------------


def lexical_symbol(term: Term) -> Optional[str]:
    """The model symbol a lexical constituent denotes, if it denotes one.

    ``like`` (a lambda over two entities) denotes the relation constant
    ``like``; ``not``, ``every`` or an attributive adjective denote no single
    model symbol and yield ``None``.  The denotation probe is only trained and
    evaluated on constituents for which this function returns a symbol.
    """
    body: Term = term
    while isinstance(body, Lam):
        body = body.body
    head: Term = body
    while isinstance(head, App):
        head = head.fn
    if isinstance(head, Const):
        return head.name
    return None


def spans_from_parse(parse: Parse, model: Model) -> List[Dict[str, Any]]:
    """Constituents of a derivation with types, classes and gold symbols."""
    seen: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    def walk(node: Node) -> None:
        key = (node.start, node.end, str(node.cat))
        if key not in seen:
            surface = parse.surface(node.start, node.end)
            type = node.cat.sem
            symbol = lexical_symbol(node.term)
            if symbol is not None and symbol not in model.types:
                symbol = None
            seen[key] = {
                "start": node.start,
                "end": node.end,
                "text": surface,
                "cat": str(node.cat),
                "type": str(type),
                "type_class": type_class(type),
                "symbol": symbol,
                "rule": node.rule,
            }
        for child in node.children:
            walk(child)

    walk(parse.root)
    return sorted(seen.values(), key=lambda s: (s["start"], -(s["end"] - s["start"])))


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------


def build_prompt(item: "DatasetItem") -> str:
    """The exact text a probe sees: the world description plus the claim."""
    return f"{item.context}\nClaim: {item.claim}"


def claim_offset(prompt: str, claim: str) -> int:
    """Character offset of the claim inside its prompt."""
    offset = prompt.rfind(claim)
    if offset < 0:  # pragma: no cover - defensive
        raise ValueError(f"claim {claim!r} not found in its prompt")
    return offset


# ---------------------------------------------------------------------------
# Dataset items
# ---------------------------------------------------------------------------


@dataclass
class DatasetItem:
    item_id: str
    world_id: str
    split: str
    context: str
    claim: str
    gold_lf: str
    gold_verdict: str
    template: str
    spans: List[Dict[str, Any]] = field(default_factory=list)
    parse_ok: bool = True
    n_parses: int = 1
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.item_id,
            "world_id": self.world_id,
            "split": self.split,
            "context": self.context,
            "claim": self.claim,
            "gold_lf": self.gold_lf,
            "gold_verdict": self.gold_verdict,
            "template": self.template,
            "spans": self.spans,
            "parse_ok": self.parse_ok,
            "n_parses": self.n_parses,
            "meta": self.meta,
        }

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "DatasetItem":
        return cls(
            item_id=data["id"],
            world_id=data["world_id"],
            split=data.get("split", "train"),
            context=data["context"],
            claim=data["claim"],
            gold_lf=data.get("gold_lf", ""),
            gold_verdict=data["gold_verdict"],
            template=data.get("template", ""),
            spans=list(data.get("spans", [])),
            parse_ok=bool(data.get("parse_ok", True)),
            n_parses=int(data.get("n_parses", 1)),
            meta=dict(data.get("meta", {})),
        )


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def _check(world: World, term: Term) -> CheckResult:
    return world.model.check(beta_normalize(term))


def make_item(
    rng: random.Random,
    world: World,
    parser: ChartParser,
    target: str,
    template_name: str,
    item_id: str,
    split: str,
    max_attempts: int = 60,
) -> Optional[DatasetItem]:
    """Sample one claim with the requested verdict, or ``None`` after retries."""
    template = TEMPLATES[template_name]
    rng.mtg_unknown = 0.6 if target == "undefined" else 0.0  # type: ignore[attr-defined]
    try:
        return _sample_item(
            rng, world, parser, target, template, template_name, item_id, split, max_attempts
        )
    finally:
        rng.mtg_unknown = 0.0  # type: ignore[attr-defined]


def _sample_item(
    rng: random.Random,
    world: World,
    parser: ChartParser,
    target: str,
    template: TemplateFn,
    template_name: str,
    item_id: str,
    split: str,
    max_attempts: int,
) -> Optional[DatasetItem]:
    for _ in range(max_attempts):
        sentence, gold = template(rng, world)
        result = _check(world, gold)
        status = result.status
        if target == "undefined":
            if status != "undefined":
                continue
        elif status != target:
            continue
        parsed = parser.parse(sentence)
        if not parsed.ok:
            continue
        if canonical_key(parsed.best.term) != canonical_key(beta_normalize(gold)):
            continue
        spans = spans_from_parse(parsed.best, world.model)
        return DatasetItem(
            item_id=item_id,
            world_id=world.world_id,
            split=split,
            context=world.context_text(),
            claim=sentence,
            gold_lf=pretty(beta_normalize(gold)),
            gold_verdict=status,
            template=template_name,
            spans=spans,
            parse_ok=True,
            n_parses=len(parsed.parses),
            meta={
                "seed": world.seed,
                "symbolic_reason": result.reason,
            },
        )
    return None


def build_dataset(
    n_worlds: int = 20,
    items_per_world: int = 12,
    seed: int = 0,
    lexicon: Optional[Lexicon] = None,
    parser: Optional[ChartParser] = None,
    world_kwargs: Optional[Dict[str, Any]] = None,
    include_ill_typed: bool = True,
    n_ill_typed_per_world: int = 1,
) -> Tuple[List[DatasetItem], List[World], Dict[str, Any]]:
    """Generate a train/val/test dataset with exact labels.

    Worlds are split (not items) so that no test claim shares its world's
    context with training.
    """
    lexicon = lexicon or Lexicon()
    parser = parser or ChartParser(lexicon)
    world_kwargs = dict(world_kwargs or {})
    rng = random.Random(seed)

    worlds: List[World] = []
    for index in range(n_worlds):
        world_seed = seed * 100_003 + index
        # world-level split; with fewer than three worlds every world is train
        # (there is nothing to hold out), otherwise test and val get at least one.
        n_test = max(1, round(0.15 * n_worlds)) if n_worlds >= 3 else 0
        n_val = max(1, round(0.15 * n_worlds)) if n_worlds >= 3 else 0
        n_train = n_worlds - n_test - n_val
        if index < n_train:
            split = "train"
        elif index < n_train + n_val:
            split = "val"
        else:
            split = "test"
        world = generate_world(seed=world_seed, lexicon=lexicon, **world_kwargs)
        world.metadata["split"] = split
        world.metadata["index"] = index
        worlds.append(world)

    items: List[DatasetItem] = []
    stats = {
        "requested": 0,
        "kept": 0,
        "dropped": 0,
        "by_template": {},
        "by_verdict": {},
    }
    template_names = sorted(TEMPLATES)
    targets = ("true", "false", "undefined")

    for world in worlds:
        split = world.metadata.get("split", "train")
        for index in range(items_per_world):
            target = targets[index % len(targets)]
            name = template_names[(index * 7 + world.metadata.get("index", 0)) % len(template_names)]
            item_id = f"{world.world_id}-{index:03d}"
            stats["requested"] += 1
            item = make_item(rng, world, parser, target, name, item_id, split)
            if item is None:
                # retry with a random template that can realise the target
                for _ in range(3):
                    fallback = rng.choice(template_names)
                    item = make_item(
                        rng, world, parser, target, fallback, item_id, split
                    )
                    if item is not None:
                        break
            if item is None:
                stats["dropped"] += 1
                continue
            stats["kept"] += 1
            stats["by_template"][item.template] = (
                stats["by_template"].get(item.template, 0) + 1
            )
            stats["by_verdict"][item.gold_verdict] = (
                stats["by_verdict"].get(item.gold_verdict, 0) + 1
            )
            items.append(item)

        if include_ill_typed:
            for index in range(n_ill_typed_per_world):
                text = ILL_TYPED[(world.metadata.get("index", 0) + index) % len(ILL_TYPED)]
                items.append(
                    DatasetItem(
                        item_id=f"{world.world_id}-ill{index}",
                        world_id=world.world_id,
                        split=split,
                        context=world.context_text(),
                        claim=text,
                        gold_lf="",
                        gold_verdict="ill_typed",
                        template="ill_typed",
                        spans=[],
                        parse_ok=False,
                        n_parses=0,
                        meta={"symbolic_reason": "no derivation"},
                    )
                )

    # deterministic shuffle so that splits are interleaved in the file
    rng.shuffle(items)
    stats["coverage"] = stats["kept"] / max(1, stats["requested"])
    return items, worlds, stats


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_dataset(
    directory: str | Path,
    items: Sequence[DatasetItem],
    worlds: Sequence[World],
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n_items = write_jsonl(directory / "dataset.jsonl", (i.to_json() for i in items))
    n_worlds = write_jsonl(directory / "worlds.jsonl", (w.to_json() for w in worlds))
    manifest = {
        "n_items": n_items,
        "n_worlds": n_worlds,
        "stats": stats or {},
        "splits": {
            split: sum(1 for i in items if i.split == split)
            for split in ("train", "val", "test")
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def load_dataset(directory: str | Path) -> Tuple[List[DatasetItem], List[World]]:
    directory = Path(directory)
    items = [DatasetItem.from_json(r) for r in read_jsonl(directory / "dataset.jsonl")]
    worlds = [World.from_json(r) for r in read_jsonl(directory / "worlds.jsonl")]
    return items, worlds
