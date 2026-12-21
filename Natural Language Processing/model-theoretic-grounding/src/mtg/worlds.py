"""Finite-world generation and world induction.

A **world** is a finite model plus a natural-language description of it.  The
description is generated from the model, so the text is guaranteed to be true
in the model; the model in turn gives every claim an exact truth value.  This
is what makes the probe supervision cheap and exact: no human annotation is
needed to obtain ``true``/``false``/``undefined`` labels, because the label is
computed by :meth:`mtg.model.Model.check`.

Two directions are supported:

``generate_world``
    model -> text (used to build datasets).
``induct_model``
    text -> model (used by the ``/v1/verify`` endpoint and the CLI when the
    caller supplies facts instead of a world identifier).

World induction is deliberately restricted to atomic facts.  A sentence such as
``Anna likes Ben`` contributes the pair ``(anna, ben)`` to the extension of
``likes``; a negated atom is recorded as *absent* (closed-world assumption).
Anything more complex is reported as skipped rather than silently guessed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .lexicon import Lexicon
from .model import Ext, Model
from .morph import base_form, third_person
from .parser import ChartParser
from .terms import App, Const, Not, Term, beta_normalize, pretty
from .types import E, Fun, T

#: Proper names known to the lexicon, used as entity identifiers.
PERSON_NAMES: Tuple[str, ...] = (
    "anna",
    "ben",
    "cara",
    "david",
    "emma",
    "felix",
    "gina",
    "hugo",
)

#: Nouns that can classify a person in this fragment.
PERSON_NOUNS: Tuple[str, ...] = (
    "man",
    "woman",
    "child",
    "student",
    "teacher",
    "artist",
    "friend",
)

#: Adjectives usable as one-place predicates.
ATTRIBUTES: Tuple[str, ...] = (
    "tall",
    "kind",
    "clever",
    "tired",
    "happy",
    "young",
    "old",
    "quiet",
)

#: Intransitive verbs.
INTRANSITIVE: Tuple[str, ...] = (
    "run",
    "sleep",
    "sing",
    "dance",
    "laugh",
    "smile",
    "work",
    "walk",
)

#: Transitive verbs.
TRANSITIVE: Tuple[str, ...] = (
    "like",
    "see",
    "chase",
    "own",
    "help",
    "know",
    "feed",
    "paint",
    "visit",
    "find",
)


@dataclass
class World:
    """A finite model with a natural-language description."""

    world_id: str
    model: Model
    facts: List[str]
    seed: int = 0
    nouns: List[str] = field(default_factory=list)
    attributes: List[str] = field(default_factory=list)
    intransitives: List[str] = field(default_factory=list)
    transitives: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- views -------------------------------------------------------------
    @property
    def entities(self) -> Tuple[str, ...]:
        return self.model.entities

    def capitalised(self, name: str) -> str:
        return name[:1].upper() + name[1:]

    def title(self, fact: str) -> str:
        return fact[:1].upper() + fact[1:]

    def context_text(self, preamble: bool = True) -> str:
        """The complete description of the world as a single string."""
        lines: List[str] = []
        if preamble:
            lines.append("The following facts describe a small world.")
            lines.append("Every fact that is not listed is false.")
        lines.extend("- " + self.title(f) for f in self.facts)
        return "\n".join(lines)

    def truth_table(self) -> Dict[str, str]:
        """Exact status of every atom, for inspection and for tests."""
        out: Dict[str, str] = {}
        for name, type in sorted(self.model.types.items()):
            if type == E:
                continue
            value = self.model.interp.get(name)
            if isinstance(value, Ext):
                for tup in value.as_pairs():
                    out[f"{name}({', '.join(tup)})"] = "true"
        return out

    # -- serialisation -----------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        return {
            "id": self.world_id,
            "model": self.model.to_json(),
            "facts": list(self.facts),
            "seed": self.seed,
            "nouns": list(self.nouns),
            "attributes": list(self.attributes),
            "intransitives": list(self.intransitives),
            "transitives": list(self.transitives),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "World":
        model = Model.from_json(data["model"])
        model.name = str(data.get("id", model.name))
        return cls(
            world_id=str(data.get("id", model.name)),
            model=model,
            facts=list(data.get("facts", [])),
            seed=int(data.get("seed", 0)),
            nouns=list(data.get("nouns", [])),
            attributes=list(data.get("attributes", [])),
            intransitives=list(data.get("intransitives", [])),
            transitives=list(data.get("transitives", [])),
            metadata=dict(data.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _available(lexicon: Lexicon, candidates: Sequence[str]) -> List[str]:
    return [w for w in candidates if w in lexicon.symbols]


def generate_world(
    seed: int = 0,
    lexicon: Optional[Lexicon] = None,
    n_entities: int = 3,
    n_nouns: int = 2,
    n_attributes: int = 2,
    n_intransitive: int = 1,
    n_transitive: int = 1,
    relation_density: float = 0.4,
    attribute_density: float = 0.5,
    closed_world_facts: bool = True,
    include_places: bool = True,
    world_id: Optional[str] = None,
) -> World:
    """Generate one random finite world and its description.

    Parameters control the size of the model; small models keep the textual
    description (and therefore the probe's context) short, which matters for
    small base models.
    """
    rng = random.Random(seed)
    lexicon = lexicon or Lexicon()
    person_nouns = _available(lexicon, PERSON_NOUNS)
    attributes = _available(lexicon, ATTRIBUTES)
    intransitives = _available(lexicon, INTRANSITIVE)
    transitives = _available(lexicon, TRANSITIVE)

    names = list(PERSON_NAMES)
    rng.shuffle(names)
    names = names[: max(1, n_entities)]

    model = Model(name=world_id or f"w{seed:04d}", metadata={"seed": seed})
    for name in names:
        model.add_entity(name)

    chosen_nouns = sorted(rng.sample(person_nouns, min(n_nouns, len(person_nouns))))
    for noun in chosen_nouns:
        model.declare(noun, Fun(E, T))

    chosen_attributes = sorted(
        rng.sample(attributes, min(n_attributes, len(attributes)))
    )
    for attr in chosen_attributes:
        model.declare(attr, Fun(E, T))

    chosen_intransitive = sorted(
        rng.sample(intransitives, min(n_intransitive, len(intransitives)))
    )
    for verb in chosen_intransitive:
        model.declare(verb, Fun(E, T))

    chosen_transitive = sorted(
        rng.sample(transitives, min(n_transitive, len(transitives)))
    )
    for verb in chosen_transitive:
        model.declare(verb, Fun(E, Fun(E, T)))

    # every entity is classified by exactly one person noun (at least)
    for name in names:
        noun = rng.choice(chosen_nouns)
        model.assert_tuple(noun, name)
        extra = [n for n in chosen_nouns if n != noun and rng.random() < 0.2]
        for other in extra:
            model.assert_tuple(other, name)

    for attr in chosen_attributes:
        for name in names:
            if rng.random() < attribute_density:
                model.assert_tuple(attr, name)

    for verb in chosen_transitive:
        for subject in names:
            for obj in names:
                if subject == obj:
                    continue
                if rng.random() < relation_density:
                    model.assert_tuple(verb, subject, obj)

    for verb in chosen_intransitive:
        for name in names:
            if rng.random() < attribute_density:
                model.assert_tuple(verb, name)

    places: Dict[str, str] = {}
    if include_places:
        for place in ("garden", "market"):
            if place not in lexicon.symbols:
                continue
            entity_id = f"place_{place}"
            model.add_entity(entity_id)
            model.declare(place, Fun(E, T))
            model.assert_tuple(place, entity_id)
            places[place] = entity_id
        if places:
            model.declare("in", Fun(E, Fun(E, T)))
            for name in names:
                for place_entity in places.values():
                    if rng.random() < 0.4:
                        model.assert_tuple("in", name, place_entity)

    facts = render_facts(
        model,
        names=names,
        nouns=chosen_nouns,
        attributes=chosen_attributes,
        intransitives=chosen_intransitive,
        transitives=chosen_transitive,
        closed_world=closed_world_facts,
        places=places,
    )
    world = World(
        world_id=model.name,
        model=model,
        facts=facts,
        seed=seed,
        nouns=chosen_nouns,
        attributes=chosen_attributes,
        intransitives=chosen_intransitive,
        transitives=chosen_transitive,
        metadata={
            "n_entities": len(names),
            "closed_world_facts": closed_world_facts,
        },
    )
    return world


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def render_facts(
    model: Model,
    names: Sequence[str],
    nouns: Sequence[str],
    attributes: Sequence[str],
    intransitives: Sequence[str],
    transitives: Sequence[str],
    closed_world: bool = True,
    places: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Render the model as a list of natural-language fact sentences.

    Positive atoms become ``Anna likes Ben.``; when ``closed_world`` is true,
    negative atoms are stated explicitly (``Anna does not like Ben.``) so that
    the description is a *complete* theory and every claim's truth value is
    determined by the text alone.
    """
    facts: List[str] = []

    def holds(symbol: str, *args: str) -> bool:
        value = model.interp.get(symbol)
        if not isinstance(value, Ext):
            return False
        return tuple(args) in value.tuples

    for name in names:
        for noun in nouns:
            positive = holds(noun, name)
            if positive:
                facts.append(f"{_cap(name)} is a {noun}.")
            elif closed_world:
                facts.append(f"{_cap(name)} is not a {noun}.")
    for name in names:
        for attr in attributes:
            positive = holds(attr, name)
            if positive:
                facts.append(f"{_cap(name)} is {attr}.")
            elif closed_world:
                facts.append(f"{_cap(name)} is not {attr}.")
    for name in names:
        for verb in intransitives:
            positive = holds(verb, name)
            if positive:
                facts.append(f"{_cap(name)} {third_person(verb)}.")
            elif closed_world:
                facts.append(f"{_cap(name)} does not {base_form(verb)}.")
    for subject in names:
        for obj in names:
            if subject == obj:
                continue
            for verb in transitives:
                positive = holds(verb, subject, obj)
                if positive:
                    facts.append(f"{_cap(subject)} {third_person(verb)} {_cap(obj)}.")
                elif closed_world:
                    facts.append(
                        f"{_cap(subject)} does not {base_form(verb)} {_cap(obj)}."
                    )
    if places:
        for name in names:
            for place_word in places:
                positive = holds("in", name, places[place_word])
                if positive:
                    facts.append(f"{_cap(name)} is in the {place_word}.")
                elif closed_world:
                    facts.append(f"{_cap(name)} is not in the {place_word}.")
    return facts


# ---------------------------------------------------------------------------
# World induction: text -> model
# ---------------------------------------------------------------------------


@dataclass
class InductionLedger:
    """What happened while turning fact sentences into a model."""

    facts: List[str] = field(default_factory=list)
    positives: int = 0
    negatives: int = 0
    skipped: List[Dict[str, str]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "facts": len(self.facts),
            "positives": self.positives,
            "negatives": self.negatives,
            "skipped": list(self.skipped),
            "errors": list(self.errors),
        }


def _atom(term: Term) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """Extract ``(predicate, args)`` from a first-order atom, if it is one."""
    if not isinstance(term, App):
        return None
    args: List[str] = []
    head: Term = term
    while isinstance(head, App):
        arg = head.arg
        if not isinstance(arg, Const):
            return None
        args.append(arg.name)
        head = head.fn
    if isinstance(head, Const):
        args.reverse()
        return head.name, tuple(args)
    return None


def induct_model(
    facts: Iterable[str],
    lexicon: Lexicon,
    parser: Optional[ChartParser] = None,
    world_id: str = "induced",
) -> Tuple[Model, InductionLedger]:
    """Build a finite model from atomic natural-language facts.

    Positive atoms extend relations; negated atoms are recorded in the ledger
    and left out of the extension (closed-world).  Everything else is skipped
    with a reason, never silently coerced.
    """
    parser = parser or ChartParser(lexicon)
    model = Model(name=world_id)
    ledger = InductionLedger()

    for sentence in facts:
        sentence = sentence.strip().rstrip(".")
        if not sentence:
            continue
        ledger.facts.append(sentence)
        result = parser.parse(sentence)
        if not result.ok:
            ledger.skipped.append(
                {
                    "sentence": sentence,
                    "reason": result.reason,
                    "oov": ",".join(result.oov),
                }
            )
            continue
        term = beta_normalize(result.best.term)
        negated = False
        if isinstance(term, Not):
            negated = True
            term = term.sub
        atom = _atom(term)
        if atom is None:
            ledger.skipped.append(
                {"sentence": sentence, "reason": "not_an_atom", "lf": pretty(term)}
            )
            continue
        predicate, args = atom
        types = lexicon.symbols
        if predicate not in types:
            ledger.skipped.append(
                {"sentence": sentence, "reason": "unknown_predicate", "lf": pretty(term)}
            )
            continue
        for arg in args:
            if arg not in types or types[arg] != E:
                ledger.skipped.append(
                    {"sentence": sentence, "reason": "unknown_entity", "lf": pretty(term)}
                )
                break
        else:
            try:
                for arg in args:
                    model.add_entity(arg)
                model.types.setdefault(predicate, types[predicate])
                model.declare(predicate, types[predicate])
                if negated:
                    ledger.negatives += 1
                else:
                    model.assert_tuple(predicate, *args)
                    ledger.positives += 1
            except Exception as exc:  # pragma: no cover - defensive
                ledger.errors.append(f"{sentence}: {exc}")
    return model, ledger
