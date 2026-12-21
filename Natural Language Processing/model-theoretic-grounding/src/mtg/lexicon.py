"""Lexicons: atomic categories, typed lexical entries, and load-time checks.

A lexicon is the axiom set of the grammar.  Every entry pairs a surface word
with a category and a *typed* lambda term; loading a lexicon type-checks each
term against the semantic type of its category, so an inconsistent lexicon
fails loudly at start-up instead of producing wrong meanings at inference
time.

The file format is YAML::

    name: core-en
    atoms:      {s: t, np: e, n: e -> t}
    aliases:    {q: "s/(s\\\\np)", ...}
    symbols:    {anna: e, man: e -> t, likes: e -> e -> t}
    entries:
      - word: every
        cat: q/n
        term: '\\P:(e->t). \\Q:(e->t). forall x:e. (P(x) -> Q(x))'
        gloss: universal determiner
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from .cats import DEFAULT_ALIASES, DEFAULT_ATOMS, Cat, CatError, parse_cat
from .surface import TermSyntaxError, parse_term
from .terms import Const, SemanticError, Term, alpha_key, infer_type, pretty
from .types import E, Type, parse_type, type_to_json


class LexiconError(ValueError):
    """Raised when a lexicon cannot be loaded or fails validation."""


def normalize_word(word: str) -> str:
    """Words are matched case-insensitively (``Anna`` -> ``anna``)."""
    return word.strip().lower()


@dataclass(frozen=True)
class LexEntry:
    """One lexical item: a word, a category and its meaning."""

    word: str
    cat: Cat
    term: Term
    gloss: str = ""
    tags: Tuple[str, ...] = ()
    weight: float = 1.0

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.word, str(self.cat), alpha_key(self.term))

    def to_json(self) -> Dict[str, Any]:
        from .terms import term_to_json
        from .types import type_to_json

        return {
            "word": self.word,
            "cat": str(self.cat),
            "sem_type": type_to_json(self.cat.sem),
            "term": term_to_json(self.term),
            "gloss": self.gloss,
            "tags": list(self.tags),
            "weight": self.weight,
        }


@dataclass
class Lexicon:
    """A loaded, validated lexicon."""

    name: str = "lexicon"
    atoms: Dict[str, Type] = field(default_factory=dict)
    aliases: Dict[str, str] = field(default_factory=dict)
    symbols: Dict[str, Type] = field(default_factory=dict)
    entries: Dict[str, List[LexEntry]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- lookup ------------------------------------------------------------
    def lookup(self, word: str) -> List[LexEntry]:
        return self.entries.get(normalize_word(word), [])

    def has(self, word: str) -> bool:
        return normalize_word(word) in self.entries

    def vocabulary(self) -> List[str]:
        return sorted(self.entries)

    def all_entries(self) -> List[LexEntry]:
        out: List[LexEntry] = []
        for word in sorted(self.entries):
            out.extend(self.entries[word])
        return out

    def entity_symbols(self) -> List[str]:
        return sorted(name for name, t in self.symbols.items() if t == E)

    def predicate_symbols(self) -> Dict[str, Type]:
        return {name: t for name, t in self.symbols.items() if t != E}

    # -- categories --------------------------------------------------------
    def cat(self, source: str) -> Cat:
        return parse_cat(source, self.atoms, self.aliases)

    # -- validation --------------------------------------------------------
    def validate(self) -> List[str]:
        """Type-check every entry; returns a list of errors (empty == valid)."""
        problems: List[str] = []
        for name, type in self.atoms.items():
            try:
                infer_type(Const(name, type))
            except SemanticError as exc:
                problems.append(f"atom {name!r}: {exc}")
        for word, entries in self.entries.items():
            if word != normalize_word(word):
                problems.append(f"entry word {word!r} is not normalized")
            for entry in entries:
                if entry.word != word:
                    problems.append(
                        f"entry for {word!r} carries mismatched word {entry.word!r}"
                    )
                try:
                    actual = infer_type(entry.term)
                except SemanticError as exc:
                    problems.append(f"{word!r} [{entry.cat}]: ill-typed term: {exc}")
                    continue
                if actual != entry.cat.sem:
                    problems.append(
                        f"{word!r} [{entry.cat}]: category expects type "
                        f"{entry.cat.sem}, term has type {actual}"
                    )
                for const_name in _constants(entry.term):
                    if const_name not in self.symbols:
                        problems.append(
                            f"{word!r} [{entry.cat}]: term mentions undeclared "
                            f"symbol {const_name!r}"
                        )
        for name, type in self.symbols.items():
            if not isinstance(type, Type):
                problems.append(f"symbol {name!r} has invalid type {type!r}")
        try:
            for alias in self.aliases:
                self.cat(alias)
        except CatError as exc:
            problems.append(f"alias error: {exc}")
        return problems

    def require_valid(self) -> "Lexicon":
        problems = self.validate()
        if problems:
            raise LexiconError(
                "invalid lexicon:\n  - " + "\n  - ".join(problems)
            )
        return self

    # -- provenance --------------------------------------------------------
    def checksum(self) -> str:
        payload = {
            "atoms": {k: str(v) for k, v in sorted(self.atoms.items())},
            "aliases": dict(sorted(self.aliases.items())),
            "symbols": {k: str(v) for k, v in sorted(self.symbols.items())},
            "entries": [e.key for e in self.all_entries()],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()

    def stats(self) -> Dict[str, Any]:
        entries = self.all_entries()
        cats = sorted({str(e.cat) for e in entries}, key=len)
        return {
            "name": self.name,
            "words": len(self.entries),
            "entries": len(entries),
            "symbols": len(self.symbols),
            "entities": len(self.entity_symbols()),
            "predicates": len(self.predicate_symbols()),
            "categories": cats,
            "checksum": self.checksum(),
        }

    # -- serialisation -----------------------------------------------------
    def to_json(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "atoms": {k: type_to_json(v) for k, v in sorted(self.atoms.items())},
            "aliases": dict(sorted(self.aliases.items())),
            "symbols": {k: type_to_json(v) for k, v in sorted(self.symbols.items())},
            "entries": [e.to_json() for e in self.all_entries()],
            "metadata": dict(self.metadata),
            "checksum": self.checksum(),
        }

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Lexicon":
        atoms: Dict[str, Type] = dict(DEFAULT_ATOMS)
        for name, type_src in (data.get("atoms") or {}).items():
            atoms[name] = type_src if isinstance(type_src, Type) else parse_type(str(type_src))
        aliases: Dict[str, str] = dict(DEFAULT_ALIASES)
        aliases.update({k: str(v) for k, v in (data.get("aliases") or {}).items()})
        symbols: Dict[str, Type] = {}
        for name, type_src in (data.get("symbols") or {}).items():
            symbols[name] = type_src if isinstance(type_src, Type) else parse_type(str(type_src))
        entries: Dict[str, List[LexEntry]] = {}
        raw_entries = data.get("entries") or []
        if isinstance(raw_entries, Mapping):
            # allow {word: [{cat, term}, ...]} as well as a list
            expanded: List[Dict[str, Any]] = []
            for word, spec in raw_entries.items():
                specs = spec if isinstance(spec, list) else [spec]
                for item in specs:
                    item = dict(item)
                    item.setdefault("word", word)
                    expanded.append(item)
            raw_entries = expanded
        for item in raw_entries:
            word = normalize_word(str(item["word"]))
            cat_src = item["cat"]
            cat = cat_src if isinstance(cat_src, Cat) else parse_cat(str(cat_src), atoms, aliases)
            term_src = item["term"]
            if isinstance(term_src, Term):
                term = term_src
            else:
                try:
                    term = parse_term(str(term_src), symbols)
                except TermSyntaxError as exc:
                    raise LexiconError(
                        f"cannot parse term for {word!r} [{cat}]: {exc}"
                    ) from exc
            entry = LexEntry(
                word=word,
                cat=cat,
                term=term,
                gloss=str(item.get("gloss", "")),
                tags=tuple(item.get("tags", ()) or ()),
                weight=float(item.get("weight", 1.0)),
            )
            entries.setdefault(word, []).append(entry)
        return cls(
            name=str(data.get("name", "lexicon")),
            atoms=atoms,
            aliases=aliases,
            symbols=symbols,
            entries=entries,
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path, validate: bool = True) -> "Lexicon":
        import yaml

        path = Path(path)
        if not path.exists():
            raise LexiconError(f"lexicon file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        lexicon = cls.from_dict(data)
        lexicon.metadata.setdefault("path", str(path))
        if validate:
            lexicon.require_valid()
        return lexicon

    def to_yaml(self, path: str | Path) -> None:
        import yaml

        data = {
            "name": self.name,
            "atoms": {k: str(v) for k, v in sorted(self.atoms.items())},
            "aliases": dict(sorted(self.aliases.items())),
            "symbols": {k: str(v) for k, v in sorted(self.symbols.items())},
            "entries": [
                {
                    "word": e.word,
                    "cat": str(e.cat),
                    "term": pretty(e.term),
                    **({"gloss": e.gloss} if e.gloss else {}),
                }
                for e in self.all_entries()
            ],
        }
        Path(path).write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )


def _constants(term: Term) -> Iterable[str]:
    from .terms import collect_constants

    return collect_constants(term)


def load_lexicon(path: str | Path) -> Lexicon:
    """Load and validate a lexicon from a YAML file."""
    return Lexicon.from_yaml(path, validate=True)
