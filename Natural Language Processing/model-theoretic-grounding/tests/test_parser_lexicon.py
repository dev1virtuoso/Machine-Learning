"""Categorial parsing and lexicon integrity."""

from __future__ import annotations

import pytest

from mtg.cats import CatError, parse_cat
from mtg.lexicon import Lexicon, LexiconError, load_lexicon
from mtg.parser import ChartParser, tokenize_with_offsets
from mtg.terms import alpha_key, beta_normalize, canonical_key


def test_lexicon_validates(lexicon):
    assert lexicon.validate() == []
    stats = lexicon.stats()
    assert stats["entries"] > 70
    assert stats["entities"] == 8


def test_category_semantics():
    assert str(parse_cat("s").sem) == "t"
    assert str(parse_cat("np").sem) == "e"
    assert str(parse_cat("vp").sem) == "e -> t"
    assert str(parse_cat("q").sem) == "(e -> t) -> t"
    assert str(parse_cat("q/n").sem) == "(e -> t) -> (e -> t) -> t"
    assert str(parse_cat("(s\\np)/np").sem) == "e -> e -> t"


def test_bad_lexicon_is_rejected(lexicon):
    data = {
        "atoms": {"s": "t", "np": "e", "n": "e -> t"},
        "symbols": {"anna": "e", "run": "e -> t"},
        "entries": [{"word": "run", "cat": "n", "term": "anna"}],
    }
    with pytest.raises(LexiconError):
        Lexicon.from_dict(data).require_valid()


def test_lexicon_checksum_is_stable(lexicon):
    again = load_lexicon("configs/lexicon/core.yaml")
    assert again.checksum() == lexicon.checksum()


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("Anna runs.", "run(anna)"),
        ("Anna does not run.", "not run(anna)"),
        ("Every man runs.", "forall x:e. man(x) -> run(x)"),
        ("Some woman sleeps.", "exists x:e. woman(x) and sleep(x)"),
        ("No man laughs.", "not (exists x:e. man(x) and laugh(x))"),
        ("Anna likes Ben.", "like(anna, ben)"),
        ("Anna is tall.", "tall(anna)"),
        ("Anna is a teacher.", "teacher(anna)"),
        ("Every man who runs sleeps.", "forall x:e. man(x) and run(x) -> sleep(x)"),
        ("The teacher runs.", "run((iota x:e. teacher(x)))"),
        ("Every tall woman runs.", "forall x:e. woman(x) and tall(x) -> run(x)"),
        ("Anna runs and sleeps.", "run(anna) and sleep(anna)"),
        (
            "Every man likes every woman.",
            "forall x:e. (man(x) -> forall y:e. (woman(y) -> like(x, y)))",
        ),
    ],
)
def test_parse_expected_logical_forms(parser, lexicon, sentence, expected):
    """The parser must derive the specified logical form (up to alpha/commutativity)."""
    from mtg.surface import parse_term

    result = parser.parse(sentence)
    assert result.ok, f"{sentence} failed with {result.reason} {result.oov}"
    specified = parse_term(expected, lexicon.symbols)
    assert canonical_key(result.best.term) == canonical_key(beta_normalize(specified))


def test_object_quantifier(parser):
    result = parser.parse("Anna likes everyone.")
    assert result.ok
    assert canonical_key(beta_normalize(result.best.term)) == canonical_key(
        __import__("mtg.surface", fromlist=["parse_term"]).parse_term(
            "forall x:e. like(anna, x)", parser.lexicon.symbols
        )
    )


def test_unknown_word(parser):
    result = parser.parse("Anna zorps.")
    assert not result.ok
    assert result.reason == "oov"
    assert "zorps" in result.oov


def test_ungrammatical_sentence_has_no_derivation(parser):
    result = parser.parse("Anna likes runs.")
    assert not result.ok


def test_verb_inflection(parser):
    for sentence in ["Anna runs.", "Anna sleeps.", "Anna dances.", "Anna chases Ben."]:
        assert parser.parse(sentence).ok, sentence


def test_constituents_and_spans(parser):
    result = parser.parse("Every man runs.")
    constituents = result.best.constituents()
    texts = {c["text"] for c in constituents}
    assert {"Every man runs", "Every man", "man", "runs"} <= texts
    subject = next(c for c in constituents if c["text"] == "Every man")
    assert subject["type"] == "(e -> t) -> t"
    noun = next(c for c in constituents if c["text"] == "man")
    assert noun["type"] == "e -> t"
    assert noun["type_class"] == "e>t"


def test_token_offsets(parser):
    tokens = tokenize_with_offsets("Anna likes Ben.")
    assert [t.text for t in tokens] == ["Anna", "likes", "Ben"]
    assert tokens[0].start == 0 and tokens[0].end == 4


def test_parse_is_deterministic(parser):
    first = parser.parse("Every man who runs sleeps.")
    second = ChartParser(parser.lexicon).parse("Every man who runs sleeps.")
    assert alpha_key(first.best.term) == alpha_key(second.best.term)


def test_bad_category_string():
    with pytest.raises(CatError):
        parse_cat("n/zzz")
