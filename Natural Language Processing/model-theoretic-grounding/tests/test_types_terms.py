"""Type system and lambda-term mechanics."""

from __future__ import annotations

import pytest

from mtg.terms import (
    App,
    Bin,
    Const,
    Iota,
    Lam,
    Not,
    Quant,
    SemanticError,
    Var,
    alpha_key,
    beta_normalize,
    canonical_key,
    free_vars,
    infer_type,
    pretty,
    subst,
    term_from_json,
    term_to_json,
)
from mtg.types import (
    E,
    Fun,
    S,
    T,
    arity,
    order,
    parse_type,
    strip_arrows,
    type_class,
    type_from_json,
    type_to_json,
)


def test_parse_and_print_types():
    assert str(parse_type("e -> t")) == "e -> t"
    assert parse_type("(e->t)->t") == Fun(Fun(E, T), T)
    assert str(parse_type("(e -> t) -> (e -> t)")) == "(e -> t) -> e -> t"
    with pytest.raises(ValueError):
        parse_type("e -> q")


def test_type_class_labels():
    assert type_class(T) == "t"
    assert type_class(E) == "e"
    assert type_class(Fun(E, T)) == "e>t"
    assert type_class(Fun(Fun(E, T), T)) == "(e>t)>t"
    assert type_class(Fun(E, Fun(E, T))) == "e>e>t"
    assert type_class(Fun(Fun(E, T), Fun(E, T))) == "(e>t)>(e>t)"
    assert type_class(Fun(T, T)) == "other"


def test_arity_order_strip():
    assert arity(Fun(E, Fun(E, T))) == 2
    args, res = strip_arrows(Fun(E, Fun(E, T)))
    assert args == [E, E] and res == T
    assert order(E) == 1 and order(T) == 0
    assert order(Fun(Fun(E, T), T)) > order(Fun(E, T))


def test_type_json_roundtrip():
    for type in (E, T, Fun(E, T), Fun(Fun(E, T), Fun(E, T)), Fun(S, T)):
        assert type_from_json(type_to_json(type)) == type


def test_type_inference_and_errors():
    x = Var("x", E)
    run = Const("run", Fun(E, T))
    assert infer_type(App(run, x), {"x": E}) == T
    with pytest.raises(SemanticError):
        infer_type(App(run, Const("anna", T)))
    with pytest.raises(SemanticError):
        infer_type(Not(Const("anna", E)))
    with pytest.raises(SemanticError):
        infer_type(Bin("eq", Const("anna", E), Const("run", Fun(E, T))))


def test_substitution_is_capture_avoiding():
    # (\y. x) substituted for x under \x would capture without renaming.
    x = Var("x", E)
    inner = Lam(Var("x", E), x)  # \x. x  (shadowing)
    body = Lam(Var("y", E), inner)
    result = subst(body, "x", Const("anna", E))
    assert free_vars(result) == set()
    assert pretty(result) != ""


def test_beta_reduction_and_alpha_key():
    x = Var("x", E)
    run = Const("run", Fun(E, T))
    anna = Const("anna", E)
    term = App(Lam(x, App(run, x)), anna)
    assert pretty(beta_normalize(term)) == "run(anna)"
    same = App(Lam(Var("z", E), App(run, Var("z", E))), anna)
    assert alpha_key(beta_normalize(term)) == alpha_key(beta_normalize(same))
    assert canonical_key(term) == canonical_key(beta_normalize(term))


def test_canonical_key_ignores_conjunction_order():
    a = Const("run", Fun(E, T))
    b = Const("sleep", Fun(E, T))
    anna = Const("anna", E)
    left = Bin("and", App(a, anna), App(b, anna))
    right = Bin("and", App(b, anna), App(a, anna))
    assert canonical_key(left) == canonical_key(right)


def test_quantifier_and_iota_typing():
    x = Var("x", E)
    body = Bin("impl", App(Const("man", Fun(E, T)), x), App(Const("run", Fun(E, T)), x))
    assert infer_type(Quant("forall", x, body)) == T
    assert infer_type(Iota(x, App(Const("man", Fun(E, T)), x))) == E


def test_term_json_roundtrip():
    x = Var("x", E)
    term = Quant(
        "forall",
        x,
        Bin("impl", App(Const("man", Fun(E, T)), x), App(Const("run", Fun(E, T)), x)),
    )
    assert alpha_key(term_from_json(term_to_json(term))) == alpha_key(term)


def test_pretty_roundtrip_parse(lexicon):
    from mtg.surface import parse_term

    source = "\\P:(e->t). \\Q:(e->t). forall x:e. (P(x) -> Q(x))"
    term = parse_term(source, lexicon.symbols)
    again = parse_term(pretty(term), lexicon.symbols)
    assert alpha_key(again) == alpha_key(term)
