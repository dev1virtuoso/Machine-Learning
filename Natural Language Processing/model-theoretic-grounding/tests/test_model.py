"""Finite models, evaluation and failure signals."""

from __future__ import annotations

from mtg.model import (
    CheckResult,
    Ext,
    Model,
)
from mtg.terms import App, Const, Quant, Var, beta_normalize
from mtg.types import E, Fun, T


def test_ext_application_currying():
    relation = Ext(2, frozenset({("anna", "ben"), ("ben", "cara")}))
    likes_ben = relation.apply("anna")
    assert likes_ben == Ext(1, frozenset({("ben",)}))
    assert likes_ben.apply("ben") is True
    assert likes_ben.apply("cara") is False


def test_regression_object_shift_argument_order(fixed_world, parser):
    from mtg.terms import pretty

    parsed = parser.parse("Anna likes Ben.")
    term = beta_normalize(parsed.best.term)
    assert pretty(term) == "like(anna, ben)"
    assert fixed_world.model.check(term).status == "true"
    parsed = parser.parse("Anna likes Cara.")
    assert fixed_world.model.check(beta_normalize(parsed.best.term)).status == "false"


def test_quantifier_evaluation(fixed_world, parser):
    model = fixed_world.model
    assert model.check(beta_normalize(parser.parse("Every man runs.").best.term)).status == "true"
    assert model.check(beta_normalize(parser.parse("No man sleeps.").best.term)).status == "true"
    assert model.check(beta_normalize(parser.parse("Some man sleeps.").best.term)).status == "false"


def test_presupposition_failure_is_undefined(fixed_world, parser):
    model = fixed_world.model
    result = model.check(beta_normalize(parser.parse("The doctor runs.").best.term))
    assert result.status == "undefined"
    assert "presupposition" in result.reason


def test_undefined_symbol(fixed_world):
    model = fixed_world.model
    term = App(Const("laugh", Fun(E, T)), Const("anna", E))
    result = model.check(term)
    assert result.status == "undefined"
    assert "laugh" in result.reason


def test_ill_typed_input(fixed_world):
    result = fixed_world.model.check(Const("anna", E))
    assert result.status == "ill_typed"


def test_unsupported_quantification_over_function_space(fixed_world):
    var = Var("P", Fun(E, T))
    term = Quant("forall", var, App(var, Const("anna", E)))
    result = fixed_world.model.check(beta_normalize(term))
    assert result.status == "unsupported"


def test_model_validation_catches_dangling_entities():
    model = Model(name="bad")
    model.add_entity("anna")
    model.declare("run", Fun(E, T))
    model.interp["run"] = Ext(1, frozenset({("ghost",)}))
    problems = model.validate()
    assert any("ghost" in problem for problem in problems)


def test_model_validation_catches_arity_mismatch():
    model = Model(name="bad")
    model.add_entity("anna")
    model.declare("run", Fun(E, T))
    model.interp["run"] = Ext(2, frozenset({("anna", "anna")}))
    assert any("arity" in problem for problem in model.validate())


def test_model_json_roundtrip(fixed_world):
    payload = fixed_world.model.to_json()
    restored = Model.from_json(payload)
    assert restored.entities == fixed_world.model.entities
    assert restored.validate() == []
    assert restored.fingerprint() == fixed_world.model.fingerprint()


def test_truth_table(fixed_world):
    table = fixed_world.model.truth_table()
    assert table["run(anna)"] == "true"
    assert table["woman(cara)"] == "true"


def test_check_result_helpers():
    result = CheckResult("true", True, "")
    assert result.decided and result.truth is True
    assert CheckResult("undefined", None, "why").decided is False
