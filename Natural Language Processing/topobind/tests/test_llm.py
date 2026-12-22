"""Offline unit tests for the semantic compiler layer.

Everything here runs without a model and without network access: the
deterministic :class:`RuleBackend` and the scripted :class:`MockBackend` cover
both the offline and the neural code paths.
"""

from __future__ import annotations

import json

import pytest

from topobind.errors import BackendError, CompilationError
from topobind.groups.families import get_group
from topobind.llm.backends import MockBackend, RuleBackend, make_backend, strip_thinking
from topobind.llm.compiler import SemanticCompiler
from topobind.llm.prompts import build_compile_messages
from topobind.llm.verifier import Verifier
from topobind.tasks.binding import BindingGenerator, BindingInstance, Statement, codebook
from topobind.vm import Op, OpKind, Program, compile_binding, execute, read_binding_answer

S3 = get_group("S3")
VALUES = codebook(S3)
VARIABLES = ("x0", "x1", "x2")

FORMAL_TEXT = "x0 = a\nx1 = x0\nx2 = x1\nQuery: x2"


def _instance() -> BindingInstance:
    """A fixed three-variable binding instance (answer ``a``)."""
    return BindingInstance(
        group_name="S3",
        variables=VARIABLES,
        values=VALUES,
        statements=(
            Statement("assign", "x0", value="a"),
            Statement("alias", "x1", source="x0"),
            Statement("alias", "x2", source="x1"),
        ),
        query="x2",
        answer="a",
    )


def _valid_dsl(answer_value: str = "a") -> str:
    """A canned statement-DSL response matching :func:`_instance`."""
    return json.dumps(
        {
            "statements": [
                {"kind": "assign", "target": "x0", "value": answer_value},
                {"kind": "alias", "target": "x1", "source": "x0"},
                {"kind": "alias", "target": "x2", "source": "x1"},
            ],
            "query": "x2",
        }
    )


def _messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


# --------------------------------------------------------------------------- RuleBackend


def test_rule_backend_parses_formal_text() -> None:
    """The offline backend recovers the exact DSL from ``render_text`` output."""
    payload = json.loads(RuleBackend().generate(_messages(_instance().render_text())))
    assert payload["query"] == "x2"
    assert payload["statements"] == [
        {"kind": "assign", "target": "x0", "value": "a"},
        {"kind": "alias", "target": "x1", "source": "x0"},
        {"kind": "alias", "target": "x2", "source": "x1"},
    ]


def test_rule_backend_parses_full_prompt_and_generated_instances() -> None:
    """RuleBackend + verifier + VM reproduce the reference on generated data."""
    verifier = Verifier()
    for seed in range(30):
        for depth in (1, 2, 3):
            instance = BindingGenerator(
                group_name="S3",
                n_vars=depth + 2,
                chain_depth=depth,
                n_distractors=2,
                seed=seed,
            ).sample()
            messages = build_compile_messages(
                instance.render_text(),
                variables=instance.variables,
                values=instance.values,
                group_name=instance.group_name,
            )
            raw = RuleBackend().generate(messages)
            payload = verifier.parse_statement_json(raw)
            typed = verifier.to_instance(
                payload,
                instance.group_name,
                variables=instance.variables,
                values=instance.values,
            )
            program = compile_binding(typed, S3)
            result = execute(program, S3, collect_ledger=True)
            assert result.ok, f"seed={seed} depth={depth}"
            assert result.certificate.verify(program)
            assert read_binding_answer(result, typed, S3) == instance.answer


def test_rule_backend_tolerates_operator_variants() -> None:
    """``let``, ``:=``, ``->``, ``is`` and ``;`` separators are understood."""
    text = "let x0 := a\nthen x1 -> x0\nx2 is x1; Query: x2"
    payload = json.loads(RuleBackend().generate(_messages(text)))
    assert payload["query"] == "x2"
    assert payload["statements"] == [
        {"kind": "assign", "target": "x0", "value": "a"},
        {"kind": "alias", "target": "x1", "source": "x0"},
        {"kind": "alias", "target": "x2", "source": "x1"},
    ]


def test_rule_backend_tolerates_discourse_prefixes() -> None:
    """``finally``/``next``-style prefixes do not derail statement parsing."""
    text = "Let x0 be set to c. Then x1 copies x0. Finally x2 is x1. Query: x2"
    payload = json.loads(RuleBackend().generate(_messages(text)))
    assert payload["query"] == "x2"
    assert payload["statements"] == [
        {"kind": "assign", "target": "x0", "value": "c"},
        {"kind": "alias", "target": "x1", "source": "x0"},
        {"kind": "alias", "target": "x2", "source": "x1"},
    ]


def test_rule_backend_errors_instead_of_dropping_prose_statements() -> None:
    """Operator-like prose that cannot be parsed is an error, not a silent drop."""
    text = "x0 should equal a\nQuery: x0"
    payload = json.loads(RuleBackend().generate(_messages(text)))
    assert "error" in payload


def test_rule_backend_reports_error_json_on_unparsable_input() -> None:
    """Unparsable input becomes an ``{"error": ...}`` payload, never an exception."""
    raw = RuleBackend().generate(_messages("this is definitely not a binding program"))
    payload = json.loads(raw)
    assert "error" in payload


def test_strip_thinking_removes_inline_blocks() -> None:
    """Inline Qwen thinking tags are stripped before JSON parsing."""
    raw = '<thinking>consider the instance</thinking>{"statements": [], "query": "x0"}'
    assert strip_thinking(raw) == '{"statements": [], "query": "x0"}'


# --------------------------------------------------------------------------- compiler


def test_compiler_mock_backend_returns_valid_result() -> None:
    """A canned DSL response compiles, executes and certifies."""
    backend = MockBackend([_valid_dsl()])
    compiler = SemanticCompiler(backend=backend, group_name="S3", max_repairs=2)
    result = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert result.valid, result.problems
    assert result.attempts == 1
    assert result.backend == "mock"
    assert result.answer_name == "a"
    assert result.program is not None
    assert result.certificate is not None
    assert result.certificate.verify(result.program)
    assert result.latency_ms >= 0.0
    assert result.agreement == 1.0


def test_repair_loop_recovers_from_garbage() -> None:
    """The first response is garbage; the repair round recovers."""
    backend = MockBackend(["definitely not JSON", _valid_dsl()])
    compiler = SemanticCompiler(backend=backend, group_name="S3", max_repairs=2)
    result = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert result.valid, result.problems
    assert result.attempts == 2
    assert len(backend.calls) == 2
    repair_content = backend.calls[1][-1]["content"]
    assert "PREVIOUS OUTPUT" in repair_content
    assert FORMAL_TEXT.splitlines()[0] in repair_content


def test_malformed_json_returns_invalid_with_problems() -> None:
    """Exhausted repairs yield ``valid=False`` with problems, not an exception."""
    backend = MockBackend(["not json"] * 3)
    compiler = SemanticCompiler(backend=backend, group_name="S3", max_repairs=2)
    result = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert not result.valid
    assert result.attempts == 3
    assert result.problems
    assert any("JSON" in problem for problem in result.problems)


def test_unknown_variable_is_rejected() -> None:
    """A statement targeting an undeclared variable invalidates the compile."""
    bad = json.dumps(
        {
            "statements": [{"kind": "assign", "target": "y0", "value": "a"}],
            "query": "x0",
        }
    )
    compiler = SemanticCompiler(backend=MockBackend([bad] * 3), group_name="S3", max_repairs=0)
    result = compiler.compile(FORMAL_TEXT, variables=("x0", "x1"), values=VALUES)
    assert not result.valid
    assert any("unknown variable" in problem for problem in result.problems)


def test_unknown_value_is_rejected() -> None:
    """A hallucinated value outside the group codebook is rejected."""
    bad = json.dumps(
        {
            "statements": [{"kind": "assign", "target": "x0", "value": "z"}],
            "query": "x0",
        }
    )
    compiler = SemanticCompiler(backend=MockBackend([bad]), group_name="S3", max_repairs=0)
    result = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert not result.valid
    assert any("unknown value" in problem for problem in result.problems)


def test_majority_voting_selects_modal_answer() -> None:
    """Three samples voting 2:1 select the modal answer."""
    responses = [_valid_dsl("a"), _valid_dsl("b"), _valid_dsl("b")]
    compiler = SemanticCompiler(
        backend=MockBackend(responses), group_name="S3", max_repairs=0, n_samples=3
    )
    result = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert result.valid
    assert result.answer_name == "b"
    assert result.agreement == pytest.approx(2 / 3)
    assert result.attempts == 3


def test_certificate_verification_rejects_tampered_program() -> None:
    """A certificate is bound to the exact program digest that produced it."""
    program = compile_binding(_instance(), S3)
    execution = execute(program, S3, collect_ledger=True)
    verifier = Verifier()
    valid, problems = verifier.verify_certificate(execution, program)
    assert valid, problems
    tampered = Program(
        group_name=program.group_name,
        n_sites=program.n_sites,
        ops=program.ops + (Op(OpKind.BRAID, (0,)),),
        answer_site=program.answer_site,
        initial_charges=program.initial_charges,
    )
    tampered_valid, tampered_problems = verifier.verify_certificate(execution, tampered)
    assert not tampered_valid
    assert tampered_problems


def test_parse_statement_json_tolerates_fences_and_prose() -> None:
    """Fenced/prose-wrapped JSON is extracted; unusable output raises."""
    raw = 'Sure, here it is:\n```json\n{"statements": [], "query": "x0"}\n```\nDone.'
    payload = Verifier.parse_statement_json(raw)
    assert payload == {"statements": [], "query": "x0"}
    with pytest.raises(CompilationError):
        Verifier.parse_statement_json("no json here at all")
    with pytest.raises(CompilationError):
        Verifier.parse_statement_json('{"statements": [}')


def test_backend_transport_errors_propagate() -> None:
    """An exhausted mock backend surfaces as ``BackendError`` (transport class)."""
    compiler = SemanticCompiler(backend=MockBackend([]), group_name="S3", max_repairs=0)
    with pytest.raises(BackendError):
        compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)


def test_compiler_cache_avoids_second_backend_call() -> None:
    """With ``use_cache=True`` a repeated compile reuses the previous result."""
    backend = MockBackend([_valid_dsl()])
    compiler = SemanticCompiler(backend=backend, group_name="S3", max_repairs=0, use_cache=True)
    first = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    second = compiler.compile(FORMAL_TEXT, variables=VARIABLES, values=VALUES)
    assert first.valid and second.valid
    assert len(backend.calls) == 1
    assert first.program is not None and second.program is not None
    assert first.program.digest() == second.program.digest()


def test_backend_factory_honours_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TOPOBIND_LLM_BACKEND=rule`` selects the offline backend; unknown is an error."""
    monkeypatch.setenv("TOPOBIND_LLM_BACKEND", "rule")
    assert make_backend(None).name() == "rule"
    with pytest.raises(BackendError):
        make_backend("does-not-exist")
