"""Offline CLI tests via Typer's ``CliRunner``.

The CLI is exercised exactly as a user would: deterministic commands only
(``groups``, ``demo``, ``selfcheck``, ``compile --backend rule``, ``verify``).
No model and no network are involved.
"""

from __future__ import annotations

import json

from typer.testing import CliRunner

from topobind.cli import app
from topobind.groups.families import get_group
from topobind.tasks.binding import BindingGenerator
from topobind.vm import compile_binding

runner = CliRunner()

FORMAL_TEXT = "x0 = a\nx1 = x0\nx2 = x1\nQuery: x2"


def test_groups_table() -> None:
    """``groups`` renders the registry as a table."""
    result = runner.invoke(app, ["groups"])
    assert result.exit_code == 0, result.output
    assert "S3" in result.stdout
    assert "A4" in result.stdout


def test_groups_json() -> None:
    """``groups --json`` emits parseable registry JSON."""
    result = runner.invoke(app, ["groups", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    names = [entry["name"] for entry in payload]
    assert "S3" in names
    s3 = next(entry for entry in payload if entry["name"] == "S3")
    assert s3["order"] == 6


def test_braid_conserves_charge() -> None:
    """``braid`` reports exact total-charge invariance."""
    result = runner.invoke(
        app, ["braid", "--group", "S3", "--n", "5", "--length", "8", "--seed", "0"]
    )
    assert result.exit_code == 0, result.output
    assert "PASS total charge invariance" in result.stdout


def test_demo_end_to_end() -> None:
    """``demo`` runs compile -> execute -> certificate -> invariance."""
    result = runner.invoke(app, ["demo", "--group", "S3"])
    assert result.exit_code == 0, result.output
    assert "PASS demo" in result.stdout
    assert "certificate" in result.stdout.lower()


def test_selfcheck_passes() -> None:
    """``selfcheck`` exits zero when every check passes."""
    result = runner.invoke(app, ["selfcheck"])
    assert result.exit_code == 0, result.output
    assert "selfcheck PASSED" in result.stdout


def test_compile_with_rule_backend() -> None:
    """``compile --backend rule`` decodes the correct answer."""
    result = runner.invoke(app, ["compile", "--backend", "rule", "--text", FORMAL_TEXT])
    assert result.exit_code == 0, result.output
    assert "answer: a" in result.stdout
    assert "PASS compilation" in result.stdout


def test_compile_json_output() -> None:
    """``compile --json`` emits the full result document."""
    result = runner.invoke(app, ["compile", "--backend", "rule", "--text", FORMAL_TEXT, "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["answer_name"] == "a"
    assert payload["program"]["group"] == "S3"


def test_ask_reports_certificate() -> None:
    """``ask`` reports the certified answer."""
    result = runner.invoke(app, ["ask", "--backend", "rule", "--text", FORMAL_TEXT])
    assert result.exit_code == 0, result.output
    assert "answer" in result.stdout
    assert "PASS verdict" in result.stdout


def test_compile_invalid_text_exits_nonzero() -> None:
    """Unparsable text makes ``compile`` exit non-zero."""
    result = runner.invoke(app, ["compile", "--backend", "rule", "--text", "this is not a program"])
    assert result.exit_code == 1
    assert "problem" in result.stdout


def test_verify_valid_program_file(tmp_path) -> None:
    """``verify`` accepts a valid program JSON file."""
    instance = BindingGenerator(group_name="S3", n_vars=4, chain_depth=2, seed=2).sample()
    program = compile_binding(instance, get_group("S3"))
    path = tmp_path / "program.json"
    path.write_text(json.dumps(program.to_json()), encoding="utf-8")
    result = runner.invoke(app, ["verify", str(path)])
    assert result.exit_code == 0, result.output
    assert "PASS verification" in result.stdout


def test_verify_accepts_compiler_result_file(tmp_path) -> None:
    """``verify`` also accepts a CompilerResult JSON document."""
    instance = BindingGenerator(group_name="S3", n_vars=4, chain_depth=2, seed=3).sample()
    program = compile_binding(instance, get_group("S3"))
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"program": program.to_json(), "valid": True}), encoding="utf-8")
    result = runner.invoke(app, ["verify", str(path)])
    assert result.exit_code == 0, result.output


def test_verify_missing_path_exits_nonzero(tmp_path) -> None:
    """A missing program path makes ``verify`` exit non-zero."""
    missing = tmp_path / "does-not-exist.json"
    result = runner.invoke(app, ["verify", str(missing)])
    assert result.exit_code != 0


def test_verify_corrupt_json_exits_nonzero(tmp_path) -> None:
    """Corrupt program JSON makes ``verify`` exit non-zero."""
    path = tmp_path / "broken.json"
    path.write_text("{not valid json", encoding="utf-8")
    result = runner.invoke(app, ["verify", str(path)])
    assert result.exit_code != 0
    assert "error" in result.stdout.lower()


def test_unknown_group_exits_nonzero() -> None:
    """An unknown group name makes ``compile`` exit non-zero."""
    result = runner.invoke(app, ["groups"])
    assert result.exit_code == 0
    result = runner.invoke(
        app, ["compile", "--backend", "rule", "--group", "nope", "--text", FORMAL_TEXT]
    )
    assert result.exit_code != 0
    assert "error" in result.stdout.lower()
