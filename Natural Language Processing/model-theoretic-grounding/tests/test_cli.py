"""CLI smoke tests."""

from __future__ import annotations

from typer.testing import CliRunner

from mtg.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "mtg" in result.stdout


def test_lexicon_check():
    result = runner.invoke(app, ["lexicon-check"])
    assert result.exit_code == 0
    assert '"problems": []' in result.stdout


def test_parse_command():
    result = runner.invoke(app, ["parse", "Anna runs."])
    assert result.exit_code == 0
    assert "run(anna)" in result.stdout


def test_selftest_command():
    result = runner.invoke(app, ["selftest"])
    assert result.exit_code == 0
    assert "selftest ok" in result.stdout


def test_world_new_command(tmp_path):
    out = tmp_path / "world.json"
    result = runner.invoke(app, ["world", "new", "--seed", "3", "--out", str(out)])
    assert result.exit_code == 0
    assert out.exists()
