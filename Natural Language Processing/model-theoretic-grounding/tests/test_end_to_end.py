"""End-to-end: dataset -> features -> probes -> evaluation -> report."""

from __future__ import annotations

import json

from mtg.config import Config
from mtg.evaluate import evaluate_all, evaluate_probes, save_report
from mtg.grounding import Grounder, GroundingConfig
from mtg.probes.bundle import ProbeBundle


def test_probe_parameter_budget(tiny_bundle):
    bundle = tiny_bundle["bundle"]
    assert 0 < bundle.n_params() < 1_000_000


def test_evaluate_all_produces_every_section(tiny_bundle, lexicon):
    data = tiny_bundle
    grounder = Grounder(
        lexicon,
        backend=data["backend"],
        bundle=data["bundle"],
        config=GroundingConfig(),
    )
    report = evaluate_all(
        data["items"], data["worlds"], data["features"], data["bundle"], grounder
    )
    assert report["n_items"] > 0
    assert set(report["probes"]) >= {"type", "denotation", "verity", "probe_parameters"}
    assert set(report["grounding"]) == {
        "combined",
        "symbolic_only",
        "neural_only",
        "no_type_selection",
        "strict_abstain",
    }
    combined = report["grounding"]["combined"]
    assert 0.0 <= combined["status_accuracy"] <= 1.0
    assert 0.0 <= combined["coverage"] <= 1.0
    assert 0.0 <= combined["detection_auroc"] <= 1.0


def test_report_renders_markdown(tiny_bundle, lexicon, tmp_path):
    data = tiny_bundle
    grounder = Grounder(
        lexicon,
        backend=data["backend"],
        bundle=data["bundle"],
        config=GroundingConfig(),
    )
    report = evaluate_all(
        data["items"], data["worlds"], data["features"], data["bundle"], grounder
    )
    path = save_report(report, tmp_path / "eval.md")
    text = path.read_text(encoding="utf-8")
    assert "## Probe metrics" in text
    assert "## Grounding decisions" in text
    assert path.with_suffix(".json").exists()
    json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def test_probe_eval_runs_on_every_split(tiny_bundle):
    for split in ("train", "val", "test"):
        metrics = evaluate_probes(
            tiny_bundle["features"], tiny_bundle["bundle"], tiny_bundle["worlds"], split=split
        )
        assert "accuracy" in metrics["type"]
        assert "top1" in metrics["denotation"]
        assert "auroc_true_vs_false" in metrics["verity"]


def test_bundle_survives_roundtrip_and_still_predicts(tiny_bundle, tmp_path):
    directory = tiny_bundle["bundle"].save(tmp_path / "b")
    restored = ProbeBundle.load(directory)
    import numpy as np

    vector = np.zeros((1, restored.feature_dim), dtype=np.float32)
    assert restored.predict_verity(vector)["label"] in ("true", "false", "undefined")
    assert restored.score_symbols(vector, ["anna"])[0]["symbol"] == "anna"


def test_config_defaults_are_consistent():
    config = Config()
    assert config.get("backend.kind") in ("auto", "qwen", "hash")
    assert config.get("probe.class_weights") is False
    assert config.get("grounding.disagreement_policy", "trust_symbolic") in (
        "trust_symbolic",
        "abstain",
    )
    assert config.get("paths.lexicon").endswith("core.yaml")
