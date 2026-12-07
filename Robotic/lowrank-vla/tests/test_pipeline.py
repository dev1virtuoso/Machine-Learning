"""End-to-end smoke: pre-train one epoch, adapt one epoch, evaluate, analyse."""

from __future__ import annotations

import json
from pathlib import Path

from lowrank_vla.config import load_config
from lowrank_vla.train import run_adapt, run_pretrain


def _cfg(tmp_path: Path, **overrides):
    base = {
        "data.dir": str(tmp_path / "data"),
        "data.n_goals_train": 10,
        "data.n_goals_eval": 6,
        "data.n_source": 8,
        "data.n_target": 6,
        "data.eval_episodes": 2,
        "model.d_model": 32,
        "model.depth": 1,
        "model.n_heads": 2,
        "pretrain.epochs": 1,
        "pretrain.eval_every": 1,
        "pretrain.eval_episodes": 1,
        "adapt.epochs": 1,
        "adapt.eval_every": 1,
        "adapt.eval_episodes": 1,
        "device": "cpu",
    }
    base.update(overrides)
    return load_config("configs/ci_smoke.yaml", overrides=base)


def test_pretrain_then_adapt(tmp_path):
    cfg = _cfg(tmp_path)
    pre = run_pretrain(cfg, tmp_path / "pre")
    assert Path(pre["checkpoint"]).exists()
    assert "success" in pre["metrics"]

    ad = run_adapt(cfg, pre["checkpoint"], rp=4, rl=2, out_dir=tmp_path / "ad", scope="head")
    assert ad["stage"] == "adapt"
    assert ad["params_trainable"] > 0
    assert 0.0 <= ad["best"]["success"] <= 1.0
    assert Path(tmp_path / "ad" / "metrics.json").exists()
    assert json.loads((tmp_path / "ad" / "metrics.json").read_text())["rp"] == 4
