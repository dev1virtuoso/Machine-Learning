"""End-to-end training, checkpointing and evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ncalg.data.order import OrderTaskConfig, build_order_task
from ncalg.train import evaluate, load_checkpoint, train_and_evaluate

torch.set_num_threads(2)


def _tiny_experiment(tmp: Path) -> dict:
    return {
        "suite": "test",
        "variant": "nc_s3",
        "task": {
            "kind": "permutation",
            "train_lengths": [2, 3],
            "ood_lengths": [6],
            "n_train_per_class": 4,
            "n_val_per_class": 4,
            "n_iid": 120,
            "n_ood": 120,
            "seed": 0,
            "include_ceiling": False,
        },
        "model": {
            "kind": "operator",
            "algebra": "s3",
            "fixed_generators": True,
            "compose": "ordered",
            "hidden": 16,
        },
        "train": {"epochs": 15, "batch_size": 16, "lr": 0.01, "patience": 5, "device": "cpu"},
        "seed": 0,
    }


def test_train_save_reload_and_evaluate(tmp_path):
    exp = _tiny_experiment(tmp_path)
    run_dir = tmp_path / "run"
    metrics = train_and_evaluate(exp, run_dir)

    assert (run_dir / "model.pt").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert json.loads((run_dir / "metrics.json").read_text())["iid_accuracy"] == metrics["iid_accuracy"]
    assert metrics["params"] > 0
    assert metrics["epochs_run"] >= 1
    assert metrics["algebra"] == "R[S3]"

    # structured algebra model reaches the ceiling of this tiny task almost immediately
    assert metrics["iid_accuracy"] >= 0.9
    assert metrics["ood_accuracy"] >= 0.9

    model, payload, vocab = load_checkpoint(run_dir)
    task = build_order_task(OrderTaskConfig.from_dict(payload["experiment"]["task"]))
    result = evaluate(model, task["iid"], device="cpu")
    assert result["accuracy"] == metrics["iid_accuracy"]
    assert payload["vocab"] == vocab


def test_commutative_model_cannot_exceed_ceiling(tmp_path):
    exp = _tiny_experiment(tmp_path)
    exp["variant"] = "sum"
    exp["model"] = {"kind": "operator", "algebra": "s3", "fixed_generators": True, "compose": "sum", "hidden": 16}
    metrics = train_and_evaluate(exp, tmp_path / "sum_run")
    # the commutative ceiling for lengths 2-3 is well below 90%
    assert metrics["iid_accuracy"] < 0.9
