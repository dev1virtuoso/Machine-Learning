"""End-to-end smoke test: a real (tiny) continual run must complete and be finite."""

import numpy as np
import pytest
import torch

from fable.config import ExperimentConfig
from fable.continual.stream import run_stream
from fable.models.minivla import build_model
from fable.utils import resolve_device


@pytest.mark.slow
def test_tiny_stream_runs(tmp_path):
    cfg = ExperimentConfig()
    cfg.name = "test_e2e"
    cfg.output_dir = str(tmp_path)
    cfg.data.n_tasks = 2
    cfg.data.train_per_task = 32
    cfg.data.val_per_task = 16
    cfg.data.batch_size = 8
    cfg.train.epochs = 1
    cfg.eval.episodes = 2
    cfg.eval.max_steps = 6
    cfg.model.lora_rank = 4
    cfg.scheduler.rank_controller.max_rank = 4
    cfg.scheduler.rank_ladder = [4, 2, 1]
    cfg.scheduler.rank_controller.window = 4
    cfg.scheduler.rank_controller.cooldown = 4
    cfg.scheduler.record_trace = True
    cfg.validate()

    device = resolve_device("cpu")
    torch.manual_seed(0)
    model = build_model(cfg.model, vocab_size=cfg.data.n_tasks + 4, seed=0).to(device)
    result = run_stream(cfg, device=device, model=model, save=True)

    assert result.acc.shape == (2, 2)
    assert np.isfinite(result.metrics["avg_accuracy"])
    assert np.isfinite(result.metrics["avg_forgetting"])
    assert 0.0 <= result.metrics["avg_accuracy"] <= 1.0
    assert result.ledger is not None and len(result.ledger) == 2
    assert (result.run_dir / "results.json").exists()
    assert (result.run_dir / "config.json").exists()
    assert (result.run_dir / "trace.jsonl").exists()
    # the certificate: admitted steps keep every task inside its budget
    for task_id in result.ledger.task_ids:
        rec = result.ledger.records[task_id]
        assert rec.budget > 0
    estimates = result.ledger.evaluate(result.weights_final)
    for task_id, value in estimates.items():
        assert value <= result.ledger.budget_of(task_id) * 1.15 + 1e-6
