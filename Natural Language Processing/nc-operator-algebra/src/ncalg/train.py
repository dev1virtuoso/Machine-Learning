"""Training, evaluation and checkpointing.

The trainer is intentionally dependency-light (plain PyTorch): it must run on a
laptop CPU or Apple MPS, not only on a GPU cluster.  Mixed precision is enabled
on CUDA; on CPU/MPS we stay in float32 for numerical stability of the
exponential-map parameterizations.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ncalg.data.base import Split, make_loader
from ncalg.nn.models import ModelConfig, build_model, count_parameters


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    patience: int = 15
    eval_batch_size: int = 256
    device: str = "cpu"
    amp: bool = True
    verbose: bool = False
    num_threads: int = 4

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown train config keys: {sorted(unknown)}")
        return cls(**dict(d))


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, batch_size: int = 256, device: str | torch.device = "cpu") -> dict:
    """Return loss, accuracy and per-class accuracy on ``split``."""
    device = torch.device(device)
    model.eval()
    loader = make_loader(split, batch_size=batch_size, shuffle=False)
    correct = 0
    total = 0
    loss_sum = 0.0
    preds = []
    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        logits = model(input_ids, attention_mask)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        loss_sum += float(loss.item())
        pred = logits.argmax(-1)
        preds.append(pred.cpu())
        correct += int((pred == labels).sum().item())
        total += int(labels.numel())
    preds_t = torch.cat(preds) if preds else torch.zeros(0, dtype=torch.long)
    num_classes = int(split.labels.max().item()) + 1 if len(split) else 0
    per_class = {}
    for c in range(num_classes):
        m = split.labels == c
        if int(m.sum()) > 0:
            per_class[str(c)] = float((preds_t[m] == c).float().mean().item())
    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": correct / max(total, 1),
        "n": total,
        "per_class_accuracy": per_class,
        "predictions": preds_t,
    }


class Trainer:
    """Trains a classifier with AdamW, warmup-cosine schedule and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        train_split: Split,
        val_split: Split,
        cfg: TrainConfig,
        *,
        device: str | torch.device | None = None,
        seed: int = 0,
        out_dir: str | Path | None = None,
    ):
        self.model = model
        self.train_split = train_split
        self.val_split = val_split
        self.cfg = cfg
        self.device = torch.device(device) if device is not None else resolve_device(cfg.device)
        self.seed = seed
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.model.to(self.device)

        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(param)
            else:
                decay.append(param)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
        )
        self.generator = torch.Generator().manual_seed(seed)
        self.steps_per_epoch = max(1, math.ceil(len(train_split) / cfg.batch_size))
        total_steps = cfg.epochs * self.steps_per_epoch
        warmup_steps = max(1, int(cfg.warmup_frac * total_steps))
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._lr_lambda)
        self._step = 0
        self.history: list[dict] = []

    def _lr_lambda(self, step: int) -> float:
        if step < self.warmup_steps:
            return step / max(1, self.warmup_steps)
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    def _autocast(self):
        if self.cfg.amp and self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return torch.autocast("cpu", enabled=False)

    def fit(self) -> dict:
        best_acc = -1.0
        best_loss = float("inf")
        best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        best_epoch = 0
        epochs_without_improvement = 0
        start = time.time()

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            loader = make_loader(
                self.train_split, batch_size=self.cfg.batch_size, shuffle=True, generator=self.generator
            )
            running = 0.0
            seen = 0
            for input_ids, attention_mask, labels in loader:
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    logits = self.model(input_ids, attention_mask)
                    loss = F.cross_entropy(logits, labels)
                loss.backward()
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                self.scheduler.step()
                self._step += 1
                running += float(loss.item()) * labels.numel()
                seen += labels.numel()
                if self.cfg.verbose and self._step % 20 == 0:
                    print(
                        f"  step {self._step:5d} loss {float(loss.item()):.4f} "
                        f"lr {self.optimizer.param_groups[0]['lr']:.2e}",
                        flush=True,
                    )
            train_loss = running / max(seen, 1)
            val = evaluate(self.model, self.val_split, self.cfg.eval_batch_size, self.device)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val["loss"],
                    "val_accuracy": val["accuracy"],
                    "lr": self.optimizer.param_groups[0]["lr"],
                }
            )
            improved = val["accuracy"] > best_acc or (
                val["accuracy"] == best_acc and val["loss"] < best_loss
            )
            if improved:
                best_acc = val["accuracy"]
                best_loss = val["loss"]
                best_epoch = epoch
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if self.cfg.verbose:
                print(
                    f"epoch {epoch:3d} train {train_loss:.4f} val {val['loss']:.4f} "
                    f"acc {val['accuracy']:.4f}"
                )
            if epochs_without_improvement >= self.cfg.patience:
                break

        self.model.load_state_dict(best_state)
        elapsed = time.time() - start
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), self.out_dir / "model.pt")
            (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        return {
            "best_val_accuracy": best_acc,
            "best_val_loss": best_loss,
            "best_epoch": best_epoch,
            "epochs_run": len(self.history),
            "train_time_s": elapsed,
            "history": self.history,
        }


def save_run_metadata(
    out_dir: str | Path,
    *,
    experiment: dict,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    task_info: dict,
    vocab_tokens: list[str],
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": experiment,
        "model": model_cfg.to_dict(),
        "train": asdict(train_cfg),
        "task": task_info,
        "vocab": vocab_tokens,
    }
    (out_dir / "config.json").write_text(json.dumps(payload, indent=2, default=str))


def load_checkpoint(run_dir: str | Path, device: str = "cpu") -> tuple[nn.Module, dict, list[str]]:
    """Rebuild a model from a run directory and load its weights."""
    run_dir = Path(run_dir)
    payload = json.loads((run_dir / "config.json").read_text())
    model_cfg = ModelConfig.from_dict(payload["model"])
    vocab = payload["vocab"]
    # fixed-generator models need a generator table at construction time; the real
    # table is a persistent buffer inside model.pt and overwrites the placeholder.
    from ncalg.algebras.registry import build_algebra

    algebra = build_algebra(model_cfg.algebra)
    placeholder = torch.zeros(len(vocab), algebra.dim)
    model = build_model(model_cfg, len(vocab), token_generators=placeholder)
    state = torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, payload, vocab


def train_and_evaluate(experiment: dict, out_dir: str | Path, *, verbose: bool = False) -> dict:
    """Full single-run pipeline: build task -> build model -> train -> test."""
    from ncalg.data.order import OrderTaskConfig, build_order_task

    out_dir = Path(out_dir)
    exp = dict(experiment)
    task = build_order_task(OrderTaskConfig.from_dict(exp["task"]))
    model_cfg = ModelConfig.from_dict(exp["model"])
    train_cfg = TrainConfig.from_dict(exp.get("train", {}))
    if verbose:
        train_cfg.verbose = True
    seed = int(exp.get("seed", 0))
    set_seed(seed)
    if train_cfg.num_threads:
        torch.set_num_threads(train_cfg.num_threads)
    device = resolve_device(train_cfg.device)
    model = build_model(model_cfg, len(task["vocab"]), token_generators=task["token_generators"])

    trainer = Trainer(
        model,
        task["train"],
        task["val"],
        train_cfg,
        device=device,
        seed=seed,
        out_dir=out_dir,
    )
    fit_info = trainer.fit()
    iid = evaluate(model, task["iid"], train_cfg.eval_batch_size, device)
    ood = evaluate(model, task["ood"], train_cfg.eval_batch_size, device)

    metrics = {
        "suite": exp.get("suite", "custom"),
        "variant": exp.get("variant", exp["model"].get("kind", "model")),
        "seed": seed,
        "n_train": len(task["train"]),
        "n_train_per_class": exp["task"].get("n_train_per_class"),
        "params": count_parameters(model),
        "algebra": getattr(model, "algebra", task["algebra"]).name,
        "task": task["task"],
        "iid_accuracy": iid["accuracy"],
        "iid_loss": iid["loss"],
        "ood_accuracy": ood["accuracy"],
        "ood_loss": ood["loss"],
        "best_val_accuracy": fit_info["best_val_accuracy"],
        "best_epoch": fit_info["best_epoch"],
        "epochs_run": fit_info["epochs_run"],
        "train_time_s": fit_info["train_time_s"],
        "commutative_ceiling": {str(k): v for k, v in task.get("ceiling", {}).items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_run_metadata(
        out_dir,
        experiment=exp,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        task_info={k: v for k, v in exp["task"].items()},
        vocab_tokens=task["vocab"].tokens,
    )
    return metrics
