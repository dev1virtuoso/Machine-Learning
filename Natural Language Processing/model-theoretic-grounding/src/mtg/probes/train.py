"""Training the three probes on cached features.

Training is deliberately small: the base model is frozen and the feature
matrix is cached, so an epoch is a handful of matrix multiplications.  The
default configuration fits all three probes in a few seconds on a laptop CPU
and produces a bundle well under the one-million-parameter budget.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bundle import ProbeBundle
from .extract import FeatureSet
from .heads import DenotationHead, TypeHead, VerityHead


@dataclass
class ProbeTrainConfig:
    """Hyper-parameters for probe training."""

    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-2
    hidden: int = 256
    dropout: float = 0.1
    embed_dim: int = 64
    seed: int = 0
    device: str = "auto"
    patience: int = 8
    #: Weight the cross-entropy by inverse class frequency.  Off by default:
    #: measured on the reference run it raises type macro-F1 (0.19 -> 0.22)
    #: but costs a large amount of accuracy (0.47 -> 0.29), and accuracy is what
    #: parse selection needs.
    class_weights: bool = False
    verbose: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "hidden": self.hidden,
            "dropout": self.dropout,
            "embed_dim": self.embed_dim,
            "seed": self.seed,
            "device": self.device,
            "patience": self.patience,
            "class_weights": self.class_weights,
        }


def _resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    scores: List[float] = []
    for label in range(n_classes):
        tp = int(((y_pred == label) & (y_true == label)).sum())
        fp = int(((y_pred == label) & (y_true != label)).sum())
        fn = int(((y_pred != label) & (y_true == label)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(scores)) if scores else 0.0


def _fit_classifier(
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: ProbeTrainConfig,
    device: str,
    n_classes: int,
) -> Dict[str, Any]:
    """Mini-batch training with early stopping; returns a report."""
    import torch
    from torch import nn

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    if config.class_weights and len(y_train):
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
        weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
    else:
        loss_fn = nn.CrossEntropyLoss()

    xt = torch.from_numpy(x_train).to(device)
    yt = torch.from_numpy(y_train).long().to(device)
    if len(x_val):
        xv = torch.from_numpy(x_val).to(device)
        yv = torch.from_numpy(y_val).long().to(device)
    else:
        xv, yv = xt, yt

    generator = np.random.default_rng(config.seed)
    history: List[Dict[str, float]] = []
    best_loss = float("inf")
    best_state = None
    best_epoch = -1
    stale = 0

    for epoch in range(config.epochs):
        model.train()
        order = generator.permutation(len(xt))
        total = 0.0
        for start in range(0, len(order), config.batch_size):
            batch = torch.from_numpy(order[start : start + config.batch_size]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xt[batch])
            loss = loss_fn(logits, yt[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        train_loss = total / max(1, len(xt))

        model.eval()
        with torch.inference_mode():
            val_logits = model(xv)
            val_loss = float(loss_fn(val_logits, yv))
            val_pred = val_logits.argmax(dim=-1).cpu().numpy()
        val_acc = float((val_pred == y_val).mean()) if len(y_val) else float("nan")
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc}
        )
        if config.verbose and epoch % 5 == 0:
            print(
                f"    epoch {epoch:3d} train {train_loss:.4f} val {val_loss:.4f} acc {val_acc:.3f}",
                flush=True,
            )
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        final_logits = model(xv)
        final_pred = final_logits.argmax(dim=-1).cpu().numpy()
    accuracy = float((final_pred == y_val).mean()) if len(y_val) else float("nan")
    report = {
        "n_train": int(len(x_train)),
        "n_val": int(len(x_val)),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_loss),
        "val_accuracy": accuracy,
        "val_macro_f1": _f1_macro(y_val, final_pred, n_classes),
        "history": history,
    }
    return report


def train_probes(
    features: FeatureSet,
    output_dir: str | Path,
    config: Optional[ProbeTrainConfig] = None,
) -> Tuple[ProbeBundle, Dict[str, Any]]:
    """Fit type, denotation and verity probes and save a bundle."""
    config = config or ProbeTrainConfig()
    import torch

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = _resolve_device(config.device)

    splits = np.array(features.item_splits)
    row_split = splits[features.row_item]
    is_span = features.row_kind == 0
    is_sentence = features.row_kind == 1
    other_index = features.type_classes.index("other") if "other" in features.type_classes else -1

    type_mask = is_span & (features.row_label >= 0) & (features.row_label != other_index)
    den_mask = is_span & (features.row_symbol >= 0)
    ver_mask = is_sentence & (features.row_label >= 0)

    def split_of(mask: np.ndarray, split: str) -> np.ndarray:
        return mask & (row_split == split)

    train_mask = split_of(type_mask, "train")
    val_mask = split_of(type_mask, "val")
    if val_mask.sum() == 0:
        val_mask = split_of(type_mask, "test")

    started = time.time()
    type_head = TypeHead(
        features.feature_dim, len(features.type_classes), hidden=config.hidden, dropout=config.dropout
    )
    type_report = _fit_classifier(
        type_head,
        features.feat[train_mask],
        features.row_label[train_mask],
        features.feat[val_mask],
        features.row_label[val_mask],
        config,
        device,
        len(features.type_classes),
    )

    den_train = split_of(den_mask, "train")
    den_val = split_of(den_mask, "val")
    if den_val.sum() == 0:
        den_val = split_of(den_mask, "test")
    denotation_head = DenotationHead(
        features.feature_dim,
        len(features.symbols),
        embed_dim=config.embed_dim,
        dropout=config.dropout,
    )
    denotation_head = denotation_head.to(device)
    optimizer = torch.optim.AdamW(
        denotation_head.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    xt = torch.from_numpy(features.feat[den_train]).to(device)
    yt = torch.from_numpy(features.row_symbol[den_train]).long().to(device)
    xv = torch.from_numpy(features.feat[den_val]).to(device)
    yv = torch.from_numpy(features.row_symbol[den_val]).long().to(device)
    generator = np.random.default_rng(config.seed)
    best_den_loss, best_den_state, stale = float("inf"), None, 0
    den_history: List[Dict[str, float]] = []
    for epoch in range(config.epochs):
        denotation_head.train()
        order = generator.permutation(len(xt))
        for start in range(0, len(order), config.batch_size):
            batch = torch.from_numpy(order[start : start + config.batch_size]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = denotation_head(xt[batch])
            loss = loss_fn(logits, yt[batch])
            loss.backward()
            optimizer.step()
        denotation_head.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(denotation_head(xv), yv))
            top1 = float(
                (denotation_head(xv).argmax(dim=-1) == yv).float().mean().item()
            )
        den_history.append({"epoch": epoch, "val_loss": val_loss, "val_top1": top1})
        if val_loss < best_den_loss - 1e-5:
            best_den_loss = val_loss
            best_den_state = {
                k: v.detach().clone() for k, v in denotation_head.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_den_state is not None:
        denotation_head.load_state_dict(best_den_state)
    denotation_head.eval()
    with torch.inference_mode():
        final_top1 = float(
            (denotation_head(xv).argmax(dim=-1) == yv).float().mean().item()
        )

    ver_train = split_of(ver_mask, "train")
    ver_val = split_of(ver_mask, "val")
    if ver_val.sum() == 0:
        ver_val = split_of(ver_mask, "test")
    verity_head = VerityHead(
        features.feature_dim, 3, hidden=config.hidden, dropout=config.dropout
    )
    verity_report = _fit_classifier(
        verity_head,
        features.feat[ver_train],
        features.row_label[ver_train],
        features.feat[ver_val],
        features.row_label[ver_val],
        config,
        device,
        3,
    )

    bundle = ProbeBundle(
        type_head=type_head.cpu(),
        verity_head=verity_head.cpu(),
        denotation_head=denotation_head.cpu(),
        feature_dim=features.feature_dim,
        layers=list(features.layers),
        symbol_vocab=list(features.symbols),
        type_classes=list(features.type_classes),
        backend_info=dict(features.backend_info),
        lexicon_checksum=features.lexicon_checksum,
        hidden=config.hidden,
        embed_dim=config.embed_dim,
    )
    report = {
        "config": config.to_json(),
        "device": device,
        "seconds": round(time.time() - started, 2),
        "parameters": bundle.n_params(),
        "type": {k: v for k, v in type_report.items() if k != "history"},
        "denotation": {
            "n_train": int(den_train.sum()),
            "n_val": int(den_val.sum()),
            "best_val_loss": float(best_den_loss),
            "val_top1": final_top1,
        },
        "verity": {k: v for k, v in verity_report.items() if k != "history"},
        "type_history": type_report["history"],
        "verity_history": verity_report["history"],
        "denotation_history": den_history,
        "split_sizes": {
            "type": {"train": int(train_mask.sum()), "val": int(val_mask.sum())},
            "denotation": {"train": int(den_train.sum()), "val": int(den_val.sum())},
            "verity": {"train": int(ver_train.sum()), "val": int(ver_val.sum())},
        },
    }
    bundle.train_report = report
    bundle.save(output_dir)
    (Path(output_dir) / "train_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return bundle, report
