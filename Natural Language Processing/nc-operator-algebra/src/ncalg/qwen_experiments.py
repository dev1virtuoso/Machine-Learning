"""Qwen experiments: offline smoke test, SST-2 training, and a non-commutativity demo."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from ncalg.algebras.registry import build_algebra
from ncalg.nn.qwen import (
    QwenOperatorClassifier,
    QwenOperatorConfig,
    QwenOperatorPrefixLM,
)
from ncalg.train import TrainConfig, Trainer, evaluate, resolve_device


def _tiny_qwen_dir() -> str:
    """Create a tiny, randomly initialised Qwen2 checkpoint for offline tests."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    tmp = tempfile.mkdtemp(prefix="ncalg-tiny-qwen-")
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(tmp)
    return tmp


def qwen_smoke(algebra: str = "matrix:3") -> dict:
    """End-to-end code-path test on a tiny Qwen, no network and no weights needed."""

    torch.manual_seed(0)
    tiny = _tiny_qwen_dir()
    print(f"tiny Qwen2 checkpoint: {tiny}")
    qcfg = QwenOperatorConfig(model_name=tiny, algebra=algebra, num_classes=3, hidden=32)
    classifier = QwenOperatorClassifier(qcfg)
    ids = torch.randint(1, 256, (2, 8))
    mask = torch.ones_like(ids)
    logits = classifier(ids, mask)
    loss = F.cross_entropy(logits, torch.zeros(2, dtype=torch.long))
    loss.backward()
    report = classifier.parameter_report()
    print(f"classifier: logits={tuple(logits.shape)} loss={loss.item():.4f}")
    print(f"  parameters: {report}, extra trainable projection/head only")
    element = classifier.algebra_element(ids, mask)
    print(f"  phrase operator: shape={tuple(element.shape)} norm={element.norm(dim=-1).tolist()}")

    prefix_cfg = QwenOperatorConfig(
        model_name=tiny, algebra=algebra, num_classes=3, hidden=32, prefix_len=4, max_length=64
    )
    prefix = QwenOperatorPrefixLM(prefix_cfg)
    out = prefix(ids, mask, labels=ids)
    out["loss"].backward()
    generated = prefix.generate(ids, mask, max_new_tokens=4, do_sample=False)
    print(f"prefix LM: lm_loss={out['loss'].item():.4f} generated={tuple(generated.shape)}")

    # checkpoint round-trip for the classifier head (eval mode: no dropout)
    classifier.eval()
    with tempfile.TemporaryDirectory() as d:
        classifier.save_pretrained(d)
        reloaded = QwenOperatorClassifier.from_pretrained(d).eval()
        assert torch.allclose(reloaded(ids, mask), classifier(ids, mask), atol=1e-5)
        print("checkpoint round-trip: OK")

    print("\nQWEN SMOKE TEST PASSED")
    return {"loss": loss.detach().item(), "params": report, "generated_shape": tuple(generated.shape)}


def _tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@torch.no_grad()
def qwen_demo(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    algebra: str = "matrix:3",
    prompt: str = "dog bites man",
) -> dict:
    """Load a real Qwen, tokenize a prompt and its reversal, show the operators differ."""
    tok = _tokenizer(model_name)
    cfg = QwenOperatorConfig(model_name=model_name, algebra=algebra, num_classes=2)
    device = resolve_device("auto")
    t0 = time.time()
    model = QwenOperatorClassifier(cfg).to(device).eval()
    load_s = time.time() - t0
    print(f"loaded {model_name} on {device} in {load_s:.1f}s, params={model.parameter_report()}")

    def analyze(text: str) -> dict:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=cfg.max_length)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        element = model.algebra_element(ids, mask)
        a = build_algebra(algebra)
        return {
            "text": text,
            "tokens": tok.convert_ids_to_tokens(ids[0]),
            "element_norm": float(a.norm(element)),
            "element": element.cpu(),
        }

    a = build_algebra(algebra)
    forward = analyze(prompt)
    words = prompt.split()
    reversed_prompt = " ".join(reversed(words))
    backward = analyze(reversed_prompt)
    comm = a.commutator(forward["element"], backward["element"])
    rel = float(a.norm(comm) / (a.norm(forward["element"]) + 1e-8))
    print(f"prompt:   {prompt}")
    print(f"reversed: {reversed_prompt}")
    print(f"represented tokens (prompt): {forward['tokens']}")
    print(f"||P|| = {forward['element_norm']:.4f}   ||[P_forward, P_reverse]|| / ||P|| = {rel:.4f}")
    print("(with an untrained operator projection this is a mechanism check, not a semantic claim;")
    print(" train with `ncalg qwen-train` for a task-specific lexicon.)")
    return {"relative_commutator": rel, "load_time_s": load_s}


def train_qwen_sst2(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    algebra: str = "matrix:3",
    max_train: int = 2000,
    max_val: int = 500,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 1e-3,
    out_dir: str | Path = "results/qwen_sst2",
    max_length: int = 64,
    verbose: bool = False,
) -> dict:
    """Train the operator readout on SST-2 with a frozen Qwen backbone."""
    from ncalg.data.text import load_text_split

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _tokenizer(model_name)
    print(f"loading SST-2 (train<={max_train}, val<={max_val})")
    train_split = load_text_split("sst2", "train", tok, max_length=max_length, max_samples=max_train)
    val_split = load_text_split(
        "sst2", "validation", tok, max_length=max_length, max_samples=max_val
    )
    print(f"train={len(train_split)} val={len(val_split)}")

    cfg = QwenOperatorConfig(
        model_name=model_name,
        algebra=algebra,
        num_classes=2,
        freeze_backbone=True,
        detach_backbone=True,
        dtype="float32",
        max_length=max_length,
    )
    device = resolve_device("auto")
    print(f"device={device}")
    model = QwenOperatorClassifier(cfg).to(device)
    report = model.parameter_report()
    print(f"parameters: total={report['total']:,} trainable={report['trainable']:,}")

    train_cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=0.01,
        grad_clip=1.0,
        patience=2,
        eval_batch_size=max(32, batch_size * 4),
        device=str(device),
        amp=False,
        num_threads=4,
        verbose=verbose,
    )
    trainer = Trainer(
        model,
        train_split,
        val_split,
        train_cfg,
        device=device,
        seed=0,
        out_dir=None,  # the backbone is not saved: only the head checkpoint is written below
    )
    t0 = time.time()
    fit = trainer.fit()
    val = evaluate(model, val_split, train_cfg.eval_batch_size, device)
    train_eval = evaluate(model, train_split.subset(list(range(min(500, len(train_split))))), 64, device)
    metrics = {
        "experiment": "qwen_sst2",
        "model_name": model_name,
        "algebra": algebra,
        "n_train": len(train_split),
        "n_val": len(val_split),
        "params_total": report["total"],
        "params_trainable": report["trainable"],
        "val_accuracy": val["accuracy"],
        "train_accuracy_subset": train_eval["accuracy"],
        "best_val_accuracy": fit["best_val_accuracy"],
        "epochs_run": fit["epochs_run"],
        "train_time_s": time.time() - t0,
        "device": str(device),
    }
    model.save_pretrained(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"saved head to {out_dir}")
    return metrics


@torch.no_grad()
def _collect_hidden(
    model: QwenOperatorClassifier, split, batch_size: int, device: torch.device
):
    from ncalg.data.base import make_loader

    loader = make_loader(split, batch_size=batch_size, shuffle=False)
    hidden, masks, labels = [], [], []
    for input_ids, attention_mask, label in loader:
        out = model.encoder.backbone(
            input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)
        )
        hidden.append(out.last_hidden_state.float().cpu())
        masks.append(attention_mask)
        labels.append(label)
    return torch.cat(hidden), torch.cat(masks), torch.cat(labels)


def _cached_hidden(model, train_split, val_split, device, cache_path: Path, batch_size: int = 16):
    """Extract (or reload) frozen Qwen hidden states once."""
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"reusing cached hidden states: {cache_path}")
        return payload["train"], payload["val"]
    h_train, m_train, y_train = _collect_hidden(model, train_split, batch_size, device)
    h_val, m_val, y_val = _collect_hidden(model, val_split, batch_size, device)
    payload = {
        "train": (h_train, m_train, y_train),
        "val": (h_val, m_val, y_val),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"cached hidden states to {cache_path}")
    return payload["train"], payload["val"]


def linear_probe_accuracy(h_train, m_train, y_train, h_val, m_val, y_val, epochs: int = 200):
    """Mean-pooled linear probe on frozen Qwen features (diagnostic baseline)."""
    def pool(h, m):
        w = m.unsqueeze(-1).float()
        return (h * w).sum(1) / w.sum(1).clamp_min(1.0)

    x_tr, x_va = pool(h_train, m_train), pool(h_val, m_val)
    probe = torch.nn.Linear(x_tr.shape[-1], 2)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(probe(x_tr), y_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((probe(x_va).argmax(-1) == y_val).float().mean())


def train_qwen_cached(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    algebra: str = "matrix:3",
    max_train: int = 800,
    max_val: int = 300,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    out_dir: str | Path = "results/qwen_sst2",
    max_length: int = 48,
    projection_init_std: float = 0.02,
    readout: str = "state",
) -> dict:
    """Frozen-feature training: cache Qwen hidden states once, then train the head.

    This is the efficient deployment path.  The 0.5B forward pass is done exactly
    once per example; the algebra head (projection + readout + classifier) is
    then trained for many epochs on cached features in seconds.
    """
    from ncalg.data.text import load_text_split

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _tokenizer(model_name)
    train_split = load_text_split("sst2", "train", tok, max_length=max_length, max_samples=max_train)
    val_split = load_text_split(
        "sst2", "validation", tok, max_length=max_length, max_samples=max_val
    )
    print(f"train={len(train_split)} val={len(val_split)}")

    cfg = QwenOperatorConfig(
        model_name=model_name,
        algebra=algebra,
        num_classes=2,
        freeze_backbone=True,
        detach_backbone=True,
        max_length=max_length,
        projection_init_std=projection_init_std,
        readout=readout,
    )
    device = resolve_device("auto")
    model = QwenOperatorClassifier(cfg).to(device).eval()
    report = model.parameter_report()
    print(f"device={device} parameters: {report}")

    t0 = time.time()
    cache_path = out_dir / f"hidden_cache_{max_train}_{max_val}_{max_length}.pt"
    (h_train, m_train, y_train), (h_val, m_val, y_val) = _cached_hidden(
        model, train_split, val_split, device, cache_path
    )
    cache_s = time.time() - t0
    print(f"hidden states ready in {cache_s:.1f}s: train={tuple(h_train.shape)} val={tuple(h_val.shape)}")
    probe_acc = linear_probe_accuracy(h_train, m_train, y_train, h_val, m_val, y_val)
    print(f"mean-pooled linear probe on frozen features: {probe_acc:.4f}")

    model.to("cpu")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(h_train) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch
    )
    best_acc = -1.0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("encoder.backbone.")}
    history = []
    t1 = time.time()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(h_train))
        total_loss = 0.0
        for start in range(0, len(h_train), batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model.forward_from_hidden(h_train[idx], m_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(idx)
        # evaluation on cached val features
        model.eval()
        with torch.no_grad():
            val_logits = model.forward_from_hidden(h_val, m_val)
            val_acc = float((val_logits.argmax(-1) == y_val).float().mean())
        model.train()
        history.append({"epoch": epoch, "train_loss": total_loss / len(h_train), "val_accuracy": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
                if not k.startswith("encoder.backbone.")
            }
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} train_loss {total_loss / len(h_train):.4f} val_acc {val_acc:.4f}")
    model.load_state_dict(best_state, strict=False)
    model.eval()
    with torch.no_grad():
        val_logits = model.forward_from_hidden(h_val, m_val)
        val_acc = float((val_logits.argmax(-1) == y_val).float().mean())
        train_logits = model.forward_from_hidden(h_train[: min(400, len(h_train))], m_train[: min(400, len(h_train))])
        train_acc = float((train_logits.argmax(-1) == y_train[: min(400, len(h_train))]).float().mean())
    train_s = time.time() - t1
    metrics = {
        "experiment": "qwen_sst2_cached",
        "model_name": model_name,
        "algebra": algebra,
        "n_train": len(train_split),
        "n_val": len(val_split),
        "max_length": max_length,
        "params_total": report["total"],
        "params_trainable": report["trainable"],
        "val_accuracy": val_acc,
        "train_accuracy_head": train_acc,
        "best_val_accuracy": best_acc,
        "cache_time_s": cache_s,
        "head_train_time_s": train_s,
        "epochs": epochs,
        "linear_probe_val_accuracy": probe_acc,
        "history": history,
    }
    model.save_pretrained(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
    print(f"saved head to {out_dir}")
    return metrics
