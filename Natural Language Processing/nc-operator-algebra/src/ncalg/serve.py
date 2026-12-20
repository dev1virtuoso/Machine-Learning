"""FastAPI service for a trained NCALG model.

Two checkpoint flavours are detected automatically:

* a synthetic-algebra run directory (``config.json`` + ``model.pt`` + vocab);
* a Qwen run directory (``qwen_config.json`` + ``head.pt``), in which case the
  tokenizer is loaded from the configured Qwen checkpoint.

Endpoints
---------
``GET  /health``       liveness
``GET  /v1/info``      algebra, vocabulary, parameter counts
``POST /v1/classify``  label probabilities for a batch of texts
``POST /v1/compose``   the phrase operator, its norm, and the non-commutativity
                       witness ``||P - P_reversed|| / ||P||``

Run with::

    ncalg serve --checkpoint results/perm_s3/nc__n128__s0 --port 8000
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ncalg.algebras.registry import build_algebra
from ncalg.version import __version__


class TextBatch(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    top_k: int = Field(2, ge=1, le=16)


def _load_synthetic(checkpoint: Path, device: torch.device):
    from ncalg.train import load_checkpoint

    model, payload, vocab = load_checkpoint(checkpoint, device=str(device))
    return model, payload, vocab


def create_app(checkpoint: str | Path, device: str = "cpu") -> FastAPI:
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint}")
    device_t = torch.device(device)

    app = FastAPI(title="ncalg", version=__version__, description=__doc__)
    app.state.checkpoint = str(checkpoint)
    app.state.device = str(device_t)

    if (checkpoint / "qwen_config.json").exists():
        from transformers import AutoTokenizer

        from ncalg.nn.qwen import QwenOperatorClassifier, QwenOperatorConfig

        qcfg = QwenOperatorConfig.from_dict(
            json.loads((checkpoint / "qwen_config.json").read_text())
        )
        tokenizer = AutoTokenizer.from_pretrained(qcfg.model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = QwenOperatorClassifier.from_pretrained(checkpoint, map_location=device_t)
        model.to(device_t).eval()
        algebra = build_algebra(qcfg.algebra)
        app.state.kind = "qwen"
        app.state.tokenizer = tokenizer
        app.state.model_name = qcfg.model_name
        app.state.max_length = qcfg.max_length

        def encode(texts: list[str]):
            enc = tokenizer(
                texts,
                truncation=True,
                max_length=qcfg.max_length,
                padding=True,
                return_tensors="pt",
            )
            return enc["input_ids"].to(device_t), enc["attention_mask"].to(device_t)

        info_extra = {"model_name": qcfg.model_name, "params": model.parameter_report()}
    else:
        if not (checkpoint / "config.json").exists():
            raise FileNotFoundError(
                f"{checkpoint} is neither an ncalg run (config.json) nor a Qwen head (qwen_config.json)"
            )
        from ncalg.data.base import Vocab

        model, payload, saved_tokens = _load_synthetic(checkpoint, device_t)
        algebra = build_algebra(payload["model"]["algebra"])
        tokens = list(saved_tokens)
        if tokens and tokens[0] == "<pad>":
            tokens = tokens[1:]
        vocab = Vocab(tokens)

        def encode(texts: list[str]):
            rows = []
            for text in texts:
                ids = [vocab.token_to_id.get(tok, 0) for tok in text.split()][:64]
                rows.append(ids)
            width = max(1, max(len(r) for r in rows))
            input_ids = torch.zeros(len(rows), width, dtype=torch.long)
            mask = torch.zeros(len(rows), width, dtype=torch.long)
            for i, ids in enumerate(rows):
                input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                mask[i, : len(ids)] = 1
            return input_ids.to(device_t), mask.to(device_t)

        app.state.vocab = vocab
        info_extra = {
            "vocab_size": len(vocab),
            "params": sum(p.numel() for p in model.parameters()),
            "model_config": payload.get("model", {}),
        }

    app.state.model = model
    app.state.algebra = algebra
    app.state.kind_name = "qwen" if (checkpoint / "qwen_config.json").exists() else "algebra"

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "checkpoint": str(checkpoint)}

    @app.get("/v1/info")
    def info() -> dict[str, Any]:
        return {
            "version": __version__,
            "kind": app.state.kind_name,
            "checkpoint": str(checkpoint),
            "algebra": algebra.describe(),
            **info_extra,
        }

    @torch.no_grad()
    def _classify(texts: list[str], top_k: int) -> list[dict]:
        input_ids, attention_mask = encode(texts)
        logits = model(input_ids, attention_mask)
        probs = logits.softmax(-1)
        out = []
        k = min(top_k, probs.shape[-1])
        top = probs.topk(k, dim=-1)
        for i, text in enumerate(texts):
            out.append(
                {
                    "text": text,
                    "top_k": [
                        {"label": int(idx), "probability": float(p)}
                        for p, idx in zip(top.values[i], top.indices[i], strict=True)
                    ],
                }
            )
        return out

    @torch.no_grad()
    def _compose(texts: list[str]) -> list[dict]:
        input_ids, attention_mask = encode(texts)
        ops = model.embed(input_ids) if hasattr(model, "embed") else None
        if ops is None:  # Qwen model
            features, element, _ = model.encoder(input_ids, attention_mask)
        else:
            element = model.compose(ops, attention_mask)
        # reversed phrase: reverse the token axis; the mask follows
        rev_ids = input_ids.flip(1)
        rev_mask = attention_mask.flip(1)
        if ops is None:
            _, rev_element, _ = model.encoder(rev_ids, rev_mask)
        else:
            rev_element = model.compose(model.embed(rev_ids), rev_mask)
        norm = algebra.norm(element)
        comm_norm = algebra.norm(element - rev_element)
        rel = (comm_norm / norm.clamp_min(1e-8)).tolist()
        result = []
        for i, text in enumerate(texts):
            result.append(
                {
                    "text": text,
                    "element": [round(float(x), 6) for x in element[i].tolist()],
                    "norm": float(norm[i]),
                    "relative_noncommutativity": float(rel[i]),
                    "token_count": int(attention_mask[i].sum()),
                }
            )
        return result

    @app.post("/v1/classify")
    def classify(batch: TextBatch) -> dict[str, Any]:
        return {"predictions": _classify(batch.texts, batch.top_k)}

    @app.post("/v1/compose")
    def compose(batch: TextBatch) -> dict[str, Any]:
        return {
            "algebra": algebra.describe(),
            "results": _compose(batch.texts),
        }

    return app
