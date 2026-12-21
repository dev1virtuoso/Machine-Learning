"""Serialisation and inference for trained probe bundles.

A bundle contains everything needed to score a sentence: the trained heads,
the symbol vocabulary, the type-class vocabulary, the feature layout (which
layers were pooled) and provenance (base model, lexicon checksum).  Loading a
bundle is a pure-Python operation and does not touch the network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .heads import DenotationHead, TypeHead, VerityHead

BUNDLE_FILE = "probe_bundle.json"
WEIGHTS_FILE = "probe_weights.pt"
VERITY_LABELS = ("true", "false", "undefined")


@dataclass
class ProbeBundle:
    """Trained probes plus the metadata needed to apply them."""

    type_head: TypeHead
    verity_head: VerityHead
    denotation_head: DenotationHead
    feature_dim: int
    layers: List[int]
    symbol_vocab: List[str]
    type_classes: List[str]
    backend_info: Dict[str, Any] = field(default_factory=dict)
    lexicon_checksum: str = ""
    train_report: Dict[str, Any] = field(default_factory=dict)
    hidden: int = 256
    embed_dim: int = 64
    version: int = 1

    # -- introspection -----------------------------------------------------
    def n_params(self) -> int:
        total = 0
        for module in (self.type_head, self.verity_head, self.denotation_head):
            total += sum(p.numel() for p in module.parameters())
        return int(total)

    def info(self) -> Dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "layers": list(self.layers),
            "n_symbols": len(self.symbol_vocab),
            "type_classes": list(self.type_classes),
            "parameters": self.n_params(),
            "backend": dict(self.backend_info),
            "lexicon_checksum": self.lexicon_checksum,
            "train_report": dict(self.train_report),
            "version": self.version,
        }

    # -- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch_save(
            {
                "type": self.type_head.state_dict(),
                "verity": self.verity_head.state_dict(),
                "denotation": self.denotation_head.state_dict(),
            },
            directory / WEIGHTS_FILE,
        )
        payload = {
            "version": self.version,
            "feature_dim": self.feature_dim,
            "layers": list(self.layers),
            "symbol_vocab": list(self.symbol_vocab),
            "type_classes": list(self.type_classes),
            "backend_info": dict(self.backend_info),
            "lexicon_checksum": self.lexicon_checksum,
            "train_report": dict(self.train_report),
            "hidden": self.hidden,
            "embed_dim": self.embed_dim,
            "parameters": self.n_params(),
        }
        (directory / BUNDLE_FILE).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path, map_location: str = "cpu") -> "ProbeBundle":
        import torch

        directory = Path(directory)
        meta = json.loads((directory / BUNDLE_FILE).read_text(encoding="utf-8"))
        weights = torch.load(
            directory / WEIGHTS_FILE, map_location=map_location, weights_only=True
        )
        type_classes = list(meta["type_classes"])
        symbol_vocab = list(meta["symbol_vocab"])
        dim = int(meta["feature_dim"])

        type_head = TypeHead(dim, len(type_classes), hidden=int(meta.get("hidden", 256)))
        verity_head = VerityHead(dim, len(VERITY_LABELS), hidden=int(meta.get("hidden", 256)))
        denotation_head = DenotationHead(
            dim, len(symbol_vocab), embed_dim=int(meta.get("embed_dim", 64))
        )
        type_head.load_state_dict(weights["type"])
        verity_head.load_state_dict(weights["verity"])
        denotation_head.load_state_dict(weights["denotation"])
        for module in (type_head, verity_head, denotation_head):
            module.eval()
        return cls(
            type_head=type_head,
            verity_head=verity_head,
            denotation_head=denotation_head,
            feature_dim=dim,
            layers=[int(x) for x in meta["layers"]],
            symbol_vocab=symbol_vocab,
            type_classes=type_classes,
            backend_info=dict(meta.get("backend_info", {})),
            lexicon_checksum=str(meta.get("lexicon_checksum", "")),
            train_report=dict(meta.get("train_report", {})),
            hidden=int(meta.get("hidden", 256)),
            embed_dim=int(meta.get("embed_dim", 64)),
            version=int(meta.get("version", 1)),
        )

    # -- inference ---------------------------------------------------------
    def predict_type(self, features: np.ndarray) -> Dict[str, Any]:
        """Return the predicted type class and the full distribution."""
        import torch

        with torch.inference_mode():
            logits = self.type_head(torch.from_numpy(np.asarray(features, dtype=np.float32)))
            probs = logits.softmax(dim=-1).numpy()[0]
        best = int(probs.argmax())
        return {
            "label": self.type_classes[best],
            "confidence": float(probs[best]),
            "probs": probs.tolist(),
        }

    def predict_verity(self, features: np.ndarray) -> Dict[str, Any]:
        import torch

        with torch.inference_mode():
            logits = self.verity_head(torch.from_numpy(np.asarray(features, dtype=np.float32)))
            probs = logits.softmax(dim=-1).numpy()[0]
        best = int(probs.argmax())
        return {
            "label": VERITY_LABELS[best],
            "probs": {label: float(probs[i]) for i, label in enumerate(VERITY_LABELS)},
            "p_true": float(probs[0]),
        }

    def score_symbols(
        self, features: np.ndarray, candidates: Optional[Sequence[str]] = None
    ) -> List[Dict[str, Any]]:
        """Rank model symbols for a constituent, optionally restricted."""
        import torch

        with torch.inference_mode():
            logits = self.denotation_head(
                torch.from_numpy(np.asarray(features, dtype=np.float32))
            )[0]
        if candidates is None:
            indices = list(range(len(self.symbol_vocab)))
        else:
            index_of = {s: i for i, s in enumerate(self.symbol_vocab)}
            indices = [index_of[c] for c in candidates if c in index_of]
        if not indices:
            return []
        subset = logits[torch.tensor(indices)]
        probs = subset.softmax(dim=-1).numpy()
        ranked = sorted(
            zip(indices, probs.tolist(), strict=False),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            {"symbol": self.symbol_vocab[i], "score": float(p)} for i, p in ranked
        ]


def torch_save(payload: Any, path: Path) -> None:
    import torch

    torch.save(payload, path)
