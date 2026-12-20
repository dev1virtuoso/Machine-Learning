"""Models: non-commutative operator classifiers and matched baselines.

The flagship model is :class:`OperatorClassifier`::

    token ids -> token operators (B, T, D)
              -> ordered product (B, D)          # non-commutative composition
              -> GNS / matrix-coefficient readout (B, F)
              -> MLP head -> logits

Setting ``compose: sum`` gives the *matched commutative control*: identical
lexicon, identical readout, identical head; only the composition law changes.
That ablation is the empirical heart of the project.

Baselines (bag-of-words MLP, Transformer encoder, GRU) are provided so the
operator models can be compared against standard architectures at a similar
parameter budget.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import Tensor, nn

from ncalg.algebras.base import Algebra
from ncalg.algebras.registry import build_algebra
from ncalg.nn.compose import build_composer
from ncalg.nn.operators import TokenOperatorEncoder
from ncalg.nn.readout import AlgebraReadout


@dataclass
class ModelConfig:
    """Configuration shared by all model variants."""

    kind: str = "operator"  # operator | bag | transformer | gru
    algebra: str = "matrix:4"
    operator_mode: str = "unitary"
    compose: str = "ordered"
    readout: str = "state"
    state_init: str = "identity"
    hidden: int = 64
    dropout: float = 0.1
    num_classes: int = 6
    init_std: float = 0.5
    layers: int = 2
    heads: int = 4
    max_len: int = 128
    fixed_generators: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**dict(d))

    def to_dict(self) -> dict:
        return asdict(self)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class OperatorClassifier(nn.Module):
    """Word = algebra element, phrase = ordered product, meaning = readout."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        cfg: ModelConfig,
        token_generators: Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.algebra: Algebra = build_algebra(cfg.algebra)
        mode = "fixed" if cfg.fixed_generators else cfg.operator_mode
        self.encoder = TokenOperatorEncoder(
            vocab_size,
            self.algebra,
            mode=mode,
            init_std=cfg.init_std,
            fixed_elements=token_generators if cfg.fixed_generators else None,
        )
        self.composer = build_composer(self.algebra, cfg.compose)
        self.readout = AlgebraReadout(self.algebra, cfg.readout, init=cfg.state_init)
        self.head = MLPHead(self.readout.out_dim, cfg.hidden, num_classes, cfg.dropout)

    def embed(self, token_ids: Tensor) -> Tensor:
        return self.encoder(token_ids)

    def compose(self, ops: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.composer(ops, mask)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        return_hidden: bool = False,
    ):
        ops = self.embed(input_ids)
        element = self.compose(ops, attention_mask)
        features = self.readout(element, ops)
        logits = self.head(features)
        if return_hidden:
            return logits, {"element": element, "features": features, "ops": ops}
        return logits

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def describe(self) -> dict:
        d = self.cfg.to_dict()
        d["parameters"] = self.num_parameters
        d["algebra"] = self.algebra.describe()
        return d


class BagOfWordsClassifier(nn.Module):
    """Commutative baseline: mean of token embeddings."""

    def __init__(self, vocab_size: int, num_classes: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.hidden)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.head = MLPHead(cfg.hidden, cfg.hidden, num_classes, cfg.dropout)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, **_):
        x = self.embedding(input_ids)
        if attention_mask is not None:
            w = attention_mask.to(x.dtype).unsqueeze(-1)
            x = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
        else:
            x = x.mean(1)
        return self.head(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GRUClassifier(nn.Module):
    """Recurrent order-sensitive baseline (no positional encoding needed)."""

    def __init__(self, vocab_size: int, num_classes: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.hidden)
        self.gru = nn.GRU(cfg.hidden, cfg.hidden, batch_first=True, bidirectional=False)
        self.head = MLPHead(cfg.hidden, cfg.hidden, num_classes, cfg.dropout)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, **_):
        x = self.embedding(input_ids)
        out, _ = self.gru(x)
        if attention_mask is not None:
            w = attention_mask.to(out.dtype).unsqueeze(-1)
            pooled = (out * w).sum(1) / w.sum(1).clamp_min(1.0)
        else:
            pooled = out.mean(1)
        return self.head(pooled)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerClassifier(nn.Module):
    """Small Transformer encoder with learned absolute positional embeddings."""

    def __init__(self, vocab_size: int, num_classes: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(vocab_size, cfg.hidden)
        self.position = nn.Embedding(cfg.max_len, cfg.hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden,
            nhead=cfg.heads,
            dim_feedforward=2 * cfg.hidden,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.layers)
        self.head = MLPHead(cfg.hidden, cfg.hidden, num_classes, cfg.dropout)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None, **_):
        b, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.embedding(input_ids) + self.position(pos)
        key_padding = None if attention_mask is None else ~attention_mask.bool()
        x = self.encoder(x, src_key_padding_mask=key_padding)
        if attention_mask is not None:
            w = attention_mask.to(x.dtype).unsqueeze(-1)
            pooled = (x * w).sum(1) / w.sum(1).clamp_min(1.0)
        else:
            pooled = x.mean(1)
        return self.head(pooled)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(
    cfg: ModelConfig,
    vocab_size: int,
    token_generators: Tensor | None = None,
) -> nn.Module:
    """Build any supported model from a :class:`ModelConfig`."""
    if cfg.kind == "operator":
        return OperatorClassifier(vocab_size, cfg.num_classes, cfg, token_generators)
    if cfg.kind == "bag":
        return BagOfWordsClassifier(vocab_size, cfg.num_classes, cfg)
    if cfg.kind == "gru":
        return GRUClassifier(vocab_size, cfg.num_classes, cfg)
    if cfg.kind == "transformer":
        return TransformerClassifier(vocab_size, cfg.num_classes, cfg)
    raise ValueError(f"unknown model kind {cfg.kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
