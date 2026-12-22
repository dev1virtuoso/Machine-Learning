"""Decoder-only Transformer language model used as a TopoBind neural baseline.

The model consumes the packed causal sequences produced by
:func:`topobind.models.data.pack_example` and is trained with teacher forcing;
the exact encoding convention and loss masking rule live in
:mod:`topobind.models.data`.  Architecture: pre-layer-norm residual blocks with
manual multi-head causal self-attention (no dependency on
``torch.nn.functional.scaled_dot_product_attention``), learned absolute
positions or rotary position embeddings (RoPE), a GELU feed-forward network and
optionally tied input/output embeddings.

Only the logits are produced here; the training loss (with ``ignore_index``
masking) is computed by :mod:`topobind.models.train`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .data import ModelError

#: Architecture names understood by :func:`build_model`.
ARCHITECTURES: tuple[str, ...] = ("transformer", "lstm", "gru")

#: Positional-encoding names understood by :class:`ModelConfig`.
POSITION_ENCODINGS: tuple[str, ...] = ("learned", "rope")

#: Attention-mask shapes accepted by the models: ``(batch, length)`` or
#: ``(batch, 1, 1, length)``, with ``True`` marking tokens that may be attended.
_ATTENTION_MASK_SHAPES: tuple[int, ...] = (2, 4)


@dataclass
class ModelConfig:
    """Hyper-parameters of a neural baseline.

    Parameters
    ----------
    vocab_size:
        Number of token ids; must match ``len(vocab)`` of the dataset.
    n_layers:
        Number of Transformer blocks (or recurrent layers for ``lstm``/``gru``).
    d_model:
        Hidden width; must be divisible by ``n_heads``.
    n_heads:
        Number of attention heads (ignored by the recurrent models).
    d_ff:
        Feed-forward width; defaults to ``4 * d_model`` when omitted.
    dropout:
        Dropout probability applied throughout the model.
    max_len:
        Maximum packed sequence length the model accepts; longer inputs raise
        :class:`~topobind.models.data.ModelError`.  Use
        ``SequenceDataset.max_len``.
    arch:
        ``"transformer"``, ``"lstm"`` or ``"gru"``; see :func:`build_model`.
    pos_encoding:
        ``"learned"`` absolute embeddings or ``"rope"`` rotary embeddings.
        RoPE is only valid for ``arch="transformer"``.
    tie_embeddings:
        Whether the output head shares the token-embedding matrix.
    """

    vocab_size: int
    n_layers: int = 2
    d_model: int = 64
    n_heads: int = 4
    d_ff: int | None = None
    dropout: float = 0.0
    max_len: int = 128
    arch: str = "transformer"
    pos_encoding: str = "learned"
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        """Validate the configuration, raising :class:`ModelError` on errors."""
        if not isinstance(self.vocab_size, int) or isinstance(self.vocab_size, bool):
            raise ModelError(f"vocab_size must be an int, got {type(self.vocab_size).__name__}")
        if self.vocab_size < 1:
            raise ModelError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if not isinstance(self.n_layers, int) or self.n_layers < 1:
            raise ModelError(f"n_layers must be an int >= 1, got {self.n_layers!r}")
        if not isinstance(self.d_model, int) or self.d_model < 1:
            raise ModelError(f"d_model must be an int >= 1, got {self.d_model!r}")
        if not isinstance(self.n_heads, int) or self.n_heads < 1:
            raise ModelError(f"n_heads must be an int >= 1, got {self.n_heads!r}")
        if self.d_model % self.n_heads != 0:
            raise ModelError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.d_ff is not None and (
            not isinstance(self.d_ff, int) or isinstance(self.d_ff, bool) or self.d_ff < 1
        ):
            raise ModelError(f"d_ff must be None or an int >= 1, got {self.d_ff!r}")
        if not isinstance(self.dropout, (int, float)) or not 0.0 <= float(self.dropout) < 1.0:
            raise ModelError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if not isinstance(self.max_len, int) or isinstance(self.max_len, bool) or self.max_len < 1:
            raise ModelError(f"max_len must be an int >= 1, got {self.max_len!r}")
        if self.arch not in ARCHITECTURES:
            raise ModelError(f"arch must be one of {ARCHITECTURES}, got {self.arch!r}")
        if self.pos_encoding not in POSITION_ENCODINGS:
            raise ModelError(
                f"pos_encoding must be one of {POSITION_ENCODINGS}, got {self.pos_encoding!r}"
            )
        if self.arch != "transformer" and self.pos_encoding != "learned":
            raise ModelError(
                f"pos_encoding={self.pos_encoding!r} is only supported for arch='transformer', "
                f"not arch={self.arch!r}"
            )
        if self.pos_encoding == "rope" and (self.d_model // self.n_heads) % 2 != 0:
            raise ModelError(
                "RoPE requires an even head dimension, got "
                f"d_model={self.d_model} / n_heads={self.n_heads}"
            )
        if not isinstance(self.tie_embeddings, bool):
            kind = type(self.tie_embeddings).__name__
            raise ModelError(f"tie_embeddings must be a bool, got {kind}")

    @property
    def ffn_dim(self) -> int:
        """Feed-forward width (``d_ff`` if set, else ``4 * d_model``)."""
        return self.d_ff if self.d_ff is not None else 4 * self.d_model


def validate_sequence_input(idx: Tensor, max_len: int) -> Tensor:
    """Validate a causal token-id tensor and return it as ``torch.long``.

    Parameters
    ----------
    idx:
        Integer tensor of shape ``(batch, length)``.
    max_len:
        Largest accepted sequence length.

    Returns
    -------
    Tensor
        ``idx`` converted to ``torch.long``.

    Raises
    ------
    ModelError
        If ``idx`` is not a 2-D integer tensor, is empty, or is longer than
        ``max_len`` (the error names both lengths and how to fix it).
    """
    if not isinstance(idx, Tensor):
        raise ModelError(f"model input must be a torch.Tensor, got {type(idx).__name__}")
    if idx.dim() != 2:
        shape = tuple(idx.shape)
        raise ModelError(f"model input must have shape (batch, length), got shape {shape}")
    if torch.is_floating_point(idx):
        raise ModelError("model input must contain integer token ids, not floats")
    length = int(idx.shape[1])
    if length == 0:
        raise ModelError("model input must contain at least one token")
    if length > max_len:
        raise ModelError(
            f"sequence length {length} exceeds the model max_len={max_len}; "
            "shorten the input or build the model with a larger max_len"
        )
    return idx.long()


def _build_rope_cache(max_len: int, head_dim: int, base: float = 10_000.0) -> tuple[Tensor, Tensor]:
    """Pre-compute the cosine/sine tables for rotary position embeddings.

    Returns
    -------
    tuple[Tensor, Tensor]
        ``(cos, sin)`` tables of shape ``(max_len, head_dim // 2)`` in float32.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate consecutive feature pairs of ``x`` by the cached angles.

    ``x`` has shape ``(batch, heads, length, head_dim)``; ``cos``/``sin`` have
    shape ``(length, head_dim // 2)`` and broadcast over batch and heads.
    """
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class _MultiHeadSelfAttention(nn.Module):
    """Manual multi-head causal self-attention with an optional key mask."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ModelError(
                f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"
            )
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.query = nn.Linear(cfg.d_model, cfg.d_model)
        self.key = nn.Linear(cfg.d_model, cfg.d_model)
        self.value = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        """Reshape ``(batch, length, d_model)`` to ``(batch, heads, length, head_dim)``."""
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        causal_mask: Tensor,
        key_mask: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Attend causally and return the output projection of the values."""
        batch, length, _ = x.shape
        query = self._split_heads(self.query(x))
        key = self._split_heads(self.key(x))
        value = self._split_heads(self.value(x))
        if rope is not None:
            query = _apply_rope(query, rope[0], rope[1])
            key = _apply_rope(key, rope[0], rope[1])
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            ~causal_mask[:length, :length], torch.finfo(scores.dtype).min
        )
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        context = torch.matmul(weights, value)
        context = context.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.resid_dropout(self.out_proj(context))


class _FeedForward(nn.Module):
    """Position-wise GELU feed-forward network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn_dim)
        self.fc2 = nn.Linear(cfg.ffn_dim, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the two-layer feed-forward transform."""
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class _Block(nn.Module):
    """Pre-layer-norm Transformer block: attention then feed-forward residual."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln_attention = nn.LayerNorm(cfg.d_model)
        self.attention = _MultiHeadSelfAttention(cfg)
        self.ln_ff = nn.LayerNorm(cfg.d_model)
        self.feed_forward = _FeedForward(cfg)

    def forward(
        self,
        x: Tensor,
        causal_mask: Tensor,
        key_mask: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Run the residual block on ``x``."""
        x = x + self.attention(self.ln_attention(x), causal_mask, key_mask, rope)
        x = x + self.feed_forward(self.ln_ff(x))
        return x


class TransformerLM(nn.Module):
    """A decoder-only causal Transformer language model.

    Inputs are packed token-id sequences (see
    :func:`topobind.models.data.pack_example`).  ``forward`` returns raw logits
    of shape ``(batch, length, vocab_size)``; the training loss is computed by
    :mod:`topobind.models.train` so that target-position masking stays in one
    place.

    Parameters
    ----------
    cfg:
        Model configuration; ``cfg.arch`` must be ``"transformer"``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.arch != "transformer":
            raise ModelError(f"TransformerLM requires arch='transformer', got {cfg.arch!r}")
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos_encoding == "learned":
            self.position_embedding: nn.Embedding | None = nn.Embedding(cfg.max_len, cfg.d_model)
        else:
            self.position_embedding = None
        self.embedding_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        head_dim = cfg.d_model // cfg.n_heads
        if cfg.pos_encoding == "rope":
            cos, sin = _build_rope_cache(cfg.max_len, head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", torch.empty(0), persistent=False)
            self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.max_len, cfg.max_len, dtype=torch.bool)),
            persistent=False,
        )
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith(("out_proj.weight", "fc2.weight")):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @property
    def max_len(self) -> int:
        """Maximum accepted packed sequence length."""
        return self.cfg.max_len

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialise linear and embedding weights with the GPT-2 normal scale."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters())

    def _prepare_key_mask(
        self, attention_mask: Tensor | None, batch: int, length: int
    ) -> Tensor | None:
        """Normalise ``attention_mask`` to a boolean ``(batch, 1, 1, length)`` mask."""
        if attention_mask is None:
            return None
        if not isinstance(attention_mask, Tensor):
            raise ModelError(
                f"attention_mask must be a torch.Tensor, got {type(attention_mask).__name__}"
            )
        if attention_mask.dim() not in _ATTENTION_MASK_SHAPES:
            raise ModelError(
                "attention_mask must have shape (batch, length) or "
                f"(batch, 1, 1, length), got {tuple(attention_mask.shape)}"
            )
        mask = attention_mask[:, None, None, :] if attention_mask.dim() == 2 else attention_mask
        mask = mask.to(torch.bool)
        if mask.shape[0] != batch or mask.shape[-1] != length:
            raise ModelError(
                f"attention_mask shape {tuple(attention_mask.shape)} is incompatible with "
                f"input shape {(batch, length)}"
            )
        return mask

    def forward(self, idx: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return next-token logits for a batch of packed token-id sequences.

        Parameters
        ----------
        idx:
            Long tensor of shape ``(batch, length)`` with packed token ids.
        attention_mask:
            Optional boolean mask of shape ``(batch, length)`` (or
            ``(batch, 1, 1, length)``) where ``True`` marks tokens that may be
            attended to; padding positions are usually ``False``.

        Returns
        -------
        Tensor
            Logits of shape ``(batch, length, vocab_size)``.

        Raises
        ------
        ModelError
            If the input is empty, not 2-D integer or longer than ``max_len``.
        """
        idx = validate_sequence_input(idx, self.cfg.max_len)
        batch, length = idx.shape
        key_mask = self._prepare_key_mask(attention_mask, batch, length)

        hidden = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(length, device=idx.device)
            hidden = hidden + self.position_embedding(positions)
        hidden = self.embedding_dropout(hidden)

        rope: tuple[Tensor, Tensor] | None = None
        if self.cfg.pos_encoding == "rope":
            rope = (
                self.rope_cos[:length].to(dtype=hidden.dtype, device=hidden.device),
                self.rope_sin[:length].to(dtype=hidden.dtype, device=hidden.device),
            )
        causal = self.causal_mask[:length, :length]
        for block in self.blocks:
            hidden = block(hidden, causal, key_mask, rope)
        hidden = self.ln_final(hidden)
        return self.lm_head(hidden)


def build_model(cfg: ModelConfig) -> nn.Module:
    """Build the model selected by ``cfg.arch``.

    Parameters
    ----------
    cfg:
        Model configuration.

    Returns
    -------
    torch.nn.Module
        A :class:`TransformerLM` for ``arch="transformer"``, or an
        :class:`~topobind.models.rnn.LSTMLM` for ``arch="lstm"``/``"gru"``.
        Both implement ``forward(idx, attention_mask=None) -> logits`` and
        expose ``max_len`` and ``num_parameters()``.

    Raises
    ------
    ModelError
        If ``cfg.arch`` is not a supported architecture.
    """
    if not isinstance(cfg, ModelConfig):
        raise ModelError(f"build_model expects a ModelConfig, got {type(cfg).__name__}")
    if cfg.arch == "transformer":
        return TransformerLM(cfg)
    # Deferred import: rnn.py imports ModelConfig from this module at import time.
    from .rnn import LSTMLM

    if cfg.arch in ("lstm", "gru"):
        return LSTMLM(cfg)
    raise ModelError(f"arch must be one of {ARCHITECTURES}, got {cfg.arch!r}")
