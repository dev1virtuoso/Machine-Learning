"""Recurrent language-model baselines (LSTM / GRU) for TopoBind.

The recurrent models are the non-attentional control condition for the
benchmark: they consume the same packed causal sequences as
:class:`~topobind.models.transformer.TransformerLM`, expose the same ``forward``
contract and are trained by the same loop in :mod:`topobind.models.train`.

Padding policy
--------------
Training batches are padded **on the right** only (all real tokens come first,
padding last), so the recurrent hidden state at every real position is exactly
the state it would have in an unpadded run.  ``attention_mask`` is therefore
accepted for interface compatibility but ignored by this model; only its
right-padding assumption matters.  The loss is masked on input positions by
:mod:`topobind.models.train`, never by this module.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from .data import ModelError
from .transformer import ModelConfig, validate_sequence_input


class LSTMLM(nn.Module):
    """A multi-layer recurrent language model with an affine output head.

    Depending on ``cfg.arch`` the recurrent core is :class:`torch.nn.LSTM`
    (``"lstm"``) or :class:`torch.nn.GRU` (``"gru"``).  ``forward`` returns raw
    next-token logits; the masked cross-entropy loss is computed by
    :mod:`topobind.models.train`.

    Parameters
    ----------
    cfg:
        Model configuration; ``cfg.arch`` must be ``"lstm"`` or ``"gru"``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.arch not in ("lstm", "gru"):
            raise ModelError(f"LSTMLM requires arch='lstm' or 'gru', got {cfg.arch!r}")
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embedding_dropout = nn.Dropout(cfg.dropout)
        recurrent_cls = nn.LSTM if cfg.arch == "lstm" else nn.GRU
        self.recurrent = recurrent_cls(
            input_size=cfg.d_model,
            hidden_size=cfg.d_model,
            num_layers=cfg.n_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.n_layers > 1 else 0.0,
        )
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._reset_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @property
    def max_len(self) -> int:
        """Maximum accepted packed sequence length."""
        return self.cfg.max_len

    def _reset_weights(self) -> None:
        """Initialise the embedding, head and recurrent weights."""
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for name, parameter in self.recurrent.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def num_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, idx: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Return next-token logits for a batch of packed token-id sequences.

        Parameters
        ----------
        idx:
            Long tensor of shape ``(batch, length)`` with packed token ids,
            right-padded with the pad id.
        attention_mask:
            Accepted for interface compatibility with the Transformer and
            ignored: right padding is handled position-wise by the recurrence.

        Returns
        -------
        Tensor
            Logits of shape ``(batch, length, vocab_size)``.

        Raises
        ------
        ModelError
            If the input is empty, not 2-D integer or longer than ``max_len``.
        """
        del attention_mask  # interface compatibility; right padding keeps prefix states exact
        idx = validate_sequence_input(idx, self.cfg.max_len)
        hidden = self.embedding_dropout(self.token_embedding(idx))
        outputs, _ = self.recurrent(hidden)
        return self.lm_head(self.ln_final(outputs))
