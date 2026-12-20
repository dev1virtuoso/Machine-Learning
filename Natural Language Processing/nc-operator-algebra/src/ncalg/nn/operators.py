"""Token -> algebra element encoders.

``TokenOperatorEncoder`` is the lexicon: it maps a token id to an element of the
semantic algebra.  Several parameterizations are supported.

``free``
    An unconstrained coefficient vector (dimension ``D``).
``unit``
    A coefficient vector normalized to unit Hilbert-Schmidt norm.
``unitary``
    Raw parameters are pushed through the exponential map of the algebra's
    skew (Hermitian) part, yielding an orthogonal/unitary element.  Products
    stay bounded for arbitrarily long phrases and are always invertible.
``fixed``
    A fixed generator per token (e.g. a group element or a Weyl monomial),
    multiplied by a learned scalar coefficient.  The algebra carries all
    composition structure; only 1 parameter per token is learned.  This is the
    purest realization of "the algebra is the inductive bias".
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ncalg.algebras.base import Algebra


class TokenOperatorEncoder(nn.Module):
    """Maps token ids ``(B, T)`` to algebra elements ``(B, T, D)``."""

    def __init__(
        self,
        vocab_size: int,
        algebra: Algebra,
        mode: str = "unitary",
        *,
        init_std: float = 0.5,
        fixed_elements: Tensor | None = None,
        learnable_scale: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.algebra = algebra
        self.mode = mode
        if mode == "fixed":
            if fixed_elements is None:
                raise ValueError("mode='fixed' requires fixed_elements of shape (vocab_size, dim)")
            if fixed_elements.shape != (self.vocab_size, algebra.dim):
                raise ValueError(
                    f"fixed_elements must have shape {(self.vocab_size, algebra.dim)}, "
                    f"got {tuple(fixed_elements.shape)}"
                )
            self.register_buffer("fixed_elements", fixed_elements.clone(), persistent=True)
            if learnable_scale:
                self.scale = nn.Parameter(torch.ones(self.vocab_size))
            else:
                self.register_buffer("scale", torch.ones(self.vocab_size), persistent=True)
        else:
            self.param_dim = algebra.param_dim(mode)
            self.embedding = nn.Embedding(self.vocab_size, self.param_dim)
            nn.init.normal_(self.embedding.weight, std=init_std)

    @property
    def element_dim(self) -> int:
        return self.algebra.dim

    def forward(self, token_ids: Tensor) -> Tensor:
        if self.mode == "fixed":
            elems = self.fixed_elements[token_ids]  # (B, T, D)
            return elems * self.scale[token_ids].unsqueeze(-1)
        raw = self.embedding(token_ids)
        elems = self.algebra.from_params(raw, mode=self.mode)
        if self.mode == "unit":
            elems = self.algebra.normalize(elems)
        return elems

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"vocab_size={self.vocab_size}, mode={self.mode}, algebra={self.algebra.name}"


class ProjectedOperatorMap(nn.Module):
    """Maps arbitrary features (e.g. Qwen hidden states) to algebra elements.

    Used by the Qwen integration: ``features (..., d_in) -> raw (..., p) ->
    element (..., D)`` with the same algebra-specific element parameterization.
    """

    def __init__(self, d_in: int, algebra: Algebra, mode: str = "unitary", init_std: float = 0.02):
        super().__init__()
        self.algebra = algebra
        self.mode = mode
        self.param_dim = algebra.param_dim(mode)
        self.linear = nn.Linear(d_in, self.param_dim)
        nn.init.normal_(self.linear.weight, std=init_std)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: Tensor) -> Tensor:
        raw = self.linear(features)
        return self.algebra.from_params(raw, mode=self.mode)
