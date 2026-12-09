"""Linear attention, the ICL least-squares identity, and a tiny ICL model.

The central identity used by the rest of the repository is:

    linear_attention(q, K, V) = q^T (K^T V)          (unnormalised)

For a context of regression pairs ``(x_i, y_i)`` with ``K = X`` and ``V = Y``,
``K^T V = sum_i x_i y_i^T`` is exactly the negative gradient of the squared
loss at ``w = 0``.  Hence one linear-attention readout is one gradient step::

    w_1 = eta * sum_i x_i y_i^T
    y_hat(q) = q^T w_1

A preconditioned readout replaces ``eta * I`` by ``(X^T X + lambda I)^-1`` and
becomes the closed-form ridge solution.  Both identities are exercised in
``tests/test_linear_attention.py``.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Functional forms
# ---------------------------------------------------------------------------


def linear_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    feature_map: Literal["elu", "relu", "none"] = "none",
    normalize: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Linear attention over arbitrary leading dimensions.

    Args:
        query: ``(..., Q, D)``.
        key: ``(..., N, D)``.
        value: ``(..., N, Dv)``.
        feature_map: optional positive feature map applied to query/key.
        normalize: divide by the sum of attention scores (standard linear
            attention).  The ICL identity uses ``normalize=False``.
        eps: numerical floor for the denominator.

    Returns:
        ``(..., Q, Dv)``.
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(f"query/key dim mismatch: {query.shape[-1]} vs {key.shape[-1]}")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(f"key/value length mismatch: {key.shape[-2]} vs {value.shape[-2]}")

    if feature_map == "elu":
        query = F.elu(query) + 1.0
        key = F.elu(key) + 1.0
    elif feature_map == "relu":
        query = F.relu(query)
        key = F.relu(key)
    elif feature_map != "none":
        raise ValueError(f"unknown feature map: {feature_map}")

    scores = torch.matmul(query, key.transpose(-1, -2))
    out = torch.matmul(scores, value)
    if normalize:
        denom = scores.sum(dim=-1, keepdim=True).abs().clamp_min(eps)
        out = out / denom
    return out


def sufficient_statistics(
    key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(K^T V, K^T K)`` for a batch of contexts.

    These are the two statistics a linear-attention block would accumulate in
    its state.  ``K^T V`` is the regression gradient; ``K^T K`` is the
    query-key second moment used as a preconditioner.
    """
    if key.shape[-2] != value.shape[-2]:
        raise ValueError("key/value length mismatch")
    kv = torch.einsum("...nd,...nv->...dv", key, value)
    kk = torch.einsum("...nd,...ne->...de", key, key)
    return kv, kk


def one_step_gd_weights(
    key: torch.Tensor, value: torch.Tensor, lr: float = 1.0
) -> torch.Tensor:
    """Weights after one full-batch gradient step from zero: ``lr * K^T V``."""
    kv, _ = sufficient_statistics(key, value)
    return lr * kv


def ridge_weights(
    key: torch.Tensor,
    value: torch.Tensor,
    ridge: float = 1e-6,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Closed-form ridge weights ``(K^T K + lambda I)^-1 K^T V``.

    Shape: ``(..., D, Dv)``.  Supports batched contexts.
    """
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    work_dtype = dtype or torch.float64
    k = key.to(work_dtype)
    v = value.to(work_dtype)
    kv, kk = sufficient_statistics(k, v)
    d = kk.shape[-1]
    eye = torch.eye(d, dtype=work_dtype, device=k.device)
    system = kk + ridge * eye
    weights = torch.linalg.solve(system, kv)
    return weights.to(key.dtype)


def ridge_predict(
    key: torch.Tensor,
    value: torch.Tensor,
    query: torch.Tensor,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Ridge readout for a batch of contexts and queries."""
    weights = ridge_weights(key, value, ridge).to(query.dtype)
    return torch.matmul(query, weights)


def one_step_gd_predict(
    key: torch.Tensor, value: torch.Tensor, query: torch.Tensor, lr: float = 1.0
) -> torch.Tensor:
    """Prediction of the one-gradient-step ICL reader."""
    weights = one_step_gd_weights(key, value, lr).to(query.dtype)
    return torch.matmul(query, weights)


def normalized_attention_predict(
    key: torch.Tensor,
    value: torch.Tensor,
    query: torch.Tensor,
    *,
    feature_map: Literal["elu", "relu", "none"] = "elu",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-query normalised linear attention (the long-context ICL baseline)."""
    return linear_attention(
        query, key, value, feature_map=feature_map, normalize=True, eps=eps
    )


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------


class ICLLinearAttention(nn.Module):
    """Multi-head linear attention with an ELU+1 positive feature map.

    ``forward(context, query)`` lets a query read from a context and is the
    module used by the small ICL transformer.  It is intentionally simple: the
    paper-scale claim is about the analytic limit, not about this particular
    network.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, context: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        b, n, _ = context.shape
        q_len = query.shape[1]
        q = self.q_proj(query).view(b, q_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(context).view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(context).view(b, n, self.n_heads, self.d_head).transpose(1, 2)
        out = linear_attention(
            q, k, v, feature_map="elu", normalize=True, eps=1e-6
        )
        out = self.dropout(out)
        out = out.transpose(1, 2).reshape(b, q_len, self.d_model)
        return self.out_proj(out)


class MiniICLTransformer(nn.Module):
    """A minimal linear-attention model trained on synthetic linear regression.

    The model sees ``N`` support pairs ``(x_i, y_i)`` and predicts ``y`` for a
    query ``x_q``.  Training it is an *offline* step; adaptation at inference
    time is analytic and does not use gradients.
    """

    def __init__(
        self,
        d_in: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_in = d_in
        self.ctx_embed = nn.Sequential(
            nn.Linear(d_in + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.query_embed = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [ICLLinearAttention(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, 1)

    def forward(
        self, x_context: torch.Tensor, y_context: torch.Tensor, x_query: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x_context: ``(B, N, d_in)``.
            y_context: ``(B, N, 1)`` or ``(B, N)``.
            x_query: ``(B, Q, d_in)``.

        Returns:
            ``(B, Q)`` predictions.
        """
        if y_context.dim() == 2:
            y_context = y_context.unsqueeze(-1)
        context = self.ctx_embed(torch.cat([x_context, y_context], dim=-1))
        query = self.query_embed(x_query)
        for block in self.blocks:
            query = query + block(context, query)
        query = self.norm(query)
        return self.readout(query).squeeze(-1)


# ---------------------------------------------------------------------------
# Synthetic ICL regression distribution
# ---------------------------------------------------------------------------


def sample_regression_tasks(
    batch_size: int,
    n_support: int,
    n_query: int,
    d: int,
    *,
    noise: float = 0.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Sample a batch of linear-regression tasks with unit-norm ground truth."""
    device = torch.device(device)
    w = torch.randn(batch_size, d, generator=generator, device=device, dtype=dtype)
    w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x = torch.randn(batch_size, n_support, d, generator=generator, device=device, dtype=dtype)
    y = (x @ w.unsqueeze(-1)).squeeze(-1)
    if noise > 0:
        y = y + noise * torch.randn(
            batch_size, n_support, generator=generator, device=device, dtype=dtype
        )
    xq = torch.randn(batch_size, n_query, d, generator=generator, device=device, dtype=dtype)
    yq = (xq @ w.unsqueeze(-1)).squeeze(-1)
    return {"x": x, "y": y, "xq": xq, "yq": yq, "w": w}
