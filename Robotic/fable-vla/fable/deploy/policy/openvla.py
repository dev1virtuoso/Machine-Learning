"""OpenVLA specifics: 256-bin action detokenisation and the OpenVLA-OFT L1 head.

What the adapter claims
-----------------------
OpenVLA-OFT predicts a continuous action chunk with an **L1-regression head** (a
small MLP ending in a linear projection from the LLM hidden state to
``chunk_size * 7`` normalised actions).  That final linear projection is a single
linear readout of a frozen feature vector -- exactly the layer FABLE's certificate
is exact for -- so :class:`OpenVLAPolicy` wraps it in
:class:`~fable.deploy.policy.base.DenseDeltaLinear`::

    W_eff = W_base + D,    base: (chunk_size*7, hidden),   D: same shape

Assumed OpenVLA-OFT layout (documented, not verified against weights here)::

    model.action_head                # MLP: hidden -> action_dim*chunk_size
        .proj / .fc2 / .linear       # nn.Linear(hidden, chunk_size * 7)  <-- adapted
    model.language_model / model.llm # Llama-2-7B, hidden_size == 4096
    h = last-token hidden state      # (4096,) fed to action_head

If the model exposes such a linear (``action_head.proj``, ``action_head.fc2``,
``action_out_proj``, ...) it is adapted.  If it only exposes the *discrete*
vanilla-OpenVLA head (``lm_head`` over 256 bins per action dimension), adaptation is
refused with an explanatory error: the layer the certificate would have to reason
about is ``hidden x vocab`` (4096 x 32000, ~0.5 GB per delta) and it is not the
action readout; the discrete logits are instead supported for *evaluation* through
:func:`detokenise_actions`.

What is *not* claimed
---------------------
* No OpenVLA / OpenVLA-OFT checkpoint was run here and **no real-model numbers are
  claimed**.  The 256-bin detokenisation and the q01/q99 unnormalisation are unit
  tested on synthetic bins; the head wrapping is exercised with a fake model.
* The regression head is assumed to be a *single* ``nn.Linear`` (a plain
  ``nn.Sequential`` whose last element is that linear also works because
  ``action_head`` is matched and checked for ``in_features/out_features``).
* The discrete head is not adapted and no KV-cache / generation loop is implemented.

Detokenisation convention (OpenVLA)
-----------------------------------
Each action dimension is discretised into ``ACTION_BINS = 256`` uniformly spaced
bins over ``[-1, 1]``: bin ``i`` (0-based) maps to ``-1 + 2*i/255``.  The predicted
token's bin index is read from the logits (argmax) or passed in directly, then the
vector is unnormalised with the dataset's per-dimension q01/q99 statistics::

    a = 0.5 * (a_norm + 1) * (q99 - q01) + q01

with ``a_norm = bins/255*2 - 1``.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

from ..config import PolicyConfig
from .base import DenseDeltaLinear, find_action_head, module_path_of, replace_module
from .hf import HFVLAPolicy

__all__ = [
    "OPENVLA_ACTION_DIM",
    "ACTION_BINS",
    "detokenise_actions",
    "unnormalise_actions",
    "normalise_actions",
    "resolve_q01_q99",
    "OpenVLAPolicy",
]

#: OpenVLA action layout: ``[dx, dy, dz, drx, dry, drz, gripper]``.
OPENVLA_ACTION_DIM = 7
#: Number of discretisation bins per action dimension in vanilla OpenVLA.
ACTION_BINS = 256


# --------------------------------------------------------------------------------------
# Detokenisation / unnormalisation (dependency-free math)
# --------------------------------------------------------------------------------------
def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def resolve_q01_q99(unnormalisation: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(q01, q99)`` per-action-dimension statistics.

    Accepts the shapes real code passes around:

    * ``{"q01": ..., "q99": ...}`` (a dataset-statistics mapping, or a dataclass
      with those attributes);
    * ``(q01, q99)`` tuple/list;
    * an object with ``.q01`` / ``.q99`` attributes (e.g. a LeRobot-style stats
      object).
    """
    if unnormalisation is None:
        raise TypeError("unnormalisation statistics are required for unnormalisation")
    q01: Any = None
    q99: Any = None
    if isinstance(unnormalisation, Mapping):
        for keys in (("q01", "q99"), ("min", "max"), ("low", "high")):
            if keys[0] in unnormalisation and keys[1] in unnormalisation:
                q01, q99 = unnormalisation[keys[0]], unnormalisation[keys[1]]
                break
    elif isinstance(unnormalisation, (tuple, list)) and len(unnormalisation) == 2:
        q01, q99 = unnormalisation
    else:
        q01 = getattr(unnormalisation, "q01", None)
        q99 = getattr(unnormalisation, "q99", None)
    if q01 is None or q99 is None:
        raise TypeError(
            "cannot read q01/q99 from unnormalisation statistics; pass "
            "{'q01': array, 'q99': array}, a (q01, q99) pair, or an object with .q01/.q99"
        )
    low = np.asarray(_as_numpy(q01), dtype=np.float32).reshape(-1)
    high = np.asarray(_as_numpy(q99), dtype=np.float32).reshape(-1)
    if low.shape != high.shape:
        raise ValueError(f"q01 shape {low.shape} != q99 shape {high.shape}")
    if low.size == 0:
        raise ValueError("q01/q99 statistics are empty")
    return low, high


def bins_to_normalised(bins: np.ndarray) -> np.ndarray:
    """OpenVLA bin indices -> ``[-1, 1]`` normalised actions (``-1 + 2*i/255``)."""
    arr = np.asarray(bins, dtype=np.float32)
    return (arr / float(ACTION_BINS - 1)) * 2.0 - 1.0


def unnormalise_actions(normalised: np.ndarray, unnormalisation: Any) -> np.ndarray:
    """``0.5 * (a + 1) * (q99 - q01) + q01`` per action dimension."""
    arr = np.asarray(_as_numpy(normalised), dtype=np.float32)
    low, high = resolve_q01_q99(unnormalisation)
    if low.size != arr.shape[-1]:
        raise ValueError(
            f"q01/q99 have {low.size} dimensions but the action vector has {arr.shape[-1]}"
        )
    return (0.5 * (arr + 1.0) * (high - low) + low).astype(np.float32)


def normalise_actions(actions: np.ndarray, unnormalisation: Any) -> np.ndarray:
    """Inverse of :func:`unnormalise_actions` (useful for building targets)."""
    arr = np.asarray(_as_numpy(actions), dtype=np.float32)
    low, high = resolve_q01_q99(unnormalisation)
    if low.size != arr.shape[-1]:
        raise ValueError(
            f"q01/q99 have {low.size} dimensions but the action vector has {arr.shape[-1]}"
        )
    span = np.where((high - low) == 0.0, 1.0, high - low)
    return np.clip(2.0 * (arr - low) / span - 1.0, -1.0, 1.0).astype(np.float32)


def detokenise_actions(
    logits_or_bins: Any,
    unnormalisation: Any = None,
    *,
    action_dim: int = OPENVLA_ACTION_DIM,
) -> np.ndarray:
    """Decode OpenVLA action tokens into actions.

    ``logits_or_bins`` is either:

    * integer bin indices, shape ``(..., action_dim)``; or
    * per-dimension logits, shape ``(..., action_dim, 256)`` (argmax is taken).

    Returns ``(..., action_dim)`` float32.  With ``unnormalisation=None`` the result
    is the normalised ``[-1, 1]`` action; otherwise the dataset q01/q99
    unnormalisation is applied.  ``action_dim`` defaults to OpenVLA's 7
    (``x, y, z, rx, ry, rz, gripper``).
    """
    arr = _as_numpy(logits_or_bins)
    if arr.ndim < 1:
        raise ValueError("logits_or_bins must have at least one dimension")
    if arr.dtype.kind in "iu":
        bins = arr.astype(np.int64)
    elif arr.shape[-1] == ACTION_BINS:
        bins = np.argmax(arr, axis=-1).astype(np.int64)
    elif np.all(np.isfinite(arr)) and np.allclose(arr, np.round(arr)):
        bins = arr.astype(np.int64)
    else:
        raise ValueError(
            f"cannot interpret input of shape {arr.shape} as bins or logits; expected "
            f"(..., {action_dim}) integer bins or (..., {action_dim}, {ACTION_BINS}) logits"
        )
    if bins.shape[-1] != int(action_dim):
        raise ValueError(f"expected {action_dim} action dimensions, got {bins.shape[-1]} ({bins.shape})")
    if np.any(bins < 0) or np.any(bins >= ACTION_BINS):
        raise ValueError(f"bin indices must lie in [0, {ACTION_BINS - 1}]")
    normalised = bins_to_normalised(bins)
    if unnormalisation is None:
        return normalised.astype(np.float32)
    return unnormalise_actions(normalised, unnormalisation)


# --------------------------------------------------------------------------------------
# OpenVLAPolicy: dense delta on the OpenVLA-OFT L1 head
# --------------------------------------------------------------------------------------
class OpenVLAPolicy(HFVLAPolicy):
    """OpenVLA(-OFT) with a dense-delta adapter on its continuous action head.

    Inherits the single-forward-pass ``act`` / ``capture_features`` / adapter
    export-load machinery from :class:`~fable.deploy.policy.hf.HFVLAPolicy`; this
    subclass only fixes the action dimension (7), resolves the OFT head and refuses
    the discrete-lm_head configuration with a precise error.
    """

    #: Head globs tried for the OpenVLA-OFT regression readout, in finder order.
    OFT_HEAD_PATTERNS: tuple[str, ...] = (
        "action_head.proj",
        "action_head.fc2",
        "action_head.linear",
        "action_out_proj",
        "action_head",
    )

    def __init__(
        self,
        cfg: PolicyConfig | None = None,
        *,
        backbone: Any = None,
        processor: Any = None,
        unnormalisation: Any = None,
        device: str | torch.device | None = None,
        pool: str = "last",
        clock: Any = None,
        seed: int = 0,
    ) -> None:
        self.unnormalisation = unnormalisation
        base_cfg = cfg if cfg is not None else PolicyConfig(kind="openvla")
        if int(base_cfg.action_dim) not in (0, OPENVLA_ACTION_DIM):
            raise ValueError(
                f"OpenVLA action dim is {OPENVLA_ACTION_DIM} [dx, dy, dz, drx, dry, drz, gripper]; "
                f"PolicyConfig.action_dim={base_cfg.action_dim} -- set it to {OPENVLA_ACTION_DIM} "
                "for kind='openvla'"
            )
        if int(base_cfg.action_dim) == 0:
            import copy as _copy

            base_cfg = _copy.deepcopy(base_cfg)
            base_cfg.action_dim = OPENVLA_ACTION_DIM
        super().__init__(
            base_cfg,
            backbone=backbone,
            processor=processor,
            device=device,
            pool=pool,
            clock=clock,
            seed=seed,
        )
        if self._fresh_head:  # pragma: no cover - guarded in _resolve_head
            raise NotImplementedError("OpenVLAPolicy needs an OpenVLA-OFT regression head")

    # -- head resolution ----------------------------------------------------------------
    def _resolve_head(self) -> tuple[DenseDeltaLinear, str, bool]:
        """Resolve the OpenVLA-OFT ``action_head.proj`` linear and wrap it.

        Falls back to the HF generic resolution (which may attach a fresh head), but
        only after explicitly rejecting a discrete ``lm_head`` configuration.
        """
        patterns = tuple(self.cfg.adapter_layers) or self.OFT_HEAD_PATTERNS
        wanted = self.chunk_size * self.action_dim
        try:
            path, module = find_action_head(self.backbone, patterns, prefer_last=True)
        except KeyError:
            path, module = "", None
        if isinstance(module, torch.nn.Linear):
            if int(module.in_features) == int(self.feature_dim) and int(module.out_features) == wanted:
                wrapper = DenseDeltaLinear(module, name="head_out", rank_cap=int(self.cfg.lora_rank))
                replace_module(self.backbone, path, wrapper)
                return wrapper, path, False
            if int(module.out_features) > wanted and int(module.out_features) >= ACTION_BINS:
                raise NotImplementedError(
                    "found a discrete OpenVLA logits head "
                    f"({path or 'head'}: hidden {module.in_features} -> {module.out_features} logits). "
                    "FABLE's certificate targets the continuous action readout, and a dense delta on "
                    "the token logits would be hidden x vocab (~0.5 GB fp32) -- not adapted here. "
                    "Use an OpenVLA-OFT checkpoint with an L1 regression head "
                    "(action_head.proj: hidden -> chunk_size*7), or use detokenise_actions() for "
                    "evaluation of the discrete policy."
                )
        # Nothing that looks like an OFT readout.  A discrete OpenVLA checkpoint has a
        # large lm_head; refuse it explicitly rather than silently attaching a fresh head.
        try:
            lm_path, lm_head = find_action_head(self.backbone, ("lm_head",), prefer_last=True)
        except KeyError:
            lm_path, lm_head = "", None
        if isinstance(lm_head, torch.nn.Linear) and int(lm_head.out_features) >= ACTION_BINS:
            raise NotImplementedError(
                f"discrete OpenVLA logits head {lm_path!r}: hidden {lm_head.in_features} -> "
                f"{lm_head.out_features} logits. FABLE adapts a continuous action readout; a dense "
                "delta on the token logits (hidden x vocab) is not a certified layer. Use an "
                "OpenVLA-OFT L1-regression checkpoint (action_head.proj -> chunk_size*7), or "
                "detokenise_actions() for evaluation only."
            )
        # Last resort: let the generic HF path attach a fresh head (only reachable for
        # a fake/probe backbone whose output width matches chunk_size*7).
        return super()._resolve_head()

    # -- evaluation helpers --------------------------------------------------------------
    def decode_logits(self, logits: Any) -> np.ndarray:
        """Detokenise discrete OpenVLA logits (evaluation only; not adapted)."""
        return detokenise_actions(logits, self.unnormalisation, action_dim=self.action_dim)

    @property
    def head_path(self) -> str:
        return self._head_path or module_path_of(self.backbone, self._head) or "head_out"
