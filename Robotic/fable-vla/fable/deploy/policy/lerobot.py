"""LeRobot (SmolVLA / pi0) adapter: map a LeRobot ``PreTrainedPolicy`` to ``VLAPolicy``.

What the adapter claims
-----------------------
A LeRobot policy is wrapped, not reimplemented.  The only thing that changes is the
final linear layer of the action head, replaced in place by a
:class:`~fable.deploy.policy.base.DenseDeltaLinear`::

    W_eff = W_base + D,   base: (out, in),   D: same shape

LeRobot already returns actions / action chunks and does its own input and action
normalisation, so this class is deliberately thin: ``build_batch`` -> LeRobot
``select_action(batch)`` / ``predict_action_chunk(batch)`` -> :class:`ActionChunk`.
The adapter stays inside the LeRobot model, so the model's own forward pass uses
``W_base + D`` (bit-identical at ``D = 0``).

Reference mapping (documented, not run here -- ``lerobot`` is not installed in this
repo's environment and nothing is imported until a real policy is requested):

* **SmolVLA** (450M): ``SmolVLM2`` VLM backbone + a *flow-matching action expert*.
  The action head is
  ``policy.model.action_out_proj: nn.Linear(expert_hidden, action_dim)``; the expert
  is ``policy.model.vlm_with_expert.lm_expert`` (per-layer
  ``self_attn.o_proj``: ``nn.Linear(expert_hidden, expert_hidden)``).  The default
  adapter target is ``model.action_out_proj`` (the theory-exact linear readout of
  the expert hidden state); set ``PolicyConfig.adapter_layers`` to a specific
  ``...o_proj`` path to adapt an attention projection instead (that is a much larger
  dense delta: ``expert_hidden^2`` floats per layer, e.g. ~3.5 MB at width 960).
* **pi0** (3B): PaliGemma VLM + flow-matching action expert; the expert attention
  projections live under ``policy.model.paligemma_with_expert.gemma_expert.*`` and
  the readout under ``policy.model.action_out_proj``.  Same treatment.
* Flow matching means ``predict_action_chunk`` runs the head several denoising
  steps; :meth:`LeRobotVLAPolicy.capture_features` therefore records *several head
  inputs and aggregates them (``feature_capture="last"`` by default = the final
  denoising step, the one that produced the returned action).

Tensor layout
-------------
* batch keys (LeRobot convention): ``observation.images.<camera>`` ->
  ``(1, 3, H, W)`` float32 in ``[0, 1]`` (LeRobot applies its own normalisation
  inside the policy); ``observation.state`` -> ``(1, dof + 1)`` float32 (joints then
  gripper); ``task`` -> ``[instruction]`` (a list of strings).
* ``act`` returns whatever the policy returns, shaped to
  ``(chunk_size, action_dim)`` float32.  ``select_action`` (a single action) is
  repeated ``chunk_size`` times ("hold") so the control path always sees a chunk;
  ``predict_action_chunk`` is truncated / padded to ``chunk_size`` the same way.
* features ``h``: the tensor fed to the adapted linear, flattened to ``(in,)``
  float32 -- captured with a ``register_forward_pre_hook`` on the head (stable since
  torch 1.8; this repo requires torch >= 2.0, which is what we document).
* adapter deltas: ``(out, in)`` float32 under the layer name ``"head_out"``.

What is *not* claimed
---------------------
* No SmolVLA / pi0 checkpoint was run here and **no real-model numbers are
  claimed**; ``lerobot`` is imported lazily and tests use a fake policy object that
  implements ``select_action`` plus a fake head module.  Real checkpoint wiring
  needs the dataset statistics LeRobot normally loads with the policy (see
  ``docs/DEPLOYMENT.md``); pass the constructed ``policy=`` explicitly for that.
* Camera name mapping must match the policy's dataset keys; names are not guessed.
* The forward hook sees the input *after* LeRobot's own normalisation, which is the
  right ``h`` for the certificate (it is what the adapted layer consumed).
* Re-entrancy: ``predict_action_chunk`` is stateless, but LeRobot's
  ``select_action`` keeps a small internal action queue between calls, so a policy
  that only implements ``select_action`` is *per-call stateful* (that is LeRobot's
  contract, not this adapter's). Prefer ``predict_action_chunk`` on the control
  path; the adapter itself never caches anything across ``act`` calls.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..api import ActionChunk, Observation
from ..config import PolicyConfig
from .base import (
    AdapterContainer,
    DenseDeltaLinear,
    _PolicyAdapterMixin,
    _default_clock,
    find_action_head,
    make_action_space,
    replace_module,
)

__all__ = ["LeRobotVLAPolicy", "DEFAULT_LEROBOT_HEAD_PATTERNS"]


#: Head globs tried for a LeRobot action readout, in finder order.  ``prefer_last``
#: picks the deepest / final match; ``PolicyConfig.adapter_layers`` overrides these.
DEFAULT_LEROBOT_HEAD_PATTERNS: tuple[str, ...] = (
    "model.action_out_proj",
    "*action_out_proj",
    "action_out_proj",
    "model.vlm_with_expert.lm_expert.*.o_proj",
    "*lm_expert*layers*.o_proj",
    "*.action_head",
)


class LeRobotVLAPolicy(_PolicyAdapterMixin):
    """Wrap a LeRobot ``PreTrainedPolicy`` with a dense-delta action head.

    ``policy`` is injectable (tests pass a fake object exposing
    ``select_action(dict)`` and a fake ``nn.Linear`` head); when omitted, the policy
    is loaded lazily from ``lerobot`` via :meth:`_load_lerobot_policy`.
    """

    def __init__(
        self,
        cfg: PolicyConfig | None = None,
        *,
        policy: Any = None,
        clock: Callable[[], int] | None = None,
        device: str | torch.device = "cpu",
        feature_capture: str = "last",
    ) -> None:
        self.cfg = cfg if cfg is not None else PolicyConfig(kind="lerobot")
        self.name = str(self.cfg.lerobot_policy or "lerobot")
        self._clock = clock or _default_clock
        self._version = 0
        self._certificate_id = ""
        self._default_task_index = 0
        self._closed = False
        self._warmed = False
        self.device = torch.device(device)
        if feature_capture not in {"last", "first", "mean"}:
            raise ValueError(f"feature_capture must be 'last', 'first' or 'mean', got {feature_capture!r}")
        self._feature_capture = feature_capture
        self.chunk_size = int(self.cfg.chunk_size)
        if self.chunk_size < 1:
            raise ValueError("PolicyConfig.chunk_size must be >= 1")

        self.policy = policy if policy is not None else self._load_lerobot_policy()
        if isinstance(self.policy, nn.Module):
            self.policy.eval()
            self.policy.to(self.device)

        patterns: Sequence[str] = tuple(self.cfg.adapter_layers) or DEFAULT_LEROBOT_HEAD_PATTERNS
        try:
            head_path, head_module = find_action_head(self.policy, patterns, prefer_last=True)
        except KeyError as exc:
            raise ValueError(
                f"no LeRobot action head matches {list(patterns)}; set "
                "PolicyConfig.adapter_layers to the exact module path (e.g. "
                "'model.action_out_proj' or 'model.vlm_with_expert.lm_expert.layers.3.self_attn.o_proj')"
            ) from exc
        if not isinstance(head_module, nn.Linear):
            raise TypeError(
                f"action head {head_path!r} is {type(head_module).__name__}, not nn.Linear; "
                "point PolicyConfig.adapter_layers at the final linear (e.g. ...action_out_proj)"
            )
        self._head = DenseDeltaLinear(head_module, name="head_out", rank_cap=int(self.cfg.lora_rank))
        replace_module(self.policy, head_path, self._head)
        self._head_path = head_path
        self.feature_dim = int(self._head.in_features)
        self.action_dim = self._infer_action_dim(self.policy, self._head)
        self._adapters = AdapterContainer({"head_out": self._head}, name="head_out")
        self._action_space = make_action_space(
            self.cfg.action_space,
            self.action_dim,
            self.cfg.action_scale,
            self.cfg.max_action_step,
            clock=self._clock,
        )

    # -- optional dependency (lazy) ------------------------------------------------------
    def _load_lerobot_policy(self) -> Any:
        """Load a LeRobot policy; imports ``lerobot`` lazily.

        TODO(real checkpoint): SmolVLA/pi0 normally need the dataset statistics that
        ship with ``PolicyConfig.lerobot_dataset``; build the policy there and pass
        it in explicitly.  This best-effort loader only handles a plain
        ``PreTrainedPolicy.from_pretrained(checkpoint)`` and raises a precise error
        otherwise.
        """
        try:  # pragma: no cover - lerobot is absent in this repo's environment
            from lerobot.common.policies.pretrained import PreTrainedPolicy
        except Exception as exc:  # pragma: no cover - the expected path today
            raise ImportError(
                "LeRobotVLAPolicy needs `lerobot` to load a real policy (not installed here). "
                "Install lerobot and follow docs/DEPLOYMENT.md, or inject a constructed policy via "
                "LeRobotVLAPolicy(cfg, policy=...). No real-model numbers are claimed by this module."
            ) from exc
        source = self.cfg.checkpoint or self.cfg.model_id
        if not source:  # pragma: no cover
            raise ValueError("PolicyConfig.checkpoint must point at a LeRobot checkpoint")
        try:  # pragma: no cover
            return PreTrainedPolicy.from_pretrained(source)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"could not load a LeRobot policy from {source!r}: {exc}. Build the policy "
                "(with its dataset statistics) yourself and pass policy=..."
            ) from exc

    # -- geometry ------------------------------------------------------------------------
    def _infer_action_dim(self, policy: Any, head: nn.Linear) -> int:
        if int(self.cfg.action_dim) > 0 and int(self.cfg.action_dim) == int(head.out_features):
            return int(head.out_features)
        if int(head.out_features) <= 64:  # a readout that small is the action projection
            return int(head.out_features)
        config = getattr(policy, "config", None)
        output_features = getattr(config, "output_features", None)
        if isinstance(output_features, Mapping) and "action" in output_features:
            shape = getattr(output_features["action"], "shape", None)
            if shape:
                return int(shape[0])
        return int(self.cfg.action_dim) or int(head.out_features)

    # -- properties ----------------------------------------------------------------------
    @property
    def action_space(self):
        return self._action_space

    @property
    def head_path(self) -> str:
        return self._head_path

    @property
    def warmed_up(self) -> bool:
        return self._warmed

    # -- observation -> LeRobot batch ----------------------------------------------------
    def _build_batch(self, observation: Observation) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        for camera, image in observation.images.items():
            arr = np.asarray(image)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"camera {camera!r}: expected (H, W, 3), got {arr.shape}")
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.float32)
            if arr.dtype == np.uint8:
                tensor = tensor / 255.0
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
            batch[f"observation.images.{camera}"] = tensor
        state = observation.state
        joints = np.asarray(state.joints, dtype=np.float32).reshape(-1)
        gripper = np.asarray([float(state.gripper)], dtype=np.float32)
        state_tensor = torch.from_numpy(np.concatenate([joints, gripper]))
        batch["observation.state"] = state_tensor.unsqueeze(0).to(self.device)
        batch["task"] = [observation.instruction or self.cfg.task_instruction or ""]
        return batch

    # -- policy call ---------------------------------------------------------------------
    def _raw_actions(self, batch: Mapping[str, Any]) -> np.ndarray:
        policy = self.policy
        chunk_fn = getattr(policy, "predict_action_chunk", None)
        if callable(chunk_fn):
            raw = chunk_fn(dict(batch))
        else:
            select_fn = getattr(policy, "select_action", None)
            if not callable(select_fn):
                raise TypeError(
                    f"{type(policy).__name__} exposes neither predict_action_chunk() nor select_action()"
                )
            raw = select_fn(dict(batch))
        if isinstance(raw, torch.Tensor):
            arr = raw.detach().float().cpu().numpy()
        else:
            arr = np.asarray(raw, dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"policy returned actions of shape {arr.shape}; expected (horizon, action_dim)")
        if arr.shape[1] != self.action_dim:
            raise ValueError(
                f"policy returned action_dim {arr.shape[1]} but LeRobotVLAPolicy inferred "
                f"{self.action_dim}; set PolicyConfig.action_dim explicitly"
            )
        return self._fit_horizon(arr)

    def _fit_horizon(self, arr: np.ndarray) -> np.ndarray:
        horizon = int(arr.shape[0])
        if horizon == self.chunk_size:
            return arr
        if horizon <= 0:
            raise ValueError("policy returned an empty action chunk")
        if horizon > self.chunk_size:
            return arr[: self.chunk_size]
        # Hold the last action to fill the requested chunk (documented behaviour for
        # single-step select_action policies).
        pad = np.repeat(arr[-1:], self.chunk_size - horizon, axis=0)
        return np.concatenate([arr, pad], axis=0)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"{self.name} policy is closed")

    # -- VLAPolicy -----------------------------------------------------------------------
    def warmup(self, observation: Observation) -> None:
        self.act(observation)
        self._warmed = True

    def act(self, observation: Observation, *, task_index: int = -1) -> ActionChunk:
        self._check_open()
        batch = self._build_batch(observation)
        start = time.perf_counter()
        with torch.no_grad():
            actions = self._raw_actions(batch)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ActionChunk(
            actions=np.ascontiguousarray(actions.astype(np.float32)),
            task_index=int(task_index),
            adapter_version=int(self._version),
            created_ns=int(self._clock()),
            policy_latency_ms=float(latency_ms),
            certificate_id=self._certificate_id,
            meta={"policy": self.name, "head_path": self._head_path, "lerobot": True},
        )

    def capture_features(self, observation: Observation) -> np.ndarray:
        """Head-input ``h`` captured with a ``register_forward_pre_hook``.

        Flow-matching heads run the adapted linear once per denoising step; which
        call is kept is selected by ``feature_capture`` (``"last"`` by default).
        """
        self._check_open()
        captured: list[np.ndarray] = []

        def _pre_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            tensor = inputs[0] if inputs else None
            if isinstance(tensor, torch.Tensor):
                captured.append(tensor.detach().float().cpu().numpy())

        handle = self._head.register_forward_pre_hook(_pre_hook)
        try:
            with torch.no_grad():
                self._raw_actions(self._build_batch(observation))
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError(
                f"the adapted head {self._head_path!r} was not executed by the policy; "
                "capture_features needs the policy forward pass to reach the head"
            )
        if self._feature_capture == "first":
            h = captured[0]
        elif self._feature_capture == "mean":
            h = np.mean(np.stack([c[0] if c.ndim > 1 else c for c in captured], axis=0), axis=0)
        else:
            h = captured[-1]
        h = np.asarray(h).reshape(-1, h.shape[-1])[0].astype(np.float32)
        return h

    def close(self) -> None:
        self._closed = True
