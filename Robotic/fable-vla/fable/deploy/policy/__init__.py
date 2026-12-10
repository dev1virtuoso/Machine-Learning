"""VLA policy backends with one contract: a dense, explicit delta on the action head.

Every policy in this package exposes (see :class:`fable.deploy.api.VLAPolicy`):

* ``act(observation) -> ActionChunk`` -- one forward pass, no generation loop;
* ``capture_features(observation) -> np.ndarray`` -- the exact ``h`` fed to the
  adapted linear layer (``d == policy.feature_dim``);
* ``export_adapter() / load_adapter(v) / adapter_state()`` -- immutable dense-float32
  :class:`~fable.deploy.api.AdapterVersion` snapshots of ``W_eff = W_base + D``;
* ``adapters`` -- the :class:`~fable.deploy.policy.base.AdapterContainer`
  (``name -> DenseDeltaLinear``) the deployment engine and the adaptation worker
  operate on, and ``adapter_trainer(lr=...)`` /
  :meth:`AdapterTrainer.from_policy` for proposal/commit/reject updates.

Shared building blocks live in :mod:`fable.deploy.policy.base`; the concrete
backends are :mod:`toy`, :mod:`sim`, :mod:`hf`, :mod:`openvla` and :mod:`lerobot`,
dispatched by :func:`fable.deploy.policy.registry.build_policy`.

What is *not* claimed
---------------------
No real 3B VLA checkpoint was run in this package and no real-model latency/accuracy
numbers are claimed.  Optional dependencies (``transformers``, ``lerobot``) are
imported lazily and are injectable, so the whole package imports and is tested with
numpy + torch only.
"""

from __future__ import annotations

from .base import (  # noqa: F401
    DEFAULT_ACTION_HEAD_PATTERNS,
    AdapterContainer,
    AdapterTrainer,
    DenseDeltaLinear,
    EEFDeltaActionSpace,
    JointPositionActionSpace,
    TrainStepResult,
    as_adapter_container,
    as_dense_delta,
    find_action_head,
    flatten_action_targets,
    make_action_space,
    module_path_of,
    replace_module,
    unflatten_action_targets,
)
from .toy import ToyVLAPolicy
from .sim import SimVLAPolicy, load_minivla_checkpoint
from .hf import HFVLAPolicy, hidden_size_of, resolve_device, resolve_dtype
from .openvla import (
    ACTION_BINS,
    OPENVLA_ACTION_DIM,
    OpenVLAPolicy,
    detokenise_actions,
    normalise_actions,
    resolve_q01_q99,
    unnormalise_actions,
)
from .lerobot import DEFAULT_LEROBOT_HEAD_PATTERNS, LeRobotVLAPolicy
from .registry import POLICY_KINDS, action_mode_for, build_policy, estimate_feature_dim

__all__ = [
    # base
    "DEFAULT_ACTION_HEAD_PATTERNS",
    "AdapterContainer",
    "AdapterTrainer",
    "DenseDeltaLinear",
    "EEFDeltaActionSpace",
    "JointPositionActionSpace",
    "TrainStepResult",
    "as_adapter_container",
    "as_dense_delta",
    "find_action_head",
    "flatten_action_targets",
    "make_action_space",
    "module_path_of",
    "replace_module",
    "unflatten_action_targets",
    # policies
    "ToyVLAPolicy",
    "SimVLAPolicy",
    "HFVLAPolicy",
    "OpenVLAPolicy",
    "LeRobotVLAPolicy",
    # helpers
    "ACTION_BINS",
    "DEFAULT_LEROBOT_HEAD_PATTERNS",
    "OPENVLA_ACTION_DIM",
    "POLICY_KINDS",
    "action_mode_for",
    "build_policy",
    "detokenise_actions",
    "estimate_feature_dim",
    "hidden_size_of",
    "load_minivla_checkpoint",
    "normalise_actions",
    "resolve_device",
    "resolve_dtype",
    "resolve_q01_q99",
    "unnormalise_actions",
]
