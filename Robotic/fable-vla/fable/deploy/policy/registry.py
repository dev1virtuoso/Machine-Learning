"""Policy factory: one ``build_policy`` for every supported VLA kind.

``PolicyConfig.kind`` selects the implementation:

===========  ===========================================================  ==========================
kind         implementation                                                real checkpoint today?
===========  ===========================================================  ==========================
``sim``      :class:`~fable.deploy.policy.sim.SimVLAPolicy` (MiniVLA)       yes -- proxy checkpoint
``toy``      :class:`~fable.deploy.policy.toy.ToyVLAPolicy`                 n/a (random by design)
``hf``       :class:`~fable.deploy.policy.hf.HFVLAPolicy`                   needs ``transformers``
``openvla``  :class:`~fable.deploy.policy.openvla.OpenVLAPolicy`             needs OpenVLA-OFT weights
``smolvla``  :class:`~fable.deploy.policy.lerobot.LeRobotVLAPolicy`          needs ``lerobot``
``lerobot``  :class:`~fable.deploy.policy.lerobot.LeRobotVLAPolicy`          needs ``lerobot``
===========  ===========================================================  ==========================

What the adapter claims (all kinds)
-----------------------------------
A dense, explicit delta on the final linear layer of the action head,
``W_eff = W_base + D``, plus the features ``h`` the head consumed and an immutable
:class:`~fable.deploy.api.AdapterVersion` snapshot; see
:mod:`fable.deploy.policy.base` for the exact tensor layout.

What is *not* claimed
---------------------
No real 3B checkpoint is loaded by this module and no real-model numbers are
claimed.  Optional dependencies (``transformers``, ``lerobot``) are imported lazily
inside the concrete classes, so importing the registry is cheap and works with only
numpy + torch installed.

``RobotCapabilities`` (optional) is used to fail fast on an action-space / DOF
mismatch before the robot is touched; it never changes the policy's action space.
"""

from __future__ import annotations

from typing import Callable

from ..api import ControlMode, RobotCapabilities, VLAPolicy
from ..config import PolicyConfig

__all__ = [
    "POLICY_KINDS",
    "build_policy",
    "estimate_feature_dim",
    "action_mode_for",
]

#: Every policy kind accepted by :func:`build_policy`.
POLICY_KINDS: tuple[str, ...] = ("sim", "toy", "hf", "openvla", "smolvla", "lerobot")

#: Aliases -> canonical kind.
_KIND_ALIASES = {
    "sim": "sim",
    "minivla": "sim",
    "toy": "toy",
    "toyvla": "toy",
    "hf": "hf",
    "huggingface": "hf",
    "openvla": "openvla",
    "openvla_oft": "openvla",
    "smolvla": "smolvla",
    "pi0": "lerobot",
    "lerobot": "lerobot",
}


def _canonical(kind: str) -> str:
    key = str(kind or "").strip().lower()
    if key not in _KIND_ALIASES:
        raise ValueError(f"unknown policy kind {kind!r}; expected one of {list(POLICY_KINDS)}")
    return _KIND_ALIASES[key]


def action_mode_for(cfg: PolicyConfig) -> ControlMode:
    """The :class:`ControlMode` a policy config targets."""
    kind = str(cfg.action_space or "").strip().lower()
    if kind in {"eef_delta", "eef"}:
        return ControlMode.EEF_DELTA
    if kind in {"joint_position", "joint"}:
        return ControlMode.JOINT_POSITION
    raise ValueError(
        f"unknown PolicyConfig.action_space {cfg.action_space!r}; expected eef_delta|joint_position"
    )


def _validate_capabilities(cfg: PolicyConfig, caps: RobotCapabilities) -> None:
    mode = action_mode_for(cfg)
    if mode not in caps.control_modes:
        raise ValueError(
            f"robot {caps.name!r} does not accept {mode.value!r} commands "
            f"(available: {[m.value for m in caps.control_modes]}); retrain the policy in a "
            "supported action space"
        )
    if mode is ControlMode.JOINT_POSITION:
        wanted = int(cfg.action_dim) - 1  # last column is the gripper
        if wanted != int(caps.dof):
            raise ValueError(
                f"joint_position policy has {wanted} joints but robot {caps.name!r} has dof={caps.dof}"
            )


def _build_toy(cfg: PolicyConfig) -> VLAPolicy:
    from .toy import ToyVLAPolicy

    return ToyVLAPolicy(cfg)


def _build_sim(cfg: PolicyConfig) -> VLAPolicy:
    from .sim import SimVLAPolicy

    return SimVLAPolicy(cfg)


def _build_hf(cfg: PolicyConfig) -> VLAPolicy:
    from .hf import HFVLAPolicy

    return HFVLAPolicy(cfg)


def _build_openvla(cfg: PolicyConfig) -> VLAPolicy:
    from .openvla import OpenVLAPolicy

    return OpenVLAPolicy(cfg)


def _build_lerobot(cfg: PolicyConfig) -> VLAPolicy:
    from .lerobot import LeRobotVLAPolicy

    return LeRobotVLAPolicy(cfg)


_BUILDERS: dict[str, Callable[[PolicyConfig], VLAPolicy]] = {
    "sim": _build_sim,
    "toy": _build_toy,
    "hf": _build_hf,
    "openvla": _build_openvla,
    "smolvla": _build_lerobot,
    "lerobot": _build_lerobot,
}


def build_policy(cfg: PolicyConfig, caps: RobotCapabilities | None = None) -> VLAPolicy:
    """Construct the policy named by ``cfg.kind``.

    ``caps`` is optional; when given, the configured action space must be one the
    robot accepts (and, for joint-position control, the joint count must match).
    Missing optional dependencies raise ``ImportError`` with an actionable message --
    they are never silently replaced with random weights.
    """
    if cfg is None:
        raise TypeError("build_policy() needs a PolicyConfig")
    kind = _canonical(cfg.kind)
    if caps is not None:
        _validate_capabilities(cfg, caps)
    return _BUILDERS[kind](cfg)


def estimate_feature_dim(kind: str, cfg: PolicyConfig | None = None) -> int:
    """Best-effort width ``d`` of the action head's input for ``kind``.

    Used for pre-allocation / telemetry before a model is loaded.  Estimates are
    documented defaults, not measurements:

    * ``toy`` -> ``cfg.feature_dim`` or 64;
    * ``sim`` -> MiniVLA ``head_hidden + 1`` (default 129);
    * ``hf`` / ``openvla`` -> ``cfg.feature_dim`` or 4096 (3B-class hidden width);
    * ``smolvla`` / ``lerobot`` -> ``cfg.feature_dim`` or 960 (SmolVLA expert width);
    * ``pi0`` -> ``cfg.feature_dim`` or 2048 (PaliGemma 3B hidden width);
    * aliases resolve like :func:`build_policy`; unknown kinds return 0.
    """
    cfg = cfg if cfg is not None else PolicyConfig()
    raw = str(kind or "").strip().lower()
    try:
        canonical = _canonical(kind)
    except ValueError:
        return 0
    explicit = int(getattr(cfg, "feature_dim", 0) or 0)
    if explicit > 0:
        return explicit
    if raw == "pi0":
        return 2048
    if canonical == "toy":
        return 64
    if canonical == "sim":
        return 129  # ModelConfig.head_hidden (128) + constant-1 coordinate
    if canonical in {"hf", "openvla"}:
        return 4096
    if canonical in {"smolvla", "lerobot"}:
        return 960
    return 0
