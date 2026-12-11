"""Deployment bundle: a self-contained, versioned policy artefact.

A bundle contains everything a robot host needs to run the policy without the
training code:

``policy.ts``
    a TorchScript module with signature
    ``(image, tokens, token_mask, proprio, target) -> (dq, gripper_logit, z)``;
``manifest.json``
    joint names/order/limits, gripper mapping, observation normalisation,
    camera crop, control period, the exact OpenArm MJCF variant, and the
    adapter ranks;
``deploy.yaml``
    the human-editable hardware interface (CAN interface, camera, safety);
``README.md``
    the three commands needed to run it.

The bundle records the git commit and the library versions so a deployed
policy can always be traced back to a reproducible training run.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..config import Config, OpenArmCfg, to_dict
from ..data import ensure_dir, save_json
from ..train import build_adapted_policy, get_arm

__all__ = ["DeployPolicyModule", "export_bundle", "load_bundle", "BUNDLE_FORMAT"]

BUNDLE_FORMAT = "lowrank-vla-deploy/1"


class DeployPolicyModule(nn.Module):
    """Trace-friendly wrapper returning tensors instead of a dict."""

    def __init__(self, policy: nn.Module):
        super().__init__()
        self.policy = policy

    def forward(self, image, tokens, token_mask, proprio, target):
        out = self.policy(image=image, tokens=tokens, token_mask=token_mask,
                          proprio=proprio, target=target)
        return out["a"], out["g"], out["z"]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parents[3],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _version(pkg: str) -> str:
    try:
        import importlib.metadata as md

        return md.version(pkg)
    except Exception:
        return "not-installed"


def _calibrate_pixel_to_world(arm, image_size: int) -> list[list[float]] | None:
    """Fit the observation-pixel -> world-xy affine map from the actual camera."""
    if arm._crop_px is None:
        return None

    from ..sim.openarm.render import project_points
    from ..sim.openarm.spec import TASK_OBJECT_HALF_HEIGHT, TASK_SURFACE_Z

    # Calibrate on the *visible top surface* of the object, because the detector
    # observes the top face.  The target pose's z is the hover height and is
    # supplied separately.
    object_top_z = TASK_SURFACE_Z + 2.0 * TASK_OBJECT_HALF_HEIGHT
    x0, x1, y0, y1 = (float(v) for v in arm.cfg.crop)
    xs = np.linspace(x0, x1, 5)
    ys = np.linspace(y0, y1, 5)
    world = np.array([[x, y, object_top_z] for x in xs for y in ys], dtype=np.float64)
    uv, _ = project_points(arm.model, arm.data, arm.camera_id, world, int(arm.cfg.render_size))
    u0, v0, u1, v1 = arm._crop_px
    u = (uv[:, 0] - u0) / max(u1 - u0, 1)
    v = (uv[:, 1] - v0) / max(v1 - v0, 1)
    design = np.stack([u, v, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(design, world[:, :2], rcond=None)
    return coef.T.tolist()  # (2, 3)


def _openarm_dict(cfg: OpenArmCfg) -> dict[str, Any]:
    d = dataclasses.asdict(cfg)
    d["crop"] = list(d["crop"])
    return d


def export_bundle(
    cfg: Config,
    ckpt: str | Path,
    out_dir: str | Path,
    rp: int = 6,
    rl: int = 8,
    scope: str = "head",
    instruction: str | None = None,
) -> dict:
    """Export a checkpoint + adapter cell as a deployable bundle."""
    from ..sim.language import VOCAB
    from ..sim.openarm.scene import TASK_GOAL_Z

    out = ensure_dir(out_dir)
    arm = get_arm(cfg.data.target_arm, cfg)
    if getattr(arm, "kind", "") != "mujoco":
        raise SystemExit(
            "deployable bundles are currently exported for the OpenArm backend only; "
            f"target_arm={cfg.data.target_arm!r} is analytic"
        )
    device = torch.device("cpu")
    policy, meta = build_adapted_policy(
        ckpt, arm, rp=rp, rl=rl, scope=scope, device=device,
        image_size=cfg.model.image_size, use_target_pose=cfg.model.use_target_pose,
    )
    policy.eval()
    policy.freezeweights(train_gripper=True, train_projection=True)
    model_cfg = policy.cfg

    image_size = int(model_cfg.image_size)
    proprio_in = int(model_cfg.proprio_dim)
    sample = (
        torch.zeros(1, 3, image_size, image_size),
        torch.zeros(1, model_cfg.max_text_len, dtype=torch.long),
        torch.ones(1, model_cfg.max_text_len, dtype=torch.bool),
        torch.zeros(1, proprio_in),
        torch.zeros(1, 3),
    )
    wrapper = DeployPolicyModule(policy).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, sample, strict=False)
        torch.jit.save(traced, out / "policy.ts")

    text = instruction or cfg.deploy.instruction
    tokens, mask = VOCAB.encode(text)
    manifest = {
        "format": BUNDLE_FORMAT,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "checkpoint": str(ckpt),
        "source_arm": meta.get("source_arm"),
        "target_arm": arm.name,
        "arm_side": arm.side,
        "openarm_config": str(cfg.deploy.openarm_config),
        "openarm": _openarm_dict(arm.cfg),
        "joint_names": list(arm.joint_names),
        "joint_limits": {
            "lower": arm.lower.tolist(),
            "upper": arm.upper.tolist(),
            "home": arm.home.tolist(),
        },
        "gripper": {
            "open": arm.GRIPPER_OPEN,
            "closed": arm.GRIPPER_CLOSED,
            "joint_range": list(arm.finger_range),
            "activation_threshold": 0.5,
        },
        "control": {
            "control_dt": float(arm.cfg.control_dt),
            "control_hz": float(1.0 / arm.cfg.control_dt),
            "physics_timestep": float(arm.timestep),
        },
        "observation": {
            "image_size": image_size,
            "camera": arm.cfg.camera,
            "sim_crop_world": list(arm.cfg.crop),
            "sim_crop_px_render_size": int(arm.cfg.render_size),
            "sim_crop_px": list(arm._crop_px) if arm._crop_px else None,
            "normalization": {"mean": float(model_cfg.image_mean), "std": float(model_cfg.image_std)},
            "channels_first": True,
        },
        "policy": {
            "format": "torchscript",
            "file": "policy.ts",
            "rp": int(rp),
            "rl": int(rl),
            "scope": scope,
            "canonical_dim": int(model_cfg.canonical_dim),
            "joint_dim": int(model_cfg.joint_dim),
            "use_target_pose": bool(model_cfg.use_target_pose),
            "max_text_len": int(model_cfg.max_text_len),
            "proprio_dim": int(model_cfg.proprio_dim),
            "proprio_input_dim": proprio_in + (3 if model_cfg.use_target_pose else 0),
            "params_trainable": int(policy.trainable_parameter_count()),
        },
        "task": {
            "goal_z": float(TASK_GOAL_Z),
            "crop_world": [float(v) for v in cfg.openarm.crop],
            "target_color": str(cfg.deploy.target_color),
            "distractor_color": str(cfg.deploy.distractor_color),
            "pixel_to_world": _calibrate_pixel_to_world(arm, image_size),
        },
        "language": {
            "instruction": text,
            "tokens": tokens.tolist(),
            "token_mask": mask.tolist(),
            "vocab_size": int(model_cfg.vocab_size),
        },
        "metrics": meta.get("pretrain_metrics", {}),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": _version("torch"),
            "mujoco": _version("mujoco"),
            "openarm_mujoco": _version("openarm-mujoco"),
            "openarm_driver": _version("openarm-driver"),
        },
    }
    save_json(out / "manifest.json", manifest)

    import yaml

    deploy_iface = to_dict(cfg)["deploy"]
    deploy_iface.update(
        {
            "bundle": str(Path(out).resolve()),
            "instruction": text,
            "joint_names": manifest["joint_names"],
            "joint_lower": manifest["joint_limits"]["lower"],
            "joint_upper": manifest["joint_limits"]["upper"],
            "control_dt": manifest["control"]["control_dt"],
            "gripper_open": arm.GRIPPER_OPEN,
            "gripper_closed": arm.GRIPPER_CLOSED,
        }
    )
    (out / "deploy.yaml").write_text(
        "# Hardware interface for this policy bundle. Edit CAN interface, camera and\n"
        "# safety limits to match the host. See docs/DEPLOYMENT.md.\n"
        + yaml.safe_dump(deploy_iface, sort_keys=False),
        encoding="utf-8",
    )
    (out / "README.md").write_text(
        f"""# Deployable bundle: {arm.name}

Exported {manifest['created_utc']} from commit `{manifest['git_commit']}`.

```bash
# 1. verify the stack end-to-end without hardware (mock arm, simulated camera)
lvla deploy-selftest --bundle {out} --steps 60

# 2. dry-run against the real arm: reads state, sends nothing
lvla deploy --bundle {out} --backend openarm_can --dry-run

# 3. real closed-loop run (30 s, Ctrl-C is a controlled stop)
lvla deploy --bundle {out} --backend openarm_can --duration 30
```

The policy expects a `{image_size}x{image_size}` RGB image from the
`{arm.cfg.camera}` viewpoint (or a calibrated equivalent) and the 7 right-arm
joints in the order listed in `manifest.json`. See `docs/DEPLOYMENT.md`.
""",
        encoding="utf-8",
    )
    return {
        "bundle": str(out),
        "format": BUNDLE_FORMAT,
        "target_arm": arm.name,
        "rp": int(rp),
        "rl": int(rl),
        "params_trainable": int(policy.trainable_parameter_count()),
        "files": sorted(p.name for p in out.iterdir() if p.is_file()),
    }


def load_bundle(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Load a bundle's TorchScript policy and manifest."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != BUNDLE_FORMAT:
        raise SystemExit(f"{path} is not a {BUNDLE_FORMAT} bundle")
    policy = torch.jit.load(str(path / manifest["policy"]["file"]), map_location=device)
    policy.eval()
    return policy, manifest


def bundle_openarm_cfg(manifest: dict) -> OpenArmCfg:
    raw = dict(manifest["openarm"])
    raw["crop"] = tuple(float(v) for v in raw.get("crop", (0.24, 0.62, -0.34, 0.07)))
    raw["render"] = "auto"
    return OpenArmCfg(**raw)
