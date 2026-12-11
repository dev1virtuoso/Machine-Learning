"""Pre-training on the source embodiment and low-rank adaptation to OpenArm.

The pipeline is deliberately split in two stages so that the *pretrained VLA* is
genuinely fixed before adaptation:

1. :func:`run_pretrain` trains the backbone, the canonical action head and the
   source projection on the 6-DoF analytic arm;
2. :func:`run_adapt` freezes all of that, keeps the canonical head, and trains
   only ``P_tgt`` (rank ``r_p``) and LoRA (rank ``r_l``) on the target
   embodiment -- the OpenArm v2 MuJoCo digital twin by default.

Checkpoints contain the model config, the embodiment name and the metrics, so
adaptation never has to guess the architecture.  Input dimensions are derived
from the recorded data rather than from the YAML, which removes a whole class of
silent shape mismatches.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import AdaptCfg, Config, ModelCfg, PretrainCfg
from .data import EpisodeDataset, ensure_dir, resolve_device, save_json, set_seed
from .evaluate import evaluate_expert, evaluate_policy
from .models.vla import VLAPolicy, build_policy
from .projection import home_jacobian_pinv
from .sim.embodiments import make_arm
from .sim.envs import expert_config_from_sim, generate_episodes
from .sim.expert import ExpertConfig
from .sim.openarm.scene import build_openarm_goal_pool
from .sim.scene import build_goal_pool, load_episodes, save_episodes

__all__ = [
    "get_arm",
    "get_goals",
    "get_episodes",
    "home_projection",
    "run_pretrain",
    "run_adapt",
    "build_adapted_policy",
]


# --------------------------------------------------------------------- data
def get_arm(name_or_cfg, cfg: Config | None = None):
    """Build an embodiment from a name, honouring ``cfg.openarm`` if given."""
    if cfg is None:
        return make_arm(str(name_or_cfg))
    return make_arm(str(name_or_cfg), cfg.openarm)


def _expert_cfg(cfg: Config) -> ExpertConfig:
    return expert_config_from_sim(cfg.sim)


def get_goals(cfg: Config, arm, split: str, cache_dir: str = "data") -> np.ndarray:
    if split == "train":
        n, seed = cfg.data.n_goals_train, cfg.data.seed_goal_train
    else:
        n, seed = cfg.data.n_goals_eval, cfg.data.seed_goal_eval
    if getattr(arm, "kind", "serial") == "mujoco":
        return build_openarm_goal_pool(
            arm,
            n_goals=n,
            seed=seed,
            expert_cfg=_expert_cfg(cfg),
            cache_dir=cache_dir,
            horizon=cfg.sim.horizon,
        )
    return build_goal_pool(
        arm,
        n_goals=n,
        seed=seed,
        expert_cfg=_expert_cfg(cfg),
        cache_dir=cache_dir,
        horizon=cfg.sim.horizon,
    )


def _episode_tag(cfg: Config, arm) -> str:
    goal_tag = ""
    if getattr(arm, "kind", "serial") == "mujoco":
        from .sim.openarm.scene import TASK_GOAL_Z  # noqa: PLC0415

        goal_tag = f"_z{int(TASK_GOAL_Z * 1000)}"
    # Generated episodes do not depend on `use_target_pose` (the target pose is
    # always recorded and only consumed by the model), so the pose flag is not
    # part of the cache key.  Domain randomisation changes the pixels and is.
    dr = int(cfg.openarm.randomize_lighting) if getattr(arm, "kind", "serial") == "mujoco" else 0
    if getattr(arm, "kind", "serial") != "mujoco":
        dr = int(cfg.openarm.randomize_lighting)
    return f"episodes_{arm.name}_img{cfg.model.image_size}_dr{dr}{goal_tag}"


def get_episodes(
    cfg: Config, arm, split: str, n_episodes: int, seed: int, cache_dir: str = "data"
) -> dict[str, np.ndarray]:
    path = Path(cache_dir) / f"{_episode_tag(cfg, arm)}_{split}_n{n_episodes}_seed{seed}.npz"
    if path.exists() and not cfg.data.overwrite_cache:
        return load_episodes(path)
    print(f"[data] generating {n_episodes} {arm.name} {split} episodes -> {path}", flush=True)
    goals = get_goals(cfg, arm, "train" if split in ("source", "target") else split, cache_dir)
    data = generate_episodes(
        arm,
        goals,
        n_episodes=n_episodes,
        horizon=cfg.sim.horizon,
        seed=seed,
        sim=cfg.sim,
        expert_cfg=_expert_cfg(cfg),
        init_jitter=cfg.sim.init_jitter,
        noise=cfg.sim.noise,
        image_size=cfg.model.image_size,
        use_target_pose=cfg.model.use_target_pose,
        domain_randomization=cfg.openarm.randomize_lighting,
        converge_tol=cfg.sim.converge_tol,
    )
    save_episodes(path, data)
    return data


def home_projection(arm) -> torch.Tensor:
    """``J^+(home)`` -- the analytic, physically meaningful initialisation of P."""
    return torch.tensor(home_jacobian_pinv(arm), dtype=torch.float32)


# ------------------------------------------------------------------ helpers
def _make_loader(ds: EpisodeDataset, batch_size: int, shuffle: bool, num_workers: int = 0) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=False,
    )


MODEL_KEYS = ("image", "proprio", "tokens", "token_mask", "target")


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    batch = {k: v.to(device) for k, v in batch.items()}
    batch["_model"] = {k: batch[k] for k in MODEL_KEYS}  # type: ignore[assignment]
    return batch


def _loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    dq_scale: float,
    aux_z_weight: float,
    aux_xy_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    mag = batch["dq"].norm(dim=-1) / dq_scale
    w = 1.0 + 2.0 * mag.clamp(max=1.0)
    act = (w * ((out["a"] - batch["dq"]) ** 2).mean(dim=-1)).mean() / (dq_scale**2)
    grip = F.binary_cross_entropy_with_logits(out["g"], batch["gripper"])
    aux = F.mse_loss(out["z"], batch["z"]) if aux_z_weight > 0 else torch.zeros((), device=act.device)
    if aux_xy_weight > 0:
        aux_xy = F.mse_loss(out["xy"], batch["target"][:, :2])
    else:
        aux_xy = torch.zeros((), device=act.device)
    total = act + grip + aux_z_weight * aux + aux_xy_weight * aux_xy
    return total, {
        "loss": float(total.detach()),
        "act": float(act.detach()),
        "grip": float(grip.detach()),
        "aux": float(aux.detach()),
        "xy": float(aux_xy.detach()),
    }


def _cosine_lr(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t)))


def _model_cfg_from_data(cfg: Config, data: dict, arm) -> ModelCfg:
    """Derive all input dimensions from the recorded data (single source of truth)."""
    proprio_dim = int(data["proprio"].shape[1])
    image_size = int(data["image"].shape[1])
    vocab_size = int(max(data["tokens"].max(), 0) + 1)
    mc = ModelCfg(**{**cfg.model.__dict__})
    mc.proprio_dim = proprio_dim
    mc.image_size = image_size
    mc.vocab_size = max(int(mc.vocab_size), vocab_size)
    mc.joint_dim = int(arm.n_joints)
    return mc


def _canonicalize_checkpoint_cfg(raw: dict) -> ModelCfg:
    known = set(ModelCfg.__dataclass_fields__)  # type: ignore[attr-defined]
    return ModelCfg(**{k: v for k, v in raw.items() if k in known})


# ------------------------------------------------------------------ pretrain
def run_pretrain(cfg: Config, out_dir: str | Path) -> dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    outdir = ensure_dir(out_dir)
    arm = get_arm(cfg.data.source_arm, cfg)
    cache = cfg.data.dir

    data = get_episodes(cfg, arm, "source", cfg.data.n_source, cfg.data.seed_source, cache)
    ds = EpisodeDataset(data)
    train_idx, val_idx = ds.split_by_episode(0.1, seed=cfg.seed)
    train_ds = EpisodeDataset(data, train_idx)
    val_ds = EpisodeDataset(data, val_idx)

    model_cfg = _model_cfg_from_data(cfg, data, arm)
    policy = build_policy(model_cfg, lora_rank=0, lora_scope=cfg.model.lora_scope)
    # A full-rank additive residual is what lets the *source* policy represent the
    # state-dependent J^+(q); the low-rank projection alone cannot.  Adaptation
    # replaces it with a rank-r_l residual, which is exactly the quantity the
    # rank-budget theorems constrain.
    policy.set_head_lora(model_cfg.d_model)
    policy.set_projection(model_cfg.canonical_dim, init_matrix=home_projection(arm))
    policy.projection.requires_grad_(False)
    with torch.no_grad():
        policy.canonical.weight.zero_()
        policy.canonical.bias.zero_()
    policy.to(device)
    for p in policy.parameters():
        p.requires_grad_(True)

    pc: PretrainCfg = cfg.pretrain
    loader = _make_loader(train_ds, pc.batch_size, True, pc.num_workers)
    val_loader = _make_loader(val_ds, 256, False)
    opt = torch.optim.AdamW(policy.parameters(), lr=pc.lr, weight_decay=pc.weight_decay)
    total_steps = max(1, len(loader) * pc.epochs)
    warmup = max(1, int(total_steps * pc.warmup_frac))
    step = 0

    goals_eval = get_goals(cfg, arm, "eval", cache)
    history = []
    best = -1.0
    t0 = time.time()
    for epoch in range(pc.epochs):
        policy.train()
        agg = {"loss": 0.0, "act": 0.0, "grip": 0.0, "n": 0}
        for batch in loader:
            batch = _to_device(batch, device)
            out = policy(**batch["_model"])
            loss, logs = _loss(out, batch, cfg.sim.dq_max, pc.aux_z_weight, pc.aux_xy_weight)
            lr = _cosine_lr(step, total_steps, pc.lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if pc.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), pc.grad_clip)
            opt.step()
            step += 1
            for k in ("loss", "act", "grip"):
                agg[k] += logs[k] * len(batch["dq"])
            agg["n"] += len(batch["dq"])

        policy.eval()
        val_loss, n_val = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = _to_device(batch, device)
                out = policy(**batch["_model"])
                _, logs = _loss(out, batch, cfg.sim.dq_max, pc.aux_z_weight, pc.aux_xy_weight)
                val_loss += logs["act"] * len(batch["dq"])
                n_val += len(batch["dq"])

        rec = {
            "epoch": epoch,
            "train_loss": agg["loss"] / max(agg["n"], 1),
            "train_act": agg["act"] / max(agg["n"], 1),
            "train_grip": agg["grip"] / max(agg["n"], 1),
            "val_act": val_loss / max(n_val, 1),
            "lr": lr,
        }
        if (epoch + 1) % pc.eval_every == 0 or epoch == pc.epochs - 1:
            rec.update(
                evaluate_policy(
                    policy,
                    arm,
                    goals_eval,
                    cfg.sim,
                    n_episodes=pc.eval_episodes,
                    seed=cfg.data.seed_eval + 100,
                    device=device,
                )
            )
            if rec["success"] > best:
                best = rec["success"]
                torch.save(
                    {
                        "state_dict": policy.state_dict(),
                        "model_cfg": model_cfg.__dict__,
                        "arm": arm.name,
                        "joint_dim": arm.n_joints,
                        "metrics": rec,
                        "config": cfg.__dict__,
                    },
                    outdir / "best.pt",
                )
        rec["elapsed_s"] = round(time.time() - t0, 1)
        history.append(rec)
        print(
            f"[pretrain] ep {epoch + 1:3d}/{pc.epochs} "
            f"loss={rec['train_loss']:.5f} val={rec['val_act']:.5f} "
            + (f"success={rec.get('success', float('nan')):.2f} " if "success" in rec else "")
            + f"({rec['elapsed_s']}s)",
            flush=True,
        )

    if not (outdir / "best.pt").exists():
        # A source policy can be weak at first; always leave a loadable trunk.
        torch.save(
            {
                "state_dict": policy.state_dict(),
                "model_cfg": model_cfg.__dict__,
                "arm": arm.name,
                "joint_dim": arm.n_joints,
                "metrics": history[-1],
                "config": cfg.__dict__,
            },
            outdir / "best.pt",
        )
    oracle = evaluate_expert(
        arm, get_goals(cfg, arm, "eval", cache), cfg.sim,
        n_episodes=cfg.data.eval_episodes, seed=cfg.data.seed_eval,
    )
    final = {
        "stage": "pretrain",
        "arm": arm.name,
        "kind": getattr(arm, "kind", "serial"),
        "metrics": history[-1],
        "best_success": best,
        "oracle": oracle,
        "history": history,
        "params_total": policy.total_parameter_count(),
        "checkpoint": str(outdir / "best.pt"),
        "elapsed_s": round(time.time() - t0, 1),
        "data": {
            "n_samples": int(len(ds)),
            "n_episodes": int(cfg.data.n_source),
            "image_size": model_cfg.image_size,
            "use_target_pose": model_cfg.use_target_pose,
            "proprio_dim": model_cfg.proprio_dim,
            "render_backend": str(data["meta"]),
        },
    }
    save_json(outdir / "metrics.json", final)
    return final


# --------------------------------------------------------------------- adapt
def build_adapted_policy(
    ckpt_path: str | Path,
    arm,
    rp: int,
    rl: int,
    scope: str = "head",
    device: str | torch.device = "cpu",
    lora_targets: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"),
    scale_init: float = 1.0,
    use_target_pose: bool | None = None,
    image_size: int | None = None,
) -> tuple[VLAPolicy, dict]:
    """Load a frozen pretrained trunk, attach ``P`` (rank ``rp``) and LoRA (rank ``rl``)."""
    device = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = _canonicalize_checkpoint_cfg(dict(ckpt["model_cfg"]))
    model_cfg.joint_dim = int(arm.n_joints)
    if image_size is not None:
        model_cfg.image_size = int(image_size)
    if use_target_pose is not None and bool(use_target_pose) != bool(model_cfg.use_target_pose):
        raise ValueError(
            "model.use_target_pose differs between the checkpoint "
            f"({model_cfg.use_target_pose}) and the requested run ({use_target_pose}). "
            "Pretrain a separate trunk for the vision-only path instead of changing it at "
            "adaptation time."
        )
    policy = build_policy(model_cfg, lora_rank=0).to(device)
    add_block = rl > 0 and scope in ("blocks", "head+blocks", "full")
    if add_block:
        # Block LoRA wraps the pretrained Linears, so it must be injected
        # *before* loading a checkpoint that was itself saved with block LoRA.
        policy.add_lora(rl, lora_targets)
    missing, unexpected = policy.load_state_dict(ckpt["state_dict"], strict=False)
    allowed_missing = {k for k in missing if ("projection" in k or "head_lora" in k)}
    if add_block:
        allowed_missing |= {k for k in missing if ("lora_A" in k or "lora_B" in k)}
    if set(missing) - allowed_missing:
        raise RuntimeError(f"unexpected missing keys when loading trunk: {sorted(set(missing) - allowed_missing)}")
    unexpected = {k for k in unexpected if ("projection" not in k and "head_lora" not in k)}
    if unexpected:
        raise RuntimeError(f"unexpected keys in checkpoint: {sorted(unexpected)}")
    policy.set_projection(rp, init_matrix=home_projection(arm) * float(scale_init))
    policy.set_head_lora(rl)
    policy.to(device)
    meta = {
        "pretrain_metrics": ckpt.get("metrics", {}),
        "source_arm": ckpt.get("arm", "unknown"),
        "use_target_pose": bool(model_cfg.use_target_pose),
        "image_size": int(model_cfg.image_size),
        "proprio_dim": int(model_cfg.proprio_dim),
    }
    return policy, meta


def run_adapt(
    cfg: Config,
    ckpt_path: str | Path,
    rp: int,
    rl: int,
    out_dir: str | Path,
    scope: str | None = None,
    epochs: int | None = None,
    eval_episodes: int | None = None,
    tag: str = "",
    verbose: bool = True,
) -> dict:
    set_seed(cfg.seed + 17 * rp + rl)
    device = resolve_device(cfg.device)
    outdir = ensure_dir(out_dir)
    arm = get_arm(cfg.data.target_arm, cfg)
    scope = scope or cfg.model.lora_scope
    epochs = cfg.adapt.epochs if epochs is None else epochs
    eval_episodes = cfg.adapt.eval_episodes if eval_episodes is None else eval_episodes

    policy, meta = build_adapted_policy(
        ckpt_path,
        arm,
        rp,
        rl,
        scope=scope,
        device=device,
        lora_targets=cfg.model.lora_targets,
        use_target_pose=cfg.model.use_target_pose,
        image_size=cfg.model.image_size,
    )
    policy.freezeweights(train_gripper=True, train_projection=True, train_trunk=(scope == "full"))

    data = get_episodes(cfg, arm, "target", cfg.data.n_target, cfg.data.seed_target, cfg.data.dir)
    ds = EpisodeDataset(data)
    train_idx, val_idx = ds.split_by_episode(0.1, seed=cfg.seed)
    train_ds = EpisodeDataset(data, train_idx)
    val_ds = EpisodeDataset(data, val_idx)

    ac: AdaptCfg = cfg.adapt
    trunk_params = (
        [
            p
            for n, p in policy.named_parameters()
            if p.requires_grad
            and (n.startswith("backbone.") or n.startswith("canonical.") or n.startswith("target_xy."))
            and "lora_" not in n
        ]
        if scope == "full"
        else []
    )
    groups = [
        {"params": [p for p in policy.projection.parameters() if p.requires_grad], "lr": ac.lr_projection},
        {"params": [p for p in policy.head_lora.parameters() if p.requires_grad], "lr": ac.lr_lora},
        {"params": [p for n, p in policy.named_parameters() if ("lora_A" in n or "lora_B" in n) and p.requires_grad],
         "lr": ac.lr_lora},
        {"params": [p for p in policy.gripper.parameters() if p.requires_grad], "lr": ac.lr_gripper},
    ]
    if scope == "full" and trunk_params:
        groups.append({"params": trunk_params, "lr": ac.lr_lora})
    groups = [g for g in groups if len(g["params"]) > 0]
    opt = torch.optim.AdamW(groups, lr=ac.lr_projection, weight_decay=ac.weight_decay)
    base_lrs = [g["lr"] for g in groups]
    loader = _make_loader(train_ds, ac.batch_size, True, ac.num_workers)
    val_loader = _make_loader(val_ds, 256, False)
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(total_steps * ac.warmup_frac))
    step = 0

    goals_eval = get_goals(cfg, arm, "eval", cfg.data.dir)
    zero_shot = evaluate_policy(
        policy, arm, goals_eval, cfg.sim,
        n_episodes=eval_episodes, seed=cfg.data.seed_eval, device=device,
    )

    history = []
    best = -1.0
    best_rec: dict = {}
    t0 = time.time()
    for epoch in range(epochs):
        policy.train()
        agg = {"loss": 0.0, "act": 0.0, "grip": 0.0, "n": 0}
        for batch in loader:
            batch = _to_device(batch, device)
            out_fwd = policy(**batch["_model"])
            loss, logs = _loss(out_fwd, batch, cfg.sim.dq_max, ac.aux_z_weight, ac.aux_xy_weight)
            for i, g in enumerate(opt.param_groups):
                g["lr"] = base_lrs[i] * _cosine_lr(step, total_steps, 1.0, warmup)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ac.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy.parameters() if p.requires_grad], ac.grad_clip
                )
            opt.step()
            step += 1
            for k in ("loss", "act", "grip"):
                agg[k] += logs[k] * len(batch["dq"])
            agg["n"] += len(batch["dq"])

        rec = {
            "epoch": epoch,
            "train_loss": agg["loss"] / max(agg["n"], 1),
            "train_act": agg["act"] / max(agg["n"], 1),
        }
        if (epoch + 1) % ac.eval_every == 0 or epoch == epochs - 1:
            rec.update(
                evaluate_policy(
                    policy, arm, goals_eval, cfg.sim, n_episodes=eval_episodes,
                    seed=cfg.data.seed_eval, device=device,
                )
            )
            if rec["success"] > best:
                best = rec["success"]
                best_rec = dict(rec)
                torch.save(
                    {"state_dict": policy.state_dict(), "model_cfg": policy.cfg.__dict__,
                     "arm": arm.name, "rp": rp, "rl": rl, "scope": scope, "metrics": rec},
                    outdir / "best.pt",
                )
        rec["elapsed_s"] = round(time.time() - t0, 1)
        history.append(rec)
        if verbose:
            msg = f"  ep {epoch + 1:3d}/{epochs} loss={rec['train_loss']:.5f}"
            if "success" in rec:
                msg += f" success={rec['success']:.3f} reach={rec['reach']:.3f}"
            print(msg, flush=True)

    policy.eval()
    se, cnt = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            batch = _to_device(batch, device)
            out_fwd = policy(**batch["_model"])
            se += float(((out_fwd["a"] - batch["dq"]) ** 2).sum())
            cnt += int(batch["dq"].numel())
    val_rmse = math.sqrt(se / max(cnt, 1))

    final = {
        "stage": "adapt",
        "val_rmse": val_rmse,
        "tag": tag,
        "source_arm": meta.get("source_arm"),
        "target_arm": arm.name,
        "target_kind": getattr(arm, "kind", "serial"),
        "rp": int(rp),
        "rl": int(rl),
        "scope": scope,
        "use_target_pose": bool(cfg.model.use_target_pose),
        "image_size": int(cfg.model.image_size),
        "zero_shot": zero_shot,
        "best": best_rec,
        "final": history[-1],
        "history": history,
        "params_total": policy.total_parameter_count(),
        "params_trainable": policy.trainable_parameter_count(),
        "params_projection": sum(p.numel() for p in policy.projection.parameters()),
        "params_head_lora": sum(p.numel() for p in policy.head_lora.parameters()),
        "params_block_lora": sum(
            p.numel() for n, p in policy.named_parameters() if "lora_A" in n or "lora_B" in n
        ),
        "n_target_episodes": cfg.data.n_target,
        "n_target_samples": len(ds),
        "elapsed_s": round(time.time() - t0, 1),
        "checkpoint": str(outdir / "best.pt"),
        "data_meta": str(data.get("meta", "")),
    }
    save_json(outdir / "metrics.json", final)
    return final
