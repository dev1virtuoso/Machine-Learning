"""Command line interface: ``lvla <command>``.

Commands
--------
``pretrain``  train the reference VLA on the source embodiment
``adapt``     freeze it and fit ``P`` (rank ``r_p``) + LoRA (rank ``r_l``)
``sweep``     run the full ``(r_p, r_l)`` grid
``evaluate``  closed-loop success of a saved checkpoint
``theory``    estimate the spectra and closed-form bounds
``analyze``   figures + markdown report from a sweep
``preview``   render sample observations (sanity check of the simulator)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/quick_cpu.yaml", help="YAML config path")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dot-path override, e.g. --set adapt.epochs=4 (repeatable)",
    )


def _parse_overrides(items: list[str]) -> dict:
    import yaml

    out: dict = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lvla", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("pretrain", help="train the source-embodiment VLA")
    _add_common(p_pre)
    p_pre.add_argument("--out", default="runs/pretrain")

    p_ada = sub.add_parser("adapt", help="low-rank adaptation to the target embodiment")
    _add_common(p_ada)
    p_ada.add_argument("--ckpt", required=True)
    p_ada.add_argument("--rp", type=int, required=True)
    p_ada.add_argument("--rl", type=int, required=True)
    p_ada.add_argument("--scope", default=None, choices=["head", "head+blocks"])
    p_ada.add_argument("--out", default=None)

    p_sw = sub.add_parser("sweep", help="run the (r_p, r_l) frontier")
    _add_common(p_sw)
    p_sw.add_argument("--ckpt", required=True)
    p_sw.add_argument("--out", default="runs/sweep")
    p_sw.add_argument("--rp", default=None, help="comma separated ranks")
    p_sw.add_argument("--rl", default=None, help="comma separated ranks")
    p_sw.add_argument("--scope", default=None, choices=["head", "head+blocks"])
    p_sw.add_argument("--no-resume", action="store_true")

    p_ev = sub.add_parser("evaluate", help="closed-loop success of a checkpoint")
    _add_common(p_ev)
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--rp", type=int, default=0)
    p_ev.add_argument("--rl", type=int, default=0)
    p_ev.add_argument("--episodes", type=int, default=None)

    p_th = sub.add_parser("theory", help="estimate spectra and bounds")
    _add_common(p_th)
    p_th.add_argument("--ckpt", required=True)
    p_th.add_argument("--out", default="results/theory.json")

    p_an = sub.add_parser("analyze", help="figures and report from a sweep")
    _add_common(p_an)
    p_an.add_argument("--sweep", default="runs/sweep")
    p_an.add_argument("--ckpt", default="runs/pretrain/best.pt")
    p_an.add_argument("--out", default="results")

    p_pv = sub.add_parser("preview", help="render sample observations")
    _add_common(p_pv)
    p_pv.add_argument("--out", default="results/preview.png")

    args = parser.parse_args(argv)
    overrides = _parse_overrides(args.set)
    cfg = load_config(args.config, overrides)

    if args.command == "pretrain":
        from .train import run_pretrain

        res = run_pretrain(cfg, args.out)
        print(json.dumps({k: res[k] for k in ("best_success", "oracle", "elapsed_s")}, indent=2))
        return 0

    if args.command == "adapt":
        from .train import run_adapt

        out = args.out or f"runs/adapt_rp{args.rp}_rl{args.rl}"
        res = run_adapt(cfg, args.ckpt, args.rp, args.rl, out, scope=args.scope)
        print(json.dumps({"best": res["best"], "zero_shot": res["zero_shot"]}, indent=2))
        return 0

    if args.command == "sweep":
        from .sweep import run_sweep

        rp = [int(x) for x in args.rp.split(",")] if args.rp else None
        rl = [int(x) for x in args.rl.split(",")] if args.rl else None
        rows = run_sweep(cfg, args.ckpt, args.out, rp_list=rp, rl_list=rl, scope=args.scope,
                         resume=not args.no_resume)
        best = max(rows, key=lambda r: r["success"]) if rows else {}
        print(json.dumps({"cells": len(rows), "best": best}, indent=2))
        return 0

    if args.command == "evaluate":
        from .data import resolve_device
        from .evaluate import evaluate_policy
        from .train import build_adapted_policy, get_arm, get_goals
        import torch

        arm = get_arm(cfg.data.target_arm)
        device = resolve_device(cfg.device)
        policy, _ = build_adapted_policy(args.ckpt, arm, args.rp, args.rl, scope=cfg.model.lora_scope, device=device)
        goals = get_goals(cfg, arm, "eval", cfg.data.dir)
        metrics = evaluate_policy(
            policy, arm, goals, cfg.sim,
            n_episodes=args.episodes or cfg.data.eval_episodes,
            seed=cfg.data.seed_eval, device=device,
        )
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "theory":
        from .analyze import estimate_theory

        report = estimate_theory(cfg, args.ckpt, args.out)
        print(json.dumps({"spectrum": report["spectrum"], "rmse_pred": report["rmse_pred"]}, indent=2))
        return 0

    if args.command == "analyze":
        from .analyze import analyze_sweep

        out = analyze_sweep(cfg, args.sweep, args.ckpt, args.out)
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "preview":
        from .preview import render_preview

        render_preview(cfg, args.out)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
