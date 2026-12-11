"""Command line interface: ``lvla <command>``.

Experiment commands
-------------------
``pretrain``      train the reference VLA on the source embodiment
``adapt``         freeze it and fit ``P`` (rank ``r_p``) + LoRA (rank ``r_l``)
``sweep``         run the diagnostic-selected ``(r_p, r_l)`` frontier
``evaluate``      closed-loop success of a saved checkpoint
``theory``        estimate the spectra, ``rho`` and closed-form bounds
``diagnose``      theory + cross-embodiment ``rho`` comparison (S6 vs OpenArm)
``baseline``      re-run the zero-learning analytic projection on each embodiment
``analyze``       figures + markdown report from a sweep

OpenArm commands
----------------
``openarm-check`` validate the installed MJCF, kinematics, renderer and expert
``export``        build a deployable policy bundle (TorchScript + manifest)
``deploy-selftest`` end-to-end deployment loop against a mock OpenArm
``deploy``        run the policy on a real OpenArm (``openarm_driver`` / CAN)

Misc
----
``preview``       render sample observations (sanity check of the simulator)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/openarm_cell.yaml", help="YAML config path")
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


def _cells(text: str | None) -> list[list[int]] | None:
    if not text:
        return None
    out = []
    for part in text.split(";"):
        a, b = part.split(",")
        out.append([int(a), int(b)])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lvla", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("pretrain", help="train the source-embodiment VLA")
    _add_common(p_pre)
    p_pre.add_argument("--out", default="runs/pretrain")

    p_ada = sub.add_parser("adapt", help="low-rank adaptation to the target embodiment")
    _add_common(p_ada)
    p_ada.add_argument("--ckpt", required=True)
    p_ada.add_argument("--rp", type=int, required=True)
    p_ada.add_argument("--rl", type=int, required=True)
    p_ada.add_argument("--scope", default=None, choices=["head", "head+blocks", "full"])
    p_ada.add_argument("--out", default=None)

    p_sw = sub.add_parser("sweep", help="run the (r_p, r_l) frontier")
    _add_common(p_sw)
    p_sw.add_argument("--ckpt", required=True)
    p_sw.add_argument("--out", default="runs/sweep")
    p_sw.add_argument("--cells", default=None, help='e.g. "0,0;2,8;4,8;6,4"')
    p_sw.add_argument("--rp", default=None, help="comma separated ranks (full grid)")
    p_sw.add_argument("--rl", default=None, help="comma separated ranks (full grid)")
    p_sw.add_argument("--seeds", default=None, help="comma separated seeds")
    p_sw.add_argument("--scope", default=None, choices=["head", "head+blocks", "full"])
    p_sw.add_argument("--no-resume", action="store_true")

    p_ev = sub.add_parser("evaluate", help="closed-loop success of a checkpoint")
    _add_common(p_ev)
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--rp", type=int, default=0)
    p_ev.add_argument("--rl", type=int, default=0)
    p_ev.add_argument("--episodes", type=int, default=None)

    p_th = sub.add_parser("theory", help="estimate spectra, rho and bounds")
    _add_common(p_th)
    p_th.add_argument("--ckpt", required=True)
    p_th.add_argument("--out", default="results/theory.json")

    p_diag = sub.add_parser("diagnose", help="theory + cross-embodiment rho comparison")
    _add_common(p_diag)
    p_diag.add_argument("--ckpt", required=True)
    p_diag.add_argument("--out", default="results")
    p_diag.add_argument("--arms", default=None, help="comma separated embodiment names")

    p_base = sub.add_parser("baseline", help="zero-learning analytic projection baseline")
    _add_common(p_base)
    p_base.add_argument("--out", default="results/baseline.json")
    p_base.add_argument("--episodes", type=int, default=None)
    p_base.add_argument("--arms", default="S6,OPENARM")

    p_an = sub.add_parser("analyze", help="figures and report from a sweep")
    _add_common(p_an)
    p_an.add_argument("--sweep", default="runs/sweep")
    p_an.add_argument("--ckpt", default="runs/pretrain/best.pt")
    p_an.add_argument("--out", default="results")

    p_pv = sub.add_parser("preview", help="render sample observations")
    _add_common(p_pv)
    p_pv.add_argument("--out", default="results/preview.png")

    p_ck = sub.add_parser("openarm-check", help="validate the OpenArm MuJoCo backend")
    _add_common(p_ck)
    p_ck.add_argument("--out", default="results/openarm_check")
    p_ck.add_argument("--episodes", type=int, default=8)

    p_ex = sub.add_parser("export", help="build a deployable policy bundle")
    _add_common(p_ex)
    p_ex.add_argument("--ckpt", required=True)
    p_ex.add_argument("--rp", type=int, default=6)
    p_ex.add_argument("--rl", type=int, default=8)
    p_ex.add_argument("--scope", default="head", choices=["head", "head+blocks", "full"])
    p_ex.add_argument("--out", default="runs/bundle")

    p_st = sub.add_parser("deploy-selftest", help="end-to-end deployment loop with a mock arm")
    _add_common(p_st)
    p_st.add_argument("--bundle", default="runs/bundle")
    p_st.add_argument("--steps", type=int, default=60)

    p_dep = sub.add_parser("deploy", help="run a policy bundle on a real OpenArm")
    _add_common(p_dep)
    p_dep.add_argument("--bundle", default="runs/bundle")
    p_dep.add_argument("--backend", default="openarm_can", choices=["openarm_can", "mock"])
    p_dep.add_argument("--duration", type=float, default=30.0, help="seconds (0 = until Ctrl-C)")
    p_dep.add_argument("--max-steps", type=int, default=0)
    p_dep.add_argument("--instruction", default=None)
    p_dep.add_argument("--camera", default=None, choices=["opencv", "realsense", "replay", "null"])
    p_dep.add_argument("--perception", default=None, choices=["color", "none"])
    p_dep.add_argument("--dry-run", action="store_true")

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
        seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else None
        rows = run_sweep(
            cfg, args.ckpt, args.out,
            cells=_cells(args.cells), rp_list=rp, rl_list=rl,
            scope=args.scope, seeds=seeds, resume=not args.no_resume,
        )
        best = max(rows, key=lambda r: r["success"]) if rows else {}
        print(json.dumps({"cells": len(rows), "best": best}, indent=2))
        return 0

    if args.command == "evaluate":
        import torch  # noqa: F401

        from .data import resolve_device
        from .evaluate import evaluate_policy
        from .train import build_adapted_policy, get_arm, get_goals

        arm = get_arm(cfg.data.target_arm, cfg)
        device = resolve_device(cfg.device)
        policy, _ = build_adapted_policy(
            args.ckpt, arm, args.rp, args.rl, scope=cfg.model.lora_scope,
            device=device, image_size=cfg.model.image_size,
        )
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
        print(json.dumps({"arm": report["target_arm"], "rho": report["rho"],
                          "spectrum": report["spectrum"], "fit_r2": report["fit_r2"],
                          "grid_recommendation": report["grid_recommendation"]}, indent=2))
        return 0

    if args.command == "diagnose":
        from .analyze import compare_embodiments, estimate_theory
        from .data import ensure_dir

        out = ensure_dir(args.out)
        theory = estimate_theory(cfg, args.ckpt, out / "theory.json")
        arms = tuple(a.strip() for a in args.arms.split(",")) if args.arms else None
        compare = compare_embodiments(cfg, args.ckpt, out / "theory_compare.json", arms=arms)
        summary = {
            "target_arm": theory["target_arm"],
            "rho": theory["rho"],
            "grid_recommendation": theory["grid_recommendation"],
            "comparison": {
                name: {
                    "rho": rep["rho"],
                    "rank_M_99": rep["spectrum"]["rank_M_99"],
                    "rank_N_99": rep["spectrum"]["rank_N_99"],
                    "rank_perp_99": rep["spectrum"]["rank_perp_99"],
                    "fit_r2": rep["fit_r2"],
                    "n_samples": rep["n_samples"],
                }
                for name, rep in compare["arms"].items()
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "baseline":
        from .data import ensure_dir, resolve_device, save_json
        from .evaluate import evaluate_expert, evaluate_projection
        from .train import get_arm, get_goals

        device = resolve_device(cfg.device)
        out = ensure_dir(Path(args.out).parent)
        results: dict = {}
        for name in [a.strip() for a in args.arms.split(",") if a.strip()]:
            arm = get_arm(name, cfg)
            goals = get_goals(cfg, arm, "eval", cfg.data.dir)
            n_ep = args.episodes or cfg.data.eval_episodes
            oracle = evaluate_expert(arm, goals, cfg.sim, n_episodes=n_ep, seed=cfg.data.seed_eval)
            results[f"{arm.name}_oracle"] = oracle
            ranks = [6] if getattr(arm, "kind", "serial") == "serial" else [6, 7]
            for rank in ranks:
                metrics = evaluate_projection(
                    arm, goals, cfg.sim, rank=rank, n_episodes=n_ep,
                    seed=cfg.data.seed_eval, image_size=cfg.model.image_size,
                )
                results[f"{arm.name}_rank{rank}"] = metrics
                print(f"[baseline] {arm.name} rank={rank} success={metrics['success']:.3f} "
                      f"dist={metrics['dist_median']:.4f}", flush=True)
        save_json(args.out, results)
        print(json.dumps({"out": args.out, "arms": list(results)}, indent=2))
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

    if args.command == "openarm-check":
        from .openarm_check import run_openarm_check

        result = run_openarm_check(cfg, args.out, episodes=args.episodes)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "export":
        from .deploy.bundle import export_bundle

        info = export_bundle(
            cfg, args.ckpt, args.out, rp=args.rp, rl=args.rl, scope=args.scope,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "deploy-selftest":
        from .deploy.runner import run_selftest

        info = run_selftest(cfg, args.bundle, steps=args.steps)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "deploy":
        from .deploy.runner import run_deploy

        info = run_deploy(
            cfg, args.bundle, backend=args.backend, duration=args.duration,
            max_steps=args.max_steps, instruction=args.instruction,
            camera=args.camera, perception=args.perception,
            dry_run=bool(args.dry_run or cfg.deploy.dry_run),
        )
        print(json.dumps(info, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
