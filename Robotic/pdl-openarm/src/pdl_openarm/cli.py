"""Command line interface: ``python -m pdl_openarm.cli <command>``.

Commands
--------
``scene``      dump the composed MuJoCo scene XML and a preview render
``sim-check``  validate force tracking of the simulated force plate
``collect``    collect the Tier-1 dimensional-pair dataset
``train``      train one variant (task_only / pdl_full / pdl_posthoc / ...)
``eval``       probing benchmark + zero-shot extrapolation for checkpoints
``synthetic``  identifiability check on a synthetic latent space
``report``     build the markdown results report and figures
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from pdl_openarm.config import DataConfig, EnvConfig, ModelConfig, PDLConfig, RunConfig, TrainConfig, load_config


def _override(cfg: RunConfig, section: str, **kwargs) -> RunConfig:
    current = getattr(cfg, section)
    allowed = {f.name for f in dataclasses.fields(current)}
    applied = {k: v for k, v in kwargs.items() if v is not None and k in allowed}
    return dataclasses.replace(cfg, **{section: dataclasses.replace(current, **applied)})


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_scene(args) -> int:
    from pdl_openarm.config import SceneConfig
    from pdl_openarm.sim.env import PressEnv
    from pdl_openarm.sim.scene import dump_scene

    cfg = load_config(args.config)
    xml_path = dump_scene(cfg.env.scene, args.dump)
    print(f"[scene] wrote {xml_path}")
    env = PressEnv(cfg.env, render=True, camera=args.camera)
    env.reset((0.0, 0.0), 0.0)
    for _ in range(200):
        env.step_physics()
    image = env.render()
    Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(image).save(args.preview)
    print(f"[scene] wrote {args.preview} ({image.shape[1]}x{image.shape[0]})")
    return 0


def cmd_sim_check(args) -> int:
    from pdl_openarm.sim.env import PHASE_ID, PressEnv

    cfg = load_config(args.config)
    env = PressEnv(cfg.env, render=False)
    rows = []
    for force in args.force_points:
        for off in [(0.0, 0.0), (0.008, -0.006), (-0.008, 0.006)]:
            env.reset(off, 0.0)
            ep = env.run_episode(force, record_frames=False)
            hold = ep.log["force_n"][ep.log["phase"] == PHASE_ID["hold"]]
            steady = hold[int(0.4 * len(hold)):] if len(hold) else np.zeros(1)
            rows.append({
                "force_sp": force,
                "pad_offset": list(off),
                "hold_mean": float(steady.mean()),
                "hold_std": float(steady.std()),
                "rel_err": float(abs(steady.mean() - force) / force),
                "peak": float(np.max(np.abs(ep.log["force_n"]))),
                "sea_force": float(np.mean(ep.log["sea_force"][-10:])),
                "compression_mm": float(np.max(ep.log["compression"]) * 1000.0),
                "valid": bool(ep.valid),
                "notes": ep.notes,
            })
            print(f"[sim-check] F={force:5.1f} offset={off} hold={steady.mean():6.2f} "
                  f"rel={rows[-1]['rel_err']:.4f} valid={ep.valid}", flush=True)
    summary = {
        "rows": rows,
        "max_rel_err": float(max(r["rel_err"] for r in rows)),
        "mean_rel_err": float(np.mean([r["rel_err"] for r in rows])),
        "all_valid": bool(all(r["valid"] for r in rows)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[sim-check] wrote {args.out}: {summary['mean_rel_err']:.4f} mean rel err")
    return 0


def cmd_collect(args) -> int:
    from pdl_openarm.data.collect import collect_dataset

    cfg = load_config(args.config)
    data_cfg = _override(cfg, "data", out_dir=args.out, n_templates=args.n_templates,
                         seed=args.seed).data
    env_cfg = _override(cfg, "env", render_size=args.render_size).env
    collect_dataset(data_cfg, env_cfg=env_cfg, out_dir=args.out, camera=args.camera)
    return 0


def cmd_train(args) -> int:
    from pdl_openarm.pdl.train import train_variant

    cfg = load_config(args.config)
    cfg = _override(cfg, "train", epochs=args.epochs, batch_size=args.batch_size,
                    seed=args.seed, out_dir=args.out)
    cfg = _override(cfg, "pdl", beta=args.beta, lam=args.lam, gamma=args.gamma,
                    n_dimensions=args.n_dimensions, init_kind=args.init_kind,
                    loss_kind=args.loss_kind)
    cfg = _override(cfg, "model", n_frames=args.n_frames, latent_dim=args.latent_dim,
                    width=args.width)
    metrics = train_variant(cfg, args.data, args.variant, out_dir=args.out,
                            device=args.device, init_from=args.init_from, tag=args.tag)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
    return 0


def cmd_eval(args) -> int:
    from pdl_openarm.eval.runner import evaluate_many

    cfg = load_config(args.config)
    checkpoints = list(args.checkpoints)
    if args.runs:
        checkpoints += [str(p) for p in sorted(Path(args.runs).glob("*/checkpoint.pt"))]
    if not checkpoints:
        print("[eval] no checkpoints given", file=sys.stderr)
        return 2
    results = evaluate_many(checkpoints, args.data, cfg, args.out, device=args.device)
    print(f"[eval] wrote {args.out}/results.json ({len(results)} variants)")
    return 0


def cmd_synthetic(args) -> int:
    from pdl_openarm.pdl.synthetic import noise_sweep, run_synthetic_recovery

    rec = run_synthetic_recovery(latent_dim=args.latent_dim, n_pairs=args.n_pairs,
                                 sigma_epsilon=args.sigma, steps=args.steps, seed=args.seed,
                                 verbose=True)
    payload = {"recovery": rec.to_dict(), "history": rec.history}
    if args.sweep:
        payload["sweep"] = noise_sweep(latent_dim=args.latent_dim, n_pairs=args.n_pairs,
                                       steps=args.steps, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[synthetic] wrote {args.out}")
    return 0


def cmd_report(args) -> int:
    from pdl_openarm.eval.report import build_report

    build_report(args.results, args.out, figures_dir=args.figures)
    print(f"[report] wrote {args.out}")
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pdl-openarm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scene", help="dump the composed scene and a preview render")
    p.add_argument("--config", default=None)
    p.add_argument("--dump", default="artifacts/scene/scene.xml")
    p.add_argument("--preview", default="artifacts/scene/preview.png")
    p.add_argument("--camera", default=None)
    p.set_defaults(func=cmd_scene)

    p = sub.add_parser("sim-check", help="validate force tracking")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="artifacts/sim/sim_check.json")
    p.add_argument("--force-points", type=float, nargs="+",
                   default=[4.0, 8.0, 16.0, 31.0, 45.0])
    p.set_defaults(func=cmd_sim_check)

    p = sub.add_parser("collect", help="collect the Tier-1 dataset")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="artifacts/data/tier1")
    p.add_argument("--camera", default=None)
    p.add_argument("--n-templates", type=int, default=None)
    p.add_argument("--render-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("train", help="train one variant")
    p.add_argument("--variant", required=True,
                   choices=["task_only", "pdl_full", "pdl_posthoc", "oracle", "force_inject"])
    p.add_argument("--data", default="artifacts/data/tier1")
    p.add_argument("--out", default="artifacts/runs")
    p.add_argument("--config", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--init-from", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--n-dimensions", type=int, default=None)
    p.add_argument("--n-frames", type=int, default=None)
    p.add_argument("--latent-dim", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--init-kind", default=None)
    p.add_argument("--loss-kind", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="probe + extrapolation for checkpoints")
    p.add_argument("--checkpoints", nargs="*", default=[])
    p.add_argument("--runs", default=None, help="directory with */checkpoint.pt")
    p.add_argument("--data", default="artifacts/data/tier1")
    p.add_argument("--out", default="artifacts/results")
    p.add_argument("--config", default=None)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("synthetic", help="identifiability check")
    p.add_argument("--out", default="artifacts/synthetic/recovery.json")
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--n-pairs", type=int, default=4000)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sweep", action="store_true")
    p.set_defaults(func=cmd_synthetic)

    p = sub.add_parser("report", help="build the results report")
    p.add_argument("--results", default="artifacts/results")
    p.add_argument("--out", default="docs/RESULTS.md")
    p.add_argument("--figures", default="artifacts/figures")
    p.set_defaults(func=cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
