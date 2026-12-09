"""Command line interface for the ICL-LoRA control reference system."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .arm_sim import (
    HELDOUT_TASKS,
    ArmSimulator,
    collect_pair_demos,
    collect_trajectory_demos,
    get_task,
    sample_joint_configuration,
)
from .benchmark import BenchmarkConfig, run_all, run_edge_experiment
from .icl_pretrain import ICLTrainConfig, train_icl
from .linear_attention import linear_attention, one_step_gd_weights, ridge_predict
from .lora import LinearActionHead
from .sandbox import Sandbox, SandboxConfig, make_rank_problem
from .translation import ICLToLoRATranslator
from .utils import ensure_dir, json_dump, set_seed


def _cmd_version(_: argparse.Namespace) -> int:
    print(f"icl-lora-control {__version__}")
    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}  mps={torch.backends.mps.is_available()}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    set_seed(args.seed)
    torch.manual_seed(0)
    n, d, dv = 32, 6, 3
    x = torch.randn(n, d, dtype=torch.float64)
    y = torch.randn(n, dv, dtype=torch.float64)
    q = torch.randn(5, d, dtype=torch.float64)
    attention = linear_attention(q, x, y, normalize=False)
    gd = q @ one_step_gd_weights(x, y, lr=1.0)
    gd_err = float((attention - gd).abs().max())

    lam = 1e-5
    ridge_err = float(
        (
            ridge_predict(x, y, q, ridge=lam)
            - q
            @ torch.linalg.solve(
                x.T @ x + lam * torch.eye(d, dtype=torch.float64), x.T @ y
            )
        )
        .abs()
        .max()
    )

    problem = make_rank_problem(n_train=96, n_eval=256, d_in=32, d_out=8, true_rank=2, noise=0.0, seed=1)
    head = LinearActionHead(32, 8, weight=problem.w0)
    r1 = ICLToLoRATranslator(head, rank=1, ridge=1e-8, method="rrr").adapt(problem.h_train, problem.a_train)
    r2 = ICLToLoRATranslator(head, rank=2, ridge=1e-8, method="rrr").adapt(problem.h_train, problem.a_train)
    mse1 = float(((problem.a_eval - problem.h_eval @ (head.weight + r1.delta).T) ** 2).mean().detach())
    mse2 = float(((problem.a_eval - problem.h_eval @ (head.weight + r2.delta).T) ** 2).mean().detach())

    checks = [
        ("linear attention == one gradient step", gd_err < 1e-10, f"max err {gd_err:.2e}"),
        ("ridge readout == explicit solve", ridge_err < 1e-9, f"max err {ridge_err:.2e}"),
        ("rank-2 RRR recovers rank-2 task", mse2 < 1e-6, f"MSE {mse2:.2e}"),
        ("rank-1 is insufficient for rank-2 task", mse1 > 10 * max(mse2, 1e-12), f"MSE {mse1:.2e}"),
    ]
    print("ICL-LoRA verification")
    print("=" * 60)
    ok = True
    for name, passed, detail in checks:
        ok &= bool(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name:48s} {detail}")
    print("=" * 60)
    return 0 if ok else 1


def _cmd_pretrain(args: argparse.Namespace) -> int:
    cfg = ICLTrainConfig(
        steps=args.steps,
        seed=args.seed,
        device=args.device,
        d_model=args.d_model,
        n_layers=args.layers,
        verbose=True,
    )
    model, meta = train_icl(cfg, verbose=True)
    out = ensure_dir(args.out)
    torch.save(model.state_dict(), out / "icl_model.pt")
    json_dump(meta, out / "icl_metrics.json")
    print(f"saved {out / 'icl_model.pt'}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    set_seed(args.seed)
    task = get_task(args.task or "rot_cw_strong")
    config = SandboxConfig(
        seed=args.seed,
        device=args.device,
        artifacts_dir=args.artifacts,
        use_vision=args.vision,
        verbose=True,
    )
    sandbox = Sandbox(config)
    if args.vision:
        h, a = sandbox.demo_pairs(task, args.demos)
    else:
        h, a, _, _ = collect_pair_demos(
            task, args.demos, encoder=None, seed=args.seed + 10, use_vision=False
        )
    result = sandbox.translator.adapt(h, a, method=args.method, rank=args.rank)
    print("\n" + ICLToLoRATranslator.explain(result))

    h_eval, a_eval = sandbox.eval_pairs(task)
    with torch.no_grad():
        pred = sandbox.translator.predict(h_eval, result)
        mse = float(torch.mean((pred - a_eval) ** 2))
        zero_mse = float(torch.mean((sandbox.head(h_eval) - a_eval) ** 2))
    print(f"\nheld-out action MSE: zero-shot {zero_mse:.5f} -> adapted {mse:.5f}")
    print(f"instruction: {task.instruction!r}")

    sim = ArmSimulator()
    target = torch.tensor([1.2, 0.6])
    policy = sandbox.policy_from_result(result)
    if args.vision:
        metrics = sim.evaluate(
            target,
            policy,
            encoder=sandbox.encoder,
            use_vision=True,
            n_episodes=12,
            seed=args.seed + 3,
        )
        print(
            f"closed-loop (pixels): success {metrics['success_rate']:.2f}, "
            f"min distance {metrics['mean_min_distance']:.3f}"
        )
    else:
        rng = np.random.default_rng(args.seed + 3)
        q0 = torch.stack([sample_joint_configuration(rng) for _ in range(8)])
        metrics = sim.track_batch(
            q0,
            target.unsqueeze(0).expand(8, 2),
            policy,
            task,
            horizon=sim.horizon,
            ade_success=0.10,
        )
        print(
            f"closed-loop: success {metrics['success_rate']:.2f}, "
            f"reach {metrics['reach_rate']:.2f}, ADE {metrics['mean_ade']:.3f}"
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = BenchmarkConfig(
        out_dir=args.out,
        artifacts_dir=args.artifacts,
        seed=args.seed,
        device=args.device,
        quick=args.quick,
        run_vision=not args.no_vision,
        verbose=True,
    )
    run_all(cfg)
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    cfg = BenchmarkConfig(seed=args.seed, device=args.device, verbose=True)
    rows = run_edge_experiment(cfg)["rows"]
    out = ensure_dir(args.out)
    json_dump(rows, out / "edge_profile.json")
    print(f"saved {out / 'edge_profile.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icl-lora",
        description="Translate in-context linear regression into a LoRA control primitive.",
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"])
    common.add_argument("--out", default="results")
    common.add_argument("--artifacts", default="artifacts")

    p = sub.add_parser("verify", parents=[common], help="run the mathematical identity checks")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("pretrain", parents=[common], help="train the small ICL backbone")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--layers", type=int, default=6)
    p.set_defaults(func=_cmd_pretrain)

    p = sub.add_parser("demo", parents=[common], help="adapt one instruction and inspect it")
    p.add_argument("--task", default="rot_cw_strong", help="task key or instruction")
    p.add_argument("--demos", type=int, default=24)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument("--method", default="rrr", choices=["rrr", "spectral", "full", "none", "one_step", "preconditioned"])
    p.add_argument("--vision", action="store_true", help="use the frozen CNN encoder")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("benchmark", parents=[common], help="run all experiments")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-vision", action="store_true", help="skip the CNN in the loop experiment")
    p.set_defaults(func=_cmd_benchmark)

    p = sub.add_parser("profile", parents=[common], help="edge latency/memory scaling only")
    p.set_defaults(func=_cmd_profile)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        return _cmd_version(args)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
