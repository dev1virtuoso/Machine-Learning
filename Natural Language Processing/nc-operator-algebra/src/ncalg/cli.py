"""Command line interface for NCALG.

Examples::

    ncalg info
    ncalg tour
    ncalg train --config configs/perm_s3_nc.yaml
    ncalg sweep --config configs/sweep_perm_s3.yaml --out results/perm_s3
    ncalg eval --run results/perm_s3/nc__n128__s0
    ncalg bench
    ncalg qwen-smoke
    ncalg qwen-demo --prompt "dog bites man"
    ncalg serve --checkpoint results/perm_s3/nc__n128__s0 --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from ncalg.algebras.registry import build_algebra
from ncalg.version import __version__

DEFAULT_ALGEBRAS = ["matrix:2", "matrix:3", "s3", "quaternion", "weyl:q=2,p=1", "weyl:q=3,p=1"]


def cmd_info(args: argparse.Namespace) -> int:
    print(f"ncalg {__version__}  |  torch {torch.__version__}")
    print()
    print(f"{'algebra':24s} {'dim':>4s} {'commutative':>12s}  description")
    for spec in args.algebras or DEFAULT_ALGEBRAS:
        alg = build_algebra(spec)
        d = alg.describe()
        extra = d.get("wedderburn") or d.get("unit_group") or d.get("phase") or ""
        print(f"{alg.name:24s} {alg.dim:4d} {str(d['commutative']):>12s}  {extra}")
    return 0


def cmd_tour(args: argparse.Namespace) -> int:
    """Print the algebraic facts the system is built on, with numeric verification."""
    from ncalg.algebras import GroupAlgebraS3, QuaternionAlgebra, WeylAlgebra

    s3 = GroupAlgebraS3()
    a = torch.randn(4, 6, generator=torch.Generator().manual_seed(0))
    b = torch.randn(4, 6, generator=torch.Generator().manual_seed(1))
    conv_err = (s3.fourier(s3.mul(a, b)) - _block_product(s3, s3.fourier(a), s3.fourier(b))).abs().max()
    print("R[S3]: Wedderburn decomposition R x R x M_2(R)")
    print(f"  dim = 1 + 1 + 2^2 = {1 + 1 + 2**2}")
    print(f"  ||F(a*b) - F(a).F(b)||_max = {float(conv_err):.2e}   (non-commutative convolution theorem)")
    print(f"  ||F^-1(F(a)) - a||_max     = {float((s3.inverse_fourier(s3.fourier(a)) - a).abs().max()):.2e}")
    u, v = s3.generators()[3], s3.generators()[2]
    print(f"  ||uv - vu||_HS = {float(s3.norm(s3.commutator(u, v))):.3f}  (order matters)")
    print()

    w = WeylAlgebra(q=3, p=1)
    U, V = w.weyl_generators()
    comm = float(w.norm(w.commutator(U, V)))
    print("Weyl algebra W_3:  U V = omega V U,  omega = exp(2 pi i / 3)")
    print(f"  dim = 2*q^2 = {w.dim}")
    print(f"  |omega - 1| = {abs(w.phase() - 1):.6f}")
    print(f"  ||UV - VU||_HS = {comm:.6f}  (expected sqrt(q)*|omega-1| = {3 ** 0.5 * abs(w.phase() - 1):.6f})")
    print()

    h = QuaternionAlgebra()
    i = torch.tensor([0.0, 1.0, 0.0, 0.0])
    j = torch.tensor([0.0, 0.0, 1.0, 0.0])
    print("Quaternions H:  i j = k,  j i = -k")
    print(f"  i*j = {h.mul(i, j).tolist()}")
    print(f"  j*i = {h.mul(j, i).tolist()}")
    print(f"  |ij| - |i||j| = {float(h.norm(h.mul(i, j)) - h.norm(i) * h.norm(j)):.2e}  (norm multiplicative)")
    print()
    print("Interpretation: words are algebra elements; a phrase is their ordered product.")
    print("Reversing the phrase reverses the product, which changes the operator unless the")
    print("algebra is commutative.  Commutative baselines are exactly the q=1 / sum ablations.")
    return 0


def _block_product(alg, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
    mat = fa[..., 2:].reshape(*fa.shape[:-1], 2, 2) @ fb[..., 2:].reshape(*fb.shape[:-1], 2, 2)
    return torch.cat(
        [
            (fa[..., 0] * fb[..., 0]).unsqueeze(-1),
            (fa[..., 1] * fb[..., 1]).unsqueeze(-1),
            mat.reshape(*mat.shape[:-2], 4),
        ],
        dim=-1,
    )


def cmd_train(args: argparse.Namespace) -> int:
    from ncalg.config import load_experiment_config
    from ncalg.train import train_and_evaluate

    exp = load_experiment_config(args.config)
    out = Path(args.out) if args.out else Path("runs") / Path(args.config).stem
    if args.quick:
        exp.setdefault("train", {})["epochs"] = 10
        exp["task"]["n_train_per_class"] = 16
        exp["task"]["n_iid"] = 300
        exp["task"]["n_ood"] = 300
    metrics = train_and_evaluate(exp, out, verbose=True)
    print(json.dumps({k: v for k, v in metrics.items() if k != "commutative_ceiling"}, indent=2))
    print(f"\nsaved run to {out}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from ncalg.data.order import OrderTaskConfig, build_order_task
    from ncalg.train import evaluate, load_checkpoint

    run = Path(args.run)
    model, payload, vocab = load_checkpoint(run, device=args.device)
    task_cfg = payload["experiment"]["task"]
    task = build_order_task(OrderTaskConfig.from_dict(task_cfg))
    for split_name in ("val", "iid", "ood"):
        split = task[split_name]
        res = evaluate(model, split, device=args.device)
        print(f"{split_name:>4s}: loss {res['loss']:.4f} accuracy {res['accuracy'] * 100:.2f}% (n={res['n']})")
        print(f"      per-class {res['per_class_accuracy']}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from ncalg.config import load_yaml
    from ncalg.sweep import run_sweep

    spec = load_yaml(args.config)
    if args.quick:
        spec["train_sizes_per_class"] = spec["train_sizes_per_class"][:2]
        spec["seeds"] = spec["seeds"][:1]
        spec.setdefault("train", {})["epochs"] = 12
        spec["task"]["n_iid"] = 500
        spec["task"]["n_ood"] = 500
    out = Path(args.out) if args.out else Path("results") / spec.get("suite", "sweep")
    summary = run_sweep(spec, out, verbose=args.verbose)
    print(f"\nwrote {out / 'summary.json'} and {out / 'summary.md'}")
    print(f"{len(summary['rows'])} aggregate rows")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Parameter counts and CPU step time for each algebra / model family."""
    from ncalg.nn.models import ModelConfig, build_model, count_parameters

    torch.set_num_threads(4)
    batch, length, vocab = 32, 16, 9
    ids = torch.randint(1, vocab, (batch, length))
    mask = torch.ones_like(ids)
    print(f"benchmark: batch={batch}, length={length}, vocab={vocab}, threads={torch.get_num_threads()}")
    print()
    print(f"{'model':22s} {'algebra':20s} {'params':>10s} {'ms/step':>9s}")
    cases = [
        ("bag", "matrix:2", dict(kind="bag", hidden=64)),
        ("transformer", "matrix:2", dict(kind="transformer", hidden=64, layers=2, heads=4)),
        ("gru", "matrix:2", dict(kind="gru", hidden=64)),
        ("operator", "matrix:2", dict(kind="operator", compose="sum", algebra="matrix:2")),
        ("operator", "matrix:2", dict(kind="operator", compose="ordered", algebra="matrix:2")),
        ("operator", "matrix:3", dict(kind="operator", compose="ordered", algebra="matrix:3")),
        ("operator", "quaternion", dict(kind="operator", compose="ordered", algebra="quaternion")),
        ("operator", "s3", dict(kind="operator", compose="ordered", algebra="s3", fixed_generators=True)),
        ("operator", "weyl:q=3", dict(kind="operator", compose="ordered", algebra="weyl:q=3,p=1", fixed_generators=True)),
    ]
    for kind, alg, overrides in cases:
        cfg = ModelConfig(kind=kind, num_classes=6, **overrides)
        model = build_model(cfg, vocab, token_generators=torch.eye(build_algebra(alg).dim)[:vocab])
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # warmup
        for _ in range(2):
            opt.zero_grad()
            loss = model(ids, mask).sum()
            loss.backward()
            opt.step()
        reps = 5
        start = time.perf_counter()
        for _ in range(reps):
            opt.zero_grad()
            loss = model(ids, mask).sum()
            loss.backward()
            opt.step()
        elapsed = (time.perf_counter() - start) / reps * 1000
        print(f"{kind:22s} {alg:20s} {count_parameters(model):10,d} {elapsed:9.2f}")
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    from ncalg.reproduce import reproduce

    reproduce(out_dir=args.out, quick=args.quick, include_text=args.include_text)
    return 0


def cmd_qwen_smoke(args: argparse.Namespace) -> int:
    from ncalg.qwen_experiments import qwen_smoke

    qwen_smoke(algebra=args.algebra)
    return 0


def cmd_qwen_train(args: argparse.Namespace) -> int:
    if args.cached:
        from ncalg.qwen_experiments import train_qwen_cached

        train_qwen_cached(
            model_name=args.model,
            algebra=args.algebra,
            max_train=args.max_train,
            max_val=args.max_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            out_dir=args.out,
            max_length=args.max_length,
            projection_init_std=args.projection_init_std,
            readout=args.readout,
        )
    else:
        from ncalg.qwen_experiments import train_qwen_sst2

        train_qwen_sst2(
            model_name=args.model,
            algebra=args.algebra,
            max_train=args.max_train,
            max_val=args.max_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            out_dir=args.out,
            max_length=args.max_length,
        )
    return 0


def cmd_qwen_demo(args: argparse.Namespace) -> int:
    from ncalg.qwen_experiments import qwen_demo

    qwen_demo(model_name=args.model, algebra=args.algebra, prompt=args.prompt)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from ncalg.serve import create_app

    app = create_app(args.checkpoint, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ncalg", description="Non-commutative operator algebras for language")
    p.add_argument("--version", action="version", version=f"ncalg {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="list available algebras")
    info.add_argument("algebras", nargs="*")
    info.set_defaults(func=cmd_info)

    tour = sub.add_parser("tour", help="verify the core algebraic facts")
    tour.set_defaults(func=cmd_tour)

    train = sub.add_parser("train", help="train one experiment from a YAML config")
    train.add_argument("--config", required=True)
    train.add_argument("--out", default=None)
    train.add_argument("--quick", action="store_true")
    train.set_defaults(func=cmd_train)

    ev = sub.add_parser("eval", help="evaluate a saved run")
    ev.add_argument("--run", required=True)
    ev.add_argument("--device", default="cpu")
    ev.set_defaults(func=cmd_eval)

    sweep = sub.add_parser("sweep", help="run a sweep from a YAML config")
    sweep.add_argument("--config", required=True)
    sweep.add_argument("--out", default=None)
    sweep.add_argument("--quick", action="store_true")
    sweep.add_argument("--verbose", action="store_true")
    sweep.set_defaults(func=cmd_sweep)

    bench = sub.add_parser("bench", help="parameter counts and step timings")
    bench.set_defaults(func=cmd_bench)

    rep = sub.add_parser("reproduce", help="reproduce all headline experiments")
    rep.add_argument("--out", default="results")
    rep.add_argument("--quick", action="store_true")
    rep.add_argument("--include-text", action="store_true", help="also run the Qwen/real-text demo")
    rep.set_defaults(func=cmd_reproduce)

    qs = sub.add_parser("qwen-smoke", help="offline Qwen integration smoke test (tiny random model)")
    qs.add_argument("--algebra", default="matrix:3")
    qs.set_defaults(func=cmd_qwen_smoke)

    qt = sub.add_parser("qwen-train", help="train a Qwen operator classifier on SST-2")
    qt.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    qt.add_argument("--algebra", default="matrix:3")
    qt.add_argument("--max-train", type=int, default=2000)
    qt.add_argument("--max-val", type=int, default=500)
    qt.add_argument("--epochs", type=int, default=3)
    qt.add_argument("--batch-size", type=int, default=8)
    qt.add_argument("--lr", type=float, default=1e-3)
    qt.add_argument("--max-length", type=int, default=64)
    qt.add_argument("--cached", action="store_true", help="cache frozen Qwen features, then train the head")
    qt.add_argument("--projection-init-std", type=float, default=0.02)
    qt.add_argument("--readout", default="state", choices=["state", "flat", "state_flat"])
    qt.add_argument("--out", default="results/qwen_sst2")
    qt.set_defaults(func=cmd_qwen_train)

    qd = sub.add_parser("qwen-demo", help="show non-commutativity with a real Qwen tokenizer/model")
    qd.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    qd.add_argument("--algebra", default="matrix:3")
    qd.add_argument("--prompt", default="dog bites man")
    qd.set_defaults(func=cmd_qwen_demo)

    serve = sub.add_parser("serve", help="serve a trained model over HTTP")
    serve.add_argument("--checkpoint", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="cpu")
    serve.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
