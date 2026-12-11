"""Command line interface for ICL-LoRA Control.

The CLI is a thin dispatcher: each subsystem registers its own subcommands so
the heavy dependencies (Torch, MuJoCo, ROS 2) are only imported when the
corresponding command actually runs.

    icl-lora verify ...        analytic identity checks (planar reference system)
    icl-lora demo ...          planar adaptation demo
    icl-lora benchmark ...     planar benchmark suite
    icl-lora sim ...           OpenArm model, simulation, and adaptation
    icl-lora deploy ...        safety-gated runtime, doctor, calibration
    icl-lora vla ...           phase-2 VLA LoRA-initialisation study
"""

from __future__ import annotations

import argparse
import importlib
import sys

from . import __version__


def _register_optional(subparsers: argparse._SubParsersAction) -> list[str]:
    """Register subcommands from optional subpackages that exist in this build."""
    registered = []
    for module_name in (
        "icl_lora.openarm.cli_sim",
        "icl_lora.deploy.cli_deploy",
        "icl_lora.vla.cli_vla",
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        register = getattr(module, "register", None)
        if register is None:
            continue
        register(subparsers)
        registered.append(module_name.split(".")[-2])
    return registered


# ---------------------------------------------------------------------------
# Legacy (planar reference system) commands
# ---------------------------------------------------------------------------


def _cmd_version(_: argparse.Namespace) -> int:
    import numpy

    print(f"icl-lora-control {__version__}")
    print(f"numpy {numpy.__version__}  python {sys.version.split()[0]}")
    try:
        import torch

        print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}  mps={torch.backends.mps.is_available()}")
    except Exception:
        print("torch not installed (install the 'train' extra)")
    try:
        import mujoco

        print(f"mujoco {mujoco.__version__}")
    except Exception:
        print("mujoco not installed (install the 'sim' extra)")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .cli_legacy import cmd_verify

    return cmd_verify(args)


def _cmd_pretrain(args: argparse.Namespace) -> int:
    from .cli_legacy import cmd_pretrain

    return cmd_pretrain(args)


def _cmd_demo(args: argparse.Namespace) -> int:
    from .cli_legacy import cmd_demo

    return cmd_demo(args)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .cli_legacy import cmd_benchmark

    return cmd_benchmark(args)


def _cmd_profile(args: argparse.Namespace) -> int:
    from .cli_legacy import cmd_profile

    return cmd_profile(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icl-lora",
        description="Analytic ICL->LoRA adaptation and a deployable 7-DOF OpenArm controller.",
    )
    parser.add_argument("--version", action="store_true", dest="show_version", help="print version and exit")
    parser.add_argument("--verbose", action="store_true", help="more logging")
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
    p = sub.add_parser("demo", parents=[common], help="adapt one planar instruction")
    p.add_argument("--task", default="rot_cw_strong")
    p.add_argument("--demos", type=int, default=24)
    p.add_argument("--rank", type=int, default=2)
    p.add_argument(
        "--method",
        default="rrr",
        choices=["rrr", "spectral", "full", "none", "one_step", "preconditioned"],
    )
    p.add_argument("--vision", action="store_true")
    p.set_defaults(func=_cmd_demo)
    p = sub.add_parser("benchmark", parents=[common], help="run the planar experiment suite")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-vision", action="store_true")
    p.set_defaults(func=_cmd_benchmark)
    p = sub.add_parser("profile", parents=[common], help="planar edge latency/memory scaling")
    p.set_defaults(func=_cmd_profile)

    _register_optional(sub)
    return parser


def _resolve_handler(args: argparse.Namespace):
    """Return the subcommand handler for a parsed namespace.

    Most subsystems register ``func``; the VLA tree registers ``vla_func``
    because its leaf commands are dispatched through one entry point.  Keeping
    both conventions here means a subsystem can evolve without editing the
    top-level parser.
    """
    if hasattr(args, "func"):
        return args.func
    if hasattr(args, "vla_func"):
        return args.vla_func
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "show_version", False):
        return _cmd_version(args)
    handler = _resolve_handler(args)
    if handler is None:
        # A command group without a leaf command: show the most specific help
        # that argparse knows about.
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
