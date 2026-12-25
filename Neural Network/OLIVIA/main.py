"""O.L.I.V.I.A. — command-line entry point.

Run the simulation headless, print yearly progress, save the full history to
JSON, and optionally open the tkinter GUI or the matplotlib replay.

Examples
--------
    python main.py                                  # default run, prints progress
    python main.py --years 200 --seed 42            # longer, reproducible run
    python main.py --set init_pop_military=10_000_000 --set combat_intensity=0.2
    python main.py --config my_world.json           # load overrides from JSON
    python main.py --dump-config example.json       # write the full default config
    python main.py --gui                            # open the interactive GUI
    python main.py --viz history.json               # replay a saved run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from config import (SimulationConfig, default_config, load_config_file,
                    parse_set_override)
from environment import Environment, StepResult
from agent import build_agent_pair


def build_config(args: argparse.Namespace) -> SimulationConfig:
    cfg = default_config()
    if args.config:
        cfg = cfg.update(load_config_file(args.config))
    for token in args.set or []:
        key, value = parse_set_override(token)
        cfg = cfg.update({key: value})
    if args.seed is not None:
        cfg.seed = args.seed
    if args.years is not None:
        cfg.max_years = args.years
    return cfg


def run_episode(cfg: SimulationConfig, quiet: bool = False):
    """Run one full episode; returns (history, config, summary)."""
    env = Environment(cfg)
    agent_a, agent_b = build_agent_pair(cfg)
    done = False

    while not done:
        state_a = env.state_index("A")
        state_b = env.state_index("B")
        action_a = agent_a.act(state_a)
        action_b = agent_b.act(state_b)
        result = env.step(action_a, action_b)

        next_a = env.state_index("A")
        next_b = env.state_index("B")
        agent_a.learn(state_a, action_a, result.reward_a, next_a)
        agent_b.learn(state_b, action_b, result.reward_b, next_b)
        agent_a.decay_epsilon()
        agent_b.decay_epsilon()
        result.info["epsilon"] = agent_a.epsilon
        done = result.done

        if not quiet:
            print_year(result)

    return env.history, cfg, summarize(env, agent_a, agent_b)


def print_year(r: StepResult) -> None:
    a, b = r.a, r.b
    if r.year % 10 == 0 or r.done:
        print(f"Year {r.year:>3}  Front {r.terrain} ({r.front})  "
              f"A home {r.home_terrain_a}  B home {r.home_terrain_b}  "
              f"Weather {r.weather}  eps={r.info['epsilon']:.4f}")
        print(f"  A  {a.snapshot()}  act={r.action_a}  reward={r.reward_a:.1f}  loss={r.loss_a:.0f}")
        print(f"  B  {b.snapshot()}  act={r.action_b}  reward={r.reward_b:.1f}  loss={r.loss_b:.0f}")
    else:
        print(f"Year {r.year:>3}  A act={r.action_a} troops={a.military:.0f} "
              f"res={a.resources:.0f} | B act={r.action_b} troops={b.military:.0f} "
              f"res={b.resources:.0f}")


def summarize(env: Environment, agent_a, agent_b) -> Dict[str, Any]:
    winner = env.history[-1].winner if env.history else None
    return {
        "years": env.year,
        "winner": winner,
        "A": env.a.snapshot(),
        "B": env.b.snapshot(),
        "q_table_size": (len(agent_a.q_table), len(agent_b.q_table)),
    }


def history_to_json(history: List[StepResult], cfg: SimulationConfig,
                    summary: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "config": cfg.to_dict(),
        "summary": summary,
        "history": [
            {
                "year": r.year,
                "terrain": r.terrain,
                "home_terrain_a": r.home_terrain_a,
                "home_terrain_b": r.home_terrain_b,
                "front": r.front,
                "front_position": r.front_position,
                "weather": r.weather,
                "action_a": r.action_a,
                "action_b": r.action_b,
                "reward_a": r.reward_a,
                "reward_b": r.reward_b,
                "loss_a": r.loss_a,
                "loss_b": r.loss_b,
                "A": r.a.snapshot(),
                "B": r.b.snapshot(),
                "winner": r.winner,
            }
            for r in history
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="O.L.I.V.I.A. strategic warfare reinforcement-learning simulation.")
    parser.add_argument("--config", metavar="FILE", help="load overrides from a JSON file")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override a parameter (repeatable), e.g. --set seed=42")
    parser.add_argument("--years", type=int, help="override max_years")
    parser.add_argument("--seed", type=int, help="override the random seed")
    parser.add_argument("--out", metavar="FILE", default="history.json",
                        help="write the full history to this JSON file")
    parser.add_argument("--dump-config", metavar="FILE",
                        help="write the default (or overridden) config to a JSON file and exit")
    parser.add_argument("--list-params", action="store_true",
                        help="print every tunable parameter and exit")
    parser.add_argument("--quiet", action="store_true", help="suppress per-year output")
    parser.add_argument("--gui", action="store_true", help="open the tkinter GUI")
    parser.add_argument("--viz", metavar="FILE", nargs="?",
                        const="history.json", help="open the matplotlib replay of a saved run")

    args = parser.parse_args(argv)

    if args.list_params:
        cfg = default_config()
        for name in cfg.param_names():
            print(f"{name:<26} = {getattr(cfg, name)!r}")
        return 0

    cfg = build_config(args)

    if args.dump_config:
        cfg.to_json(args.dump_config)
        print(f"Wrote config to {args.dump_config}")
        return 0

    if args.viz:
        try:
            from visualize import replay
        except ImportError as exc:
            print(f"matplotlib is required for --viz ({exc}). Run: pip install matplotlib",
                  file=sys.stderr)
            return 2
        replay(args.viz)
        return 0

    if args.gui:
        from gui import run_gui
        run_gui(cfg)
        return 0

    history, cfg, summary = run_episode(cfg, quiet=args.quiet)

    payload = history_to_json(history, cfg, summary)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\nHistory saved to {args.out}")

    print("\n" + "=" * 80)
    print(f"Simulation finished after {summary['years']} years. Winner: {summary['winner']}")
    print(f"A: {summary['A']}")
    print(f"B: {summary['B']}")
    print(f"Q-table sizes (A, B): {summary['q_table_size']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
