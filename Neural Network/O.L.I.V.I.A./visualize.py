"""O.L.I.V.I.A. — matplotlib replay of a saved run.

Reads the JSON produced by ``main.py`` and renders a multi-panel dashboard of
the whole war (army, resources, technology, morale, pressure, rewards, and the
action choices over time).  Saves a PNG next to the input file and, when run
interactively, opens the figure.

Requires matplotlib:  ``pip install matplotlib``
"""

from __future__ import annotations

import json
from pathlib import Path


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _series(history, country: str, field: str) -> list[float]:
    return [h[country][field] for h in history]


def render(path: str | Path, show: bool = True) -> Path:
    import matplotlib
    matplotlib.use("Agg" if not show else matplotlib.get_backend())
    import matplotlib.pyplot as plt

    data = _load(path)
    history = data["history"]
    summary = data.get("summary", {})
    years = [h["year"] for h in history]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    fig.suptitle("O.L.I.V.I.A. — War Replay", fontsize=14, fontweight="bold")

    panels = [
        ("Army", "military"),
        ("Resources", "resources"),
        ("Technology", "tech"),
        ("Morale", "morale"),
        ("Pressure", "pressure"),
        ("Reward", "reward"),
    ]
    for ax, (title, field) in zip(axes.flat, panels):
        if field == "reward":
            ax.plot(years, [h["reward_a"] for h in history], color="#ff6b6b", label="A")
            ax.plot(years, [h["reward_b"] for h in history], color="#4dabf7", label="B")
        else:
            ax.plot(years, _series(history, "A", field), color="#ff6b6b", label="A")
            ax.plot(years, _series(history, "B", field), color="#4dabf7", label="B")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    # action choices
    axes[2, 1].clear()
    act_a = [h["action_a"] for h in history]
    act_b = [h["action_b"] for h in history]
    axes[2, 1].plot(years, act_a, color="#ff6b6b", label="A", drawstyle="steps-post", alpha=0.8)
    axes[2, 1].plot(years, act_b, color="#4dabf7", label="B", drawstyle="steps-post", alpha=0.8)
    axes[2, 1].set_title("Actions (0-9)")
    axes[2, 1].set_yticks(range(10))
    axes[2, 1].grid(alpha=0.3)
    axes[2, 1].legend(loc="best", fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    winner = summary.get("winner")
    winner_text = {"A": "A wins", "B": "B wins", "draw": "Draw"}.get(winner, str(winner))
    fig.text(0.99, 0.01, f"years={summary.get('years')}  winner={winner_text}",
             ha="right", fontsize=9, color="#555")

    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=140)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out


def replay(path: str | Path) -> None:
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        raise SystemExit(
            "matplotlib is required to replay a saved run. Install it with:\n"
            "    pip install matplotlib"
        )
    try:
        out = render(path, show=True)
        print(f"Replay figure saved to {out}")
    except Exception as exc:  # headless environments may fail on show()
        out = render(path, show=False)
        print(f"Could not open a window ({exc}); saved figure to {out}")


if __name__ == "__main__":
    import sys
    replay(sys.argv[1] if len(sys.argv) > 1 else "history.json")
