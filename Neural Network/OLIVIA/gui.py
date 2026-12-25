"""O.L.I.V.I.A. — interactive tkinter GUI.

A desktop interface for the simulation:

  * left  : a tabbed panel exposing *every* tunable parameter
  * center: live line charts (army, resources, technology, morale, pressure, reward)
  * bottom: start / pause / single-step / reset controls and a speed slider

The simulation runs in a background thread and posts results through a queue,
so the interface stays responsive.  Only ``tkinter`` and ``numpy`` are required.

Launch with ``python main.py --gui`` or ``python gui.py``.
"""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List

from config import SimulationConfig, default_config
from environment import Environment, StepResult
from agent import build_agent_pair, QLearningAgent
from utils import ACTION_SHORT, TERRAINS, WEATHERS


# ---------------------------------------------------------------------------
# Simulation controller (shared by the worker thread and the GUI)
# ---------------------------------------------------------------------------
class Simulator:
    def __init__(self, cfg: SimulationConfig):
        self.reset(cfg)

    def reset(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        self.env = Environment(cfg)
        self.agent_a, self.agent_b = build_agent_pair(cfg)
        self.done = False
        self.result: StepResult | None = None

    def step_once(self) -> StepResult:
        if self.done:
            return self.result
        env = self.env
        state_a = env.state_index("A")
        state_b = env.state_index("B")
        action_a = self.agent_a.act(state_a)
        action_b = self.agent_b.act(state_b)
        result = env.step(action_a, action_b)
        self.agent_a.learn(state_a, action_a, result.reward_a, env.state_index("A"))
        self.agent_b.learn(state_b, action_b, result.reward_b, env.state_index("B"))
        self.agent_a.decay_epsilon()
        self.agent_b.decay_epsilon()
        result.info["epsilon"] = self.agent_a.epsilon
        self.done = result.done
        self.result = result
        return result


class Worker(threading.Thread):
    """Runs the sim in a loop and pushes each StepResult onto a queue."""

    def __init__(self, sim: Simulator, out: "queue.Queue[StepResult]"):
        super().__init__(daemon=True)
        self.sim = sim
        self.out = out
        self.paused = False
        self._stop = threading.Event()
        self.delay = 0.02  # seconds between steps

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            if self.paused:
                time.sleep(0.03)
                continue
            result = self.sim.step_once()
            self.out.put(result)
            if self.sim.done:
                break
            time.sleep(self.delay)


# ---------------------------------------------------------------------------
# Line chart drawn on a canvas (no matplotlib needed)
# ---------------------------------------------------------------------------
class LineChart(tk.Canvas):
    def __init__(self, master, title: str, series: List[tuple], height: int = 150):
        super().__init__(master, height=height, bg="#151522",
                         highlightthickness=1, highlightbackground="#2c2c44")
        self.title = title
        self.series_names = [name for name, _ in series]
        self.colors = {name: color for name, color in series}
        self.data: Dict[str, List[float]] = {name: [] for name in self.series_names}
        self.max_points = 800
        self.bind("<Configure>", lambda e: self.redraw())

    def clear(self) -> None:
        for k in self.data:
            self.data[k] = []
        self.redraw()

    def add(self, name: str, value: float) -> None:
        if name in self.data:
            self.data[name].append(float(value))
            if len(self.data[name]) > self.max_points:
                self.data[name] = self.data[name][-self.max_points:]
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 40 or h < 30:
            return
        left, right, top, bottom = 52, 8, 18, 16
        plot_w = w - left - right
        plot_h = h - top - bottom

        # collect all values for scaling
        all_vals: List[float] = []
        max_len = 0
        for name in self.series_names:
            all_vals.extend(self.data[name])
            max_len = max(max_len, len(self.data[name]))
        if all_vals:
            ymin, ymax = min(all_vals), max(all_vals)
        else:
            ymin, ymax = 0.0, 1.0
        if ymax - ymin < 1e-9:
            ymax = ymin + 1.0
        pad = (ymax - ymin) * 0.08
        ymin, ymax = ymin - pad, ymax + pad

        def x_of(i: int) -> float:
            if max_len <= 1:
                return left + plot_w / 2
            return left + plot_w * i / (max_len - 1)

        def y_of(v: float) -> float:
            return top + plot_h * (1.0 - (v - ymin) / (ymax - ymin))

        # title
        self.create_text(left + plot_w / 2, 6, text=self.title, fill="#e6e6f0",
                         font=("Menlo", 10, "bold"))
        # gridlines + y labels (5 ticks)
        for k in range(5):
            frac = k / 4
            gy = top + plot_h * frac
            val = ymax - frac * (ymax - ymin)
            self.create_line(left, gy, left + plot_w, gy, fill="#23233a")
            self.create_text(left - 6, gy, text=self._fmt(val), anchor="e",
                             fill="#9a9ab8", font=("Menlo", 8))
        # x-axis
        self.create_line(left, top + plot_h, left + plot_w, top + plot_h, fill="#3a3a5a")

        # series polylines
        for name in self.series_names:
            pts = self.data[name]
            if len(pts) < 2:
                if len(pts) == 1:
                    x = x_of(0)
                    y = y_of(pts[0])
                    self.create_oval(x - 2, y - 2, x + 2, y + 2, fill=self.colors[name],
                                     outline="")
                continue
            coords: List[float] = []
            for i, v in enumerate(pts):
                coords += [x_of(i), y_of(v)]
            self.create_line(*coords, fill=self.colors[name], width=1.5)
        # legend
        lx = left + 6
        for name in self.series_names:
            self.create_line(lx, top + 6, lx + 12, top + 6, fill=self.colors[name], width=2)
            self.create_text(lx + 16, top + 6, text=name, anchor="w",
                             fill="#c8c8de", font=("Menlo", 8))
            lx += 16 + 6 * len(name) + 16

    @staticmethod
    def _fmt(v: float) -> str:
        av = abs(v)
        if av >= 1e6:
            return f"{v / 1e6:.1f}M"
        if av >= 1e3:
            return f"{v / 1e3:.1f}k"
        if av >= 100 or av == 0:
            return f"{v:.0f}"
        return f"{v:.2f}"


# ---------------------------------------------------------------------------
# Parameter panel
# ---------------------------------------------------------------------------
CATEGORIES: List[tuple] = [
    ("Initial", ["init_pop_military", "init_pop_economic", "init_pop_tech",
                 "init_children", "init_resources", "init_tech", "init_morale",
                 "init_pressure", "init_fortification"]),
    ("Learning", ["alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay",
                  "q_cache_capacity"]),
    ("Economy", ["production_per_econ", "upkeep_per_troop", "upkeep_per_fort",
                 "tech_upkeep", "corruption", "trade_gain", "trade_risk"]),
    ("Population", ["birth_rate", "death_rate", "carrying_capacity",
                    "conversion_fraction", "child_maturation"]),
    ("Technology", ["research_cost", "research_per_tech", "tech_attack_mult",
                    "tech_defense_mult", "tech_economy_mult"]),
    ("Combat", ["combat_intensity", "fortification_defense", "fortification_decay",
                "casualty_variance", "fort_gain", "defeat_military_threshold"]),
    ("Geography", ["terrain_a", "terrain_b", "border_terrain",
                   "initial_front_position", "front_advance_rate", "front_deadband"]),
    ("Morale / Pressure", ["pressure_max", "rebellion_threshold", "rebellion_prob",
                           "rebellion_troop_loss", "rebellion_resource_loss",
                           "conscript_pressure", "propaganda_cost"]),
    ("Weather & Other", ["initial_weather", "seed", "max_years"]),
]


class ParamPanel(ttk.Frame):
    def __init__(self, master, cfg: SimulationConfig):
        super().__init__(master, padding=6)
        self.rows: Dict[str, dict] = {}
        self._build(cfg)

    def _build(self, cfg: SimulationConfig) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)
        known = {name for _, names in CATEGORIES for name in names}
        for cat_title, names in CATEGORIES:
            frame = ttk.Frame(notebook, padding=6)
            notebook.add(frame, text=cat_title)
            for i, name in enumerate(names):
                self._make_row(frame, i, name, getattr(cfg, name))
        # any field not explicitly categorised
        extra = [n for n in cfg.param_names() if n not in known]
        if extra:
            frame = ttk.Frame(notebook, padding=6)
            notebook.add(frame, text="Other")
            for i, name in enumerate(extra):
                self._make_row(frame, i, name, getattr(cfg, name))

    def _make_row(self, parent, row: int, name: str, value: Any) -> None:
        ttk.Label(parent, text=name, anchor="w").grid(row=row, column=0, sticky="w", pady=2)
        choices = None
        if name in ("terrain_a", "terrain_b"):
            choices = ["Random"] + TERRAINS
        elif name == "border_terrain":
            choices = TERRAINS
        elif name == "initial_weather":
            choices = WEATHERS
        if isinstance(value, bool):
            var = tk.BooleanVar(value=value)
            widget = ttk.Checkbutton(parent, variable=var)
            widget.grid(row=row, column=1, sticky="w", padx=6)
            self.rows[name] = {"var": var, "kind": "bool", "widget": widget}
        elif choices is not None:
            var = tk.StringVar(value=str(value))
            widget = ttk.Combobox(parent, textvariable=var, values=choices,
                                  state="readonly", width=14)
            widget.grid(row=row, column=1, sticky="ew", padx=6)
            self.rows[name] = {"var": var, "kind": "str", "widget": widget}
        else:
            var = tk.StringVar(value="" if value is None else str(value))
            widget = ttk.Entry(parent, textvariable=var, width=16)
            widget.grid(row=row, column=1, sticky="ew", padx=6)
            kind = "str"
            if isinstance(value, int):
                kind = "int"
            elif isinstance(value, float):
                kind = "float"
            self.rows[name] = {"var": var, "kind": kind, "widget": widget}

    def read_overrides(self) -> Dict[str, Any]:
        overrides: Dict[str, Any] = {}
        for name, row in self.rows.items():
            kind = row["kind"]
            raw = row["var"].get()
            if kind == "bool":
                overrides[name] = bool(row["var"].get())
                continue
            text = str(raw).strip()
            if kind == "str":
                overrides[name] = text
            elif text == "":
                overrides[name] = None
            else:
                try:
                    overrides[name] = int(text) if kind == "int" else float(text)
                except ValueError:
                    pass  # keep current config value
        return overrides


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
COLORS = {"A": "#ff6b6b", "B": "#4dabf7"}


class App:
    def __init__(self, root: tk.Tk, cfg: SimulationConfig):
        self.root = root
        self.base_cfg = cfg
        self.result_queue: "queue.Queue[StepResult]" = queue.Queue()
        self.worker: Worker | None = None
        self.sim = Simulator(cfg)

        root.title("O.L.I.V.I.A. — Strategic Warfare Simulation")
        root.configure(bg="#12121c")

        self._build_layout()
        self._build_charts()
        self._build_status()
        self._build_controls()

        self.root.after(50, self._poll)

    # ---------------------------------------------------------------- layout
    def _build_layout(self) -> None:
        self.main = ttk.PanedWindow(self.root, orient="horizontal")
        self.main.pack(fill="both", expand=True)

        # left: parameter panel
        self.param_panel = ParamPanel(self.main, self.base_cfg)
        self.main.add(self.param_panel, weight=0)

        # right: charts + status + controls
        right = ttk.Frame(self.main)
        self.main.add(right, weight=1)

        self.chart_frame = ttk.Frame(right)
        self.chart_frame.pack(fill="both", expand=True, padx=6, pady=6)

        self.status_frame = tk.Frame(right, bg="#12121c")
        self.status_frame.pack(fill="x", padx=6, pady=(0, 4))

        self.control_frame = ttk.Frame(right)
        self.control_frame.pack(fill="x", padx=6, pady=(0, 6))

    def _build_charts(self) -> None:
        specs = [
            ("Army (A/B)", [("A", COLORS["A"]), ("B", COLORS["B"])]),
            ("Resources", [("A", COLORS["A"]), ("B", COLORS["B"])]),
            ("Technology", [("A", COLORS["A"]), ("B", COLORS["B"])]),
            ("Morale", [("A", COLORS["A"]), ("B", COLORS["B"])]),
            ("Pressure", [("A", COLORS["A"]), ("B", COLORS["B"])]),
            ("Reward", [("A", COLORS["A"]), ("B", COLORS["B"])]),
        ]
        self.charts: Dict[str, LineChart] = {}
        for i, (title, series) in enumerate(specs):
            chart = LineChart(self.chart_frame, title, series, height=150)
            chart.grid(row=i // 2, column=i % 2, sticky="nsew", padx=3, pady=3)
            key = title.split(" ")[0]
            self.charts[key] = chart
        for i in range(3):
            self.chart_frame.rowconfigure(i, weight=1)
        for i in range(2):
            self.chart_frame.columnconfigure(i, weight=1)

    def _build_status(self) -> None:
        self.status_vars: Dict[str, tk.StringVar] = {}
        rows = [
            [("year", "Year"), ("weather", "Weather"), ("eps", "eps"), ("winner", "Result")],
            [("front", "Front"), ("home_a", "A Home"), ("home_b", "B Home"),
             ("act_a", "A Action"), ("act_b", "B Action")],
        ]
        for r, items in enumerate(rows):
            for c, (key, text) in enumerate(items):
                var = tk.StringVar(value="—")
                self.status_vars[key] = var
                tk.Label(self.status_frame, text=text + ":", bg="#12121c",
                         fg="#9a9ab8", font=("Menlo", 10)).grid(
                    row=r, column=c * 2, sticky="e", padx=(10, 2), pady=1)
                tk.Label(self.status_frame, textvariable=var, bg="#12121c",
                         fg="#e6e6f0", font=("Menlo", 10, "bold")).grid(
                    row=r, column=c * 2 + 1, sticky="w", padx=(0, 10), pady=1)

    def _build_controls(self) -> None:
        bar = self.control_frame

        self.btn_start = ttk.Button(bar, text="Start", command=self.start)
        self.btn_start.pack(side="left", padx=4)
        self.btn_pause = ttk.Button(bar, text="Pause", command=self.pause, state="disabled")
        self.btn_pause.pack(side="left", padx=4)
        self.btn_step = ttk.Button(bar, text="Step", command=self.step)
        self.btn_step.pack(side="left", padx=4)
        self.btn_reset = ttk.Button(bar, text="Reset", command=self.reset)
        self.btn_reset.pack(side="left", padx=4)

        ttk.Label(bar, text="Speed").pack(side="left", padx=(20, 4))
        self.speed = tk.IntVar(value=60)
        ttk.Scale(bar, from_=1, to=100, variable=self.speed,
                  command=self._on_speed).pack(side="left", padx=4)

    # ---------------------------------------------------------------- actions
    def _build_config(self) -> SimulationConfig:
        overrides = self.param_panel.read_overrides()
        # drop unset (None) seed etc. is fine — config.update ignores unknown keys
        return self.base_cfg.update(overrides)

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            self.worker.paused = False
            return
        cfg = self._build_config()
        self.sim.reset(cfg)
        for c in self.charts.values():
            c.clear()
        self.worker = Worker(self.sim, self.result_queue)
        self.worker.delay = self._delay()
        self.worker.start()
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal")
        self._set_winner("")

    def pause(self) -> None:
        if self.worker:
            self.worker.paused = not self.worker.paused
            self.btn_pause.config(text="Resume" if self.worker.paused else "Pause")

    def step(self) -> None:
        self._stop_worker()
        result = self.sim.step_once()
        self._apply_result(result)

    def reset(self) -> None:
        self._stop_worker()
        cfg = self._build_config()
        self.sim.reset(cfg)
        for c in self.charts.values():
            c.clear()
        self._set_winner("")

    def _stop_worker(self) -> None:
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled")

    def _delay(self) -> float:
        return max(0.001, (100 - self.speed.get()) / 100 * 0.2)

    def _on_speed(self, _val) -> None:
        if self.worker:
            self.worker.delay = self._delay()

    # ---------------------------------------------------------------- update
    def _poll(self) -> None:
        try:
            while True:
                result = self.result_queue.get_nowait()
                self._apply_result(result)
        except queue.Empty:
            pass
        if self.worker and not self.worker.is_alive() and self.result_queue.empty():
            self._stop_worker()
        self.root.after(50, self._poll)

    def _apply_result(self, r: StepResult) -> None:
        a, b = r.a, r.b
        self.charts["Army"].add("A", a.military)
        self.charts["Army"].add("B", b.military)
        self.charts["Resources"].add("A", a.resources)
        self.charts["Resources"].add("B", b.resources)
        self.charts["Technology"].add("A", a.tech)
        self.charts["Technology"].add("B", b.tech)
        self.charts["Morale"].add("A", a.morale)
        self.charts["Morale"].add("B", b.morale)
        self.charts["Pressure"].add("A", a.pressure)
        self.charts["Pressure"].add("B", b.pressure)
        self.charts["Reward"].add("A", r.reward_a)
        self.charts["Reward"].add("B", r.reward_b)

        self.status_vars["year"].set(str(r.year))
        self.status_vars["front"].set(f"{r.terrain} ({r.front})")
        self.status_vars["home_a"].set(r.home_terrain_a)
        self.status_vars["home_b"].set(r.home_terrain_b)
        self.status_vars["weather"].set(r.weather)
        self.status_vars["act_a"].set(ACTION_SHORT.get(r.action_a, str(r.action_a)))
        self.status_vars["act_b"].set(ACTION_SHORT.get(r.action_b, str(r.action_b)))
        self.status_vars["eps"].set(f"{r.info.get('epsilon', 0):.4f}")

        if r.done:
            self._set_winner(r.winner)

    def _set_winner(self, winner) -> None:
        if not winner:
            self.status_vars["winner"].set("running...")
        else:
            names = {"A": "A wins", "B": "B wins", "draw": "Draw"}
            self.status_vars["winner"].set(names.get(winner, str(winner)))


def run_gui(cfg: SimulationConfig | None = None) -> None:
    cfg = cfg or default_config()
    root = tk.Tk()
    App(root, cfg)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
