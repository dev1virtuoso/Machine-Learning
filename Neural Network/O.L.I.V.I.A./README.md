# O.L.I.V.I.A.

**Optimal Logic for Integrated Warfare and Insight Acquisition**

O.L.I.V.I.A. is a strategic warfare simulation framework that models two
competing countries (A and B) over a sequence of years. Each country manages an
army, an economy, a technology sector, and a population, and picks one of ten
strategic actions every year. Two reinforcement-learning agents (tabular
Q-learning with an LRU-bounded Q-table) learn to balance military, economic,
and technological development to win — or to survive a long war of attrition.

## Highlights

- **A realistic model** — Lanchester-style combat with morale, technology,
  fortification, terrain, and weather; a logistics/upkeep system; logistic
  population growth with a maturing labour force; supply crises and rebellions.
- **A graphical interface** — an interactive tkinter desktop app with live
  charts, a parameter panel, and step/pause/reset controls, plus an optional
  matplotlib replay of a saved run.
- **Many more parameters** — ~55 tunable parameters, editable on the command
  line, in a JSON file, or in the GUI.

## Files

| File | Purpose |
|------|---------|
| `utils.py`       | Action / terrain / weather constants and labels |
| `config.py`      | `SimulationConfig` — every tunable parameter + JSON/CLI loading |
| `environment.py` | `Environment` — the simulation (economy, demographics, front line, combat, weather, rebellion) |
| `agent.py`       | `QLearningAgent` — epsilon-greedy tabular Q-learning with an LRU cache |
| `main.py`        | Command-line entry point; runs headless and saves `history.json` |
| `gui.py`         | Interactive tkinter GUI (parameter panel + live charts + controls) |
| `visualize.py`   | matplotlib replay of a saved `history.json` (optional dependency) |

## Installation

1. Install **Python 3.10+** (the code uses modern type hints and `dataclasses`).
2. Install the required dependency:
   ```bash
   pip install numpy
   ```
3. Optional, for the static replay charts only:
   ```bash
   pip install matplotlib
   ```

The tkinter GUI uses only the standard library (`tkinter` ships with Python on
Windows, macOS, and most Linux distributions), so **no GUI dependency** is
needed.

> If you use the bundled `.venv`, install the dependencies into it first
> (`pip install numpy`), otherwise the imports will fail.

## Usage

### 1. Headless simulation

```bash
python main.py                          # run the default simulation
python main.py --years 200 --seed 42    # longer, reproducible run
python main.py --quiet                  # suppress per-year output
```

Each run writes the full history to `history.json` (override with `--out`).

### 2. Tuning parameters

Override any parameter on the command line:

```bash
python main.py --set init_pop_military=10000000 --set combat_intensity=0.05
python main.py --set corruption=0.1 --set rebellion_prob=0.4
```

Load a whole parameter set from JSON (dump a starter file first):

```bash
python main.py --dump-config example.json   # write the full default config
# edit example.json, then:
python main.py --config example.json
```

See every parameter name and default:

```bash
python main.py --list-params
```

### 3. Graphical interface

```bash
python main.py --gui     # or: python gui.py
```

The GUI has:

- a **tabbed parameter panel** exposing every parameter (Initial, Learning,
  Economy, Population, Technology, Combat, Geography, Morale/Pressure,
  Weather & Other);
- **six live charts** — army, resources, technology, morale, pressure, reward
  (A = red, B = blue);
- **start / pause / single-step / reset** controls and a **speed slider**.

### 4. Replay a saved run (matplotlib)

```bash
python main.py --viz history.json      # renders and opens a multi-panel figure
```

## Actions (10)

| # | Action | Effect |
|---|--------|--------|
| 0 | Attack | full-scale assault |
| 1 | Defend | hold ground, minimise losses |
| 2 | Fortify | build fortifications (defense bonus) |
| 3 | Economy | shift manpower into production |
| 4 | Research | shift manpower into technology |
| 5 | Tech to Military | convert researchers into soldiers |
| 6 | Economy to Military | convert workers into soldiers |
| 7 | Trade | mutual resource gain (but exposed to attack) |
| 8 | Propaganda | raise morale, relieve pressure |
| 9 | Conscript | rapid mobilisation (pressure & morale cost) |

## Simulation model

- **Economy & logistics** — economic workers produce resources; the army,
  fortifications, and technology all consume resources (upkeep). A supply
  shortfall causes attrition and a morale hit.
- **Demographics** — population grows logistically toward a carrying capacity;
  births mature after `child_maturation` years and join the labour force in
  proportion to the existing sector split.
- **Combat** — casualties follow an attrition model scaled by relative power,
  technology, morale, fortification, terrain, and weather, with random variance.
- **Technology** — research requires manpower and resources, and grants
  attack / defense / economy bonuses that scale with the tech level.
- **Geography & the front line** — each country has its **own fixed home
  terrain** (`terrain_a`, `terrain_b`; the default `Random` rolls once per run
  and then stays frozen), exactly like real geography. A persistent **front
  line** (`front_position`, −1…+1) advances only when a side attacks and
  otherwise stays where it is. The battlefield is the terrain of whichever
  country currently owns that soil, so the scene is stable from one step to the
  next unless an offensive actually moves the front. The side whose soil is
  being fought on (the owner) gets the terrain's defensive bonus, while the
  invader must cross the same terrain and pays the attack penalty.
- **Weather** — 5 weather states follow a persistent **Markov chain**
  (`weather_transitions`), biased by the local **climate** (`terrain_climate`),
  so weather lingers for several years instead of re-rolling every turn.
- **Morale, pressure & rebellion** — casualties lower morale, victories raise
  it; sustained war and conscription raise political pressure, and high pressure
  can trigger a rebellion that destroys troops and resources.

## Parameters (a selection)

All parameters live in `config.py` (`SimulationConfig`). Notable groups:

- **Initial conditions** — `init_pop_military`, `init_pop_economic`,
  `init_pop_tech`, `init_resources`, `init_tech`, `init_morale`,
  `init_pressure`, `init_fortification`.
- **Learning** — `alpha`, `gamma`, `epsilon`, `epsilon_min`, `epsilon_decay`,
  `q_cache_capacity`.
- **Economy** — `production_per_econ`, `upkeep_per_troop`, `upkeep_per_fort`,
  `tech_upkeep`, `corruption`, `trade_gain`, `trade_risk`.
- **Population** — `birth_rate`, `death_rate`, `carrying_capacity`,
  `conversion_fraction`, `child_maturation`.
- **Technology** — `research_cost`, `research_per_tech`, `tech_attack_mult`,
  `tech_defense_mult`, `tech_economy_mult`.
- **Combat** — `combat_intensity`, `fortification_defense`,
  `fortification_decay`, `casualty_variance`, `fort_gain`,
  `defeat_military_threshold`.
- **Geography & front** — `terrain_a`, `terrain_b`, `border_terrain`,
  `initial_front_position`, `front_advance_rate`, `front_deadband`.
- **Morale / pressure** — `pressure_max`, `rebellion_threshold`,
  `rebellion_prob`, `rebellion_troop_loss`, `rebellion_resource_loss`,
  `conscript_pressure`, `propaganda_cost`.
- **Reward weights** — `reward_weights.*` (nested, tune via JSON or
  `--set reward_weights.morale=30`).
- **Weather & terrain** — `initial_weather`, the `weather_transitions.*` Markov
  matrix (e.g. `--set weather_transitions.Clear.Rain=0.3`), the
  `terrain_climate.*` bias table, and the `terrain_effects.*` /
  `weather_effects.*` nested tables (e.g.
  `--set terrain_effects.Mountains.attack=0.5`).

Run `python main.py --list-params` for the complete list.

## License

MIT License.
