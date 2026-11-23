"""O.L.I.V.I.A. — configuration and parameters.

Every number that drives the simulation is declared here as a dataclass field
so it can be:

  * overridden on the command line, e.g.  ``python main.py --set init_pop_military=10_000_000``
  * loaded from a JSON file,        e.g.  ``python main.py --config my_world.json``
  * edited live in the GUI parameter panel.

Nested ``*Effect`` tables describe how terrain and weather modulate combat and
the economy.  They are plain dataclasses so the JSON loader can recurse into
them automatically.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields, replace
from pathlib import Path
from typing import Any, Dict


# ---------------------------------------------------------------------------
# Effect tables
# ---------------------------------------------------------------------------
@dataclass
class TerrainEffect:
    """How a terrain modulates a fight happening *in* that terrain.

    attack   : multiplier on the attacker's offensive power
    defense  : multiplier on the defender's defensive power
    economy  : multiplier on economic production
    attrition: extra yearly casualties (fraction of troops) just from being there
    """
    attack: float = 1.0
    defense: float = 1.0
    economy: float = 1.0
    attrition: float = 0.0


@dataclass
class WeatherEffect:
    """How the current weather modulates combat and the economy.

    attack   : offensive power multiplier (visibility / mobility)
    defense  : defensive power multiplier
    economy  : economic production multiplier
    morale   : additive morale drift per year
    attrition: extra yearly casualties (fraction of troops)
    """
    attack: float = 1.0
    defense: float = 1.0
    economy: float = 1.0
    morale: float = 0.0
    attrition: float = 0.0


# ---------------------------------------------------------------------------
# Main configuration
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """All tunable parameters for one O.L.I.V.I.A. run."""

    # -- randomness ----------------------------------------------------------
    seed: int | None = None              # None = non-deterministic

    # -- initial conditions ---------------------------------------------------
    init_pop_military: float = 8_000_000   # army size (the fighting population)
    init_pop_economic: float = 1_000_000   # economic workers
    init_pop_tech: float = 1_000_000       # researchers
    init_children: float = 0.0
    init_resources: float = 5_000_000
    init_tech: float = 0.0
    init_morale: float = 1.0             # 0..1
    init_pressure: float = 0.0           # 0..100
    init_fortification: float = 0.0

    # -- reinforcement learning ----------------------------------------------
    alpha: float = 0.1                   # learning rate
    gamma: float = 0.9                   # discount factor
    epsilon: float = 0.1                 # initial exploration rate
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.99999
    q_cache_capacity: int = 1_000_000

    # -- simulation flow ------------------------------------------------------
    max_years: int = 100
    child_maturation: int = 18           # years before children become soldiers

    # -- economy --------------------------------------------------------------
    production_per_econ: float = 0.5     # resources produced per economic worker / yr
    upkeep_per_troop: float = 0.02       # resources spent per soldier / yr
    upkeep_per_fort: float = 0.5         # resources spent per fortification level / yr
    tech_upkeep: float = 100.0           # resources spent per tech level / yr
    corruption: float = 0.0              # 0..1 fraction of production lost
    trade_gain: float = 50_000.0         # resources each side earns when both trade
    trade_risk: float = 0.05             # extra defense penalty while trading

    # -- population -----------------------------------------------------------
    birth_rate: float = 0.02             # births per adult per year
    death_rate: float = 0.008            # natural deaths per adult per year
    carrying_capacity: float = 60_000_000  # logistic cap on total adult population
    conversion_fraction: float = 0.02    # fraction of total pop moved per conversion action

    # -- technology -----------------------------------------------------------
    research_cost: float = 0.1           # resources spent per researcher / yr
    research_per_tech: float = 1e-6      # tech level gained per researcher / yr
    tech_attack_mult: float = 0.02       # attack bonus per tech level
    tech_defense_mult: float = 0.015     # defense bonus per tech level
    tech_economy_mult: float = 0.01      # economy bonus per tech level

    # -- combat ---------------------------------------------------------------
    combat_intensity: float = 0.08       # base fraction of enemy power exchanged / yr
    fortification_defense: float = 0.08  # defense bonus per fortification level
    fortification_decay: float = 0.1     # fraction of forts lost per year (attrition)
    casualty_variance: float = 0.1       # +/- random jitter on casualties
    fort_gain: float = 1.0               # fortification levels built per FORTIFY action
    defeat_military_threshold: float = 1_000.0  # army size below which a country falls

    # -- morale & pressure ----------------------------------------------------
    pressure_max: float = 100.0
    rebellion_threshold: float = 80.0    # pressure above which a rebellion can fire
    rebellion_prob: float = 0.3          # chance of rebellion once above threshold
    rebellion_troop_loss: float = 0.1    # fraction of troops lost in a rebellion
    rebellion_resource_loss: float = 0.1
    conscript_pressure: float = 8.0      # pressure added by CONSCRIPT
    propaganda_cost: float = 20_000.0    # resources spent by PROPAGANDA

    # -- reward shaping (weights) ----------------------------------------------
    reward_weights: Dict[str, float] = field(default_factory=lambda: {
        "enemy_casualties": 1e-6,
        "own_casualties": -1.5e-6,
        "resource_growth": 1e-6,          # scale ~ resources delta
        "tech_growth": 20.0,
        "morale": 20.0,
        "pressure": -0.5,
    })

    # -- geography (fixed per country — real countries do not re-roll terrain) -
    terrain_a: str = "Random"            # "Random" rolls once at reset, then stays fixed
    terrain_b: str = "Random"            # or an explicit terrain name (e.g. "Mountains")
    border_terrain: str = "Plains"       # neutral ground when the front is mid-way

    # -- front line (advances only through offensives, otherwise persists) -----
    initial_front_position: float = 0.0  # -1 deep in A, 0 border, +1 deep in B
    front_advance_rate: float = 0.15     # how far one year of attack pushes the front
    front_deadband: float = 0.25         # |pos| below this counts as border ground

    # -- weather (persistent Markov chain, climate-biased by the front) --------
    initial_weather: str = "Clear"
    weather_transitions: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        # P(next weather | current weather) — rows sum to 1.0
        "Clear": {"Clear": 0.70, "Rain": 0.15, "Storm": 0.03, "Fog": 0.10, "Snow": 0.02},
        "Rain":  {"Clear": 0.20, "Rain": 0.55, "Storm": 0.15, "Fog": 0.10, "Snow": 0.00},
        "Storm": {"Clear": 0.15, "Rain": 0.35, "Storm": 0.40, "Fog": 0.10, "Snow": 0.00},
        "Fog":   {"Clear": 0.25, "Rain": 0.15, "Storm": 0.10, "Fog": 0.50, "Snow": 0.00},
        "Snow":  {"Clear": 0.15, "Rain": 0.00, "Storm": 0.10, "Fog": 0.15, "Snow": 0.60},
    })
    terrain_climate: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        # per-terrain weather bias applied to the Markov row before sampling
        "Plains":    {"Clear": 1.0, "Rain": 1.0, "Storm": 0.8, "Fog": 0.9, "Snow": 0.6},
        "Mountains": {"Clear": 0.9, "Rain": 1.0, "Storm": 1.0, "Fog": 1.1, "Snow": 1.5},
        "City":      {"Clear": 1.0, "Rain": 0.9, "Storm": 0.8, "Fog": 1.0, "Snow": 0.7},
        "Forest":    {"Clear": 0.9, "Rain": 1.1, "Storm": 0.9, "Fog": 1.2, "Snow": 0.8},
        "Desert":    {"Clear": 1.9, "Rain": 0.5, "Storm": 0.3, "Fog": 0.3, "Snow": 0.05},
        "River":     {"Clear": 1.0, "Rain": 1.1, "Storm": 1.0, "Fog": 1.1, "Snow": 0.6},
        "Arctic":    {"Clear": 0.8, "Rain": 0.5, "Storm": 0.8, "Fog": 0.9, "Snow": 2.4},
    })

    # -- terrain / weather effect tables --------------------------------------
    terrain_effects: Dict[str, TerrainEffect] = field(default_factory=lambda: {
        "Plains":    TerrainEffect(1.0, 1.0, 1.0, 0.0),
        "Mountains": TerrainEffect(0.7, 1.35, 0.8, 0.02),
        "City":      TerrainEffect(0.9, 1.25, 1.1, 0.0),
        "Forest":    TerrainEffect(0.8, 1.2, 0.95, 0.01),
        "Desert":    TerrainEffect(1.1, 0.9, 0.7, 0.03),
        "River":     TerrainEffect(0.85, 1.3, 1.05, 0.01),
        "Arctic":    TerrainEffect(0.6, 1.1, 0.5, 0.05),
    })

    weather_effects: Dict[str, WeatherEffect] = field(default_factory=lambda: {
        "Clear": WeatherEffect(1.0, 1.0, 1.0, 0.0, 0.0),
        "Rain":  WeatherEffect(0.9, 1.05, 0.95, -0.01, 0.005),
        "Storm": WeatherEffect(0.6, 1.1, 0.8, -0.03, 0.02),
        "Fog":   WeatherEffect(0.7, 0.95, 1.0, 0.0, 0.01),
        "Snow":  WeatherEffect(0.55, 1.05, 0.7, -0.02, 0.03),
    })

    # ------------------------------------------------------------------ tools
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                             encoding="utf-8")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    def update(self, overrides: Dict[str, Any]) -> "SimulationConfig":
        """Return a new config with ``overrides`` applied.

        Top-level scalar fields are replaced directly.  Nested table entries use
        a dotted path, e.g. ``terrain_effects.Mountains.attack=0.5``.
        """
        cfg = self
        simple = {k: v for k, v in overrides.items() if "." not in k}
        nested = {k: v for k, v in overrides.items() if "." in k}

        valid = {f.name for f in fields(cfg)}
        cfg = replace(cfg, **{k: v for k, v in simple.items() if k in valid})

        for path, v in nested.items():
            _set_nested(cfg, path, v)
        return cfg

    def param_names(self) -> list[str]:
        """Names of the scalar parameters (for the GUI / CLI help)."""
        nested = ("terrain_effects", "weather_effects", "reward_weights",
                  "weather_transitions", "terrain_climate")
        return [f.name for f in fields(self) if f.name not in nested]


def _set_nested(cfg: SimulationConfig, path: str, value: Any) -> None:
    parts = path.split(".")
    if len(parts) == 3 and parts[0] == "terrain_effects":
        name, attr = parts[1], parts[2]
        if name in cfg.terrain_effects and attr in {f.name for f in fields(TerrainEffect)}:
            cfg.terrain_effects[name] = replace(cfg.terrain_effects[name], **{attr: float(value)})
            return
    if len(parts) == 3 and parts[0] == "weather_effects":
        name, attr = parts[1], parts[2]
        if name in cfg.weather_effects and attr in {f.name for f in fields(WeatherEffect)}:
            cfg.weather_effects[name] = replace(cfg.weather_effects[name], **{attr: float(value)})
            return
    if len(parts) == 3 and parts[0] == "weather_transitions":
        current, nxt = parts[1], parts[2]
        if current in cfg.weather_transitions and nxt in cfg.weather_transitions[current]:
            cfg.weather_transitions[current][nxt] = float(value)
            return
    if len(parts) == 3 and parts[0] == "terrain_climate":
        terrain, weather = parts[1], parts[2]
        if terrain in cfg.terrain_climate and weather in cfg.terrain_climate[terrain]:
            cfg.terrain_climate[terrain][weather] = float(value)
            return
    if len(parts) == 2 and parts[0] == "reward_weights":
        name = parts[1]
        if name in cfg.reward_weights:
            cfg.reward_weights[name] = float(value)
            return
    raise KeyError(f"unknown config path: {path}")


def load_config_file(path: str | Path) -> Dict[str, Any]:
    """Load a JSON file into flat overrides (dotted paths for nested tables)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    nested_tables = ("terrain_effects", "weather_effects", "weather_transitions",
                     "terrain_climate")
    overrides: Dict[str, Any] = {}
    for key, value in raw.items():
        if key in nested_tables and isinstance(value, dict):
            for name, sub in value.items():
                for attr, v in sub.items():
                    overrides[f"{key}.{name}.{attr}"] = v
        elif key == "reward_weights" and isinstance(value, dict):
            for name, v in value.items():
                overrides[f"reward_weights.{name}"] = v
        else:
            overrides[key] = value
    return overrides


def parse_set_override(token: str) -> tuple[str, Any]:
    """Parse a ``key=value`` override into a typed (key, value) pair."""
    if "=" not in token:
        raise ValueError(f"override must be key=value, got: {token!r}")
    key, value = token.split("=", 1)
    key, value = key.strip(), value.strip()
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            continue
    low = value.lower()
    if low in ("true", "false"):
        return key, low == "true"
    if low in ("none", "null"):
        return key, None
    return key, value


def default_config() -> SimulationConfig:
    return SimulationConfig()
