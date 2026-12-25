"""O.L.I.V.I.A. — realistic strategic simulation environment.

The world is modelled as two countries (A and B) competing across a sequence of
years.  Each country has:

  * an army          (``military`` — the fighting population)
  * economic workers (``economic`` — generate resources)
  * researchers      (``tech_workers`` — generate technology)
  * a stock of resources, a technology level, morale, political pressure,
    fortification level, and a queue of children maturing into the army.

Every year the two agents pick one of ten actions; the environment then runs a
fixed pipeline (economy → demographics → actions → research → combat →
attrition → morale/pressure → rebellion) and returns rewards + the new state.

The class is self-contained: it owns the RNG (seeded for reproducibility) and
exposes ``reset()`` / ``step()``, so it can be driven headless, by the tkinter
GUI, or by the matplotlib replay without duplication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import SimulationConfig
import utils
from utils import (ATTACK, DEFEND, FORTIFY, ECONOMY, RESEARCH, TECH_TO_MIL,
                   ECON_TO_MIL, TRADE, PROPAGANDA, CONSCRIPT, TERRAINS, WEATHERS)


# ---------------------------------------------------------------------------
# Country state
# ---------------------------------------------------------------------------
@dataclass
class Country:
    name: str
    home_terrain: str = "Plains"   # fixed geography — assigned once, never re-rolled
    military: float = 0.0          # army size (fighting population)
    economic: float = 0.0          # economic workers
    tech_workers: float = 0.0      # researchers
    children: List[Tuple[int, float]] = field(default_factory=list)  # (mature_year, count)

    resources: float = 0.0
    tech: float = 0.0              # technology level
    morale: float = 0.5            # 0..1
    pressure: float = 0.0          # 0..100
    fortification: float = 0.0

    # per-year bookkeeping (for display & reward)
    last_loss: float = 0.0
    last_resource_delta: float = 0.0
    last_tech_delta: float = 0.0

    @property
    def troops(self) -> float:
        """Alias: the army *is* the fighting population."""
        return self.military

    @property
    def total_pop(self) -> float:
        return self.military + self.economic + self.tech_workers

    @property
    def children_total(self) -> float:
        return sum(c for _, c in self.children)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "military": self.military,
            "economic": self.economic,
            "tech_workers": self.tech_workers,
            "children": self.children_total,
            "total_pop": self.total_pop,
            "resources": self.resources,
            "tech": self.tech,
            "morale": self.morale,
            "pressure": self.pressure,
            "fortification": self.fortification,
        }


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
@dataclass
class StepResult:
    year: int
    terrain: str                 # terrain of the current front (battlefield)
    home_terrain_a: str          # country A's fixed home terrain
    home_terrain_b: str          # country B's fixed home terrain
    front: str                   # 'A' (front on A's soil), 'B', or 'border'
    front_position: float        # -1 deep in A ... 0 border ... +1 deep in B
    weather: str
    a: Country
    b: Country
    action_a: int
    action_b: int
    reward_a: float
    reward_b: float
    loss_a: float
    loss_b: float
    done: bool
    winner: Optional[str]      # 'A', 'B', 'draw', or None
    info: Dict[str, Any]


class Environment:
    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.year = 0
        self.terrain = self.config.border_terrain
        self.front = "border"
        self.front_position = 0.0
        self.weather = self.config.initial_weather
        self.a = Country("A")
        self.b = Country("B")
        self.history: List[StepResult] = []
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        cfg = self.config
        self.year = 0
        self.front_position = float(cfg.initial_front_position)
        self.front = self._front_side()
        self.terrain = self._front_terrain()
        self.weather = cfg.initial_weather if cfg.initial_weather in WEATHERS else "Clear"
        self.history = []
        homes = {}
        for c in (self.a, self.b):
            spec = cfg.terrain_a if c.name == "A" else cfg.terrain_b
            homes[c.name] = self._resolve_home_terrain(spec)
        for c in (self.a, self.b):
            c.home_terrain = homes[c.name]
            c.military = max(0.0, float(cfg.init_pop_military))
            c.economic = max(0.0, float(cfg.init_pop_economic))
            c.tech_workers = max(0.0, float(cfg.init_pop_tech))
            c.children = []
            if cfg.init_children > 0:
                c.children.append((self.year + cfg.child_maturation, float(cfg.init_children)))
            c.resources = max(0.0, float(cfg.init_resources))
            c.tech = max(0.0, float(cfg.init_tech))
            c.morale = float(np.clip(cfg.init_morale, 0.05, 1.0))
            c.pressure = float(np.clip(cfg.init_pressure, 0.0, cfg.pressure_max))
            c.fortification = max(0.0, float(cfg.init_fortification))
            c.last_loss = 0.0
            c.last_resource_delta = 0.0
            c.last_tech_delta = 0.0

    def _resolve_home_terrain(self, spec: str) -> str:
        """Resolve a terrain spec; 'Random' rolls once per run, then stays fixed."""
        if isinstance(spec, str) and spec.strip().lower() == "random":
            return TERRAINS[int(self.rng.integers(0, len(TERRAINS)))]
        return spec if spec in TERRAINS else "Plains"

    def state_index(self, side: str) -> tuple:
        """Discretised state tuple used as the Q-table key (agent perspective)."""
        c, o = (self.a, self.b) if side == "A" else (self.b, self.a)
        return self._state_index(c, o)

    def _state_index(self, c: Country, o: Country) -> tuple:
        """A *bounded, integer* state key.

        Every component is bucketed: an unbounded float key (as the previous
        version produced) makes practically every state unique, so the agent
        never revisits one and cannot learn.  Bucketing keeps the table small
        enough for Q-values to be shared across similar situations.
        """
        troops_bucket = int(np.clip(int((c.military / (c.military + o.military + 1.0)) * 10), 0, 10))
        res_diff = int(np.clip(int((c.resources - o.resources) // 100_000), -20, 20))
        tech_diff = int(np.clip(int(c.tech - o.tech), -20, 20))
        morale_diff = int(np.clip(int((c.morale - o.morale) * 20), -10, 10))
        mil_share = int(np.clip(int((c.military / (c.total_pop + 1.0)) * 10), 0, 10))
        pressure = int(np.clip(int(c.pressure // 10), 0, 10))
        own_terrain = TERRAINS.index(c.home_terrain)
        front_terrain = TERRAINS.index(self.terrain)
        weather_idx = WEATHERS.index(self.weather)
        return (troops_bucket, res_diff, tech_diff, morale_diff, mil_share,
                pressure, own_terrain, front_terrain, weather_idx)

    # ------------------------------------------------------------------ step
    def step(self, action_a: int, action_b: int) -> StepResult:
        self.year += 1
        cfg = self.config

        # the front advances only through offensives and otherwise persists;
        # geography never re-rolls from year to year
        self._advance_front(action_a, action_b)
        self.front = self._front_side()
        self.terrain = self._front_terrain()
        self._evolve_weather(self.terrain)
        weather_eff = cfg.weather_effects[self.weather]
        combat_mods = self._combat_modifiers()

        # 1. economy (each country works its own fixed home terrain) -----------
        for c in (self.a, self.b):
            self._run_economy(c, cfg.terrain_effects[c.home_terrain], weather_eff)

        # 2. demographics -------------------------------------------------------
        for c in (self.a, self.b):
            self._run_demographics(c)

        # 3. action effects (population reallocation, fortify, trade, etc.) -----
        self._apply_action(self.a, action_a)
        self._apply_action(self.b, action_b)
        if action_a == TRADE and action_b == TRADE:
            self.a.resources += cfg.trade_gain
            self.b.resources += cfg.trade_gain

        # 4. research ----------------------------------------------------------
        for c in (self.a, self.b):
            self._run_research(c)

        # 5. combat ------------------------------------------------------------
        loss_a, loss_b = self._resolve_combat(action_a, action_b, combat_mods, weather_eff)

        # 6. attrition (home terrain + weather + fortification decay) ------------
        for c, loss in ((self.a, loss_a), (self.b, loss_b)):
            c.last_loss = loss
            attrit = cfg.terrain_effects[c.home_terrain].attrition + weather_eff.attrition
            c.military = max(0.0, c.military * (1.0 - attrit))
            c.fortification = max(0.0, c.fortification * (1.0 - cfg.fortification_decay))

        # 7. morale & pressure ---------------------------------------------------
        self._update_morale_pressure(action_a, action_b, loss_a, loss_b)

        # 8. rebellion -----------------------------------------------------------
        for c in (self.a, self.b):
            self._maybe_rebel(c)

        # 9. rewards & termination -------------------------------------------------
        reward_a = self._reward(self.a, self.b, loss_b, loss_a)
        reward_b = self._reward(self.b, self.a, loss_a, loss_b)

        done, winner = self._termination()

        result = StepResult(
            year=self.year, terrain=self.terrain,
            home_terrain_a=self.a.home_terrain, home_terrain_b=self.b.home_terrain,
            front=self.front, front_position=self.front_position,
            weather=self.weather,
            a=self.a, b=self.b, action_a=action_a, action_b=action_b,
            reward_a=reward_a, reward_b=reward_b, loss_a=loss_a, loss_b=loss_b,
            done=done, winner=winner, info={"epsilon": None},
        )
        self.history.append(result)
        return result

    # ------------------------------------------------------------- internals
    def _advance_front(self, action_a: int, action_b: int) -> None:
        """Move the front line.  Only offensive actions push it; it persists."""
        cfg = self.config
        denom = self.a.military + self.b.military + 1.0
        rel_a = self.a.military / denom
        rel_b = self.b.military / denom
        push_a = cfg.front_advance_rate * rel_a * 2.0
        push_b = cfg.front_advance_rate * rel_b * 2.0
        net = 0.0
        if action_a == ATTACK and action_b == ATTACK:
            net = push_a - push_b
        elif action_a == ATTACK:
            net = push_a
        elif action_b == ATTACK:
            net = -push_b
        if net:
            self.front_position = float(np.clip(self.front_position + net, -1.0, 1.0))

    def _front_side(self) -> str:
        """Which country's soil the front is on: 'A', 'B' or 'border'."""
        db = self.config.front_deadband
        if self.front_position >= db:
            return "B"
        if self.front_position <= -db:
            return "A"
        return "border"

    def _front_terrain(self) -> str:
        side = self._front_side()
        if side == "A":
            return self.a.home_terrain
        if side == "B":
            return self.b.home_terrain
        return self.config.border_terrain

    def _combat_modifiers(self) -> Dict[str, Tuple[float, float]]:
        """Per-country (attack_mult, defense_mult) for the terrain being fought on.

        The country whose soil the front is on is the *owner*: it gets the
        terrain's defensive bonus.  The invader must cross the same terrain
        (attack penalty) but does not get the owner's defensive works.
        """
        cfg = self.config
        side = self._front_side()
        if side == "border":
            eff = cfg.terrain_effects[cfg.border_terrain]
            both = (eff.attack, eff.defense)
            return {"A": both, "B": both}
        eff = cfg.terrain_effects[self.terrain]
        owner = (eff.attack, eff.defense)
        invader = (eff.attack, 1.0)
        if side == "A":
            return {"A": owner, "B": invader}
        return {"A": invader, "B": owner}

    def _evolve_weather(self, terrain: str) -> None:
        """Persistent Markov weather, biased by the climate of the battlefield."""
        cfg = self.config
        row = cfg.weather_transitions.get(self.weather)
        if not row:
            self.weather = "Clear"
            return
        bias = cfg.terrain_climate.get(terrain, {})
        weights = np.array([row.get(w, 0.0) * bias.get(w, 1.0) for w in WEATHERS],
                           dtype=float)
        total = weights.sum()
        if total <= 0:
            weights = np.ones(len(WEATHERS), dtype=float)
            total = weights.sum()
        probs = weights / total
        self.weather = WEATHERS[int(self.rng.choice(len(WEATHERS), p=probs))]

    def _run_economy(self, c: Country, terrain_eff, weather_eff) -> None:
        cfg = self.config
        tech_econ = 1.0 + c.tech * cfg.tech_economy_mult
        gross = (c.economic * cfg.production_per_econ * terrain_eff.economy
                 * weather_eff.economy * tech_econ * (1.0 - cfg.corruption))
        upkeep = (c.military * cfg.upkeep_per_troop
                  + c.fortification * cfg.upkeep_per_fort
                  + c.tech * cfg.tech_upkeep)
        c.resources += gross - upkeep
        c.last_resource_delta = gross - upkeep
        if c.resources < 0:  # supply crisis
            shortfall = -c.resources
            c.resources = 0.0
            c.morale = max(0.05, c.morale - 0.05)
            c.military = max(0.0, c.military * (1.0 - min(0.2, shortfall / 1e6)))

    def _run_demographics(self, c: Country) -> None:
        cfg = self.config
        total = c.total_pop
        # logistic growth toward carrying capacity
        growth_factor = max(0.0, 1.0 - total / cfg.carrying_capacity)
        births = total * cfg.birth_rate * growth_factor
        # natural deaths fall on adults proportionally
        survival = max(0.0, 1.0 - cfg.death_rate)
        c.military *= survival
        c.economic *= survival
        c.tech_workers *= survival
        # births enter the children queue, maturing into the labour force later
        if births > 0:
            c.children.append((self.year + cfg.child_maturation, births))
        # maturation
        matured = 0.0
        remaining = []
        for mature_year, count in c.children:
            if self.year >= mature_year:
                matured += count
            else:
                remaining.append((mature_year, count))
        c.children = remaining
        if matured > 0:
            self._add_labour(c, matured)

    def _add_labour(self, c: Country, amount: float) -> None:
        """New adults join sectors in proportion to the existing labour split."""
        total = c.military + c.economic + c.tech_workers
        if total <= 0:
            c.economic += amount
            return
        c.military += amount * c.military / total
        c.economic += amount * c.economic / total
        c.tech_workers += amount * c.tech_workers / total

    def _transfer(self, c: Country, src: str, dst: str, fraction: float) -> None:
        """Move a fraction of one sector into another, with some friction."""
        amount = c.total_pop * fraction
        if src == "military":
            moved = min(c.military, amount)
            c.military -= moved
        elif src == "economic":
            moved = min(c.economic, amount)
            c.economic -= moved
        elif src == "tech":
            moved = min(c.tech_workers, amount)
            c.tech_workers -= moved
        else:
            moved = 0.0
        moved *= 0.9  # conversion friction: 10% lost
        if dst == "military":
            c.military += moved
        elif dst == "economic":
            c.economic += moved
        elif dst == "tech":
            c.tech_workers += moved

    def _apply_action(self, c: Country, action: int) -> None:
        cfg = self.config
        f = cfg.conversion_fraction
        if action == ECONOMY:
            self._transfer(c, "military", "economic", f)
        elif action == RESEARCH:
            self._transfer(c, "military", "tech", f)
        elif action == TECH_TO_MIL:
            self._transfer(c, "tech", "military", f)
        elif action == ECON_TO_MIL:
            self._transfer(c, "economic", "military", f)
        elif action == CONSCRIPT:
            self._transfer(c, "economic", "military", f * 3)
            c.pressure = min(cfg.pressure_max, c.pressure + cfg.conscript_pressure)
            c.morale = max(0.05, c.morale - 0.03)
        elif action == FORTIFY:
            cost = min(c.resources, 50_000.0)
            c.resources -= cost
            c.fortification += cfg.fort_gain
        elif action == PROPAGANDA:
            c.resources = max(0.0, c.resources - cfg.propaganda_cost)
            c.morale = min(1.0, c.morale + 0.1)
            c.pressure = max(0.0, c.pressure - 10.0)

    def _run_research(self, c: Country) -> None:
        cfg = self.config
        spend = min(c.resources, c.tech_workers * cfg.research_cost)
        c.resources -= spend
        gain = c.tech_workers * cfg.research_per_tech
        c.tech += gain
        c.last_tech_delta = gain

    def _power(self, c: Country, attack_mult: float, defense_mult: float,
               weather_eff) -> Tuple[float, float]:
        cfg = self.config
        tech_att = 1.0 + c.tech * cfg.tech_attack_mult
        tech_def = 1.0 + c.tech * cfg.tech_defense_mult
        morale_f = 0.5 + 0.5 * c.morale
        offense = (c.military * tech_att * attack_mult
                   * weather_eff.attack * morale_f)
        defense = (c.military * tech_def * defense_mult
                   * weather_eff.defense * morale_f
                   * (1.0 + c.fortification * cfg.fortification_defense))
        return offense, defense

    def _resolve_combat(self, action_a: int, action_b: int,
                        mods: Dict[str, Tuple[float, float]],
                        weather_eff) -> Tuple[float, float]:
        cfg = self.config
        off_a, def_a = self._power(self.a, *mods["A"], weather_eff)
        off_b, def_b = self._power(self.b, *mods["B"], weather_eff)

        # posture factors (how committed each side is to offense / defense)
        def posture(action: int) -> Tuple[float, float]:
            if action == ATTACK:
                return 1.0, 0.5          # all-out attack, exposed
            if action in (DEFEND, FORTIFY):
                return 0.15, 1.0         # hold ground
            if action == TRADE:
                return 0.05, 0.7         # distracted by trade (trade_risk applied below)
            return 0.1, 0.65             # passive (economy/tech/social)

        att_a, def_post_a = posture(action_a)
        att_b, def_post_b = posture(action_b)
        if action_a == TRADE:
            def_post_a *= (1.0 - cfg.trade_risk)
        if action_b == TRADE:
            def_post_b *= (1.0 - cfg.trade_risk)

        # fraction of B lost = B's attacker power scaled against A's defense
        loss_fraction_b = cfg.combat_intensity * (off_a * att_a) / max(1.0, def_b * def_post_b)
        loss_fraction_a = cfg.combat_intensity * (off_b * att_b) / max(1.0, def_a * def_post_a)

        loss_fraction_b *= 1.0 + self.rng.uniform(-cfg.casualty_variance, cfg.casualty_variance)
        loss_fraction_a *= 1.0 + self.rng.uniform(-cfg.casualty_variance, cfg.casualty_variance)

        loss_b = min(self.b.military, self.b.military * min(0.9, max(0.0, loss_fraction_b)))
        loss_a = min(self.a.military, self.a.military * min(0.9, max(0.0, loss_fraction_a)))

        self.a.military = max(0.0, self.a.military - loss_a)
        self.b.military = max(0.0, self.b.military - loss_b)
        return loss_a, loss_b

    def _update_morale_pressure(self, action_a: int, action_b: int,
                                loss_a: float, loss_b: float) -> None:
        for c, own_action, enemy_loss, own_loss in (
            (self.a, action_a, loss_b, loss_a),
            (self.b, action_b, loss_a, loss_b),
        ):
            # combat pressure & morale
            if own_action in (ATTACK, DEFEND, FORTIFY):
                c.pressure = min(self.config.pressure_max, c.pressure + 6.0)
            if own_loss > 0:
                loss_ratio = own_loss / max(1.0, c.military + own_loss)
                c.morale = max(0.05, c.morale - 0.15 * loss_ratio)
            if enemy_loss > own_loss:
                c.morale = min(1.0, c.morale + 0.05)
            # prosperity relieves pressure
            if c.last_resource_delta > 0:
                c.pressure = max(0.0, c.pressure - 2.0)
            # weather morale drift
            c.morale = float(np.clip(
                c.morale + self.config.weather_effects[self.weather].morale, 0.05, 1.0))

    def _maybe_rebel(self, c: Country) -> None:
        cfg = self.config
        if c.pressure >= cfg.rebellion_threshold and self.rng.random() < cfg.rebellion_prob:
            c.military = max(0.0, c.military * (1.0 - cfg.rebellion_troop_loss))
            c.resources = max(0.0, c.resources * (1.0 - cfg.rebellion_resource_loss))
            c.pressure = max(0.0, c.pressure - 40.0)
            c.morale = max(0.05, c.morale - 0.1)

    def _reward(self, c: Country, other: Country,
                enemy_loss: float, own_loss: float) -> float:
        w = self.config.reward_weights
        return (w["enemy_casualties"] * enemy_loss
                + w["own_casualties"] * own_loss
                + w["resource_growth"] * c.last_resource_delta
                + w["tech_growth"] * c.last_tech_delta
                + w["morale"] * (c.morale - 0.5)
                + w["pressure"] * c.pressure)

    def _termination(self) -> Tuple[bool, Optional[str]]:
        thr = self.config.defeat_military_threshold
        a_dead = self.a.military <= thr or self.a.resources <= 0
        b_dead = self.b.military <= thr or self.b.resources <= 0
        if a_dead and b_dead:
            return True, "draw"
        if a_dead:
            return True, "B"
        if b_dead:
            return True, "A"
        if self.year >= self.config.max_years:
            # decide by overall strength when the time limit is reached
            strength_a = self.a.military + self.a.resources / 100.0
            strength_b = self.b.military + self.b.resources / 100.0
            if strength_a + strength_b <= 0:
                return True, "draw"
            ratio = max(strength_a, strength_b) / (min(strength_a, strength_b) + 1e-9)
            if ratio > 1.25:
                return True, ("A" if strength_a > strength_b else "B")
            return True, "draw"
        return False, None
