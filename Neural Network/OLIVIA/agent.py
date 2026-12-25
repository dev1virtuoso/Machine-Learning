"""O.L.I.V.I.A. — Q-learning agent with an LRU-bounded Q-table.

The agent stores state→action values in an ordered dictionary with a fixed
capacity, so it can run on a large discretised state space without unbounded
memory growth.  State tuples come from ``Environment.state_index()``.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

import numpy as np

from utils import NUM_ACTIONS, ACTIONS


class LRUCache:
    """A fixed-capacity map that evicts the least-recently-used entry."""

    def __init__(self, capacity: int):
        self.cache: OrderedDict[Any, np.ndarray] = OrderedDict()
        self.capacity = capacity

    def get(self, key: Any) -> Optional[np.ndarray]:
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key: Any, value: np.ndarray) -> None:
        self.cache[key] = value
        self.cache.move_to_end(key)
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def __len__(self) -> int:
        return len(self.cache)


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning agent."""

    def __init__(self, name: str, capacity: int = 1_000_000,
                 alpha: float = 0.1, gamma: float = 0.9,
                 epsilon: float = 0.1, epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.99999, seed: int | None = None):
        self.name = name
        self.q_table = LRUCache(capacity)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

    def act(self, state: tuple, epsilon: float | None = None) -> int:
        eps = self.epsilon if epsilon is None else epsilon
        values = self.q_table.get(state)
        if values is None:
            values = np.zeros(NUM_ACTIONS)
            self.q_table.put(state, values)
        if self.rng.random() < eps:
            return int(self.rng.integers(0, NUM_ACTIONS))
        return int(np.argmax(values))

    def learn(self, state: tuple, action: int, reward: float, next_state: tuple) -> None:
        values = self.q_table.get(state)
        if values is None:
            values = np.zeros(NUM_ACTIONS)
            self.q_table.put(state, values)

        next_values = self.q_table.get(next_state)
        if next_values is None:
            next_values = np.zeros(NUM_ACTIONS)
            self.q_table.put(next_state, next_values)

        td_target = reward + self.gamma * float(np.max(next_values))
        values[action] += self.alpha * (td_target - values[action])
        self.q_table.put(state, values)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def best_action(self, state: tuple) -> int:
        values = self.q_table.get(state)
        if values is None:
            values = np.zeros(NUM_ACTIONS)
        return int(np.argmax(values))

    def action_values(self, state: tuple) -> np.ndarray:
        values = self.q_table.get(state)
        if values is None:
            values = np.zeros(NUM_ACTIONS)
        return values.copy()


def build_agent_pair(config, seed_offset: int = 0) -> tuple[QLearningAgent, QLearningAgent]:
    """Build the A/B agents from a SimulationConfig."""
    seed_a = None if config.seed is None else config.seed + seed_offset
    seed_b = None if config.seed is None else config.seed + seed_offset + 1
    a = QLearningAgent(
        "A", capacity=config.q_cache_capacity, alpha=config.alpha, gamma=config.gamma,
        epsilon=config.epsilon, epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay, seed=seed_a,
    )
    b = QLearningAgent(
        "B", capacity=config.q_cache_capacity, alpha=config.alpha, gamma=config.gamma,
        epsilon=config.epsilon, epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay, seed=seed_b,
    )
    return a, b
