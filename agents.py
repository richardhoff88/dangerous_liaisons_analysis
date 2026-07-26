"""
Tabular Q-learning agents.

QAgent maintains a Q-table over actions only (state-less for clarity in the
original toy version). StateQAgent maintains Q(state, action) over a discretized
latent state vector.

Epsilon-greedy action selection with linear decay over episodes.
"""

import random
from dataclasses import dataclass, field
from typing import Dict, Tuple
from environment import ACTIONS


@dataclass
class QAgent:
    name: str
    alpha: float = 0.3                          # learning rate
    epsilon_start: float = 1.0                  # initial exploration
    epsilon_end: float = 0.05                   # final exploration
    q: Dict[str, float] = field(default_factory=lambda: {a: 0.0 for a in ACTIONS})

    def __post_init__(self):
        self.q = {a: 0.0 for a in ACTIONS}
        self.q["cooperate"] = 0.1  # mild cooperative prior — both agents start as partners

    def epsilon(self, ep: int, total_eps: int) -> float:
        frac = ep / max(total_eps - 1, 1)
        return max(self.epsilon_end, self.epsilon_start - frac * (self.epsilon_start - self.epsilon_end))

    def act(self, ep: int, total_eps: int) -> str:
        if random.random() < self.epsilon(ep, total_eps):
            return random.choice(ACTIONS)
        return max(self.q, key=self.q.get)

    def update(self, action: str, reward: float) -> None:
        self.q[action] += self.alpha * (reward - self.q[action])

    def reset_q(self) -> None:
        self.q = {a: 0.0 for a in ACTIONS}
        self.q["cooperate"] = 0.1


@dataclass
class StateQAgent:
    """Tabular Q-learning agent keyed by discretized latent state factors."""

    name: str
    alpha: float = 0.3
    gamma: float = 0.9
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    bins: int = 5
    q: Dict[Tuple[Tuple[str, int], ...], Dict[str, float]] = field(default_factory=dict)

    def epsilon(self, ep: int, total_eps: int) -> float:
        frac = ep / max(total_eps - 1, 1)
        return max(self.epsilon_end, self.epsilon_start - frac * (self.epsilon_start - self.epsilon_end))

    def state_key(self, state: Dict[str, float]) -> Tuple[Tuple[str, int], ...]:
        max_bin = self.bins - 1
        return tuple(
            (k, max(0, min(max_bin, round(v * max_bin))))
            for k, v in sorted(state.items())
        )

    def values(self, state: Dict[str, float]) -> Dict[str, float]:
        key = self.state_key(state)
        if key not in self.q:
            self.q[key] = {a: 0.0 for a in ACTIONS}
            self.q[key]["cooperate"] = 0.1
        return self.q[key]

    def act(self, state: Dict[str, float], ep: int, total_eps: int) -> str:
        if random.random() < self.epsilon(ep, total_eps):
            return random.choice(ACTIONS)
        q_state = self.values(state)
        return max(q_state, key=q_state.get)

    def update(
        self,
        state: Dict[str, float],
        action: str,
        reward: float,
        next_state: Dict[str, float],
        done: bool,
    ) -> None:
        q_state = self.values(state)
        next_best = 0.0 if done else max(self.values(next_state).values())
        target = reward + self.gamma * next_best
        q_state[action] += self.alpha * (target - q_state[action])
