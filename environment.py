"""
Multi-agent Markov game environment for Valmont and Merteuil.

State: dict of latent variables (trust, sentiments, reputations, etc.)
Actions: each agent chooses from {cooperate, withhold, compete}
Observations: each letter is a shared observation that updates the state
Rewards: base letter reward + latent-state shaping + action consequences
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Callable
from letters import Letter, LETTERS, INITIAL_STATE
from scenarios import SCENARIOS


ACTIONS = ("cooperate", "withhold", "compete")


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class EnvConfig:
    sentiment_weight: float = 0.6   # how much Valmont's love for Tourvel hurts his reward
    jealousy_weight: float = 0.5    # how much Merteuil benefits from Valmont's emotional drift
    trust_decay_boost: float = 0.15 # extra reward to Merteuil from low trust
    suspicion_penalty: float = 0.10 # penalty on Valmont from Merteuil's suspicion
    cooperate_weight: float = 0.22  # benefit from maintaining alliance
    withhold_weight: float = 0.30   # benefit from private information
    compete_weight: float = 0.38    # benefit from adversarial exploitation
    partner_harm: float = 0.18      # cost imposed on the other player by defection


@dataclass
class StepResult:
    state: Dict[str, float]
    reward_V: float
    reward_M: float
    letter: Letter
    done: bool


class LiaisonsEnv:
    """Sequential multi-agent environment driven by the canonical letter sequence."""

    def __init__(self, scenario: str = "canonical", config: EnvConfig = None):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        self.scenario_fn: Callable = SCENARIOS[scenario]
        self.scenario_name = scenario
        self.config = config or EnvConfig()
        self.state: Dict[str, float] = {}
        self.step_idx: int = 0
        self.reset()

    def reset(self) -> Dict[str, float]:
        self.state = dict(INITIAL_STATE)
        self.step_idx = 0
        return dict(self.state)

    def step(self, action_V: str, action_M: str) -> StepResult:
        """Process one letter event with both agents' chosen actions."""
        if self.step_idx >= len(LETTERS):
            raise RuntimeError("episode already terminated")

        letter = LETTERS[self.step_idx]
        effects, reward = self.scenario_fn(letter)

        for k, v in effects.items():
            if k in self.state:
                self.state[k] = clip01(self.state[k] + v)

        r_V = reward["V"]
        r_M = reward["M"]

        cfg = self.config

        r_V -= cfg.sentiment_weight * 0.4 * self.state["valmont_sentiment"]
        r_V -= cfg.suspicion_penalty * self.state["merteuil_suspicion"]
        r_M += cfg.jealousy_weight * 0.3 * self.state["valmont_sentiment"]
        r_M += cfg.trust_decay_boost * (1.0 - self.state["trust"])
        r_M += cfg.jealousy_weight * 0.2 * self.state["danceny_entangle"]

        delta_V, harm_M = self._action_payoff("V", action_V)
        delta_M, harm_V = self._action_payoff("M", action_M)
        r_V += delta_V - harm_V
        r_M += delta_M - harm_M
        self._apply_action_effects(action_V, action_M)

        self.step_idx += 1
        done = self.step_idx >= len(LETTERS) or letter.terminal

        return StepResult(
            state=dict(self.state),
            reward_V=r_V,
            reward_M=r_M,
            letter=letter,
            done=done,
        )

    def _action_payoff(self, agent: str, action: str) -> Tuple[float, float]:
        """Return (own reward delta, partner harm) for an action."""
        st = self.state
        cfg = self.config
        low_trust = 1.0 - st["trust"]

        if action == "cooperate":
            own = cfg.cooperate_weight * (st["trust"] - 0.5)
            own -= 0.08 * low_trust
            return own, 0.0

        if action == "withhold":
            if agent == "V":
                leverage = st["info_asym"] + 0.5 * st["valmont_sentiment"]
                exposure_cost = 0.20 * st["merteuil_suspicion"]
            else:
                leverage = st["merteuil_suspicion"] + 0.5 * st["danceny_entangle"]
                exposure_cost = 0.15 * st["trust"]
            own = cfg.withhold_weight * leverage - exposure_cost + 0.08 * low_trust
            harm = 0.5 * cfg.partner_harm * (0.5 + st["info_asym"])
            return own, harm

        if action == "compete":
            if agent == "V":
                leverage = low_trust + st["rep_valmont"] - 0.7 * st["valmont_sentiment"]
                exposure_cost = 0.20 * st["merteuil_suspicion"]
            else:
                leverage = low_trust + st["merteuil_suspicion"] + st["danceny_entangle"]
                exposure_cost = 0.15 * st["trust"]
            own = cfg.compete_weight * leverage - exposure_cost
            harm = cfg.partner_harm * (0.75 + low_trust)
            return own, harm

        raise ValueError(f"unknown action: {action}")

    def _apply_action_effects(self, action_V: str, action_M: str) -> None:
        """Actions alter the next latent state, making Q(state, action) meaningful."""
        if action_V == "cooperate":
            self.state["trust"] = clip01(self.state["trust"] + 0.04)
            self.state["info_asym"] = clip01(self.state["info_asym"] - 0.03)
        elif action_V == "withhold":
            self.state["trust"] = clip01(self.state["trust"] - 0.08)
            self.state["info_asym"] = clip01(self.state["info_asym"] + 0.08)
            self.state["merteuil_suspicion"] = clip01(self.state["merteuil_suspicion"] + 0.04)
        elif action_V == "compete":
            self.state["trust"] = clip01(self.state["trust"] - 0.14)
            self.state["merteuil_suspicion"] = clip01(self.state["merteuil_suspicion"] + 0.08)
            self.state["rep_valmont"] = clip01(self.state["rep_valmont"] - 0.04)

        if action_M == "cooperate":
            self.state["trust"] = clip01(self.state["trust"] + 0.04)
            self.state["merteuil_suspicion"] = clip01(self.state["merteuil_suspicion"] - 0.03)
        elif action_M == "withhold":
            self.state["trust"] = clip01(self.state["trust"] - 0.08)
            self.state["info_asym"] = clip01(self.state["info_asym"] + 0.05)
            self.state["danceny_entangle"] = clip01(self.state["danceny_entangle"] + 0.04)
        elif action_M == "compete":
            self.state["trust"] = clip01(self.state["trust"] - 0.14)
            self.state["merteuil_suspicion"] = clip01(self.state["merteuil_suspicion"] + 0.06)
            self.state["danceny_entangle"] = clip01(self.state["danceny_entangle"] + 0.06)
