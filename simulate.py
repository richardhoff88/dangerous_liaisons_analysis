"""
Simulation driver.

Runs N episodes of the Liaisons environment with two Q-learning agents,
collects per-letter trajectories, and computes per-letter mean cumulative
rewards across episodes.

Usage:
    from simulate import run_simulation
    result = run_simulation(scenario="canonical", episodes=100)
    result.cum_reward_V, result.cum_reward_M, result.state_trajectory, ...
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

from letters import LETTERS, INITIAL_STATE
from environment import LiaisonsEnv, EnvConfig, ACTIONS
from agents import QAgent, StateQAgent


@dataclass
class SimResult:
    scenario: str
    episodes: int
    start_letter: str = ""
    start_index: int = 0
    start_state: Dict[str, float] = field(default_factory=dict)
    letter_labels: List[str] = field(default_factory=list)
    cum_reward_V: np.ndarray = field(default_factory=lambda: np.zeros(0))   # mean over episodes, per letter
    cum_reward_M: np.ndarray = field(default_factory=lambda: np.zeros(0))
    q_traj_V: Dict[str, np.ndarray] = field(default_factory=dict)            # action -> per-letter mean Q
    q_traj_M: Dict[str, np.ndarray] = field(default_factory=dict)
    episode_q_traj_V: Dict[str, np.ndarray] = field(default_factory=dict)    # action -> Q within representative episode
    episode_q_traj_M: Dict[str, np.ndarray] = field(default_factory=dict)
    representative_episode: int = 0
    state_trajectory: Dict[str, List[float]] = field(default_factory=dict)   # deterministic, one pass
    defection_letter: str = ""
    defection_agent: str = ""

    @property
    def final_V(self) -> float:
        return float(self.cum_reward_V[-1]) if len(self.cum_reward_V) else 0.0

    @property
    def final_M(self) -> float:
        return float(self.cum_reward_M[-1]) if len(self.cum_reward_M) else 0.0

    @property
    def joint_final(self) -> float:
        return self.final_V + self.final_M

    def survival_label(self) -> str:
        s = self.joint_final
        if s > -0.5:
            return "survive"
        if s > -1.5:
            return "damaged"
        return "ruin"


def run_simulation(
    scenario: str = "canonical",
    episodes: int = 100,
    config: EnvConfig = None,
    seed: int = None,
    representative_episode: int = None,
) -> SimResult:
    """Run the full multi-episode simulation."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    if seed is not None:
        import random as _r
        _r.seed(seed)
        np.random.seed(seed)

    env = LiaisonsEnv(scenario=scenario, config=config)
    agent_V = QAgent(name="Valmont")
    agent_M = QAgent(name="Merteuil")

    n_steps = len(LETTERS)
    sum_cum_V = np.zeros(n_steps)
    sum_cum_M = np.zeros(n_steps)
    sum_q_V = {a: np.zeros(n_steps) for a in ACTIONS}
    sum_q_M = {a: np.zeros(n_steps) for a in ACTIONS}
    rep_ep = episodes - 1 if representative_episode is None else representative_episode
    rep_ep = max(0, min(rep_ep, episodes - 1))
    episode_q_V = {a: np.zeros(n_steps) for a in ACTIONS}
    episode_q_M = {a: np.zeros(n_steps) for a in ACTIONS}

    defection_letter, defection_agent = "", ""

    for ep in range(episodes):
        env.reset()
        cum_V, cum_M = 0.0, 0.0

        for li in range(n_steps):
            a_V = agent_V.act(ep, episodes)
            a_M = agent_M.act(ep, episodes)
            res = env.step(a_V, a_M)

            agent_V.update(a_V, res.reward_V)
            agent_M.update(a_M, res.reward_M)

            cum_V += res.reward_V
            cum_M += res.reward_M

            sum_cum_V[li] += cum_V
            sum_cum_M[li] += cum_M
            for a in ACTIONS:
                sum_q_V[a][li] += agent_V.q[a]
                sum_q_M[a][li] += agent_M.q[a]
                if ep == rep_ep:
                    episode_q_V[a][li] = agent_V.q[a]
                    episode_q_M[a][li] = agent_M.q[a]

            if res.done:
                break

    mean_cum_V = sum_cum_V / episodes
    mean_cum_M = sum_cum_M / episodes
    mean_q_V = {a: sum_q_V[a] / episodes for a in ACTIONS}
    mean_q_M = {a: sum_q_M[a] / episodes for a in ACTIONS}

    defection_letter, defection_agent = _find_defection(mean_q_V, mean_q_M, threshold=0.03)

    state_traj = _deterministic_state_trajectory(scenario)

    return SimResult(
        scenario=scenario,
        episodes=episodes,
        start_letter=LETTERS[0].label,
        start_index=0,
        start_state=dict(INITIAL_STATE),
        letter_labels=[l.label for l in LETTERS],
        cum_reward_V=mean_cum_V,
        cum_reward_M=mean_cum_M,
        q_traj_V=mean_q_V,
        q_traj_M=mean_q_M,
        episode_q_traj_V=episode_q_V,
        episode_q_traj_M=episode_q_M,
        representative_episode=rep_ep,
        state_trajectory=state_traj,
        defection_letter=defection_letter,
        defection_agent=defection_agent,
    )


def run_q_simulation_from_letter(
    scenario: str = "canonical",
    start_letter: str = "100",
    episodes: int = 100,
    config: EnvConfig = None,
    seed: int = None,
) -> SimResult:
    """Run Q-learning rollouts beginning from the state at a specific letter.

    The start state is the deterministic latent state immediately before
    processing start_letter. For example, start_letter="125" applies the
    effects of all prior letters, then starts rollouts at L125.
    """
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    if seed is not None:
        import random as _r
        _r.seed(seed)
        np.random.seed(seed)

    start_idx = _letter_index(start_letter)
    start_state = _state_before_letter(scenario, start_idx)
    labels = [l.label for l in LETTERS[start_idx:]]
    n_steps = len(labels)

    env = LiaisonsEnv(scenario=scenario, config=config)
    agent_V = StateQAgent(name="Valmont")
    agent_M = StateQAgent(name="Merteuil")

    sum_cum_V = np.zeros(n_steps)
    sum_cum_M = np.zeros(n_steps)
    sum_q_V = {a: np.zeros(n_steps) for a in ACTIONS}
    sum_q_M = {a: np.zeros(n_steps) for a in ACTIONS}

    for ep in range(episodes):
        env.reset()
        env.state = dict(start_state)
        env.step_idx = start_idx
        cum_V, cum_M = 0.0, 0.0

        for offset in range(n_steps):
            state = dict(env.state)
            a_V = agent_V.act(state, ep, episodes)
            a_M = agent_M.act(state, ep, episodes)
            res = env.step(a_V, a_M)
            next_state = dict(res.state)

            agent_V.update(state, a_V, res.reward_V, next_state, res.done)
            agent_M.update(state, a_M, res.reward_M, next_state, res.done)

            cum_V += res.reward_V
            cum_M += res.reward_M

            sum_cum_V[offset] += cum_V
            sum_cum_M[offset] += cum_M
            for a in ACTIONS:
                sum_q_V[a][offset] += agent_V.values(state)[a]
                sum_q_M[a][offset] += agent_M.values(state)[a]

            if res.done:
                break

    mean_q_V = {a: sum_q_V[a] / episodes for a in ACTIONS}
    mean_q_M = {a: sum_q_M[a] / episodes for a in ACTIONS}
    defection_letter, defection_agent = _find_defection(
        mean_q_V, mean_q_M, threshold=0.03, labels=labels
    )

    return SimResult(
        scenario=scenario,
        episodes=episodes,
        start_letter=LETTERS[start_idx].label,
        start_index=start_idx,
        start_state=start_state,
        letter_labels=labels,
        cum_reward_V=sum_cum_V / episodes,
        cum_reward_M=sum_cum_M / episodes,
        q_traj_V=mean_q_V,
        q_traj_M=mean_q_M,
        state_trajectory=_deterministic_state_trajectory_from(scenario, start_idx, start_state),
        defection_letter=defection_letter,
        defection_agent=defection_agent,
    )


def _find_defection(q_V: Dict[str, np.ndarray], q_M: Dict[str, np.ndarray],
                    threshold: float = 0.03,
                    labels: List[str] = None) -> Tuple[str, str]:
    """Find the first letter where compete Q-value durably overtakes cooperate.

    Returns (letter_label, agent_name). Empty strings if neither agent defects.
    """
    n = len(q_V["cooperate"])
    labels = labels or [l.label for l in LETTERS]
    for i in range(n):
        v_def = q_V["compete"][i] > q_V["cooperate"][i] + threshold
        m_def = q_M["compete"][i] > q_M["cooperate"][i] + threshold
        if m_def and not v_def:
            return labels[i], "Merteuil"
        if v_def and not m_def:
            return labels[i], "Valmont"
        if v_def and m_def:
            v_gap = q_V["compete"][i] - q_V["cooperate"][i]
            m_gap = q_M["compete"][i] - q_M["cooperate"][i]
            return labels[i], "Merteuil" if m_gap > v_gap else "Valmont"
    return "", ""


def _letter_index(label: str) -> int:
    """Resolve a letter label or id to its index."""
    normalized = str(label).upper()
    if normalized.startswith("L"):
        normalized = normalized[1:]

    for i, letter in enumerate(LETTERS):
        if normalized in (letter.label.upper(), letter.id.upper().lstrip("L")):
            return i
    raise ValueError(f"unknown letter: {label}")


def _state_before_letter(scenario: str, start_idx: int) -> Dict[str, float]:
    """Latent state immediately before LETTERS[start_idx] is processed."""
    from scenarios import SCENARIOS
    fn = SCENARIOS[scenario]
    st = dict(INITIAL_STATE)

    for letter in LETTERS[:start_idx]:
        effects, _ = fn(letter)
        for k, v in effects.items():
            if k in st:
                st[k] = max(0.0, min(1.0, st[k] + v))
    return st


def _deterministic_state_trajectory(scenario: str) -> Dict[str, List[float]]:
    """One deterministic pass through the letters to record state evolution."""
    return _deterministic_state_trajectory_from(scenario, 0, dict(INITIAL_STATE))


def _deterministic_state_trajectory_from(
    scenario: str,
    start_idx: int,
    start_state: Dict[str, float],
) -> Dict[str, List[float]]:
    """One deterministic pass from start_idx through the remaining letters."""
    from scenarios import SCENARIOS
    fn = SCENARIOS[scenario]
    st = dict(start_state)
    traj: Dict[str, List[float]] = {k: [st[k]] for k in st}

    for letter in LETTERS[start_idx:]:
        effects, _ = fn(letter)
        for k, v in effects.items():
            if k in st:
                st[k] = max(0.0, min(1.0, st[k] + v))
        for k in st:
            traj[k].append(st[k])

    return traj
