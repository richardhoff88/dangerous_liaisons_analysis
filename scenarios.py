"""
Counterfactual scenarios — alternate versions of key letter events.

Each scenario function takes a Letter and returns modified (effects, reward)
dicts. The canonical scenario is the identity transform.

Add new scenarios by registering them in SCENARIOS below.
"""

from copy import deepcopy
from typing import Callable, Dict, Tuple
from letters import Letter


def canonical(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Baseline: letters play out as written in the book."""
    return deepcopy(letter.effects), deepcopy(letter.reward)


def valmont_admits(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual: at L129, instead of denying his love for Tourvel,
    Valmont is honest with Merteuil. Trust recovers slightly; Merteuil's
    suspicion drops. He pays a small reward cost for vulnerability.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id == "L129":
        effects["trust"] = +0.15
        effects["merteuil_suspicion"] = -0.10
        reward["V"] = -0.30
        reward["M"] = +0.10
    if letter.id == "L127":
        effects["trust"] = -0.05
        reward["M"] = +0.05
    return effects, reward


def merteuil_accepts(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual: at L127, Merteuil honors the contract and grants the
    promised reward. Trust spikes positive. Downstream adversarial letters
    have softened dynamics.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id == "L127":
        effects["trust"] = +0.20
        effects["merteuil_suspicion"] = -0.20
        reward["V"] = +0.40
        reward["M"] = +0.40
    if letter.id in ("L134", "L141"):
        effects["trust"] = +0.05
        reward["V"] = +0.05
        reward["M"] = +0.05
    return effects, reward


def exit_early(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual: both agents treat L125 as terminal (the game's stated
    win condition) and stop playing. Downstream effects are damped 10x.
    Tests whether the tragedy is in the rules or in the playing.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id in ("L127", "L129", "L134", "L136", "L141", "L151", "L152", "L153"):
        for k in effects:
            effects[k] = effects[k] * 0.1
        reward["V"] = 0.05
        reward["M"] = 0.05
    return effects, reward


def valmont_no_withhold(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual: Valmont shares the Tourvel/Rosemonde letters at L115
    instead of withholding. Less info asymmetry, more trust.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id == "L115":
        effects["trust"] = +0.05
        effects["info_asym"] = -0.05
        reward["V"] = -0.05
        reward["M"] = +0.10
    return effects, reward


def counterfactual_no_sentiment_transfer(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual analyzed in Section 6 of the paper (Listing 5): at L127,
    Valmont's reciprocal love for Tourvel is fully reset instead of persisting
    into subsequent letters, removing the sentiment-driven per-letter reward
    transfer from Valmont to Merteuil described in Section 5. Base reward and
    all other effects are unchanged from canonical L127; only the sentiment
    reset is added. Tests whether Letter 125 is the point of no return even
    once the sentiment variable stops feeding the reward-shaping functions.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id == "L127":
        effects["valmont_sentiment"] = -0.65
    return effects, reward


def merteuil_no_danceny(letter: Letter) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Counterfactual: Merteuil doesn't take Danceny as a parallel lover.
    Removes the jealousy-driven escalation at L151.
    """
    effects, reward = deepcopy(letter.effects), deepcopy(letter.reward)
    if letter.id == "L151":
        effects["danceny_entangle"] = 0.0
        effects["trust"] = -0.05
        reward["V"] = -0.10
    return effects, reward


SCENARIOS: Dict[str, Callable] = {
    "canonical": canonical,
    "valmont_admits": valmont_admits,
    "merteuil_accepts": merteuil_accepts,
    "exit_early": exit_early,
    "valmont_no_withhold": valmont_no_withhold,
    "merteuil_no_danceny": merteuil_no_danceny,
    "counterfactual_no_sentiment_transfer": counterfactual_no_sentiment_transfer,
}
