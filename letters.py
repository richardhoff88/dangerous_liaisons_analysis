"""
Letter events from Dangerous Liaisons (Parts 3-4).

Each letter is an observation both agents see. It applies deltas to the
shared state vector and issues immediate rewards to Valmont (V) and Merteuil (M).

The `pivot` flag marks Letter 125 — the structural turning point where
Valmont's seduction succeeds (nominal win condition) but his genuine
sentiment for Tourvel emerges and corrupts the cooperative equilibrium.

The `terminal` flag marks Letter 153 — the formal declaration of war.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Letter:
    id: str
    label: str
    effects: Dict[str, float]
    reward: Dict[str, float]
    description: str = ""
    pivot: bool = False
    terminal: bool = False


LETTERS = [
    Letter(
        id="L100", label="100",
        effects={"tourvel_resist": +0.25, "info_asym": +0.15, "trust": -0.05},
        reward={"V": -0.40, "M": +0.05},
        description="Presidente escapes. Valmont deploys valet as spy.",
    ),
    Letter(
        id="L102", label="102",
        effects={"tourvel_resist": -0.20, "valmont_sentiment": +0.10,
                 "info_asym": +0.10, "trust": -0.05},
        reward={"V": +0.35, "M": 0.0},
        description="Tourvel confesses love. Valmont withholds from Merteuil.",
    ),
    Letter(
        id="L106", label="106-110",
        effects={"trust": -0.05, "cecile_compliance": +0.15},
        reward={"V": -0.10, "M": +0.10},
        description="Merteuil corrects Valmont's overconfidence. Collaboration on Cécile.",
    ),
    Letter(
        id="L113", label="113",
        effects={"trust": -0.10, "info_asym": +0.05, "rep_valmont": -0.20},
        reward={"V": -0.25, "M": +0.15},
        description="Merteuil signals Valmont's declining Paris reputation.",
    ),
    Letter(
        id="L115", label="115",
        effects={"trust": -0.20, "info_asym": +0.25},
        reward={"V": +0.10, "M": -0.20},
        description="Valmont withholds Tourvel/Rosemonde letters. Claims social superiority.",
    ),
    Letter(
        id="L125", label="125", pivot=True,
        effects={"tourvel_resist": -0.50, "valmont_sentiment": +0.55, "trust": -0.05},
        reward={"V": +0.80, "M": +0.20},
        description="Valmont seduces Tourvel — nominal win. Genuine sentiment emerges.",
    ),
    Letter(
        id="L127", label="127",
        effects={"trust": -0.20, "merteuil_suspicion": +0.40},
        reward={"V": +0.80, "M": -0.60},
        description="Merteuil refuses to grant reward; suspects Valmont's affection is real.",
    ),
    Letter(
        id="L129", label="129",
        effects={"trust": -0.05, "valmont_denial": +0.30},
        reward={"V": -0.10, "M": -0.05},
        description="Valmont denies love for Tourvel; appeals to old partnership.",
    ),
    Letter(
        id="L134", label="134",
        effects={"trust": -0.15, "merteuil_suspicion": +0.20},
        reward={"V": -0.20, "M": +0.05},
        description="Merteuil convinced Valmont is deluding himself.",
    ),
    Letter(
        id="L136", label="136",
        effects={"tourvel_resist": +0.80, "valmont_sentiment": -0.10, "rep_valmont": -0.30},
        reward={"V": -0.60, "M": +0.15},
        description="Tourvel discovers Valmont's infidelity. Relationship ends.",
    ),
    Letter(
        id="L141", label="141",
        effects={"trust": -0.20, "merteuil_suspicion": +0.15},
        reward={"V": -0.30, "M": -0.05},
        description="Merteuil unmoved by Valmont's persistence.",
    ),
    Letter(
        id="L151", label="151",
        effects={"trust": -0.25, "danceny_entangle": +0.50, "info_asym": +0.20},
        reward={"V": -0.40, "M": -0.10},
        description="Valmont suspects Merteuil is sleeping with Danceny.",
    ),
    Letter(
        id="L152", label="152",
        effects={"trust": -0.30, "merteuil_suspicion": +0.10},
        reward={"V": -0.60, "M": +0.05},
        description="Merteuil formally refuses the promised reward.",
    ),
    Letter(
        id="L153", label="153", terminal=True,
        effects={"trust": -1.0},
        reward={"V": -0.80, "M": -0.80},
        description="Declaration of war. Mutual demise follows.",
    ),
]


INITIAL_STATE = {
    "tourvel_resist": 0.70,
    "valmont_sentiment": 0.0,
    "info_asym": 0.0,
    "trust": 0.80,
    "rep_valmont": 0.70,
    "cecile_compliance": 0.30,
    "merteuil_suspicion": 0.0,
    "valmont_denial": 0.0,
    "danceny_entangle": 0.0,
}
