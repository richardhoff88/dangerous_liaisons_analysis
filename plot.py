"""
Plotting utilities for the Liaisons simulation.

Four canonical plots:
    plot_rewards       — cumulative reward per letter for V and M
    plot_state         — latent state variable trajectories (other characters)
    plot_qvalues       — cooperate vs compete Q-values over time
    plot_scenarios     — overlay multiple scenarios' cumulative rewards

All plots use matplotlib only. No seaborn or external themes.
"""

from itertools import cycle
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from letters import LETTERS
from simulate import SimResult


FONT_FAMILY = "Courier"
MONOSPACE_FALLBACKS = [
    FONT_FAMILY,
    "Courier New",
    "Courier Prime",
    "Menlo",
    "Monaco",
    "Consolas",
    "DejaVu Sans Mono",
]
LINE_PALETTE = [
    "#72a0d4",
    "#3d96d6",
    "#a684c8",
    "#7c589f",
    "#5a1f8a",
    "#280941",
    "#2825d0",
]
PIVOT_COLOR = "#181f76"
TITLE_SIZE = 24
LABEL_SIZE = 20
TICK_SIZE = 16
LEGEND_SIZE = 16
ANNOTATION_SIZE = 16


plt.rcParams.update({
    "font.family": "monospace",
    "font.monospace": MONOSPACE_FALLBACKS,
    "font.weight": "bold",
    "font.size": TICK_SIZE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
})


def _bold_axis_text(ax):
    """Apply bold weight to text objects created after rcParams defaults."""
    ax.title.set_fontweight("bold")
    ax.title.set_fontsize(TITLE_SIZE)
    ax.xaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(LABEL_SIZE)
    ax.yaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontsize(LABEL_SIZE)
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontweight("bold")
        text.set_fontsize(TICK_SIZE)
    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            text.set_fontweight("bold")
            text.set_fontsize(LEGEND_SIZE)
    for text in ax.texts:
        text.set_fontweight("bold")
        text.set_fontsize(ANNOTATION_SIZE)
    return ax


def plot_rewards(result: SimResult, ax=None, title: str = None):
    """Cumulative reward for both agents per letter."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))

    x = np.arange(len(result.letter_labels))

    ax.plot(x, result.cum_reward_V, color=LINE_PALETTE[0], marker="o", lw=2,
            label="Valmont", markersize=4)
    ax.plot(x, result.cum_reward_M, color=LINE_PALETTE[4], marker="s", lw=2, ls="--",
            label="Merteuil", markersize=4)

    pivot_idx = next((i for i, l in enumerate(LETTERS) if l.pivot), None)
    if pivot_idx is not None:
        ax.axvline(pivot_idx, color=PIVOT_COLOR, lw=1, ls=":", alpha=0.7)
        ax.text(pivot_idx + 0.1, ax.get_ylim()[1] * 0.95, "L125 pivot",
                color=PIVOT_COLOR, fontsize=ANNOTATION_SIZE, va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(result.letter_labels, rotation=0)
    ax.set_xlabel("Letter")
    ax.set_ylabel("Cumulative reward")
    ax.set_title(title or f"Cumulative reward — {result.scenario}")
    ax.axhline(0, color="#888", lw=0.5)
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.15)
    return _bold_axis_text(ax)


def plot_state(result: SimResult, ax=None, title: str = None):
    """Latent state variables across the letter sequence."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))

    labels = ["start"] + result.letter_labels
    x = np.arange(len(labels))

    series = [
        ("tourvel_resist", "Tourvel resistance", LINE_PALETTE[0], "-"),
        ("valmont_sentiment", "Valmont sentiment", LINE_PALETTE[1], "--"),
        ("cecile_compliance", "Cécile compliance", LINE_PALETTE[2], ":"),
        ("trust", "V-M trust", LINE_PALETTE[3], "-"),
        ("danceny_entangle", "Danceny entanglement", LINE_PALETTE[4], "-."),
    ]
    for key, lbl, color, ls in series:
        if key in result.state_trajectory:
            ax.plot(x, result.state_trajectory[key], color=color, lw=1.8,
                    ls=ls, marker="o", markersize=3, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=TICK_SIZE)
    ax.set_xlabel("Letter")
    ax.set_ylabel("Value")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title or f"State variables — {result.scenario}")
    ax.legend(loc="best", frameon=False, fontsize=LEGEND_SIZE)
    ax.grid(True, alpha=0.15)
    return _bold_axis_text(ax)


def plot_qvalues(result: SimResult, ax=None, title: str = None):
    """Q-values for cooperate vs compete actions over time, both agents."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4.5))

    x = np.arange(len(result.letter_labels))

    ax.plot(x, result.q_traj_V["cooperate"], color=LINE_PALETTE[0], lw=2,
            label="Valmont · cooperate")
    ax.plot(x, result.q_traj_V["compete"], color=LINE_PALETTE[2], lw=2, ls="--",
            label="Valmont · compete")
    ax.plot(x, result.q_traj_M["cooperate"], color=LINE_PALETTE[4], lw=2,
            label="Merteuil · cooperate")
    ax.plot(x, result.q_traj_M["compete"], color=LINE_PALETTE[6], lw=2, ls="--",
            label="Merteuil · compete")

    ax.set_xticks(x)
    ax.set_xticklabels(result.letter_labels, rotation=0)
    ax.set_xlabel("Letter")
    ax.set_ylabel("Q-value")
    ax.set_title(title or f"Q-values — {result.scenario}")
    ax.axhline(0, color="#888", lw=0.5)
    ax.legend(loc="best", frameon=False, fontsize=LEGEND_SIZE)
    ax.grid(True, alpha=0.15)
    return _bold_axis_text(ax)


def plot_qvalues_detailed(result: SimResult, agent: str = "V", ax=None):
    """Plot all three Q-values for one agent.

    agent: "V" for Valmont, "M" for Merteuil
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 4.5))

    if agent not in ("V", "M"):
        raise ValueError('agent must be "V" or "M"')

    q = result.episode_q_traj_V if agent == "V" else result.episode_q_traj_M
    source = "representative episode"
    if not q:
        q = result.q_traj_V if agent == "V" else result.q_traj_M
        source = f"rollouts from L{result.start_letter}"

    x = np.arange(len(result.letter_labels))
    name = "Valmont" if agent == "V" else "Merteuil"

    ax.plot(x, q["cooperate"], color=LINE_PALETTE[0], lw=2, label="cooperate")
    ax.plot(x, q["withhold"], color=LINE_PALETTE[2], lw=2, label="withhold", ls=":")
    ax.plot(x, q["compete"], color=LINE_PALETTE[4], lw=2, label="compete", ls="--")

    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min

    for i in range(len(x)):
        if q["compete"][i] > q["cooperate"][i] + 0.02:
            ax.axvline(i, color=LINE_PALETTE[4], lw=1.5, ls=":", alpha=0.7)
            ax.text(i + 0.1, y_min + 0.08 * y_span,
                    f"defection\nL{result.letter_labels[i]}",
                    fontsize=ANNOTATION_SIZE, color=LINE_PALETTE[4], va="bottom")
            break

    ax.set_xticks(x)
    ax.set_xticklabels(result.letter_labels)
    ax.set_title(f"{name} — Q-values ({source})")
    ax.set_xlabel("Letter")
    ax.set_ylabel("Q-value")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.15)
    ax.axhline(0, color="#888", lw=0.5)
    return _bold_axis_text(ax)


def plot_letter_qvalues(result: SimResult, axes=None):
    """Two-panel Q-value plot for both agents from a chosen letter state."""
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    plot_qvalues_detailed(result, agent="V", ax=axes[0])
    plot_qvalues_detailed(result, agent="M", ax=axes[1])
    axes[0].set_xlabel("")
    axes[0].set_xticklabels([])
    axes[0].set_title(f"Valmont — Q rollouts from L{result.start_letter} state")
    axes[1].set_title(f"Merteuil — Q rollouts from L{result.start_letter} state")
    _bold_axis_text(axes[0])
    _bold_axis_text(axes[1])
    return axes


def plot_scenarios(results: Dict[str, SimResult], ax=None, agent: str = "both"):
    """Overlay multiple scenarios' cumulative reward trajectories.

    agent: "V", "M", or "both" (default plots both, V solid and M dashed)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    sample_labels = next(iter(results.values())).letter_labels
    x = np.arange(len(sample_labels))

    for (name, res), color in zip(results.items(), cycle(LINE_PALETTE)):
        if agent in ("V", "both"):
            ax.plot(x, res.cum_reward_V, color=color, lw=2, marker="o", markersize=3,
                    label=f"{name} · V")
        if agent in ("M", "both"):
            ax.plot(x, res.cum_reward_M, color=color, lw=2, ls="--", marker="s",
                    markersize=3, label=f"{name} · M")

    ax.set_xticks(x)
    ax.set_xticklabels(sample_labels, rotation=0)
    ax.set_xlabel("Letter")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("Counterfactual comparison")
    ax.axhline(0, color="#888", lw=0.5)
    ax.legend(loc="best", frameon=False, fontsize=LEGEND_SIZE, ncol=2)
    ax.grid(True, alpha=0.15)
    return _bold_axis_text(ax)


def make_dashboard(result: SimResult, save_path: str = None):
    """Three-panel dashboard for a single scenario."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    plot_rewards(result, ax=axes[0])
    plot_state(result, ax=axes[1])
    plot_qvalues(result, ax=axes[2])
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
