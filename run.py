"""
Main entry point: run all scenarios and produce plots.

Usage:
    python run.py                    # runs everything with defaults
    python run.py --episodes 200     # more episodes
    python run.py --seed 42          # reproducible

Outputs PNG files in ./figures/ and prints a summary table.
"""

import argparse
import os
from simulate import run_q_simulation_from_letter, run_simulation
from environment import EnvConfig
from plot import (
    plot_rewards,
    plot_state,
    plot_qvalues,
    plot_qvalues_detailed,
    plot_letter_qvalues,
    plot_scenarios,
    make_dashboard,
)
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sentiment", type=float, default=0.6,
                        help="Valmont sentiment penalty weight")
    parser.add_argument("--jealousy", type=float, default=0.5,
                        help="Merteuil jealousy gain weight")
    parser.add_argument("--outdir", type=str, default="figures")
    parser.add_argument("--q-start-letters", nargs="*",
                        default=["100", "102", "106", "113", "115"],
                        help="Letters whose current latent state should seed Q(state, action) rollouts")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    cfg = EnvConfig(sentiment_weight=args.sentiment, jealousy_weight=args.jealousy)
    scenario_names = ["canonical", "valmont_admits", "merteuil_accepts",
                      "exit_early", "valmont_no_withhold", "merteuil_no_danceny",
                      "counterfactual_no_sentiment_transfer"]
    # Section 6's counterfactual is only meaningful once it diverges from
    # canonical at L127, so also roll out Q-values starting from that state.
    extra_q_start_letters = {"counterfactual_no_sentiment_transfer": ["127"]}

    results = {}
    print(f"\nRunning {len(scenario_names)} scenarios × {args.episodes} episodes each\n")

    for name in scenario_names:
        res = run_simulation(scenario=name, episodes=args.episodes,
                             config=cfg, seed=args.seed)
        results[name] = res

        dash = make_dashboard(res, save_path=os.path.join(args.outdir, f"{name}_dashboard.png"))
        plt.close(dash)

        for agent in ("V", "M"):
            fig, ax = plt.subplots(figsize=(11, 4.5))
            plot_qvalues_detailed(res, agent=agent, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(args.outdir, f"{name}_qvalues_detailed_{agent}.png"),
                        dpi=120, bbox_inches="tight")
            plt.close(fig)

        for letter in args.q_start_letters + extra_q_start_letters.get(name, []):
            q_res = run_q_simulation_from_letter(
                scenario=name,
                start_letter=letter,
                episodes=args.episodes,
                config=cfg,
                seed=args.seed,
            )
            fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
            plot_letter_qvalues(q_res, axes=axes)
            fig.tight_layout()
            fig.savefig(os.path.join(args.outdir, f"{name}_qvalues_from_L{q_res.start_letter}.png"),
                        dpi=120, bbox_inches="tight")
            plt.close(fig)

        print(f"  [{name}] V={res.final_V:+.2f}  M={res.final_M:+.2f}  "
              f"outcome={res.survival_label():<8}  "
              f"defection={res.defection_agent or 'none':>9} at L{res.defection_letter or '—'}")

    fig, ax = plt.subplots(figsize=(11, 6))
    plot_scenarios(results, ax=ax, agent="both")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "_comparison.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_scenarios(results, ax=ax, agent="V")
    ax.set_title("Counterfactual comparison — Valmont's cumulative reward")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "_comparison_V.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_scenarios(results, ax=ax, agent="M")
    ax.set_title("Counterfactual comparison — Merteuil's cumulative reward")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "_comparison_M.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"\nFigures written to {args.outdir}/")
    print("  - <scenario>_dashboard.png  (3-panel: rewards, state, Q-values)")
    print("  - <scenario>_qvalues_detailed_V.png, <scenario>_qvalues_detailed_M.png")
    print("  - <scenario>_qvalues_from_L<letter>.png  (state-action Q rollouts)")
    print("  - _comparison.png           (all scenarios overlaid)")
    print("  - _comparison_V.png, _comparison_M.png  (per-agent overlays)\n")


if __name__ == "__main__":
    main()
