# Dangerous Liaisons — RL Simulation

A multi-agent reinforcement learning simulation of the Vicomte de Valmont
and the Marquise de Merteuil as Q-learning agents across Letters 100–153
of Laclos's epistolary novel.

This is the companion code for "Reward Corruption in a Fictional Literary
Multi-Agent System" (Hoffmann, 2026). See `CITATION.cff` for citation
metadata.

## Quick start

```bash
pip install -r requirements.txt
python run.py
```

This produces a `figures/` directory: one dashboard and Q-value rollout
plot per scenario, three cross-scenario comparison plots, and (in
`figures/archive/`) the full set of per-letter Q-value rollout panels for
every scenario. Figures are build artifacts, not source — delete `figures/`
and rerun `run.py` to regenerate them at any time.

## File layout

| File | Purpose |
|------|---------|
| `letters.py` | Letter event data: effects on state vector and base rewards |
| `scenarios.py` | Counterfactual scenario functions (canonical + 6 alternatives) |
| `environment.py` | Multi-agent Markov game; latent-state and action reward shaping |
| `agents.py` | Tabular Q-learning agents with epsilon-greedy exploration |
| `simulate.py` | Episode runner; collects mean trajectories across episodes |
| `plot.py` | Matplotlib plotting utilities |
| `run.py` | Main entry point; runs all scenarios and saves figures |

## The model

**State vector** tracks 9 latent variables: Tourvel's resistance, Valmont's
sentiment for Tourvel, V↔M trust, info asymmetry, Valmont's reputation,
Cécile's compliance, Merteuil's suspicion, Valmont's denial, Danceny
entanglement.

**Actions** per agent per turn: `cooperate`, `withhold`, `compete`.

**Rewards** have three layers:
1. *Base rewards* hardcoded per letter from narrative judgment
2. *Latent-state shaping* — Valmont is penalized by his own sentiment and
   Merteuil's suspicion; Merteuil gains from Valmont's sentiment, low trust,
   and Danceny entanglement.
3. *Action consequences* — cooperate repairs trust, withhold builds private
   information and suspicion, and compete exploits low-trust/adversarial states
   while damaging the partner and altering the next latent state.

## Counterfactual scenarios

| Scenario | What changes |
|----------|--------------|
| `canonical` | Baseline — letters play out as written |
| `valmont_admits` | At L129, Valmont admits genuine love for Tourvel instead of denying |
| `merteuil_accepts` | At L127, Merteuil honors the contract and grants the reward |
| `exit_early` | Both treat L125 as terminal; downstream effects damped 10× |
| `valmont_no_withhold` | Valmont shares Tourvel/Rosemonde letters at L115 |
| `merteuil_no_danceny` | Merteuil doesn't take Danceny as a parallel lover |
| `counterfactual_no_sentiment_transfer` | Section 6's pivot analysis — at L127, `valmont_sentiment` is fully reset instead of persisting, removing the sentiment-driven reward transfer from Valmont to Merteuil described in Section 5 |

## Extending

**Add a new letter event**: append to `LETTERS` in `letters.py`.

**Add a new counterfactual**: write a function in `scenarios.py` that takes
a `Letter` and returns modified `(effects, reward)` dicts; register it in
`SCENARIOS`.

**Tune the model**: adjust `EnvConfig` parameters in `environment.py` —
`sentiment_weight`, `jealousy_weight`, `trust_decay_boost`, `suspicion_penalty`.

**Change agent learning**: edit `QAgent` in `agents.py` — alpha, epsilon
schedule, initial Q-values (the cooperative prior).

## Analysis questions answered

- When does cooperation collapse? → check `defection_letter` in `SimResult`
- Can the tragedy be avoided? → compare `survival_label()` across scenarios
- Whose strategy is dominant? → inspect Q-value trajectories in dashboards

## License

MIT — see `LICENSE`.
