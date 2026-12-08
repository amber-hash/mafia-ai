# Mafia AI

An agent that watches a game of Mafia and works out who the impostors are, using only the public record of votes, accusations and eliminations.

The agent keeps an exact Bayesian posterior over every possible pair of impostors (66 pairs in a 12-player game) and updates it after each vote. On 1,000 simulated games it names both impostors 75.4% of the time. A Bayesian model that tracks one probability per player gets 62.2% on the same games, and the joint model's probabilities are also better calibrated (ECE 0.015 against 0.037).

The joint model has a clear weakness. When it plays against bot personalities it was never built to model, it stays confident and gets things wrong, and its log-loss ends up worse than an agent that guesses uniformly. That result is in `results/mismatch.md`.

This was our term project for COMP 3106 (Introduction to Artificial Intelligence) at Carleton University, Fall 2026.

## Quick start

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python demo.py --seed 222 --compare
```

The demo plays one game and prints each player's suspicion as a bar after every round. With `--compare` it shows the joint agent next to the per-player agent. Seed 222 is the case study from the report: by the last round the joint agent has both impostors at 0.90, while the per-player agent is still sitting near the 0.50 base rate.

Other demo flags:

| Flag | Effect |
|---|---|
| `--pause` | Wait for Enter between rounds (useful when presenting) |
| `--hide-roles` | Don't mark the impostors until the game ends |
| `--transcript` | Print a plain text transcript with no inference |
| `--no-color` | Turn off terminal colours |

## The game

Twelve players, two of them impostors. Each round:

1. Night: the impostors eliminate a random living innocent.
2. Accusations: each living player may name one suspect.
3. Voting: every living player votes for someone else. Abstaining isn't allowed.
4. Elimination: the player with the most votes is removed and their role is revealed. Ties are broken with the game's seeded random generator.

Innocents win when both impostors are dead. Impostors win when they equal or outnumber the innocents.

Every bot has one of five personalities (random, follows the most-accused player, follows last round's vote leader, holds grudges, or stays quiet). Impostors follow the same rules with one change: when their rule would have them vote for their partner, they pick someone else 85% of the time. That one deviation is the only signal any agent has to work with. In the logs, impostors vote for their partner at about 0.09 times the rate you'd expect by chance.

## How the agent works

`mafia/inference.py` holds `JointBayesAgent`. It starts with a uniform prior over all 66 impostor pairs. When a player is eliminated and their role revealed, every pair that contradicts the reveal drops to zero. After each vote, every remaining pair is reweighted by how likely that vote was if that pair were the impostors, and the whole distribution is renormalised in log space. A player's suspicion is the total probability of the pairs that include them.

`mafia/likelihood.py` has three versions of the vote likelihood:

- v1 assumes each voter picks uniformly and then applies partner protection.
- v2 averages over the five personalities separately for each vote. This turned out to count the same evidence repeatedly and made the agent overconfident.
- v3 treats each seat's personality as a fixed hidden variable for the whole game. Given the impostor pair, each seat's actions depend only on its own personality, so the sum over all 5^12 personality assignments factorises into one five-term sum per seat. The result is exact and cheap, and it also gives a posterior over each seat's personality (88.6% correct, against 20% chance).

The baselines in `mafia/baselines.py` are `UniformAgent` (the floor), `HeuristicAgent` (hand-written suspicion points) and `PerPlayerBayesAgent` (one probability per player, updated with a mean-field step). The per-player agent uses the same likelihood as v1, so comparing the two isolates what the joint representation adds.

## Results

From `results/ablations.md`, over 1,000 games:

| Agent | Top-k accuracy | Log-loss | Brier | ECE |
|---|---|---|---|---|
| Uniform | 0.500 | 0.510 | 0.184 | 0.000 |
| Heuristic | 0.612 | 0.498 | 0.163 | 0.019 |
| PerPlayerBayes | 0.622 | 0.406 | 0.139 | 0.037 |
| JointBayes v1 | 0.645 | 0.388 | 0.131 | 0.015 |
| JointBayes v2 | 0.640 | 0.395 | 0.134 | 0.028 |
| JointBayes v3 | 0.706 | 0.364 | 0.123 | 0.011 |
| JointBayes (full) | 0.754 | 0.310 | 0.104 | 0.015 |

Top-k accuracy counts a prediction as correct when the k most suspected living players are exactly the k living impostors. Uniform's ECE of 0 doesn't mean much, because it always reports the base rate.

Plots for every experiment are in `figures/`, and the other result tables are in `results/`.

## Reproducing everything

Every game is seeded, and the same seed produces a byte-identical game. We checked this on two machines running different operating systems.

```bash
# 1,000 games, seeds 42 to 1041, written to data/games.jsonl
python run.py --games 1000 --seed 42 --out data/games.jsonl

# sanity statistics on the games
python run.py --stats data/games.jsonl

# score all agents
python run.py --evaluate data/games.jsonl
```

Each experiment script writes a table to `results/` and a plot to `figures/`:

| Script | Question it answers |
|---|---|
| `exp_ablations.py` | Does each part of the model help? |
| `exp_calibration.py` | When an agent says 70%, is it right 70% of the time? |
| `exp_personality.py` | Can the agent tell how each seat plays? |
| `exp_casestudy.py` | Which single game best shows what the joint model can represent? |
| `exp_mismatch.py` | What happens against bot personalities the model doesn't describe? |
| `exp_sweep.py` | How do results change as the 85% protection rate varies? |

`exp_ablations.py`, `exp_calibration.py`, `exp_personality.py` and `exp_casestudy.py` read `data/games.jsonl`, so run `run.py` first. `exp_mismatch.py` and `exp_sweep.py` generate their own games from fixed seeds.

## Tests

```bash
python -m pytest -q
```

The suite covers the engine, the inference code, both bot populations and the baselines. It includes a check that the log-space update stays stable over 2,000 votes, where plain multiplication underflows to zero.

## Repository layout

```
mafia/
  state.py         PublicState, SecretTruth, GameRecord
  engine.py        the referee: runs a game from a seed
  players.py       Population A personalities and the bot factory
  players_b.py     Population B, written after the likelihood was frozen
  agents.py        the agent interface and shared helpers
  inference.py     JointBayesAgent
  likelihood.py    the v1, v2 and v3 likelihoods
  baselines.py     Uniform, Heuristic and PerPlayerBayes agents
  evaluate.py      metrics (accuracy, log-loss, Brier, ECE, time to detection) and bootstrap intervals
  stats.py         sanity statistics for a batch of games
  logio.py         read and write games as JSON lines
  figures.py       shared plotting and table helpers
  pretty.py        prints a game as a readable story
demo.py            watch one game round by round
run.py             generate games, check them, score agents
exp_*.py           the six experiments
data/              generated games
results/           result tables (.md and .csv)
figures/           plots
tests/             pytest suite
```

Agents only ever see `PublicState`. `SecretTruth` holds the real roles and each seat's personality, and it's used only for scoring after a game ends, so an agent can't read the answer key even by accident.

## Limitations

- The agent doesn't notice when its model of player behaviour is wrong. Against the held-out personalities its calibration error rises from 0.015 to 0.134.
- The 85% protection rate is read from the bot code, not estimated from data.
- Impostors don't reason about how their votes look to others.
- There's no conversation, only votes and accusations.
- The likelihood assumes exactly two impostors.
- All games are simulated, and we wrote the bots ourselves.

## Authors

- Olivia Petherick: game engine, shared state, joint Bayesian agent and likelihoods, engine and inference tests
- Amber Haswani: bot personalities (both populations), baselines, evaluation and statistics, experiments, figures, demo comparison mode

## References

1. M. Braverman, O. Etesami and E. Mossel. Mafia: A theoretical study of players and coalitions in a partial information environment. The Annals of Applied Probability 18(3), 2008.
2. S. Wang. Optimal strategy in the Werewolf game: A theoretical study. arXiv:2408.17177, 2024.
3. Y. Kano et al. AIWolfDial 2024: Summary of natural language division of 6th International AIWolf Contest. 2nd International AIWolfDial Workshop, 2024.
4. S. Rahimirad et al. Bayesian social deduction with graph-informed language models. arXiv:2506.17788, 2025.