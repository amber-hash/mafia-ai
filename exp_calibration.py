"""
Experiment 3: calibration - are the probabilities real?

    python exp_calibration.py

An agent can rank players perfectly and still emit numbers that mean nothing.
Calibration is the difference between "this player is the most suspicious" and
"this player is 70% likely to be an impostor". The project's whole claim is
about probabilities, so this is the figure that justifies calling it Bayesian.

The reliability diagram: bucket every prediction by its stated probability, and
plot the stated probability against how often those predictions actually came
true. A perfectly calibrated agent sits on the diagonal. Above it means
under-confident, below means over-confident - the dangerous direction.

Expect HeuristicAgent to miss the diagonal: its scores were normalised into
something probability-shaped, but nothing in its construction made them
probabilities. The Bayesian agents should sit close to it. That contrast is the
result, and it is one accuracy alone can never show.
"""

from __future__ import annotations

import argparse

from mafia.baselines import HeuristicAgent, PerPlayerBayesAgent, UniformAgent
from mafia.evaluate import (
    calibration_bins,
    expected_calibration_error,
    living_impostors,
    true_impostors,
)
from mafia.figures import fmt, save_fig, save_table
from mafia.inference import JointBayesAgent
from mafia.logio import load_games


def collect(agent, games):
    """Every (predicted probability, was actually an impostor) pair."""
    pairs = []
    for rec in games:
        truth = true_impostors(rec)
        for pid, p in agent.suspicion(rec.public).items():
            pairs.append((p, pid in truth))
    return pairs


def plot(by_agent, name="calibration"):
    import matplotlib.pyplot as plt
    from mafia.figures import colour_for

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="perfect")

    for agent_name, pairs in by_agent.items():
        rows = calibration_bins(pairs, n_bins=10)
        xs = [r[3] for r in rows]            # mean predicted in the bin
        ys = [r[4] for r in rows]            # observed fraction
        ax1.plot(xs, ys, "o-", label=agent_name, color=colour_for(agent_name))

    ax1.set_xlabel("predicted probability of being an impostor")
    ax1.set_ylabel("observed fraction")
    ax1.set_title("Reliability diagram")
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

    names = list(by_agent)
    ax2.bar(range(len(names)),
            [expected_calibration_error(by_agent[n]) for n in names],
            color=[colour_for(n) for n in names])
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=30, ha="right")
    ax2.set_ylabel("Expected calibration error")
    ax2.set_title("ECE (lower is better)")

    return save_fig(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games.jsonl")
    ap.add_argument("--games", type=int, default=None)
    args = ap.parse_args()

    games = list(load_games(args.data))
    if args.games:
        games = games[:args.games]
    print(f"{len(games)} games\n")

    agents = [UniformAgent(), HeuristicAgent(), PerPlayerBayesAgent(), JointBayesAgent()]
    by_agent, rows = {}, []

    for agent in agents:
        pairs = collect(agent, games)
        by_agent[agent.name] = pairs
        ece = expected_calibration_error(pairs)
        print(f"  {agent.name:<18} ECE {ece:.4f}  ({len(pairs)} predictions)")
        for lo, hi, count, pred, obs in calibration_bins(pairs):
            rows.append({
                "agent": agent.name,
                "bin": f"{lo:.1f}-{hi:.1f}",
                "predictions": count,
                "mean predicted": fmt(pred),
                "observed": fmt(obs),
                "gap": fmt(obs - pred),
            })

    print()
    save_table(rows, "calibration",
               headers=["agent", "bin", "predictions",
                        "mean predicted", "observed", "gap"])
    plot(by_agent)


if __name__ == "__main__":
    main()