"""
Experiment 1: the main ablation table.

    python exp_ablations.py --games 1000

Every agent over the SAME games, so any difference in the numbers is the agent
and not the luck of the draw. This is the table the report is built on.

Each row removes exactly one thing from the full model, which is what makes it
an ablation rather than a list:

    Uniform           no reasoning at all (the floor)
    Heuristic         hand-written scores instead of probability
    PerPlayerBayes    correct Bayes, but players assumed INDEPENDENT
    JointBayes-v1     joint posterior, uniform likelihood
    JointBayes-v2     + personality rules, re-averaged per vote
    JointBayes-v3     + personality fixed per seat and summed over exactly
    JointBayes        + accusations as evidence (the full model)

Read it as two separate comparisons:

  PerPlayerBayes vs JointBayes-v1  isolates the JOINT REPRESENTATION, since
                                   both use the same uniform likelihood.
  v1 vs v2 vs v3                   isolates the LIKELIHOOD, holding the joint
                                   representation fixed.
"""

from __future__ import annotations

import argparse

from mafia.baselines import HeuristicAgent, PerPlayerBayesAgent, UniformAgent
from mafia.evaluate import evaluate
from mafia.figures import fmt, fmt_ci, save_fig, save_table
from mafia.inference import JointBayesAgent
from mafia.logio import load_games


def build_agents():
    """The ladder, from no reasoning to the full model."""
    return [
        UniformAgent(),
        HeuristicAgent(),
        PerPlayerBayesAgent(),
        JointBayesAgent(model="v1"),
        JointBayesAgent(model="v2", use_accusations=False),
        JointBayesAgent(model="v3", use_accusations=False),
        JointBayesAgent(model="v3", use_accusations=True),
    ]


def plot(results, name="ablations"):
    """Two panels: accuracy with error bars, and log-loss. Lower log-loss is better,
    so the two panels point in opposite directions and must be labelled clearly."""
    import matplotlib.pyplot as plt
    from mafia.figures import colour_for

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    names = [r.agent for r in results]
    x = range(len(results))

    acc = [r.accuracy for r in results]
    lo = [r.accuracy - r.accuracy_ci[0] for r in results]
    hi = [r.accuracy_ci[1] - r.accuracy for r in results]
    ax1.bar(x, acc, yerr=[lo, hi], capsize=3,
            color=[colour_for(n) for n in names])
    ax1.set_ylabel("Top-k accuracy")
    ax1.set_title("Identifying both impostors (higher is better)")

    ax2.bar(x, [r.log_loss for r in results],
            color=[colour_for(n) for n in names])
    ax2.set_ylabel("Log-loss")
    ax2.set_title("Quality of the probabilities (LOWER is better)")

    for ax in (ax1, ax2):
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=30, ha="right")

    return save_fig(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games.jsonl")
    ap.add_argument("--games", type=int, default=None, help="cap, for a quick run")
    ap.add_argument("--timing", action="store_true",
                    help="also compute time-to-detection (several times slower)")
    args = ap.parse_args()

    games = list(load_games(args.data))
    if args.games:
        games = games[:args.games]
    rounds = sum(g.public.round for g in games) / len(games)
    print(f"{len(games)} games, {rounds:.2f} rounds on average\n")

    rows, results = [], []
    for agent in build_agents():
        res = evaluate(agent, games, with_timing=args.timing)
        results.append(res)
        rows.append({
            "agent": res.agent,
            "top-k accuracy": fmt(res.accuracy),
            "95% CI": fmt_ci(res.accuracy_ci),
            "log-loss": fmt(res.log_loss),
            "Brier": fmt(res.brier),
            "ECE": fmt(res.ece),
            "detection round": fmt(res.mean_detection_round, 2),
        })
        print(f"  {res.agent:<18} acc {res.accuracy:.3f}  "
              f"logloss {res.log_loss:.3f}  ECE {res.ece:.3f}")

    print()
    save_table(rows, "ablations")
    plot(results)

    # The two comparisons the report actually claims.
    by = {r.agent: r for r in results}
    if "PerPlayerBayes" in by and "JointBayes-v1" in by:
        d = by["PerPlayerBayes"].log_loss - by["JointBayes-v1"].log_loss
        print(f"\n  joint representation alone (v1 vs per-player): "
              f"log-loss {d:+.4f}")
    if "JointBayes-v1" in by and "JointBayes" in by:
        d = by["JointBayes-v1"].log_loss - by["JointBayes"].log_loss
        print(f"  likelihood improvements (v1 vs full):          log-loss {d:+.4f}")


if __name__ == "__main__":
    main()