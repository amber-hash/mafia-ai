"""
Experiment 2: model mismatch - the honesty check.

    python exp_mismatch.py --games 400

Every number elsewhere in this project comes from games played by Population A,
the same five personalities the likelihood explicitly models. The agents were
handed the exact process they are trying to invert.

This experiment plays three populations and scores the same agents on each:

    A       the five modelled personalities (in-distribution)
    mixed   half A, half B (partial mismatch)
    B       five personalities written AFTER the likelihood was frozen, none of
            which it models (full mismatch)

What to look for, and what to say about it:

  Accuracy will fall. That is expected and not interesting on its own.

  CALIBRATION is the interesting part. An agent that degrades honestly becomes
  LESS certain when its model is wrong - accuracy drops but log-loss and ECE
  hold up. An agent that degrades badly stays confident and is simply wrong,
  which shows up as log-loss rising past the uninformed baseline.

  Whether the simpler agent is MORE robust. A model that assumes less has less
  to be wrong about. If PerPlayerBayes degrades more gracefully than JointBayes,
  that is a real finding and belongs in the report, not a result to bury.
"""

from __future__ import annotations

import argparse

from mafia.baselines import HeuristicAgent, PerPlayerBayesAgent, UniformAgent
from mafia.engine import play_game
from mafia.evaluate import evaluate
from mafia.figures import fmt, save_fig, save_table
from mafia.inference import JointBayesAgent
from mafia.players import bot_factory
from mafia.players_b import bot_factory_b, bot_factory_mixed

POPULATIONS = [
    ("A (modelled)", bot_factory),
    ("mixed", bot_factory_mixed),
    ("B (held out)", bot_factory_b),
]


def agents():
    return [UniformAgent(), HeuristicAgent(), PerPlayerBayesAgent(), JointBayesAgent()]


def plot(table, name="mismatch"):
    """Log-loss across the three populations, with the uninformed floor marked.

    Log-loss rather than accuracy, because the point of the figure is confidence,
    not ranking: an agent crossing above the Uniform line is being confidently
    wrong, which is worse than knowing nothing.
    """
    import matplotlib.pyplot as plt
    from mafia.figures import colour_for

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    labels = [p[0] for p in POPULATIONS]
    x = range(len(labels))

    for agent_name, series in table.items():
        ax1.plot(x, [s["accuracy"] for s in series], "o-",
                 label=agent_name, color=colour_for(agent_name))
        ax2.plot(x, [s["log_loss"] for s in series], "o-",
                 label=agent_name, color=colour_for(agent_name))

    ax1.set_ylabel("Top-k accuracy"); ax1.set_title("Accuracy under mismatch")
    ax2.set_ylabel("Log-loss"); ax2.set_title("Confidence under mismatch (lower better)")
    for ax in (ax1, ax2):
        ax.set_xticks(list(x)); ax.set_xticklabels(labels)
        ax.set_xlabel("bot population")
    ax1.legend(fontsize=8)
    return save_fig(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed", type=int, default=9000,
                    help="deliberately different from the training games")
    args = ap.parse_args()

    table: dict[str, list[dict]] = {}
    rows = []

    for label, factory in POPULATIONS:
        games = [play_game(args.seed + i, factory) for i in range(args.games)]
        rounds = sum(g.public.round for g in games) / len(games)
        print(f"\n--- Population {label}: {rounds:.2f} rounds/game ---")

        for agent in agents():
            res = evaluate(agent, games, with_timing=False)
            table.setdefault(res.agent, []).append(
                {"accuracy": res.accuracy, "log_loss": res.log_loss, "ece": res.ece}
            )
            rows.append({
                "population": label,
                "agent": res.agent,
                "top-k accuracy": fmt(res.accuracy),
                "log-loss": fmt(res.log_loss),
                "Brier": fmt(res.brier),
                "ECE": fmt(res.ece),
            })
            print(f"  {res.agent:<18} acc {res.accuracy:.3f}  "
                  f"logloss {res.log_loss:.3f}  ECE {res.ece:.3f}")

    print()
    save_table(rows, "mismatch",
               headers=["population", "agent", "top-k accuracy",
                        "log-loss", "Brier", "ECE"])
    plot(table)

    # State the degradation plainly, so the report does not have to eyeball it.
    print("\n  Degradation from Population A to Population B:")
    floor_b = table.get("Uniform", [{}, {}, {}])[-1].get("log_loss")
    for agent_name, series in table.items():
        if agent_name == "Uniform":
            continue
        d_acc = series[-1]["accuracy"] - series[0]["accuracy"]
        d_ll = series[-1]["log_loss"] - series[0]["log_loss"]
        flag = ""
        if floor_b is not None and series[-1]["log_loss"] > floor_b:
            flag = "  <-- now WORSE than knowing nothing"
        print(f"    {agent_name:<18} accuracy {d_acc:+.3f}   log-loss {d_ll:+.3f}{flag}")


if __name__ == "__main__":
    main()