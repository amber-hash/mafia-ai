"""
Experiment 4: how much does the result depend on how carefully impostors hide?

    python exp_sweep.py --games 200

Partner protection is the only signal in the game. An impostor about to vote for
their partner picks someone else instead, with probability p. Everything every
agent knows comes from that one deviation.

So: what happens as p changes?

    p = 0.0   impostors behave exactly like innocents. There is NO signal, and
              every agent should collapse to the uninformed baseline. If one
              does not, it is finding structure that is not there, which means
              a bug or leakage.
    p = 0.85  the project's default.
    p = 1.0   impostors NEVER vote for their partner. A single vote then rules
              a pair out completely, so the problem becomes close to trivial.

Two curves are drawn, and the gap between them is the interesting part:

    "agent knows p"   the agent is told the true value (an oracle)
    "agent assumes .85"  the agent uses 0.85 whatever the bots actually do

The second is the realistic case: in any real application the parameter would
be estimated, not known. The gap measures how much a wrong parameter costs, and
it is the honest answer to "what if your 0.85 is wrong?" at the demo.
"""

from __future__ import annotations

import argparse

from mafia.baselines import UniformAgent
from mafia.engine import play_game
from mafia.evaluate import evaluate
from mafia.figures import fmt, save_fig, save_table
from mafia.inference import JointBayesAgent
from mafia.players import PERSONALITIES

LEVELS = [0.0, 0.25, 0.5, 0.65, 0.85, 0.95, 1.0]
ASSUMED = 0.85


def factory_with_protection(prot: float):
    """A bot factory whose bots protect their partner with probability `prot`."""
    def factory(player_id, is_impostor, partner, rng):
        return rng.choice(PERSONALITIES)(rng, partner_protection=prot)
    return factory


def plot(levels, known, assumed, floor, name="sweep"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.plot(levels, [k["accuracy"] for k in known], "o-",
             color="#1a6b4a", label="agent knows p")
    ax1.plot(levels, [a["accuracy"] for a in assumed], "s--",
             color="#d08a3e", label=f"agent assumes {ASSUMED}")
    ax1.axhline(floor, color="#999", ls=":", label="uninformed floor")
    ax1.set_ylabel("Top-k accuracy")
    ax1.set_title("Accuracy vs how carefully impostors hide")

    ax2.plot(levels, [k["log_loss"] for k in known], "o-",
             color="#1a6b4a", label="agent knows p")
    ax2.plot(levels, [a["log_loss"] for a in assumed], "s--",
             color="#d08a3e", label=f"agent assumes {ASSUMED}")
    ax2.set_ylabel("Log-loss")
    ax2.set_title("Log-loss (lower is better)")

    for ax in (ax1, ax2):
        ax.set_xlabel("partner protection p used by the bots")
        ax.legend(fontsize=8)

    return save_fig(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7000)
    args = ap.parse_args()

    known, assumed, rows = [], [], []

    for p in LEVELS:
        games = [play_game(args.seed + i, factory_with_protection(p))
                 for i in range(args.games)]

        oracle = evaluate(JointBayesAgent(protection=max(p, 1e-6)),
                          games, with_timing=False)
        fixed = evaluate(JointBayesAgent(protection=ASSUMED),
                         games, with_timing=False)
        floor = evaluate(UniformAgent(), games, with_timing=False)

        known.append({"accuracy": oracle.accuracy, "log_loss": oracle.log_loss})
        assumed.append({"accuracy": fixed.accuracy, "log_loss": fixed.log_loss})
        rows.append({
            "protection p": p,
            "knows p: accuracy": fmt(oracle.accuracy),
            "knows p: log-loss": fmt(oracle.log_loss),
            f"assumes {ASSUMED}: accuracy": fmt(fixed.accuracy),
            f"assumes {ASSUMED}: log-loss": fmt(fixed.log_loss),
            "uninformed accuracy": fmt(floor.accuracy),
        })
        print(f"  p={p:<5} knows p: acc {oracle.accuracy:.3f}  |  "
              f"assumes {ASSUMED}: acc {fixed.accuracy:.3f}  |  "
              f"floor {floor.accuracy:.3f}")

    print()
    save_table(rows, "sweep")
    floor_mid = evaluate(UniformAgent(),
                         [play_game(args.seed + i, factory_with_protection(0.85))
                          for i in range(args.games)],
                         with_timing=False).accuracy
    plot(LEVELS, known, assumed, floor_mid)

    print(f"\n  At p=0 the agent should match the floor "
          f"({known[0]['accuracy']:.3f} vs {rows[0]['uninformed accuracy']}). "
          f"A large gap there means it is finding signal that does not exist.")


if __name__ == "__main__":
    main()