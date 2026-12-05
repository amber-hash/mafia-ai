"""
Experiment 6: can the agent work out HOW each seat plays?

    python exp_personality.py --games 300

A free second result. The v3 likelihood treats each seat's personality as a
fixed unknown and sums over the five possibilities exactly, which means a
posterior over personalities falls out of the same arithmetic that produces the
role posterior (inference.personality_posterior).

`secret.bot_types` records which personality actually sat in each seat, so we
can score it. The agent is never given that - it is used only as the answer key,
exactly like true_roles.

Why it is worth reporting:

  * It is a second measurable claim from one model, at no extra cost.
  * It is a direct check that v3 is doing what it claims. If personality
    identification were at chance, the v3 machinery would be adding nothing
    beyond v2 and the accuracy gain would need another explanation.
  * The per-personality breakdown is interesting in itself. Expect QuietBot and
    BandwagonerBot to be easy (neither ever accuses, which is a loud signal) and
    RandomBot to be hard, because random behaviour is consistent with anything.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from mafia.figures import fmt, save_fig, save_table
from mafia.inference import JointBayesAgent, personality_posterior
from mafia.likelihood import PERSONALITIES
from mafia.logio import load_games


def plot(per_type, overall, chance, name="personality"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    names = list(PERSONALITIES)
    vals = [per_type.get(n, 0.0) for n in names]
    ax.bar(range(len(names)), vals, color="#3b7dd8")
    ax.axhline(chance, color="#999", ls=":", label=f"chance ({chance:.2f})")
    ax.axhline(overall, color="#1a6b4a", ls="--", label=f"overall ({overall:.2f})")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("identified correctly")
    ax.set_title("Recovering each seat's personality from its actions alone")
    ax.legend(fontsize=8)
    return save_fig(fig, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games.jsonl")
    ap.add_argument("--games", type=int, default=300)
    args = ap.parse_args()

    games = list(load_games(args.data))[:args.games]
    print(f"{len(games)} games\n")

    right = Counter()
    total = Counter()
    confusion = defaultdict(Counter)
    mean_prob_on_truth = defaultdict(list)

    for rec in games:
        post = personality_posterior(rec.public)
        for seat, dist in post.items():
            actual = rec.secret.bot_types[seat]
            if actual not in PERSONALITIES:
                continue                     # a Population B game: skip
            guess = max(dist, key=dist.get)
            total[actual] += 1
            confusion[actual][guess] += 1
            mean_prob_on_truth[actual].append(dist.get(actual, 0.0))
            if guess == actual:
                right[actual] += 1

    if not total:
        print("No Population A seats found - was this file generated with bot_factory?")
        return

    chance = 1.0 / len(PERSONALITIES)
    overall = sum(right.values()) / sum(total.values())

    rows = []
    for name in PERSONALITIES:
        n = total.get(name, 0)
        if not n:
            continue
        acc = right[name] / n
        probs = mean_prob_on_truth[name]
        rows.append({
            "personality": name,
            "seats": n,
            "identified": fmt(acc),
            "mean P(correct)": fmt(sum(probs) / len(probs)),
            "most confused with": (confusion[name].most_common(2)[1][0]
                                   if len(confusion[name]) > 1 else "-"),
        })
        print(f"  {name:<18} {acc:.3f}  ({n} seats)")

    print(f"\n  overall {overall:.3f}   chance {chance:.3f}")
    print()
    save_table(rows, "personality")
    plot({r["personality"]: float(r["identified"]) for r in rows}, overall, chance)

    if overall <= chance + 0.02:
        print("  WARNING: at chance. v3 is not learning personalities, so the "
              "accuracy gain over v2 needs another explanation.")


if __name__ == "__main__":
    main()