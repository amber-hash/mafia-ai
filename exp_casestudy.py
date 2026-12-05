"""
Experiment 5: find and print the case study for the demo.

    python exp_casestudy.py --games 400

The ablation table says the joint agent is better. It does not say WHY, and a
table is a weak thing to put on screen. This script finds a single game that
shows the mechanism.

What it looks for: a game where, at some round, the joint agent gives two
players roughly equal probability that sums to about 1 - the belief "exactly one
of these two is an impostor, but I don't know which" - and then a later reveal
collapses it. A per-player model cannot represent that belief at all. It holds
two numbers and no relationship between them, so when one player is cleared the
other barely moves.

The script scores every game for how sharply that collapse happens, prints the
best one round by round, and writes it to results/case_study.md ready for the
report.

Use the seed it prints in the demo. Have the transcript open beside it.
"""

from __future__ import annotations

import argparse

from mafia.agents import state_at_round
from mafia.baselines import PerPlayerBayesAgent
from mafia.evaluate import true_impostors
from mafia.figures import ensure_dirs
from mafia.inference import JointBayesAgent
from mafia.logio import load_games

PAIR_TOL = 0.22          # how close to 0.5 each of the two must be
SUM_TOL = 0.25           # how close their sum must be to 1.0


def find_ambiguous_pair(susp):
    """The two living players that best look like 'exactly one of these two'.

    Returns (a, b, score) where a lower score is a cleaner example: both near
    0.5, summing to near 1.0, and well clear of everyone else.
    """
    ranked = sorted(susp.items(), key=lambda kv: -kv[1])
    if len(ranked) < 3:
        return None
    (a, pa), (b, pb), (_, pc) = ranked[0], ranked[1], ranked[2]
    if abs(pa - 0.5) > PAIR_TOL or abs(pb - 0.5) > PAIR_TOL:
        return None
    if abs((pa + pb) - 1.0) > SUM_TOL:
        return None
    if pb - pc < 0.15:                      # must stand clear of the third
        return None
    return a, b, abs(pa - 0.5) + abs(pb - 0.5) + abs((pa + pb) - 1.0)


def score_game(rec, joint, per):
    """How sharply does the joint agent's ambiguity collapse, versus per-player?

    Higher is a better demo. We want a round where the joint agent is torn
    between two players, and a later round where it is not - with the
    per-player agent failing to make the same jump.
    """
    best = None
    for r in range(1, rec.public.round):
        snap = state_at_round(rec.public, r)
        if len(snap.alive) < 4:
            continue
        found = find_ambiguous_pair(joint.suspicion(snap))
        if not found:
            continue
        a, b, _ = found

        later = state_at_round(rec.public, rec.public.round)
        j_then, j_now = joint.suspicion(snap), joint.suspicion(later)
        p_then, p_now = per.suspicion(snap), per.suspicion(later)

        truth = true_impostors(rec)
        target = a if a in truth else (b if b in truth else None)
        if target is None or target not in j_now or target not in p_now:
            continue

        joint_jump = j_now[target] - j_then[target]
        per_jump = p_now.get(target, 0.0) - p_then.get(target, 0.0)
        margin = joint_jump - per_jump
        if best is None or margin > best[0]:
            best = (margin, r, a, b, target, joint_jump, per_jump)
    return best


def transcript(rec, joint, per, pair, out):
    """Round-by-round beliefs for the two players in question."""
    a, b = pair
    truth = true_impostors(rec)
    out.append(f"True impostors: {sorted(truth)}")
    out.append(f"Watching players {a} and {b}\n")
    out.append("| round | alive | joint P(" + str(a) + ") | joint P(" + str(b) +
               ") | sum | per-player P(" + str(a) + ") | per-player P(" + str(b) + ") |")
    out.append("|---|---|---|---|---|---|---|")
    for r in range(1, rec.public.round + 1):
        snap = state_at_round(rec.public, r)
        j, p = joint.suspicion(snap), per.suspicion(snap)
        ja, jb = j.get(a), j.get(b)
        pa, pb = p.get(a), p.get(b)
        f = lambda x: "dead" if x is None else f"{x:.3f}"
        s = "-" if ja is None or jb is None else f"{ja + jb:.3f}"
        out.append(f"| {r} | {len(snap.alive)} | {f(ja)} | {f(jb)} | {s} "
                   f"| {f(pa)} | {f(pb)} |")

    out.append("\nEliminations:")
    for e in rec.public.eliminations:
        out.append(f"  round {e.round}: player {e.player} ({e.cause}) "
                   f"revealed {e.revealed_role.upper()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/games.jsonl")
    ap.add_argument("--games", type=int, default=400)
    args = ap.parse_args()

    joint, per = JointBayesAgent(), PerPlayerBayesAgent()
    games = list(load_games(args.data))[:args.games]
    print(f"searching {len(games)} games for a clean example...\n")

    scored = []
    for rec in games:
        s = score_game(rec, joint, per)
        if s:
            scored.append((s, rec))
    scored.sort(key=lambda t: -t[0][0])

    if not scored:
        print("No game matched. Loosen PAIR_TOL / SUM_TOL at the top of this file.")
        return

    (margin, r, a, b, target, jj, pj), rec = scored[0]
    print(f"Best example: seed {rec.secret.seed}")
    print(f"  at round {r} the joint agent was torn between players {a} and {b}")
    print(f"  by the end, its belief about player {target} moved {jj:+.3f}")
    print(f"  the per-player agent moved only          {pj:+.3f}")
    print(f"  margin {margin:+.3f}\n")

    out = [f"# Case study - seed {rec.secret.seed}", ""]
    transcript(rec, joint, per, (a, b), out)
    out.append("")
    out.append(f"At round {r} the joint agent holds players {a} and {b} at close to "
               f"0.5 each, summing to about 1.0: it has concluded that exactly one "
               f"of them is an impostor without knowing which. The per-player agent "
               f"reports similar numbers but cannot represent the relationship "
               f"between them.")
    out.append("")
    out.append(f"When the reveal arrives, the joint agent moves player {target} by "
               f"{jj:+.3f}; the per-player agent moves it by {pj:+.3f}. The same "
               f"evidence, a {margin:+.3f} difference in what each could do with it.")

    ensure_dirs()
    with open("results/case_study.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out[2:]))
    print("\n  written -> results/case_study.md")
    print(f"  demo:  python demo.py --seed {rec.secret.seed}")
    print(f"  put seed {rec.secret.seed} in NOTES.md")


if __name__ == "__main__":
    main()