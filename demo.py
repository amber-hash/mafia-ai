from __future__ import annotations

import argparse
import sys

from mafia.agents import living_impostors, state_at_round
from mafia.baselines import PerPlayerBayesAgent
from mafia.engine import play_game
from mafia.inference import JointBayesAgent
from mafia.players import bot_factory
from mafia.pretty import game_to_text
from mafia.state import IMPOSTOR

BAR_WIDTH = 24
RULE = "─"


# --- Colour -------------------------------------------------------------------

class Palette:
    """ANSI colours, switched off when the output is not a terminal."""

    def __init__(self, enabled: bool):
        self.on = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def dim(self, t):    return self._wrap("2", t)
    def bold(self, t):   return self._wrap("1", t)
    def red(self, t):    return self._wrap("31", t)
    def green(self, t):  return self._wrap("32", t)
    def yellow(self, t): return self._wrap("33", t)
    def blue(self, t):   return self._wrap("34", t)


def bar(p: float, width: int = BAR_WIDTH) -> str:
    """A text bar. Uses a half block so small probabilities are still visible."""
    full = int(p * width)
    half = 1 if (p * width - full) >= 0.5 else 0
    return "█" * full + "▌" * half + "·" * (width - full - half)


# --- Rendering ----------------------------------------------------------------

def render_round(rec, r, pal, agents, reveal):
    """Everything that happened in round r, then what the agent(s) now believe."""
    pub = rec.public
    truth = {i for i, role in enumerate(rec.secret.true_roles) if role == IMPOSTOR}

    header = f" ROUND {r} "
    pad = (72 - len(header)) // 2
    print("\n" + pal.dim(RULE * pad) + pal.bold(header) + pal.dim(RULE * (72 - pad - len(header))))

    for e in pub.eliminations:
        if e.round != r or e.cause != "night":
            continue
        print(f"  {pal.red('Night')}  player {e.player} was killed "
              f"({e.revealed_role})")

    accs = [a for a in pub.accusations if a.round == r]
    if accs:
        print("  " + pal.yellow("Accuse") + " " +
              ", ".join(f"{a.accuser}→{a.target}" for a in accs))

    votes = [v for v in pub.votes if v.round == r]
    if votes:
        print("  " + pal.blue("Vote") + "   " +
              ", ".join(f"{v.voter}→{v.target}" for v in votes))

    for e in pub.eliminations:
        if e.round != r or e.cause != "vote":
            continue
        tag = pal.red("IMPOSTOR") if e.revealed_role == IMPOSTOR else pal.green("INNOCENT")
        print(f"  {pal.bold('Out')}    player {e.player} was voted out — {tag}")

    snap = state_at_round(pub, r)
    if not snap.alive:
        return

    k = living_impostors(snap)
    print(pal.dim(f"\n  belief after round {r}   "
                  f"({len(snap.alive)} alive, {k} impostor{'s' if k != 1 else ''} left)"))

    beliefs = {name: agent.suspicion(snap) for name, agent in agents}
    primary = beliefs[agents[0][0]]
    order = sorted(snap.alive, key=lambda p: -primary.get(p, 0.0))

    if len(agents) > 1:
        names = "".join(f"{n:<34}" for n, _ in agents)
        print(pal.dim(f"        {names}"))

    for pid in order:
        row = f"  {pid:>3}  "
        for name, _ in agents:
            p = beliefs[name].get(pid, 0.0)
            b = bar(p)
            if reveal and pid in truth:
                b = pal.red(b)
            elif p >= 0.75:
                b = pal.yellow(b)
            row += f"{b} {p:.3f}   "
        if reveal and pid in truth:
            row += pal.red("← impostor")
        print(row)


def render_reasoning(rec, r, pal, n_show=5):
    """Open up the posterior: show the leading HYPOTHESES, not just the marginals.

    This is the part the bars cannot show. A per-player number like P(1) = 0.610
    is not a belief the agent holds directly - it is a SUM over every pair that
    contains player 1. Printing the pairs makes that visible, and makes it
    obvious why a model with one number per player cannot represent the same
    thing.
    """
    from mafia.inference import posterior

    snap = state_at_round(rec.public, r)
    if len(snap.alive) < 3:
        return
    worlds, probs = posterior(snap, model="v3", use_accusations=True)
    ranked = sorted(zip(worlds, probs), key=lambda t: -t[1])
    truth = {i for i, role in enumerate(rec.secret.true_roles) if role == IMPOSTOR}

    # What the agent thought one round ago, so we can show movement.
    before = {}
    if r > 1:
        pw, pp = posterior(state_at_round(rec.public, r - 1),
                           model="v3", use_accusations=True)
        before = dict(zip(pw, pp))

    print(pal.dim(f"\n  why — leading hypotheses ({len(worlds)} pairs considered)"))
    for pair, prob in ranked[:n_show]:
        was = before.get(pair)
        move = ""
        if was is not None:
            d = prob - was
            arrow = "\u2191" if d > 0.005 else ("\u2193" if d < -0.005 else " ")
            move = pal.dim(f"  {arrow}{abs(d):.3f}")
        label = "{" + ", ".join(str(x) for x in pair) + "}"
        b = bar(prob, 16)
        if set(pair) == truth:
            b, label = pal.red(b), pal.red(label)
        print(f"    {label:<10} {b} {prob:.3f}{move}")

    # Decompose the leading player's marginal into the pairs that build it.
    lead = max(snap.alive, key=lambda q: sum(pr for w, pr in zip(worlds, probs) if q in w))
    parts = sorted(((w, pr) for w, pr in zip(worlds, probs) if lead in w),
                   key=lambda t: -t[1])
    total = sum(pr for _, pr in parts)
    shown = " + ".join(f"{pr:.3f} from {{{', '.join(str(x) for x in w)}}}"
                       for w, pr in parts[:3])
    print(pal.dim(f"    P(player {lead}) = {total:.3f} = {shown} + …"))
    print(pal.dim("    a sum over pairs, which is what a per-player model cannot hold"))


def summary(rec, pal, agents):
    truth = sorted(i for i, role in enumerate(rec.secret.true_roles) if role == IMPOSTOR)
    print("\n" + pal.dim(RULE * 72))
    print(pal.bold("  Answer key"))
    print(f"  impostors : {pal.red(str(truth))}")
    print(f"  winner    : {rec.secret.winner}")
    print(f"  seats     : " + ", ".join(
        f"{i}={t.replace('Bot','')}" for i, t in enumerate(rec.secret.bot_types)))

    final = rec.public
    print()
    for name, agent in agents:
        susp = agent.suspicion(final)
        k = living_impostors(final)
        picked = sorted(sorted(susp.items(), key=lambda kv: -kv[1])[:k])
        got = {p for p, _ in picked} == (set(truth) & set(final.alive))
        mark = pal.green("correct") if got else pal.red("wrong")
        guess = ", ".join(f"{p} ({v:.2f})" for p, v in picked)
        print(f"  {name:<16} top-{k}: {guess}   {mark}")


def main():
    ap = argparse.ArgumentParser(description="Watch the inference agent work.")
    ap.add_argument("--seed", type=int, default=222,
                    help="222 is the case study from NOTES.md")
    ap.add_argument("--compare", action="store_true",
                    help="show the per-player agent alongside the joint one")
    ap.add_argument("--explain", action="store_true",
                    help="also show the leading impostor-pair hypotheses")
    ap.add_argument("--pause", action="store_true",
                    help="wait for Enter between rounds (for presenting)")
    ap.add_argument("--hide-roles", action="store_true",
                    help="do not mark the impostors until the end")
    ap.add_argument("--transcript", action="store_true",
                    help="plain week-1 text transcript, no inference")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()

    pal = Palette(not args.no_color and sys.stdout.isatty())
    rec = play_game(args.seed, bot_factory)

    if args.transcript:
        print(game_to_text(rec, reveal=not args.hide_roles))
        return

    agents = [("JointBayes", JointBayesAgent())]
    if args.compare:
        agents.append(("PerPlayerBayes", PerPlayerBayesAgent()))

    n = len(rec.public.alive) + len(rec.public.eliminations)
    print(pal.bold(f"\n  Mafia — seed {args.seed}") +
          pal.dim(f"   {n} players, 2 impostors, "
                  f"{rec.public.round} rounds"))
    print(pal.dim("  The agent sees votes, accusations and reveals. "
                  "It never sees a role until it is announced."))

    for r in range(1, rec.public.round + 1):
        render_round(rec, r, pal, agents, reveal=not args.hide_roles)
        if args.explain:
            render_reasoning(rec, r, pal)
        if args.pause and r < rec.public.round:
            try:
                input(pal.dim("\n  [Enter]"))
            except (EOFError, KeyboardInterrupt):
                break

    summary(rec, pal, agents)
    print()


if __name__ == "__main__":
    main()