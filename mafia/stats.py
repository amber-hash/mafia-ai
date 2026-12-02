"""
Sanity statistics for a batch of games (Student B owns this file).

This is the health check. It does not evaluate any AI - it asks whether the
GAMES themselves are reasonable. Run it on every new batch before trusting any
result built on top of it.

What to look for:

  Impostor win rate near 0% or 100%  -> the engine or the bots are broken, or
                                        the game is so one-sided that there is
                                        nothing to infer.
  Mean rounds under ~2               -> games end before any evidence builds
                                        up, so the AI has almost nothing to
                                        work from.
  One personality never appearing    -> the factory is not sampling evenly.
"""

from __future__ import annotations

import sys
from collections import Counter

from .logio import load_games
from .state import IMPOSTOR


def summarise(path: str) -> dict:
    """Read a .jsonl file of games and return the headline numbers."""
    n = 0
    wins = Counter()
    rounds = []
    seats = Counter()
    vote_targets = Counter()
    impostor_votes_at_partner = 0
    impostor_votes_total = 0
    chance_partner_sum = 0.0

    for rec in load_games(path):
        n += 1
        wins[rec.secret.winner] += 1
        rounds.append(rec.public.round)
        seats.update(rec.secret.bot_types)

        imps = [i for i, r in enumerate(rec.secret.true_roles) if r == IMPOSTOR]
        n_players = len(rec.public.alive) + len(rec.public.eliminations)
        for v in rec.public.votes:
            vote_targets[v.target] += 1
            if v.voter in imps:
                impostor_votes_total += 1
                if v.target in imps:
                    impostor_votes_at_partner += 1
                # How many legal targets did this voter have? Everyone alive at
                # voting time, minus themselves. Needed for the chance rate.
                dead = {e.player for e in rec.public.eliminations
                        if e.round < v.round
                        or (e.round == v.round and e.cause == "night")}
                m = n_players - len(dead) - 1
                if m > 0:
                    chance_partner_sum += 1.0 / m

    if n == 0:
        raise ValueError(f"{path} contains no games")

    return {
        "games": n,
        "impostor_win_rate": wins[IMPOSTOR + "s"] / n if (IMPOSTOR + "s") in wins
                             else wins["impostors"] / n,
        "mean_rounds": sum(rounds) / n,
        "min_rounds": min(rounds),
        "max_rounds": max(rounds),
        "seat_counts": dict(seats),
        "partner_vote_rate": (impostor_votes_at_partner / impostor_votes_total
                              if impostor_votes_total else 0.0),
        "chance_partner_rate": (chance_partner_sum / impostor_votes_total
                                if impostor_votes_total else 0.0),
        "impostor_votes": impostor_votes_total,
    }


def print_summary(path: str) -> None:
    s = summarise(path)
    print(f"file                : {path}")
    print(f"games               : {s['games']}")
    print(f"impostor win rate   : {s['impostor_win_rate']:.1%}")
    print(f"rounds per game     : mean {s['mean_rounds']:.2f} "
          f"(min {s['min_rounds']}, max {s['max_rounds']})")
    obs = s["partner_vote_rate"]
    chance = s["chance_partner_rate"]
    ratio = obs / chance if chance else float("nan")
    print(f"partner-vote rate   : {obs:.1%} observed vs {chance:.1%} by chance "
          f"(ratio {ratio:.2f})")
    print(f"                      over {s['impostor_votes']} impostor votes.")
    print("                      Ratio should be ~0.15: impostors hit their")
    print("                      partner far less often than chance. THIS is")
    print("                      the signal the AI detects. Near 1.00 means")
    print("                      partner protection is not working.")
    print("personalities seated:")
    for name, count in sorted(s["seat_counts"].items()):
        print(f"  {name:<20} {count}")


if __name__ == "__main__":
    print_summary(sys.argv[1] if len(sys.argv) > 1 else "data/games.jsonl")