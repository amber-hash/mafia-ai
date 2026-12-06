"""
Batch runner (Student B owns this file).

Generate games:
    python run.py --games 1000 --seed 42 --out data/games.jsonl

Check they look sane:
    python run.py --stats data/games.jsonl

Score the agents against each other:
    python run.py --evaluate data/games.jsonl

Seeds are the game numbers: with --seed 42 and --games 1000, the games use
seeds 42..1041. Same arguments always produce the same file, byte for byte,
which is what makes every experiment in the report reproducible.
"""

from __future__ import annotations

import argparse

from mafia.baselines import HeuristicAgent, PerPlayerBayesAgent, UniformAgent
from mafia.engine import play_game
from mafia.inference import JointBayesAgent
from mafia.logio import count_games, save_games
from mafia.players import bot_factory


def generate(n_games: int, seed: int, out: str) -> None:
    """Play n_games and stream them to disk."""
    def games():
        for i in range(n_games):
            if i and i % 200 == 0:
                print(f"  {i}/{n_games}", flush=True)
            yield play_game(seed + i, bot_factory)

    written = save_games(games(), out)
    print(f"wrote {written} games to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate or analyse Mafia games.")
    ap.add_argument("--games", type=int, default=1000, help="how many games")
    ap.add_argument("--seed", type=int, default=42, help="first seed")
    ap.add_argument("--out", default="data/games.jsonl", help="output file")
    ap.add_argument("--stats", metavar="FILE", help="print sanity stats and exit")
    ap.add_argument("--evaluate", metavar="FILE", help="score the agents and exit")
    ap.add_argument("--impostors", type=int, default=2,
                    help="how many impostors the games were played with")
    args = ap.parse_args()

    if args.stats:
        from mafia.stats import print_summary
        print_summary(args.stats)
        return

    if args.evaluate:
        from mafia.evaluate import compare
        print(f"{count_games(args.evaluate)} games in {args.evaluate}\n")
        compare(
            [UniformAgent, HeuristicAgent, PerPlayerBayesAgent, JointBayesAgent],
            args.evaluate,
            n_impostors=args.impostors,
        )
        return

    generate(args.games, args.seed, args.out)


if __name__ == "__main__":
    main()