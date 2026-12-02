"""
The likelihood function (Student A, week 2).

One question, answered for one vote:

    "If THIS pair were the impostors, how probable was it that player v voted for t?"

This is a model of how the bots generate votes. It mirrors Bot.protectPartner in
players.py:

    1. The bot picks a target uniformly from the m living players other than itself.
    2. If it is an impostor and that pick landed on its partner, it rerolls with
       probability 0.85 onto one of the other m - 1 players (not itself, not partner).

Working that through gives four cases (m = living players other than the voter):

    voter innocent in this world                    -> 1/m
    voter impostor, partner dead                    -> 1/m
    voter impostor, partner alive, t == partner     -> (1 - p) / m
    voter impostor, partner alive, t != partner     -> 1/m + p / (m * (m - 1))

with p = 0.85. The last line is "landed on t directly" (1/m) plus "landed on the
partner, rerolled, and the reroll picked t" (1/m * p * 1/(m-1)).

Exact for RandomBot and QuietBot. Approximate for NaiveBot, BandwagonerBot and
GrudgeHolderBot, whose first pick is not uniform. See NOTES.md.
"""

from __future__ import annotations

import math
from typing import Collection, Optional

PARTNER_PROTECTION = 0.85


def partner_in_world(voter: int, world: Collection[int]) -> Optional[int]:
    """The voter's partner if the voter is an impostor in this world, else None.

    The bots model exactly one partner, so this only makes sense for pairs.
    """
    if voter not in world:
        return None
    others = [p for p in world if p != voter]
    if len(others) != 1:
        raise NotImplementedError(
            "The partner-protection likelihood assumes exactly 2 impostors"
        )
    return others[0]


def vote_likelihood(voter: int,
                    target: int,
                    world: Collection[int],
                    alive_at_vote: Collection[int],
                    protection: float = PARTNER_PROTECTION) -> float:
    """P(voter voted for target | the impostors are exactly `world`).

    alive_at_vote is who was alive when the vote was cast (after that round's
    night kill, before that round's vote elimination).
    """
    if voter not in alive_at_vote or target not in alive_at_vote or target == voter:
        # The engine would have raised BotError, so this vote cannot exist.
        raise ValueError(f"Illegal vote {voter} -> {target} for alive set {sorted(alive_at_vote)}")

    m = len(alive_at_vote) - 1                      # legal targets for this voter
    partner = partner_in_world(voter, world)

    if partner is None or partner not in alive_at_vote:
        return 1.0 / m                              # innocent, or nobody to protect

    if m == 1:
        # Only the partner is left to vote for, so the reroll has nowhere to go.
        # (Can't happen with 8 players: the game is over by then. Kept for safety.)
        return 1.0

    if target == partner:
        return (1.0 - protection) / m
    return 1.0 / m + protection / (m * (m - 1))


def vote_log_likelihood(voter: int,
                        target: int,
                        world: Collection[int],
                        alive_at_vote: Collection[int],
                        protection: float = PARTNER_PROTECTION) -> float:
    """Same as vote_likelihood, in log-space. Returns -inf for an impossible vote."""
    p = vote_likelihood(voter, target, world, alive_at_vote, protection)
    return math.log(p) if p > 0 else -math.inf