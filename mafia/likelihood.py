"""
The likelihood function (Student A, weeks 2 and 3).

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

That is v1, and it is exact only for RandomBot and QuietBot.

Week 3 (v2) keeps the protection step and replaces the uniform first pick with q(t),
what each personality's own rule would pick before protection:

    P(t = partner) = q(partner) * (1 - p)
    P(t != partner) = q(t) + q(partner) * p / (m - 1)

Substituting q = 1/m gives back the four v1 cases, so v2 is a strict generalisation.
The five q's mirror players.py exactly (see base_vote_distribution).

The file also models accusations (accusation_distribution), because they are the
strongest clue to a seat's personality: QuietBot and BandwagonerBot never accuse,
RandomBot accuses half the time, NaiveBot and GrudgeHolderBot always do.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Collection, Mapping, Optional, Sequence

from .state import Accusation, Vote

PARTNER_PROTECTION = 0.85

# same order and names as players.PERSONALITIES. bot_factory picks one uniformly
PERSONALITIES = ("RandomBot", "NaiveBot", "BandwagonerBot", "GrudgeHolderBot", "QuietBot")
# the "target" of a round where a seat stayed silent
NO_ACCUSATION = None            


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
        # the engine would have raised BotError, so this vote cannot exist.
        raise ValueError(f"Illegal vote {voter} -> {target} for alive set {sorted(alive_at_vote)}")

    m = len(alive_at_vote) - 1                      # legal targets for this voter
    partner = partner_in_world(voter, world)

    if partner is None or partner not in alive_at_vote:
        return 1.0 / m                              # innocent, or nobody to protect

    if m == 1:
        # only the partner is left to vote for, so the reroll has nowhere to go.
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


# =============================================================================
# Week 3: likelihood v2
# =============================================================================

Dist = Mapping[Optional[int], float]        # target (or None) -> probability


def uniform_over(legal: Sequence[int]) -> dict[int, float]:
    return {t: 1.0 / len(legal) for t in legal}


def leaders_or_uniform(counts: Counter, legal: Sequence[int]) -> dict[int, float]:
    """Mirror the bots' "most-counted wins, ties split by rng.choice" rule.

    Ties split the mass EVENLY over the leaders (A4.2). Nobody counted means the
    bot falls back to a uniform pick, exactly as in round 1.
    """
    if not counts:
        return uniform_over(legal)
    top = max(counts.values())
    leaders = [t for t in legal if counts.get(t, 0) == top]
    return {t: (1.0 / len(leaders) if t in leaders else 0.0) for t in legal}


def base_vote_distribution(personality: str, voter: int, alive: Collection[int],
                           round_num: int, votes: Sequence[Vote],
                           accusations: Sequence[Accusation]) -> dict[int, float]:
    """q(t): what this personality's rule picks BEFORE partner protection.

    `votes` and `accusations` are exactly what the bot could see at that moment:
    for a vote, votes from earlier rounds and accusations up to and including
    this round. Each branch mirrors one class in players.py.
    """
    legal = sorted(p for p in alive if p != voter)

    if personality in ("RandomBot", "QuietBot"):
        return uniform_over(legal)

    if personality == "NaiveBot":           # most-accused player, ALL rounds so far
        counts = Counter(a.target for a in accusations
                         if a.target in alive and a.target != voter)
        return leaders_or_uniform(counts, legal)

    if personality == "BandwagonerBot":     # most-voted player, LAST round only
        counts = Counter(v.target for v in votes
                         if v.round == round_num - 1
                         and v.target in alive and v.target != voter)
        return leaders_or_uniform(counts, legal)

    if personality == "GrudgeHolderBot":    # whoever has accused ME most
        counts = Counter(a.accuser for a in accusations
                         if a.target == voter
                         and a.accuser in alive and a.accuser != voter)
        return leaders_or_uniform(counts, legal)

    raise ValueError(f"Unknown personality {personality!r}")


def protected_prob(q: Dist, target: int, voter: int, partner: Optional[int],
                   alive: Collection[int], protection: float = PARTNER_PROTECTION) -> float:
    """P(final target) after protectPartner is applied to a first pick drawn from q."""
    if partner is None or partner not in alive:
        return q.get(target, 0.0)
    m = len(alive) - 1
    if m == 1:                              # nobody else to redirect to
        return q.get(target, 0.0)
    if target == partner:
        return q.get(partner, 0.0) * (1.0 - protection)
    return q.get(target, 0.0) + q.get(partner, 0.0) * protection / (m - 1)


def accusation_distribution(personality: str, voter: int, alive: Collection[int],
                            round_num: int, votes: Sequence[Vote],
                            accusations: Sequence[Accusation]) -> tuple[dict, bool]:
    """Distribution over this seat's accusation (a player id, or None for silence).

    Returns (dist, protected): whether protectPartner applies to it. Mirrors:
        RandomBot       50% silent, else uniform; does NOT call protectPartner
        QuietBot        never accuses (inherits Bot.accuse)
        BandwagonerBot  never accuses (inherits Bot.accuse)
        NaiveBot        accuse = self.vote(view), so its vote rule, protected
        GrudgeHolderBot accuse = self.vote(view), likewise
    `accusations` here are only those from EARLIER rounds: the accusation phase
    sees the snapshot taken before anyone accuses this round.
    """
    legal = sorted(p for p in alive if p != voter)
    if personality in ("QuietBot", "BandwagonerBot"):
        return {NO_ACCUSATION: 1.0}, False
    if personality == "RandomBot":
        d = {t: 0.5 / len(legal) for t in legal}
        d[NO_ACCUSATION] = 0.5
        return d, False
    return base_vote_distribution(personality, voter, alive, round_num,
                                  votes, accusations), True


def vote_likelihood_v2(voter: int, target: int, world: Collection[int],
                       alive_at_vote: Collection[int], personality: str,
                       round_num: int, votes: Sequence[Vote],
                       accusations: Sequence[Accusation],
                       protection: float = PARTNER_PROTECTION) -> float:
    """P(voter voted for target | world, this seat's personality)."""
    q = base_vote_distribution(personality, voter, alive_at_vote, round_num,
                               votes, accusations)
    return protected_prob(q, target, voter, partner_in_world(voter, world),
                          alive_at_vote, protection)