"""
The joint Bayesian agent (Student A, week 2).

Instead of one number per player, this keeps one probability for every possible
impostor pair ("world"). With 8 players and 2 impostors there are 28 worlds, so
exact inference is cheap.

    A1  enumerate_worlds      list every pair, prior 1/28 each
    A2  apply_hard_evidence   revealed roles zero out impossible worlds
    A3  likelihood.py         P(vote | world)
    A4  update_on_votes       multiply in each vote's likelihood (a Bayes filter)
    A5  log-space throughout  add log-likelihoods, renormalise with log-sum-exp
    A6  marginals             per-player suspicion = sum of worlds containing them

The agent is stateless: every call rebuilds the posterior from the PublicState.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

from .engine import N_IMPOSTORS
from .likelihood import PARTNER_PROTECTION, vote_log_likelihood
from .state import IMPOSTOR, PublicState

try:                                    # Student B's shared contract (mafia/agents.py)
    from .agents import Agent
except ImportError:                     # not pushed yet: fall back so this file still runs
    Agent = object

World = tuple[int, ...]
NEG_INF = -math.inf


# --- A1: the hypothesis space --------------------------------------------------

def enumerate_worlds(n_players: int, n_impostors: int) -> list[World]:
    """Every possible set of impostors, as sorted tuples. 28 for 8 players / 2 impostors."""
    return list(combinations(range(n_players), n_impostors))


def log_uniform_prior(worlds: Sequence[World]) -> list[float]:
    """Roles are dealt uniformly at random, so each world starts at 1/len(worlds)."""
    return [-math.log(len(worlds))] * len(worlds)


def n_players_in(public: PublicState) -> int:
    """Everyone is either still alive or has been eliminated (never hardcoded)."""
    return len(public.alive) + len(public.eliminations)


# --- A5: log-space helpers ------------------------------------------------------

def logsumexp(xs: Sequence[float]) -> float:
    """log(sum(exp(x))) without underflow: factor out the largest term first."""
    top = max(xs)
    if top == NEG_INF:
        return NEG_INF
    return top + math.log(sum(math.exp(x - top) for x in xs))


def normalise(logp: Sequence[float]) -> list[float]:
    """Shift log-probabilities so exp(logp) sums to 1."""
    z = logsumexp(logp)
    if z == NEG_INF:
        raise ValueError("Every world has probability zero: the evidence is contradictory")
    return [x - z for x in logp]


# --- A2: hard evidence ----------------------------------------------------------

def consistent_with_reveals(world: World, public: PublicState) -> bool:
    """Does this world agree with every role announced at elimination?

    Night victims are covered automatically: they are always revealed innocent.
    """
    members = set(world)
    for e in public.eliminations:
        if (e.revealed_role == IMPOSTOR) != (e.player in members):
            return False
    return True


def apply_hard_evidence(worlds: Sequence[World], logp: Sequence[float],
                        public: PublicState) -> list[float]:
    """Set impossible worlds to log(0) = -inf. Does not renormalise."""
    return [lp if consistent_with_reveals(w, public) else NEG_INF
            for w, lp in zip(worlds, logp)]


# --- A4: the update loop --------------------------------------------------------

def alive_when_voting(public: PublicState, round_num: int) -> frozenset[int]:
    """Who was alive during round `round_num`'s vote.

    Round order is night -> accusations -> votes -> vote elimination, so remove
    everyone who died in an earlier round plus this round's night victim.
    """
    everyone = range(n_players_in(public))
    dead = {e.player for e in public.eliminations
            if e.round < round_num or (e.round == round_num and e.cause == "night")}
    return frozenset(p for p in everyone if p not in dead)


def update_on_votes(worlds: Sequence[World], logp: Sequence[float],
                    public: PublicState,
                    protection: float = PARTNER_PROTECTION) -> list[float]:
    """Add each vote's log-likelihood to every world, renormalising after each vote.

    Renormalising every step isn't required mathematically (the constant cancels),
    but it keeps the numbers near 0 and mirrors "yesterday's posterior is today's prior".
    """
    logp = list(logp)
    alive_cache: dict[int, frozenset[int]] = {}
    for v in public.votes:
        if v.round not in alive_cache:
            alive_cache[v.round] = alive_when_voting(public, v.round)
        alive = alive_cache[v.round]
        logp = [lp if lp == NEG_INF
                else lp + vote_log_likelihood(v.voter, v.target, w, alive, protection)
                for w, lp in zip(worlds, logp)]
        logp = normalise(logp)
    return logp


def posterior(public: PublicState,
              n_impostors: int = N_IMPOSTORS,
              protection: float = PARTNER_PROTECTION,
              use_votes: bool = True) -> tuple[list[World], list[float]]:
    """The full joint posterior: (worlds, probabilities summing to 1)."""
    worlds = enumerate_worlds(n_players_in(public), n_impostors)
    logp = log_uniform_prior(worlds)                       # A1
    logp = normalise(apply_hard_evidence(worlds, logp, public))  # A2
    if use_votes:
        logp = update_on_votes(worlds, logp, public, protection)  # A3-A5
    return worlds, [math.exp(lp) for lp in logp]


# --- A6: marginalise ------------------------------------------------------------

def marginals(worlds: Sequence[World], probs: Sequence[float],
              alive: Sequence[int]) -> dict[int, float]:
    """P(player is an impostor) = sum of P(world) over worlds containing that player."""
    out = {p: 0.0 for p in alive}
    for w, pr in zip(worlds, probs):
        for p in w:
            if p in out:
                out[p] += pr
    return {p: min(1.0, max(0.0, x)) for p, x in out.items()}   # clip float fuzz


# --- The agent ------------------------------------------------------------------

class JointBayesAgent(Agent):
    """Tracks a probability for every impostor pair, reports per-player suspicion."""

    def __init__(self, n_impostors: int = N_IMPOSTORS,
                 protection: float = PARTNER_PROTECTION,
                 use_votes: bool = True):
        self.n_impostors = n_impostors
        self.protection = protection
        self.use_votes = use_votes      # False = hard evidence only (the Fri 27 Nov agent)

    def posterior(self, public: PublicState) -> tuple[list[World], list[float]]:
        return posterior(public, self.n_impostors, self.protection, self.use_votes)

    def suspicion(self, public: PublicState) -> dict[int, float]:
        worlds, probs = self.posterior(public)
        return marginals(worlds, probs, public.alive)