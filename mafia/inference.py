"""
The joint Bayesian agent (Student A, weeks 2 and 3).

Instead of one number per player, this keeps one probability for every possible
impostor pair ("world"). With 8 players and 2 impostors there are 28 worlds, so
exact inference is cheap.

    A1  enumerate_worlds      list every pair, prior 1/28 each
    A2  apply_hard_evidence   revealed roles zero out impossible worlds
    A3  likelihood.py         P(vote | world)
    A4  update_on_votes       multiply in each vote's likelihood (a Bayes filter)
    A5  log-space throughout  add log-likelihoods, renormalise with log-sum-exp
    A6  marginals             per-player suspicion = sum of worlds containing them

Week 3 adds three likelihood models, chosen with JointBayesAgent(model=...):

    v1  every voter picks uniformly, then protects their partner (week 2)
    v2  each vote averages over the five personalities' rules, separately per vote
    v3  each SEAT has one fixed, unknown personality, summed over exactly

Why v3 is exact and not EM. Tracking (world, personality of every seat) jointly
looks like 66 * 5^12 = 16 billion states. But given the world, a seat's actions
depend only on that seat's own personality (everything else they react to is
the observed public history). So the sum over all 5^12 assignments factorises
into one small sum per seat:

    P(record | world) = prod over seats s of
                        sum over personalities k of (1/5) * prod over s's actions P(action | world, k)

That is 66 worlds * 12 seats * 5 personalities, which is instant. The posterior
over each seat's personality falls out of the same numbers (personality_posterior).

v2 is the same formula with the sum and the product swapped: it re-averages over
personalities for EVERY action, as if the seat's personality were redrawn each
time. That counts the same evidence about a seat over and over.

The agent is stateless: every call rebuilds the posterior from the PublicState.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Optional, Sequence

from .engine import N_IMPOSTORS
from .likelihood import (
    PARTNER_PROTECTION,
    PERSONALITIES,
    accusation_distribution,
    base_vote_distribution,
    partner_in_world,
    protected_prob,
    vote_log_likelihood,
)
from .state import IMPOSTOR, Accusation, PublicState, Vote

try:                                    # Student B's shared contract (mafia/agents.py)
    from .agents import Agent
except ImportError:                     # not pushed yet: fall back so this file still runs
    Agent = object

World = tuple[int, ...]
NEG_INF = -math.inf
MODELS = ("v1", "v2", "v3")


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


# --- Week 3: actions as events, scored under each personality ----------------

@dataclass(frozen=True)
class Action:
    """One thing a seat did (or chose not to do), with what it could see at the time."""
    seat: int
    kind: str                         # "vote" or "accuse"
    target: Optional[int]             # None = stayed silent in the accusation phase
    round: int
    alive: frozenset[int]
    votes_seen: tuple[Vote, ...]
    accusations_seen: tuple[Accusation, ...]


def public_actions(public: PublicState, use_accusations: bool) -> list[Action]:
    """Every scored action in the record.

    Votes always. With use_accusations, also every living seat's accusation-phase
    choice in each round that reached a vote, INCLUDING silence: "this seat
    never accuses" is the best clue that it is QuietBot or BandwagonerBot.
    """
    out = []
    for r in sorted({v.round for v in public.votes}):
        alive = alive_when_voting(public, r)
        earlier_votes = tuple(v for v in public.votes if v.round < r)
        if use_accusations:
            earlier_accs = tuple(a for a in public.accusations if a.round < r)
            made = {a.accuser: a.target for a in public.accusations if a.round == r}
            for seat in sorted(alive):
                out.append(Action(seat, "accuse", made.get(seat), r, alive,
                                  earlier_votes, earlier_accs))
        accs_now = tuple(a for a in public.accusations if a.round <= r)
        for v in public.votes:
            if v.round == r:
                out.append(Action(v.voter, "vote", v.target, r, alive,
                                  earlier_votes, accs_now))
    return out


def _safe_log(p: float) -> float:
    return math.log(p) if p > 0 else NEG_INF


def action_log_likelihoods(action: Action, protection: float) -> list[dict]:
    """For each personality: {partner -> log P(action | partner, personality)}.

    A world only matters to a single action through one thing: who the actor's
    partner is (None if the actor is innocent in that world). So compute the
    handful of possible values once, and let every world look its value up.
    """
    seat, alive = action.seat, action.alive
    partners = [None] + [p for p in alive if p != seat]
    out = []
    for k in PERSONALITIES:
        if action.kind == "vote":
            q = base_vote_distribution(k, seat, alive, action.round,
                                       action.votes_seen, action.accusations_seen)
            protected = True
        else:
            q, protected = accusation_distribution(k, seat, alive, action.round,
                                                   action.votes_seen,
                                                   action.accusations_seen)
        if not protected or action.target is None:
            lp = _safe_log(q.get(action.target, 0.0))
            out.append({p: lp for p in partners})
        else:
            out.append({p: _safe_log(protected_prob(q, action.target, seat, p,
                                                    alive, protection))
                        for p in partners})
    return out


def _actor_partner(action: Action, world: World) -> Optional[int]:
    """The actor's partner in this world, or None if innocent or the partner is dead."""
    p = partner_in_world(action.seat, world)
    return p if p in action.alive else None


def seat_loglik_table(worlds: Sequence[World], live: Sequence[bool],
                      actions: Sequence[Action], protection: float):
    """table[w][seat][k] = sum over that seat's actions of log P(action | world w, k)."""
    n_k = len(PERSONALITIES)
    table = [dict() for _ in worlds]
    for a in actions:
        per_k = action_log_likelihoods(a, protection)
        for wi, w in enumerate(worlds):
            if not live[wi]:
                continue
            row = table[wi].setdefault(a.seat, [0.0] * n_k)
            partner = _actor_partner(a, w)
            for k in range(n_k):
                row[k] += per_k[k][partner]
    return table


def update_v2(worlds, logp, actions, protection):
    """Per-action mixture: average the five personalities afresh for every action."""
    logp = list(logp)
    log_w = -math.log(len(PERSONALITIES))
    for a in actions:
        per_k = action_log_likelihoods(a, protection)
        for wi, w in enumerate(worlds):
            if logp[wi] == NEG_INF:
                continue
            partner = _actor_partner(a, w)
            logp[wi] += logsumexp([log_w + d[partner] for d in per_k])
    return normalise(logp)


def update_v3(worlds, logp, table):
    """Per-seat mixture: each seat's personality is fixed, summed over exactly."""
    logp = list(logp)
    log_w = -math.log(len(PERSONALITIES))
    for wi in range(len(worlds)):
        if logp[wi] == NEG_INF:
            continue
        for row in table[wi].values():
            logp[wi] += logsumexp([log_w + x for x in row])
    return normalise(logp)


def posterior(public: PublicState,
              n_impostors: int = N_IMPOSTORS,
              protection: float = PARTNER_PROTECTION,
              use_votes: bool = True,
              model: str = "v1",
              use_accusations: bool = False) -> tuple[list[World], list[float]]:
    """The full joint posterior: (worlds, probabilities summing to 1)."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    worlds = enumerate_worlds(n_players_in(public), n_impostors)
    logp = log_uniform_prior(worlds)                              # A1
    logp = normalise(apply_hard_evidence(worlds, logp, public))  # A2
    if use_votes:
        if model == "v1":
            logp = update_on_votes(worlds, logp, public, protection)
        else:
            actions = public_actions(public, use_accusations)
            if model == "v2":
                logp = update_v2(worlds, logp, actions, protection)
            else:
                live = [lp != NEG_INF for lp in logp]
                table = seat_loglik_table(worlds, live, actions, protection)
                logp = update_v3(worlds, logp, table)
    return worlds, [math.exp(lp) for lp in logp]


def personality_posterior(public: PublicState,
                          n_impostors: int = N_IMPOSTORS,
                          protection: float = PARTNER_PROTECTION,
                          use_accusations: bool = True) -> dict[int, dict[str, float]]:
    """P(seat s is personality k | public record), for every seat that acted.

    Exact under v3: average, over worlds, of each seat's personality posterior
    within that world, weighted by the world's posterior probability.
    """
    worlds = enumerate_worlds(n_players_in(public), n_impostors)
    logp = normalise(apply_hard_evidence(worlds, log_uniform_prior(worlds), public))
    live = [lp != NEG_INF for lp in logp]
    table = seat_loglik_table(worlds, live, public_actions(public, use_accusations),
                              protection)
    world_logp = update_v3(worlds, logp, table)

    out: dict[int, list[float]] = {}
    for wi in range(len(worlds)):
        if world_logp[wi] == NEG_INF:
            continue
        pw = math.exp(world_logp[wi])
        for seat, row in table[wi].items():
            z = logsumexp(row)
            acc = out.setdefault(seat, [0.0] * len(PERSONALITIES))
            for k, x in enumerate(row):
                acc[k] += pw * math.exp(x - z)
    return {seat: dict(zip(PERSONALITIES, probs)) for seat, probs in sorted(out.items())}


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
    """Tracks a probability for every impostor pair, reports per-player suspicion.

    model="v3", use_accusations=True is the full model. The others exist for the
    ablation table: v1 and v2 are the earlier likelihoods, and use_votes=False
    is hard evidence only (which is mathematically identical to UniformAgent).
    """

    name = "JointBayes"

    def __init__(self, n_impostors: int = N_IMPOSTORS,
                 protection: float = PARTNER_PROTECTION,
                 use_votes: bool = True,
                 model: str = "v3",
                 use_accusations: bool = True):
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {model!r}")
        self.n_impostors = n_impostors
        self.protection = protection
        self.use_votes = use_votes
        self.model = model
        self.use_accusations = use_accusations and model != "v1"
        # Distinct names so the results table can tell the variants apart.
        if not use_votes:
            self.name = "JointBayes-hard"
        elif (model, self.use_accusations) != ("v3", True):
            self.name = f"JointBayes-{model}" + ("+acc" if self.use_accusations else "")

    def posterior(self, public: PublicState) -> tuple[list[World], list[float]]:
        return posterior(public, self.n_impostors, self.protection, self.use_votes,
                         self.model, self.use_accusations)

    def suspicion(self, public: PublicState) -> dict[int, float]:
        worlds, probs = self.posterior(public)
        return marginals(worlds, probs, public.alive)

    def personalities(self, public: PublicState) -> dict[int, dict[str, float]]:
        return personality_posterior(public, self.n_impostors, self.protection,
                                     self.use_accusations)