"""
The three baseline agents (Student B owns this file).

These exist so that Student A's joint-posterior agent has something to be
measured against. A result is only meaningful relative to something else.

  UniformAgent          - knows nothing. The floor every agent must beat.
  HeuristicAgent        - hand-written suspicion scores. The strawman: it looks
                          plausible and should fail calibration badly.
  PerPlayerBayesAgent   - proper Bayesian updating, but tracking each player
                          INDEPENDENTLY. This is the important one: it is the
                          ablation the project's whole novelty claim rests on.

PARTNER_PROTECTION below must match the value the bots actually use in
players.py. If one changes, change both.
"""

from __future__ import annotations

from .agents import (
    Agent,
    confirmed_roles,
    living_impostors,
    n_players_of,
    normalise,
    odds_to_prob,
    prob_to_odds,
)
from .state import IMPOSTOR, INNOCENT, PublicState

PARTNER_PROTECTION = 0.85

# One sweep, not three - and this is a measured result, not a guess.
#
# Over 300 games, iterating the mean-field update makes the agent steadily
# WORSE calibrated even though its ranking barely moves:
#
#   sweeps   top-k   log-loss   ECE
#     1      0.497    0.4876   0.026
#     2      0.500    0.5008   0.034
#     3      0.500    0.5379   0.058
#     5      0.503    0.6887   0.108
#
# The cause is exactly the assumption this agent is built to expose. Each sweep
# re-reads the same votes and treats them as fresh independent evidence, so
# confidence compounds without any new information arriving. The joint agent
# cannot do this, because it never pretends the two impostors are independent
# in the first place. Worth a paragraph in the report.
MEAN_FIELD_SWEEPS = 1


# --- Shared bookkeeping -------------------------------------------------------

def alive_during_vote(public: PublicState, r: int) -> set[int]:
    """Who was alive when round r's votes were cast.

    Order inside a round is: night kill, then accusations, then votes, then the
    vote elimination. So by voting time in round r, the dead are everyone
    eliminated in an earlier round, plus round r's night victim.
    """
    n = n_players_of(public)
    dead = {
        e.player
        for e in public.eliminations
        if e.round < r or (e.round == r and e.cause == "night")
    }
    return {p for p in range(n) if p not in dead}


# --- 1. The floor -------------------------------------------------------------

class UniformAgent(Agent):
    """No reasoning at all: spread the living impostors evenly over the living.

    This is the number every other agent has to beat. Anything scoring WORSE
    than this is not weakly informative, it is actively broken - it is putting
    probability mass in the wrong places - and we want that caught immediately.
    """

    name = "Uniform"

    def suspicion(self, public: PublicState) -> dict[int, float]:
        k = living_impostors(public, self.n_impostors)
        if not public.alive:
            return {}
        share = k / len(public.alive)
        return {p: float(min(1.0, share)) for p in public.alive}


# --- 2. The strawman ----------------------------------------------------------

class HeuristicAgent(Agent):
    """Hand-written suspicion points, normalised into probabilities at the end.

    This is deliberately the WRONG way to do it. The rules below are the sort
    of thing that sounds sensible if you have never met Bayes' rule:

      +2  voted for someone later revealed INNOCENT   (you got it wrong)
      -2  voted for someone later revealed IMPOSTOR   (you got it right)
      -1  were accused by a revealed IMPOSTOR         (impostors blame innocents)
      +1  never accused anybody                      (lurking)
      +0.4 per round survived                        (impostors tend to survive)

    Its job in the report is to rank players reasonably well and still be
    badly CALIBRATED - the numbers it emits are not real probabilities, because
    nothing in the construction made them so. Showing that gap is a real
    result, because this is what most people would build by instinct.
    """

    name = "Heuristic"

    def suspicion(self, public: PublicState) -> dict[int, float]:
        if not public.alive:
            return {}

        known = confirmed_roles(public)
        scores = {p: 0.4 * public.round for p in public.alive}

        for v in public.votes:
            if v.voter not in scores:
                continue
            role = known.get(v.target)
            if role == INNOCENT:
                scores[v.voter] += 2.0
            elif role == IMPOSTOR:
                scores[v.voter] -= 2.0

        accused_anyone = set()
        for a in public.accusations:
            accused_anyone.add(a.accuser)
            if a.target in scores and known.get(a.accuser) == IMPOSTOR:
                scores[a.target] -= 1.0

        for p in scores:
            if p not in accused_anyone:
                scores[p] += 1.0

        # Hard evidence still beats any heuristic.
        for p, role in known.items():
            if p in scores:
                scores[p] = 0.0 if role == INNOCENT else 99.0

        floor = min(scores.values())
        if floor < 0:                       # shift so nothing is negative
            scores = {p: v - floor for p, v in scores.items()}

        return normalise(scores, living_impostors(public, self.n_impostors))


# --- 3. The important one -----------------------------------------------------

class PerPlayerBayesAgent(Agent):
    """Correct Bayesian updating, under the assumption that players are
    INDEPENDENT of one another.

    This is NOT a weak baseline thrown in to lose. It does the same arithmetic
    as Student A's joint agent - Bayes' rule, in odds form, on real evidence.
    It differs in exactly one respect: it keeps one number per player instead
    of a distribution over impostor PAIRS.

    That one difference is the experiment. Impostors come in pairs, so learning
    something about one tells you something about the other. A per-player model
    cannot represent that relationship, and the gap between this agent's scores
    and A's is precisely the value of being able to.

    ---------------------------------------------------------------------------
    The evidence, and why it has to be approximated here

    The only signal in the game is partner protection: an impostor who is about
    to vote for their partner picks someone else instead, 85% of the time. So a
    vote from v to t is evidence against "v and t are BOTH impostors".

    That is a statement about a pair. This agent cannot hold a belief about a
    pair, so it does the standard approximation - mean-field - and folds the
    other player's current probability into the likelihood as if it were a
    fixed, known quantity.

    With m legal targets and p = P(v is an impostor), the likelihood ratio for
    the target t is:

        P(vote | t impostor)     p*0.15/m + (1-p)/m            1 - 0.85p
        -------------------- = ------------------------- = -------------------
        P(vote | t innocent)    p*(1/m + 0.85/(m(m-1)))     1 + 0.85p/(m-1)
                                 + (1-p)/m

    Read it in plain English: if v is probably an impostor, then v voting for t
    is evidence that t is NOT v's partner - so t becomes LESS suspicious. The
    same argument runs the other way round for v, using t's probability.

    Because each update needs the other player's probability, and that one is
    also being updated, we sweep over the evidence a few times and let the
    numbers settle. That iteration is itself the approximation: the joint agent
    needs no sweeps, because it never has to pretend the two are independent.
    ---------------------------------------------------------------------------
    """

    name = "PerPlayerBayes"

    def suspicion(self, public: PublicState) -> dict[int, float]:
        if not public.alive:
            return {}

        n = n_players_of(public)
        known = confirmed_roles(public)
        k_alive = living_impostors(public, self.n_impostors)

        # --- the prior -------------------------------------------------------
        # Before any evidence, each player is an impostor with probability
        # n_impostors / n_players. The engine really does assign roles at
        # random, so this prior is not a guess - it is exactly right.
        prior = self.n_impostors / n
        prob = {p: prior for p in range(n)}

        # --- hard evidence ---------------------------------------------------
        # An eliminated player's role was announced. That is certainty, not
        # evidence: 0 or 1, and no amount of later voting should move it.
        for p, role in known.items():
            prob[p] = 1.0 if role == IMPOSTOR else 0.0

        # --- soft evidence: the votes ----------------------------------------
        for _ in range(MEAN_FIELD_SWEEPS):
            odds = {p: prob_to_odds(prob[p]) for p in range(n)}

            for v in public.votes:
                living = alive_during_vote(public, v.round)
                m = len(living) - 1                 # legal targets for v
                if m < 2 or v.voter not in living or v.target not in living:
                    continue

                p_voter = prob[v.voter]
                p_target = prob[v.target]
                boost = PARTNER_PROTECTION / (m - 1)

                # Update the TARGET using the voter's probability.
                if v.target not in known:
                    num = 1.0 - PARTNER_PROTECTION * p_voter
                    den = 1.0 + boost * p_voter
                    if num > 0:
                        odds[v.target] *= num / den

                # Update the VOTER using the target's probability.
                if v.voter not in known:
                    num = ((1.0 - PARTNER_PROTECTION) * p_target
                           + (1.0 - p_target) * (1.0 + boost))
                    if num > 0:
                        odds[v.voter] *= num

            new = {p: odds_to_prob(odds[p]) for p in range(n)}
            for p, role in known.items():
                new[p] = 1.0 if role == IMPOSTOR else 0.0
            prob = new

        # --- project back onto the living ------------------------------------
        # The marginals do not automatically sum to the number of impostors
        # still alive, because nothing in independent updating enforces it.
        # Rescaling is one more approximation the joint agent never needs.
        return normalise({p: prob[p] for p in public.alive}, k_alive)


ALL_BASELINES = [UniformAgent, HeuristicAgent, PerPlayerBayesAgent]