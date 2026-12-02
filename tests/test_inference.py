"""Tests for Student A's joint agent: python -m pytest -q tests/test_inference.py"""

import math
import random

import pytest

from mafia.engine import play_game
from mafia.inference import (
    JointBayesAgent,
    enumerate_worlds,
    log_uniform_prior,
    logsumexp,
    marginals,
    posterior,
)
from mafia.likelihood import vote_likelihood
from mafia.players import QuietBot, RandomBot
from mafia.state import Elimination, PublicState, Vote


# --- helpers --------------------------------------------------------------------

def uniform_vote_factory(pid, is_impostor, partner, rng):
    """Only the two bots whose first pick really is uniform, so the likelihood is exact."""
    return rng.choice([RandomBot, QuietBot])(rng)


def state(alive, votes=(), elims=(), round_num=1):
    return PublicState(alive=tuple(alive), round=round_num, votes=tuple(votes),
                       accusations=(), eliminations=tuple(elims))


def truncate(public, r):
    """The public record as it looked at the end of round r."""
    elims = tuple(e for e in public.eliminations if e.round <= r)
    dead = {e.player for e in elims}
    n = len(public.alive) + len(public.eliminations)
    return PublicState(alive=tuple(p for p in range(n) if p not in dead), round=r,
                       votes=tuple(v for v in public.votes if v.round <= r),
                       accusations=tuple(a for a in public.accusations if a.round <= r),
                       eliminations=elims)


def check_contract(agent, public):
    """Mirror of the contract in the work plan. Swap for B's test_agent_contract once pushed."""
    s = agent.suspicion(public)
    assert set(s) == set(public.alive), "keys must be exactly the living players"
    assert all(0.0 <= x <= 1.0 for x in s.values())
    living_imps = 2 - sum(e.revealed_role == "impostor" for e in public.eliminations)
    assert sum(s.values()) == pytest.approx(living_imps, abs=1e-9)
    assert agent.suspicion(public) == s, "stateless: same input, same output"


# --- A1 -------------------------------------------------------------------------

def test_28_worlds_and_uniform_prior():
    worlds = enumerate_worlds(8, 2)
    assert len(worlds) == 28 == len(set(worlds))
    assert sum(math.exp(lp) for lp in log_uniform_prior(worlds)) == pytest.approx(1.0)


# --- A3: the likelihood must normalise ------------------------------------------

@pytest.mark.parametrize("n_alive", [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("protection", [0.0, 0.5, 0.85, 1.0])
def test_likelihood_sums_to_one_in_every_case(n_alive, protection):
    alive = list(range(n_alive))
    voter = 0
    worlds = [
        (1, 2),                 # voter innocent
        (0, 1),                 # voter impostor, partner 1 alive
        (0, 99),                # voter impostor, partner dead (not in alive)
    ]
    for w in worlds:
        total = sum(vote_likelihood(voter, t, w, alive, protection)
                    for t in alive if t != voter)
        assert total == pytest.approx(1.0), (w, n_alive, protection)


def test_likelihood_values_match_the_plan():
    alive = range(8)                                  # m = 7
    assert vote_likelihood(0, 3, (1, 2), alive) == pytest.approx(1 / 7)
    assert vote_likelihood(0, 1, (0, 1), alive) == pytest.approx(0.15 / 7)
    assert vote_likelihood(0, 3, (0, 1), alive) == pytest.approx(1 / 7 + 0.85 / 42)


def test_likelihood_matches_the_real_bot_by_simulation():
    """Run protectPartner 200k times and compare frequencies to the formula."""
    from mafia.state import PlayerView
    rng = random.Random(0)
    bot = RandomBot(rng)
    public = state(alive=range(8))
    view = PlayerView(id=0, is_impostor=True, partner=1, public=public)
    counts = {t: 0 for t in range(1, 8)}
    n = 200_000
    for _ in range(n):
        counts[bot.vote(view)] += 1
    for t, c in counts.items():
        assert c / n == pytest.approx(vote_likelihood(0, t, (0, 1), range(8)), abs=0.004)


# --- A2: hard evidence ----------------------------------------------------------

def test_revealed_impostor_is_in_every_surviving_world():
    pub = state(alive=[0, 1, 2, 3, 5, 6, 7],
                elims=[Elimination(1, 4, "vote", "impostor")])
    worlds, probs = posterior(pub, use_votes=False)
    alive_worlds = [w for w, p in zip(worlds, probs) if p > 0]
    assert len(alive_worlds) == 7
    assert all(4 in w for w in alive_worlds)


def test_revealed_innocents_appear_in_no_world():
    pub = state(alive=[2, 3, 4, 5, 6, 7],
                elims=[Elimination(1, 0, "night", "innocent"),
                       Elimination(1, 1, "vote", "innocent")])
    worlds, probs = posterior(pub, use_votes=False)
    assert all(p == 0 for w, p in zip(worlds, probs) if 0 in w or 1 in w)
    assert sum(probs) == pytest.approx(1.0)
    s = JointBayesAgent(use_votes=False).suspicion(pub)
    assert all(x == pytest.approx(2 / 6) for x in s.values())


# --- the demo idea: anti-correlation ----------------------------------------------

def test_revealing_one_impostor_points_at_the_partner():
    """Knowing about one impostor tells you about the other.

    Over five rounds player 4 votes for everyone except player 6. On its own that
    barely moves anyone. Once 4 is revealed as an impostor, those votes become
    "4 kept avoiding 6", which is exactly what protectPartner does, so 6 jumps.
    """
    others = [0, 1, 2, 3, 5, 7]
    votes = [Vote(r, 4, others[(r - 1) % 6]) for r in range(1, 6)]
    before = JointBayesAgent().suspicion(state(alive=range(8), votes=votes, round_num=5))
    after = JointBayesAgent().suspicion(state(
        alive=[0, 1, 2, 3, 5, 6, 7], votes=votes, round_num=5,
        elims=[Elimination(5, 4, "vote", "impostor")]))
    assert max(after, key=after.get) == 6
    assert after[6] > 1 / 7 and after[6] - 1 / 7 > before[6] - 0.25


def test_joint_belief_is_anticorrelated_from_votes_alone():
    """Votes alone create "not both of these" structure that marginals can't hold.

    Players 0 and 1 vote for each other repeatedly. Impostors avoid voting for
    their partner, so the pair (0, 1) is pushed DOWN, even though 0 and 1 each
    individually look about average.
    """
    alive = range(8)
    votes = []
    for r in range(1, 6):
        votes += [Vote(r, 0, 1), Vote(r, 1, 0)]
        votes += [Vote(r, p, (p + 1) % 8 if (p + 1) % 8 > 1 else 2) for p in range(2, 8)]
    pub = state(alive=alive, votes=votes, round_num=5)
    worlds, probs = posterior(pub)
    p = dict(zip(worlds, probs))
    s = marginals(worlds, probs, alive)
    # If 0 and 1 were independent, P(both) would be about s[0] * s[1] * (normaliser).
    # The joint agent says they are far less likely together than that.
    assert p[(0, 1)] < 0.25 * s[0] * s[1]


# --- A5: numerical stability --------------------------------------------------------

def test_logsumexp_handles_tiny_numbers():
    assert logsumexp([-1000.0, -1000.0]) == pytest.approx(-1000 + math.log(2))
    assert logsumexp([-math.inf, -math.inf]) == -math.inf


def test_very_long_game_does_not_underflow():
    """2,000 votes: a naive product of likelihoods is exactly 0.0 in float64."""
    rng = random.Random(1)
    alive = list(range(8))
    votes = []
    for r in range(1, 251):
        for v in alive:
            votes.append(Vote(r, v, rng.choice([p for p in alive if p != v])))
    pub = state(alive=alive, votes=votes, round_num=250)

    naive = 1.0
    for v in votes:
        naive *= vote_likelihood(v.voter, v.target, (0, 1), alive)
    assert naive == 0.0, "sanity: the naive way really does underflow"

    worlds, probs = posterior(pub)
    assert all(not math.isnan(p) for p in probs)
    assert sum(probs) == pytest.approx(1.0)
    check_contract(JointBayesAgent(), pub)


# --- A4 + A6 on real games ------------------------------------------------------

@pytest.fixture(scope="module")
def games():
    return [play_game(seed, uniform_vote_factory) for seed in range(400)]


def test_contract_holds_after_every_round(games):
    agent = JointBayesAgent()
    for g in games[:100]:
        for r in range(1, g.public.round + 1):
            check_contract(agent, truncate(g.public, r))


def test_true_world_usually_rises(games):
    """Before any reveal, compare the true pair's posterior against its prior 1/28."""
    agent = JointBayesAgent()
    above = total = 0
    for g in games:
        truth = tuple(i for i, r in enumerate(g.secret.true_roles) if r == "impostor")
        # round-1 votes only, with no vote elimination reveal yet
        first = g.public.votes and PublicState(
            alive=tuple(p for p in range(8)
                        if p not in {e.player for e in g.public.eliminations
                                     if e.round == 1 and e.cause == "night"}),
            round=1,
            votes=tuple(v for v in g.public.votes if v.round == 1),
            accusations=(),
            eliminations=tuple(e for e in g.public.eliminations
                               if e.round == 1 and e.cause == "night"))
        if not first:
            continue
        worlds, probs = agent.posterior(first)
        hard_only = JointBayesAgent(use_votes=False).posterior(first)[1]
        i = worlds.index(truth)
        total += 1
        above += probs[i] > hard_only[i]
    assert above / total > 0.6, f"true world rose in only {above}/{total} games"


def log_loss(agent, games):
    """Average per-player log-loss over every mid-game snapshot."""
    total = n = 0
    for g in games:
        for r in range(1, g.public.round + 1):
            pub = truncate(g.public, r)
            for p, q in agent.suspicion(pub).items():
                q = min(max(q, 1e-12), 1 - 1e-12)
                y = g.secret.true_roles[p] == "impostor"
                total -= math.log(q if y else 1 - q)
                n += 1
    return total / n


def test_votes_add_information_beyond_hard_evidence(games):
    """With an exact likelihood, using votes must beat ignoring them."""
    assert log_loss(JointBayesAgent(), games) < log_loss(JointBayesAgent(use_votes=False), games)


def test_calibrated_when_the_likelihood_is_exact(games):
    """Bin every prediction; the impostor rate in each bin should match its mean."""
    agent = JointBayesAgent()
    bins = [[0, 0.0, 0] for _ in range(5)]          # count, sum of predictions, hits
    for g in games:
        for r in range(1, g.public.round + 1):
            for p, q in agent.suspicion(truncate(g.public, r)).items():
                if q in (0.0, 1.0):
                    continue
                b = bins[min(int(q * 5), 4)]
                b[0] += 1
                b[1] += q
                b[2] += g.secret.true_roles[p] == "impostor"
    for count, s, hits in bins:
        if count >= 200:
            assert hits / count == pytest.approx(s / count, abs=0.06)
