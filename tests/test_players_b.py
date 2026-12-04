"""
Tests for Population B and the experiment helpers (Student B).

Population B is held-out test data, so these tests check that the bots are
LEGAL and that they actually differ from Population A - not that they perform
in any particular way. Tuning them to produce a nicer result would defeat the
point of having them.
"""

import random

import pytest

from mafia.agents import check_agent_contract, state_at_round
from mafia.baselines import PerPlayerBayesAgent, UniformAgent
from mafia.engine import N_IMPOSTORS, play_game
from mafia.evaluate import evaluate, true_impostors
from mafia.inference import JointBayesAgent
from mafia.players import PERSONALITIES, bot_factory
from mafia.players_b import (
    PERSONALITIES_B,
    CoverBuilderBot,
    bot_factory_b,
    bot_factory_mixed,
)
from mafia.state import IMPOSTOR


@pytest.fixture(scope="module")
def games_b():
    return [play_game(9000 + s, bot_factory_b) for s in range(30)]


@pytest.fixture(scope="module")
def games_mixed():
    return [play_game(9500 + s, bot_factory_mixed) for s in range(20)]


# --- The bots are legal --------------------------------------------------------

def test_population_b_games_complete(games_b):
    """The engine asserts its own invariants, so finishing at all means every
    vote was legal: nobody voted for themselves or for a dead player."""
    assert len(games_b) == 30
    for rec in games_b:
        assert rec.secret.winner in ("impostors", "innocents")
        assert rec.public.round >= 1


def test_population_b_is_deterministic():
    a = play_game(1234, bot_factory_b)
    b = play_game(1234, bot_factory_b)
    assert a.public == b.public and a.secret == b.secret


def test_mixed_population_runs(games_mixed):
    assert all(g.secret.winner for g in games_mixed)


def test_every_population_b_bot_gets_used(games_b):
    seen = {t for rec in games_b for t in rec.secret.bot_types}
    expected = {cls.__name__ for cls in PERSONALITIES_B}
    assert seen == expected, f"missing {expected - seen}"


# --- They really are different -------------------------------------------------

def test_populations_do_not_overlap():
    """If a Population B bot were also in Population A, it would not be held out."""
    a = {cls.__name__ for cls in PERSONALITIES}
    b = {cls.__name__ for cls in PERSONALITIES_B}
    assert a.isdisjoint(b)


def test_cover_builder_votes_for_its_partner_in_round_one():
    """The adversarial bot must actually do the adversarial thing.

    Over many games, a CoverBuilder impostor should hit its partner in round 1
    far more often than Population A's bots ever would - they protect at 85%.
    """
    hits = chances = 0
    for seed in range(400):
        rec = play_game(20000 + seed, bot_factory_b)
        imps = [i for i, r in enumerate(rec.secret.true_roles) if r == IMPOSTOR]
        for v in rec.public.votes:
            if v.round != 1 or v.voter not in imps:
                continue
            if rec.secret.bot_types[v.voter] != "CoverBuilderBot":
                continue
            chances += 1
            if v.target in imps:
                hits += 1
    assert chances > 0, "no CoverBuilder impostor voted in round 1 across 400 games"
    assert hits / chances > 0.5, (
        f"CoverBuilder hit its partner only {hits}/{chances} times; "
        "it is supposed to do so deliberately"
    )


def test_cover_builder_behaves_normally_after_round_one():
    """It buys cover once; it should not keep throwing votes at its partner."""
    bot = CoverBuilderBot(random.Random(1))

    class V:
        def __init__(self, rnd):
            self.id, self.is_impostor, self.partner = 0, True, 1
            self.public = type("P", (), {"alive": (0, 1, 2, 3, 4), "round": rnd})()

    assert bot.vote(V(1)) == 1                       # round 1: straight at the partner
    later = [bot.vote(V(3)) for _ in range(200)]
    assert later.count(1) / len(later) < 0.35        # afterwards: protected again


# --- Agents still obey the contract on held-out data ---------------------------

@pytest.mark.parametrize("make", [UniformAgent, PerPlayerBayesAgent, JointBayesAgent])
def test_agents_hold_contract_on_population_b(make, games_b):
    """A different bot population must not break any agent. If one does, the
    mismatch numbers would be measuring a crash rather than a degradation."""
    agent = make()
    for rec in games_b[:10]:
        check_agent_contract(agent, rec.public, N_IMPOSTORS)
        for r in range(1, rec.public.round + 1):
            check_agent_contract(agent, state_at_round(rec.public, r), N_IMPOSTORS)


def test_agents_degrade_rather_than_break(games_b):
    """Scoring on held-out data must produce real numbers, not nan."""
    for agent in (UniformAgent(), PerPlayerBayesAgent(), JointBayesAgent()):
        res = evaluate(agent, games_b, with_timing=False)
        assert 0.0 <= res.accuracy <= 1.0
        assert res.log_loss == res.log_loss          # not nan
        assert res.log_loss < 20.0


def test_mismatch_actually_costs_something(games_b):
    """Sanity check on the headline mismatch claim: the joint agent should do
    measurably worse on Population B than on Population A.

    Generous threshold - this guards against the experiment silently comparing
    a population to itself, not against any particular size of degradation."""
    games_a = [play_game(9000 + s, bot_factory) for s in range(30)]
    on_a = evaluate(JointBayesAgent(), games_a, with_timing=False)
    on_b = evaluate(JointBayesAgent(), games_b, with_timing=False)
    assert on_b.log_loss > on_a.log_loss


# --- The answer key is never leaked -------------------------------------------

def test_agents_only_ever_see_public_state(games_b):
    """The contract's real safeguard: suspicion() takes a PublicState, so an
    agent cannot reach true_roles even by accident. This test documents it."""
    rec = games_b[0]
    agent = JointBayesAgent()
    out = agent.suspicion(rec.public)
    assert set(out) == set(rec.public.alive)
    assert not hasattr(rec.public, "true_roles")
    assert true_impostors(rec)                       # only the scorer sees this