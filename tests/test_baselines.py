"""
Tests for Student B's half: the contract, the helpers, the baselines and the
metrics.

Run from the repo root:  python -m pytest -q
"""

import math
import random

import pytest

from mafia.agents import (
    Agent,
    check_agent_contract,
    living_impostors,
    n_players_of,
    normalise,
    state_at_round,
)
from mafia.baselines import HeuristicAgent, PerPlayerBayesAgent, UniformAgent
from mafia.engine import play_game
from mafia.evaluate import (
    brier_score,
    expected_calibration_error,
    evaluate,
    log_loss,
    top_k_accuracy,
    true_impostors,
)
from mafia.logio import load_games, save_games
from mafia.players import bot_factory
from mafia.state import IMPOSTOR


# --- Fixtures -----------------------------------------------------------------

@pytest.fixture(scope="module")
def games():
    """40 real games, generated from fixed seeds so the tests are stable."""
    return [play_game(s, bot_factory) for s in range(40)]


AGENTS = [UniformAgent, HeuristicAgent, PerPlayerBayesAgent]


# --- The contract -------------------------------------------------------------

@pytest.mark.parametrize("make", AGENTS)
def test_agent_obeys_contract_on_final_state(make, games):
    agent = make()
    for rec in games:
        check_agent_contract(agent, rec.public)


@pytest.mark.parametrize("make", AGENTS)
def test_agent_obeys_contract_every_round(make, games):
    """The contract must hold on partial states too, not just finished games -
    time-to-detection replays every round."""
    agent = make()
    for rec in games[:10]:
        for r in range(1, rec.public.round + 1):
            check_agent_contract(agent, state_at_round(rec.public, r))


@pytest.mark.parametrize("make", AGENTS)
def test_agent_is_stateless(make, games):
    """Calling twice on the same state gives the same answer, and scoring one
    game cannot affect the next."""
    agent = make()
    first = agent.suspicion(games[0].public)
    for rec in games[1:5]:
        agent.suspicion(rec.public)
    assert agent.suspicion(games[0].public) == first


# --- Helpers ------------------------------------------------------------------

def test_n_players_counts_living_plus_dead(games):
    for rec in games:
        assert n_players_of(rec.public) == len(rec.secret.true_roles)


def test_living_impostors_matches_truth(games):
    for rec in games:
        truth = true_impostors(rec)
        expected = len(truth & set(rec.public.alive))
        assert living_impostors(rec.public) == expected


def test_state_at_round_rebuilds_correctly(games):
    rec = games[0]
    final = rec.public
    rebuilt = state_at_round(final, final.round)
    assert set(rebuilt.alive) == set(final.alive)
    assert len(rebuilt.votes) == len(final.votes)
    assert len(rebuilt.eliminations) == len(final.eliminations)


def test_state_at_round_1_has_more_players_alive(games):
    for rec in games:
        if rec.public.round < 2:
            continue
        early = state_at_round(rec.public, 1)
        assert len(early.alive) > len(rec.public.alive)
        assert all(v.round <= 1 for v in early.votes)


def test_normalise_sums_and_stays_in_range():
    out = normalise({0: 5.0, 1: 1.0, 2: 1.0, 3: 1.0}, 2.0)
    assert abs(sum(out.values()) - 2.0) < 1e-9
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_normalise_clips_runaway_scores():
    """A huge score must cap at 1.0, with the rest redistributed."""
    out = normalise({0: 1e6, 1: 1.0, 2: 1.0}, 2.0)
    assert out[0] == pytest.approx(1.0)
    assert abs(sum(out.values()) - 2.0) < 1e-6


def test_normalise_handles_all_zero():
    out = normalise({0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, 2.0)
    assert abs(sum(out.values()) - 2.0) < 1e-9


# --- Metrics ------------------------------------------------------------------

def test_top_k_accuracy_perfect_and_wrong():
    truth = {1, 3}
    assert top_k_accuracy({1: 0.9, 3: 0.8, 2: 0.1, 4: 0.1}, truth, 2) == 1.0
    assert top_k_accuracy({1: 0.1, 3: 0.1, 2: 0.9, 4: 0.8}, truth, 2) == 0.0


def test_log_loss_rewards_being_right_confidently():
    truth = {1}
    confident_right = log_loss({1: 0.99, 2: 0.01}, truth)
    hedging = log_loss({1: 0.5, 2: 0.5}, truth)
    confident_wrong = log_loss({1: 0.01, 2: 0.99}, truth)
    assert confident_right < hedging < confident_wrong


def test_log_loss_never_infinite_even_at_zero():
    """A probability of exactly 0 on a true impostor must not blow up."""
    assert math.isfinite(log_loss({1: 0.0, 2: 1.0}, {1}))


def test_brier_is_bounded():
    assert 0.0 <= brier_score({1: 0.7, 2: 0.2}, {1}) <= 1.0


def test_calibration_error_zero_when_honest():
    """Half the 50% predictions come true -> perfectly calibrated."""
    pairs = [(0.5, True)] * 50 + [(0.5, False)] * 50
    assert expected_calibration_error(pairs) < 1e-9


def test_calibration_error_catches_overconfidence():
    """Claiming 90% and being right half the time is badly calibrated."""
    pairs = [(0.9, True)] * 50 + [(0.9, False)] * 50
    assert expected_calibration_error(pairs) > 0.3


# --- The agents actually working ----------------------------------------------

def test_uniform_is_the_base_rate(games):
    agent = UniformAgent()
    rec = games[0]
    out = agent.suspicion(rec.public)
    assert len(set(round(v, 9) for v in out.values())) == 1   # all equal


def test_per_player_bayes_beats_uniform(games):
    """The headline check for Student B's half.

    If this fails, the likelihood ratio is probably inverted - the update is
    pushing probability toward innocents instead of away from them.
    """
    uniform = evaluate(UniformAgent(), games, with_timing=False)
    bayes = evaluate(PerPlayerBayesAgent(), games, with_timing=False)
    assert bayes.log_loss < uniform.log_loss
    assert bayes.brier < uniform.brier


def test_per_player_bayes_uses_hard_evidence(games):
    """Once an impostor has been voted out, the living players' probabilities
    must sum to 1, not 2 - that fact is public and free."""
    agent = PerPlayerBayesAgent()
    checked = 0
    for rec in games:
        revealed_imps = sum(1 for e in rec.public.eliminations
                            if e.revealed_role == IMPOSTOR)
        if revealed_imps != 1:
            continue
        out = agent.suspicion(rec.public)
        assert abs(sum(out.values()) - 1.0) < 1e-6
        checked += 1
    assert checked > 0, "no game in the sample had exactly one impostor revealed"


# --- Save and load ------------------------------------------------------------

def test_games_survive_a_round_trip(tmp_path, games):
    path = str(tmp_path / "g.jsonl")
    n = save_games(games[:10], path)
    assert n == 10
    back = list(load_games(path))
    assert len(back) == 10
    for original, reloaded in zip(games[:10], back):
        assert reloaded.public == original.public
        assert reloaded.secret == original.secret


def test_bad_schema_is_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"schema": 99, "public": {}, "secret": {}}\n')
    with pytest.raises(ValueError):
        list(load_games(str(path)))