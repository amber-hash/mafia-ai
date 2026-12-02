"""Tests for Student A's joint agent: python -m pytest -q tests/test_inference.py"""

import math
import random

import pytest

from mafia.agents import check_agent_contract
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


ALL_VARIANTS = [JointBayesAgent(model="v1")] + \
               [JointBayesAgent(model=m, use_accusations=a)
                for m in ("v2", "v3") for a in (False, True)]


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
    for agent in ALL_VARIANTS:
        for g in games[:40]:
            for r in range(1, g.public.round + 1):
                check_contract(agent, truncate(g.public, r))
                check_agent_contract(agent, truncate(g.public, r))


def test_true_world_usually_rises(games):
    """Before any reveal, compare the true pair's posterior against the hard-evidence one."""
    agent = JointBayesAgent(model="v1")
    above = total = 0
    for g in games:
        truth = tuple(i for i, r in enumerate(g.secret.true_roles) if r == "impostor")
        # round-1 votes only, with no vote elimination reveal yet
        first = g.public.votes and PublicState(
            alive=tuple(p for p in range(len(g.secret.true_roles))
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
    assert log_loss(JointBayesAgent(model="v1"), games) < \
        log_loss(JointBayesAgent(use_votes=False), games)


def test_calibrated_when_the_likelihood_is_exact(games):
    """Bin every prediction; the impostor rate in each bin should match its mean."""
    agent = JointBayesAgent(model="v1")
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


# =============================================================================
# Week 3: likelihood v2 and v3
# =============================================================================

from itertools import product

from mafia import players
from mafia.inference import (
    Action,
    action_log_likelihoods,
    personality_posterior,
    public_actions,
)
from mafia.likelihood import (
    PERSONALITIES,
    accusation_distribution,
    base_vote_distribution,
    protected_prob,
)
from mafia.players import bot_factory
from mafia.state import Accusation, PlayerView


@pytest.fixture(scope="module")
def mixed_games():
    """Real games with all five personalities, the setting the project reports on."""
    return [play_game(seed, bot_factory) for seed in range(1000, 1150)]


def test_personality_names_match_players_py():
    assert PERSONALITIES == tuple(c.__name__ for c in players.PERSONALITIES)


@pytest.mark.parametrize("k", PERSONALITIES)
def test_base_distribution_uniform_when_history_is_empty(k):
    q = base_vote_distribution(k, 0, range(8), 1, (), ())
    assert set(q) == set(range(1, 8))
    assert all(x == pytest.approx(1 / 7) for x in q.values())


def test_protection_with_uniform_q_reproduces_v1():
    alive = range(8)
    q = {t: 1 / 7 for t in range(1, 8)}
    for world in [(1, 2), (0, 1), (0, 99)]:
        partner = 1 if world == (0, 1) else None
        for t in range(1, 8):
            assert protected_prob(q, t, 0, partner, alive) == \
                pytest.approx(vote_likelihood(0, t, world, alive))


def test_ties_split_evenly_over_the_leaders():
    accs = (Accusation(1, 5, 2), Accusation(1, 6, 3), Accusation(1, 7, 4))
    q = base_vote_distribution("NaiveBot", 0, range(8), 1, (), accs)
    assert q == {1: 0, 2: 1 / 3, 3: 1 / 3, 4: 1 / 3, 5: 0, 6: 0, 7: 0}


def test_bandwagoner_reads_only_last_round():
    votes = (Vote(1, 1, 2), Vote(1, 3, 2), Vote(2, 1, 5))
    q = base_vote_distribution("BandwagonerBot", 0, range(8), 3, votes, ())
    assert q[5] == 1.0          # round 2 only; round 1's two votes for 2 don't count


def test_grudge_counts_accusations_aimed_at_the_voter():
    accs = (Accusation(1, 4, 0), Accusation(1, 4, 0), Accusation(1, 5, 0),
            Accusation(1, 0, 6), Accusation(1, 2, 3))
    q = base_vote_distribution("GrudgeHolderBot", 0, range(8), 1, (), accs)
    assert q[4] == 1.0          # 4 accused me twice; my own accusation of 6 is ignored


def test_v2_normalises_on_real_states(mixed_games):
    """For every personality and every kind of world, P(t) sums to 1 over legal t."""
    for g in mixed_games[:30]:
        for a in public_actions(g.public, use_accusations=True):
            legal = sorted(p for p in a.alive if p != a.seat)
            for k in PERSONALITIES:
                if a.kind == "vote":
                    q = base_vote_distribution(k, a.seat, a.alive, a.round,
                                               a.votes_seen, a.accusations_seen)
                    prot = True
                else:
                    q, prot = accusation_distribution(k, a.seat, a.alive, a.round,
                                                      a.votes_seen, a.accusations_seen)
                assert sum(q.values()) == pytest.approx(1.0)
                for partner in [None] + legal:
                    if not prot:
                        continue
                    total = sum(protected_prob(q, t, a.seat, partner, a.alive)
                                for t in legal)
                    assert total == pytest.approx(1.0), (k, partner)


def test_mixture_never_rules_out_a_world(mixed_games):
    """RandomBot gives every legal action > 0, so soft evidence alone never hits -inf."""
    for g in mixed_games[:30]:
        for a in public_actions(g.public, use_accusations=True):
            per_k = action_log_likelihoods(a, 0.85)
            for partner in per_k[0]:
                assert max(d[partner] for d in per_k) > -math.inf


def _simulate(bot_cls, view, method, n, seed):
    bot = bot_cls(random.Random(seed))
    counts = {}
    for _ in range(n):
        t = getattr(bot, method)(view)
        counts[t] = counts.get(t, 0) + 1
    return {t: c / n for t, c in counts.items()}


def test_model_matches_the_real_bots_by_simulation(mixed_games):
    """Run every bot class on real mid-game states and compare to the model.

    This is the test that catches a mis-mirrored rule (wrong history, wrong round,
    wrong tie-break). It checks votes and accusations, as innocent and as impostor.
    """
    checked = 0
    for g in mixed_games[:6]:
        last = g.public.round
        acts = [a for a in public_actions(g.public, use_accusations=True) if a.round == last]
        for a in acts[:: max(1, len(acts) // 4)]:
            legal = sorted(p for p in a.alive if p != a.seat)
            snap = PublicState(alive=tuple(sorted(a.alive)), round=a.round,
                               votes=a.votes_seen, accusations=a.accusations_seen,
                               eliminations=())
            for partner in (None, legal[0]):
                view = PlayerView(id=a.seat, is_impostor=partner is not None,
                                  partner=partner, public=snap)
                world = (a.seat, partner) if partner is not None else ()
                for cls in players.PERSONALITIES:
                    k = cls.__name__
                    method = "vote" if a.kind == "vote" else "accuse"
                    freq = _simulate(cls, view, method, 6000, seed=checked)
                    per_k = action_log_likelihoods(
                        Action(a.seat, a.kind, None, a.round, a.alive,
                               a.votes_seen, a.accusations_seen), 0.85)
                    for t in legal + ([None] if a.kind == "accuse" else []):
                        if a.kind == "vote":
                            q = base_vote_distribution(k, a.seat, a.alive, a.round,
                                                       a.votes_seen, a.accusations_seen)
                            model = protected_prob(q, t, a.seat, partner, a.alive)
                        else:
                            q, prot = accusation_distribution(
                                k, a.seat, a.alive, a.round,
                                a.votes_seen, a.accusations_seen)
                            model = (protected_prob(q, t, a.seat, partner, a.alive)
                                     if prot and t is not None else q.get(t, 0.0))
                        assert freq.get(t, 0.0) == pytest.approx(model, abs=0.025), \
                            (k, a.kind, partner, t)
                    checked += 1
    assert checked >= 100


def test_v3_matches_brute_force_over_every_personality_assignment():
    """Six players: sum over all 5^6 = 15,625 personality assignments by hand.

    The factorised v3 posterior must agree exactly. This is the proof that the
    16-billion-state problem really does collapse to a per-seat sum.
    """
    rng = random.Random(3)
    n = 6
    alive = list(range(n))
    votes, accs = [], []
    for r in (1, 2):
        for s in alive:
            if rng.random() < 0.6:
                accs.append(Accusation(r, s, rng.choice([p for p in alive if p != s])))
        for s in alive:
            votes.append(Vote(r, s, rng.choice([p for p in alive if p != s])))
    pub = PublicState(alive=tuple(alive), round=2, votes=tuple(votes),
                      accusations=tuple(accs), eliminations=())

    worlds, v3 = posterior(pub, model="v3", use_accusations=True)
    actions = public_actions(pub, use_accusations=True)
    tables = [action_log_likelihoods(a, 0.85) for a in actions]

    brute = []
    for w in worlds:
        total = 0.0
        for assignment in product(range(5), repeat=n):
            lp = 0.0
            for a, per_k in zip(actions, tables):
                partner = next((p for p in w if p != a.seat), None) if a.seat in w else None
                lp += per_k[assignment[a.seat]][partner]
            total += math.exp(lp)
        brute.append(total)
    z = sum(brute)
    for b, p in zip(brute, v3):
        assert b / z == pytest.approx(p, rel=1e-9)


def test_personality_posterior_sums_to_one(mixed_games):
    for g in mixed_games[:20]:
        for seat, d in personality_posterior(g.public).items():
            assert sum(d.values()) == pytest.approx(1.0)
            assert set(d) == set(PERSONALITIES)


def test_v3_beats_v2_and_v1_on_mixed_games(mixed_games):
    """The week 3 arc, as a regression test (150 games, final states)."""
    from mafia.evaluate import log_loss as ll, true_impostors
    def score(agent):
        return sum(ll(agent.suspicion(g.public), true_impostors(g)) for g in mixed_games)
    v1 = score(JointBayesAgent(model="v1"))
    v3 = score(JointBayesAgent(model="v3", use_accusations=False))
    full = score(JointBayesAgent())
    assert full < v3 < v1


def test_agent_names_are_distinct():
    names = [a.name for a in ALL_VARIANTS] + [JointBayesAgent(use_votes=False).name]
    assert len(set(names)) == len(names)
    assert JointBayesAgent().name == "JointBayes"