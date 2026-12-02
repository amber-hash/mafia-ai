"""
The contract every inference agent obeys (Student B owns this file).

An *agent* watches a game from the outside and guesses who the impostors are.
It is handed a PublicState and nothing else, so it physically cannot reach
SecretTruth. That signature is the safeguard against accidentally cheating.

This file also holds the two helpers every agent needs:

  state_at_round(public, r)  - rebuild what the record looked like after round r
  normalise(scores, total)   - turn arbitrary non-negative scores into
                               probabilities that sum to the right number

and the contract test both halves of the project run against their agents.
"""

from __future__ import annotations

from .state import IMPOSTOR, PublicState

N_IMPOSTORS_DEFAULT = 2


# --- The contract -------------------------------------------------------------

class Agent:
    """Base class for anything that guesses who the impostors are.

    Subclasses implement suspicion(). The rules, which test_agent_contract
    below enforces:

      * keys are exactly the LIVING players (public.alive)
      * values are floats in [0, 1]
      * the values sum to the number of impostors who are still alive
        (not to 1 - with two impostors both alive, they sum to 2)
      * the agent is stateless: each call recomputes from the snapshot
    """

    name = "Agent"

    def __init__(self, n_impostors: int = N_IMPOSTORS_DEFAULT):
        self.n_impostors = n_impostors

    def suspicion(self, public: PublicState) -> dict[int, float]:
        raise NotImplementedError


# --- Helpers every agent needs ------------------------------------------------

def n_players_of(public: PublicState) -> int:
    """Total players the game started with: the living plus the dead."""
    return len(public.alive) + len(public.eliminations)


def living_impostors(public: PublicState, n_impostors: int = N_IMPOSTORS_DEFAULT) -> int:
    """How many impostors have NOT been eliminated yet.

    Every elimination announces the dead player's true role, so this is a fact
    we can read straight off the public record - no inference needed.
    """
    revealed = sum(1 for e in public.eliminations if e.revealed_role == IMPOSTOR)
    return n_impostors - revealed


def confirmed_roles(public: PublicState) -> dict[int, str]:
    """Everyone whose role is already public, because they were eliminated."""
    return {e.player: e.revealed_role for e in public.eliminations}


def state_at_round(public: PublicState, r: int) -> PublicState:
    """Rebuild the public record as it stood at the END of round r.

    A saved GameRecord only keeps the final state, but time-to-detection needs
    to ask "what did the agent believe after round 1? after round 2?". So we
    reconstruct each snapshot by filtering every event list down to rounds <= r
    and recomputing who was still alive at that point.
    """
    n = n_players_of(public)
    dead_by_r = {e.player for e in public.eliminations if e.round <= r}
    return PublicState(
        alive=tuple(p for p in range(n) if p not in dead_by_r),
        round=r,
        votes=tuple(v for v in public.votes if v.round <= r),
        accusations=tuple(a for a in public.accusations if a.round <= r),
        eliminations=tuple(e for e in public.eliminations if e.round <= r),
    )


def normalise(scores: dict[int, float], total: float) -> dict[int, float]:
    """Scale non-negative scores so they sum to `total`, with every value <= 1.

    Plain proportional scaling can push a value above 1, which is not a valid
    probability. So we scale, clip anything over 1 back down to 1, and repeat -
    the excess gets redistributed over the players that still have room. This
    is the standard "water filling" fix and it converges in a few passes.
    """
    if not scores:
        return {}
    if total <= 0:
        return {k: 0.0 for k in scores}

    p = {k: max(0.0, v) for k, v in scores.items()}

    for _ in range(100):
        s = sum(p.values())
        if s <= 0:                                  # all zero: spread evenly
            return {k: min(1.0, total / len(p)) for k in p}
        if abs(s - total) < 1e-12:
            break
        p = {k: min(1.0, v * (total / s)) for k, v in p.items()}

        # If everything is pinned at 1 we cannot grow any further.
        if all(v >= 1.0 - 1e-12 for v in p.values()):
            break

    return p


def odds_to_prob(odds: float) -> float:
    """odds / (1 + odds), guarding against overflow at huge odds."""
    if odds == float("inf"):
        return 1.0
    return odds / (1.0 + odds)


def prob_to_odds(p: float) -> float:
    """p / (1 - p), clamped so we never divide by zero."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return p / (1.0 - p)


# --- The shared contract test -------------------------------------------------

def check_agent_contract(agent: Agent, public: PublicState,
                         n_impostors: int = N_IMPOSTORS_DEFAULT) -> None:
    """Assert that `agent` obeys the contract on this state. Raises on failure.

    Both halves of the project run this against their own agents. If A's joint
    agent and B's baselines all pass the same check, integration is guaranteed
    to work - the harness can swap one for another without knowing anything
    about how they think.
    """
    out = agent.suspicion(public)

    assert isinstance(out, dict), f"{agent.name}: suspicion() must return a dict"

    assert set(out.keys()) == set(public.alive), (
        f"{agent.name}: keys must be exactly the living players. "
        f"Got {sorted(out.keys())}, expected {sorted(public.alive)}"
    )

    for pid, v in out.items():
        assert isinstance(v, float), f"{agent.name}: player {pid} value is not a float"
        assert v == v, f"{agent.name}: player {pid} is nan"
        assert -1e-9 <= v <= 1.0 + 1e-9, (
            f"{agent.name}: player {pid} probability {v} is outside [0, 1]"
        )

    expected = living_impostors(public, n_impostors)
    got = sum(out.values())
    assert abs(got - expected) < 1e-6, (
        f"{agent.name}: probabilities sum to {got:.6f}, "
        f"but {expected} impostors are still alive"
    )