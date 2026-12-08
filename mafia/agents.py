from __future__ import annotations

from .state import IMPOSTOR, PublicState

N_IMPOSTORS_DEFAULT = 2


# --- the contract -------------------------------------------------------------

class Agent:
    

    name = "Agent"

    def __init__(self, n_impostors: int = N_IMPOSTORS_DEFAULT):
        self.n_impostors = n_impostors

    def suspicion(self, public: PublicState) -> dict[int, float]:
        raise NotImplementedError


# --- helpers every agent needs ------------------------------------------------

def n_players_of(public: PublicState) -> int:
    """Total players the game started with: the living plus the dead."""
    return len(public.alive) + len(public.eliminations)


def living_impostors(public: PublicState, n_impostors: int = N_IMPOSTORS_DEFAULT) -> int:
    """How many impostors have NOT been eliminated yet.

    eevery elimination announces the dead player's true role, so this is a fact
    we can read straight off the public record - no inference needed.
    """
    revealed = sum(1 for e in public.eliminations if e.revealed_role == IMPOSTOR)
    return n_impostors - revealed


def confirmed_roles(public: PublicState) -> dict[int, str]:
    """Everyone whose role is already public, because they were eliminated."""
    return {e.player: e.revealed_role for e in public.eliminations}


def state_at_round(public: PublicState, r: int) -> PublicState:
    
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

        # if everything is pinned at 1 we cannot grow any further.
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