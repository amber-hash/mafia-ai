from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .agents import Agent, living_impostors, state_at_round
from .state import IMPOSTOR, GameRecord

EPS = 1e-15                 # keeps log() away from zero
N_BOOTSTRAP = 2000


# ---pPer-game scoring ---------------------------------------------------------

def true_impostors(rec: GameRecord) -> set[int]:
    """The answer key. Only ever used for SCORING, never given to an agent."""
    return {i for i, role in enumerate(rec.secret.true_roles) if role == IMPOSTOR}


def top_k_accuracy(suspicion: dict[int, float], truth: set[int], k: int) -> float:
    
    if k <= 0:
        return 1.0
    living_truth = truth & set(suspicion.keys())
    if len(living_truth) < k:
        k = len(living_truth)
    if k == 0:
        return 1.0

    # Sort by probability, breaking ties by player id so the result is
    # deterministic rather than dependent on dict ordering.
    ranked = sorted(suspicion.items(), key=lambda kv: (-kv[1], kv[0]))
    picked = {pid for pid, _ in ranked[:k]}
    return 1.0 if picked == living_truth else 0.0


def log_loss(suspicion: dict[int, float], truth: set[int]) -> float:
    
    if not suspicion:
        return 0.0
    total = 0.0
    for pid, p in suspicion.items():
        p = min(max(p, EPS), 1.0 - EPS)
        total += -math.log(p) if pid in truth else -math.log(1.0 - p)
    return total / len(suspicion)


def brier_score(suspicion: dict[int, float], truth: set[int]) -> float:
    
    if not suspicion:
        return 0.0
    total = 0.0
    for pid, p in suspicion.items():
        actual = 1.0 if pid in truth else 0.0
        total += (p - actual) ** 2
    return total / len(suspicion)


def time_to_detection(agent: Agent, rec: GameRecord, n_impostors: int) -> float | None:
    
    truth = true_impostors(rec)
    last_round = rec.public.round
    correct_from = None

    for r in range(1, last_round + 1):
        snap = state_at_round(rec.public, r)
        if not snap.alive:
            continue
        k = living_impostors(snap, n_impostors)
        hit = top_k_accuracy(agent.suspicion(snap), truth, k) == 1.0
        if hit:
            if correct_from is None:
                correct_from = r
        else:
            correct_from = None         # broke the streak, start over

    return float(correct_from) if correct_from is not None else None


# --- Calibration --------------------------------------------------------------

def calibration_bins(pairs: Sequence[tuple[float, bool]], n_bins: int = 10):
   
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for p, actual in pairs:
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, actual))

    rows = []
    for i, b in enumerate(bins):
        if not b:
            continue
        mean_pred = sum(p for p, _ in b) / len(b)
        observed = sum(1 for _, a in b if a) / len(b)
        rows.append((i / n_bins, (i + 1) / n_bins, len(b), mean_pred, observed))
    return rows


def expected_calibration_error(pairs: Sequence[tuple[float, bool]],
                               n_bins: int = 10) -> float:
   
    if not pairs:
        return 0.0
    rows = calibration_bins(pairs, n_bins)
    total = sum(r[2] for r in rows)
    return sum(r[2] * abs(r[3] - r[4]) for r in rows) / total


# --- Bootstrap ----------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], n_resamples: int = N_BOOTSTRAP,
                 seed: int = 0) -> tuple[float, float]:
   
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return (float("nan"), float("nan"))

    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_resamples):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples) - 1]
    return (lo, hi)


# --- the harness --------------------------------------------------------------

@dataclass
class Results:
    """Everything one agent scored over one batch of games."""
    agent: str
    n_games: int
    accuracy: float
    accuracy_ci: tuple[float, float]
    log_loss: float
    log_loss_ci: tuple[float, float]
    brier: float
    brier_ci: tuple[float, float]
    detection_rate: float
    mean_detection_round: float | None
    ece: float
    calibration: list

    def as_row(self) -> str:
        d = ("-" if self.mean_detection_round is None
             else f"{self.mean_detection_round:.2f}")
        return (f"{self.agent:<16} {self.accuracy:>8.3f} "
                f"[{self.accuracy_ci[0]:.3f},{self.accuracy_ci[1]:.3f}] "
                f"{self.log_loss:>8.3f} {self.brier:>8.3f} "
                f"{self.detection_rate:>8.2f} {d:>7} {self.ece:>8.3f}")

    @staticmethod
    def header() -> str:
        return (f"{'agent':<16} {'top-k':>8} {'95% CI':>15} "
                f"{'logloss':>8} {'brier':>8} {'det.rate':>8} {'det.rd':>7} "
                f"{'ECE':>8}")


def evaluate(agent: Agent, games: Iterable[GameRecord],
             n_impostors: int = 2, with_timing: bool = True) -> Results:
 
    accs, lls, briers, det_rounds = [], [], [], []
    calib_pairs: list[tuple[float, bool]] = []
    n = 0

    for rec in games:
        n += 1
        truth = true_impostors(rec)
        final = rec.public
        k = living_impostors(final, n_impostors)

        susp = agent.suspicion(final)
        accs.append(top_k_accuracy(susp, truth, k))
        lls.append(log_loss(susp, truth))
        briers.append(brier_score(susp, truth))
        for pid, p in susp.items():
            calib_pairs.append((p, pid in truth))

        if with_timing:
            det_rounds.append(time_to_detection(agent, rec, n_impostors))

    found = [r for r in det_rounds if r is not None]
    mean_det = sum(found) / len(found) if found else None
    det_rate = len(found) / n if n and with_timing else 0.0

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return Results(
        agent=agent.name,
        n_games=n,
        accuracy=mean(accs), accuracy_ci=bootstrap_ci(accs),
        log_loss=mean(lls), log_loss_ci=bootstrap_ci(lls),
        brier=mean(briers), brier_ci=bootstrap_ci(briers),
        detection_rate=det_rate,
        mean_detection_round=mean_det,
        ece=expected_calibration_error(calib_pairs),
        calibration=calibration_bins(calib_pairs),
    )


def compare(agent_factories: Sequence[Callable[[], Agent]],
            path: str, n_impostors: int = 2, limit: int | None = None) -> list[Results]:
    
    from .logio import load_games

    out = []
    print(Results.header())
    print("-" * len(Results.header()))
    for make in agent_factories:
        agent = make()
        games = load_games(path)
        if limit:
            games = (g for i, g in enumerate(games) if i < limit)
        res = evaluate(agent, games, n_impostors)
        out.append(res)
        print(res.as_row())
    return out