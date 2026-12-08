"""
Metrics and the evaluation harness (Student B owns this file).

Whoever writes the evaluation decides what counts as success, so this file is
where the project's honesty lives. Every metric here was chosen because it can
show the project FAILING:

  top_k_accuracy       the headline number, and the easiest one to fool
  log_loss             punishes confident wrong answers; cannot be gamed
  brier_score          same idea, gentler on near-zero predictions
  time_to_detection    how FAST, which accuracy hides completely
  calibration_error    are 70% predictions right 70% of the time?

Accuracy alone is not enough. An agent that says "80% sure" about everything
can score well on accuracy while its probabilities mean nothing - and the
project's claim is about probabilities, not rankings. log_loss, brier_score
and calibration_error are what hold it to that.

Every number comes with a 95% bootstrap confidence interval, because a claim
without an error bar is not a result.
"""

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
    """1.0 if the k most-suspected living players are exactly the k living
    impostors, else 0.0.

    This is the number that goes in the abstract, and it is also the most
    misleading one on its own: it only looks at the RANKING, so it cannot tell
    a confident agent from a hedging one. That is why it is not alone here.
    """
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
    """Mean negative log-likelihood of the truth under the agent's beliefs.

    For each living player: -log(p) if they ARE an impostor, -log(1-p) if not.
    Lower is better. Perfect certainty and correct scores 0; perfect certainty
    and wrong scores infinity (clamped by EPS).

    This is a PROPER SCORING RULE: it is minimised only by reporting your true
    beliefs. You cannot improve your score by exaggerating or by hedging, which
    is exactly what makes it the right metric for a Bayesian project.
    """
    if not suspicion:
        return 0.0
    total = 0.0
    for pid, p in suspicion.items():
        p = min(max(p, EPS), 1.0 - EPS)
        total += -math.log(p) if pid in truth else -math.log(1.0 - p)
    return total / len(suspicion)


def brier_score(suspicion: dict[int, float], truth: set[int]) -> float:
    """Mean squared error between the probabilities and the 0/1 truth.

    Also a proper scoring rule, but bounded in [0, 1] and far less brutal about
    confident mistakes than log_loss. Reporting both is standard: if they
    disagree about which agent is better, the difference is about how the
    agents handle their most confident predictions.
    """
    if not suspicion:
        return 0.0
    total = 0.0
    for pid, p in suspicion.items():
        actual = 1.0 if pid in truth else 0.0
        total += (p - actual) ** 2
    return total / len(suspicion)


def time_to_detection(agent: Agent, rec: GameRecord, n_impostors: int) -> float | None:
    """The first round after which the agent names the impostors and never
    stops - or None if it never gets there.

    Why "and never stops": an agent that stumbles onto the right answer in
    round 1 and loses it again in round 2 has not detected anything. We want
    the round from which it is right for the rest of the game.

    Returns None rather than a large number when the agent never converges, so
    that failures are counted separately instead of being averaged into the
    timing. Reporting a mean over successes AND the success rate is honest;
    silently substituting a penalty number is not.
    """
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
    """Group (predicted probability, was actually an impostor) pairs into bins.

    Returns one row per non-empty bin: (bin_low, bin_high, count, mean
    predicted, observed fraction). Feeding this to matplotlib gives the
    reliability diagram for the report.
    """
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
    """Average gap between what was predicted and what happened, weighted by
    how many predictions fall in each bin.

    0.0 means perfectly calibrated: when the agent says 70%, it is right 70% of
    the time. A well-built Bayesian agent should be near zero here. A
    hand-tuned scorer normalised into fake probabilities should not be, and
    that contrast is one of the better findings in the report.
    """
    if not pairs:
        return 0.0
    rows = calibration_bins(pairs, n_bins)
    total = sum(r[2] for r in rows)
    return sum(r[2] * abs(r[3] - r[4]) for r in rows) / total


# --- Bootstrap ----------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], n_resamples: int = N_BOOTSTRAP,
                 seed: int = 0) -> tuple[float, float]:
    """95% confidence interval for the mean, by resampling games.

    We draw len(values) games WITH REPLACEMENT, take the mean, and repeat a
    couple of thousand times; the interval is the 2.5th to 97.5th percentile of
    those means. This assumes nothing about the shape of the distribution,
    which matters because none of these metrics are normally distributed.
    """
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
    """Score one agent over a batch of games.

    The agent is given each game's FINAL public state for the accuracy and
    scoring metrics, and (if with_timing) replayed round by round for
    time-to-detection.

    Note what never happens here: rec.secret is used only to build the answer
    key, and is never handed to the agent.
    """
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
    """Run several agents over the SAME games and print the results table.

    Same games for every agent, which is what makes the comparison fair - any
    difference in the numbers is the agents, not the luck of the draw.
    """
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