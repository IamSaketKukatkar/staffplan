"""Backlog burn-down: will the team clear the pile by the deadline?

A simple day-by-day Monte Carlo. Each simulated day:

1. some people are away (each person is absent with probability ``absence``);
2. each person present finishes a random number of items (lognormal around
   the team's average, so most days are near average and a few are far off);
3. new items arrive (Poisson around the daily average);
4. backlog = backlog + arrivals - finished, never below zero.

Run that for thousands of imaginary futures and count how many reach zero by
the deadline. That share is the chance of making it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from staffplan.errors import StaffplanError

_EXACT_UP_TO = 30  # above this many people, sums use the normal approximation


@dataclass(frozen=True)
class BacklogInput:
    backlog: int
    team: int
    days: int  # working days until the deadline
    productivity: float  # items one person finishes per day, on average
    productivity_cv: float = 0.3  # day-to-day spread of one person's output
    arrivals_per_day: float = 0.0
    absence: float = 0.0  # chance a given person is away on a given day
    trials: int = 2000
    seed: int = 1

    def check(self) -> None:
        if self.backlog < 0:
            raise StaffplanError("the backlog cannot be negative")
        if self.team < 0 or self.team > 100_000:
            raise StaffplanError("the team size must be between 0 and 100,000")
        if self.days < 1 or self.days > 3650:
            raise StaffplanError("the number of days must be between 1 and 3650")
        if not math.isfinite(self.productivity) or self.productivity <= 0:
            raise StaffplanError("productivity must be greater than zero")
        if not math.isfinite(self.productivity_cv) or self.productivity_cv < 0:
            raise StaffplanError("the productivity spread (cv) cannot be negative")
        if not math.isfinite(self.arrivals_per_day) or self.arrivals_per_day < 0:
            raise StaffplanError("arrivals per day cannot be negative")
        if not 0 <= self.absence < 1:
            raise StaffplanError("the absence rate must be at least 0 and less than 1")
        if self.trials < 100 or self.trials > 1_000_000:
            raise StaffplanError("the number of trials must be between 100 and 1,000,000")


@dataclass(frozen=True)
class BacklogResult:
    inputs: BacklogInput
    p_clear: float
    ci_low: float
    ci_high: float
    median_day: int | None  # day by which half of the futures were clear
    p90_day: int | None
    remaining_mean: float  # items left at the deadline, averaged over all futures
    remaining_p90: float
    burn_mean: list[float]  # average backlog at the end of each day
    burn_p10: list[float]
    burn_p90: list[float]

    def to_dict(self) -> dict:
        return {
            "backlog": self.inputs.backlog,
            "team": self.inputs.team,
            "days": self.inputs.days,
            "p_clear": self.p_clear,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "median_clear_day": self.median_day,
            "p90_clear_day": self.p90_day,
            "remaining_mean": self.remaining_mean,
            "remaining_p90": self.remaining_p90,
            "burn_mean": self.burn_mean,
            "burn_p10": self.burn_p10,
            "burn_p90": self.burn_p90,
        }


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% confidence interval for a proportion (Wilson score interval)."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _binomial(rng: random.Random, n: int, p: float) -> int:
    if p >= 1.0:
        return n
    if n <= _EXACT_UP_TO:
        return sum(1 for _ in range(n) if rng.random() < p)
    value = round(rng.gauss(n * p, math.sqrt(n * p * (1.0 - p))))
    return min(n, max(0, value))


def _poisson(rng: random.Random, mean: float) -> int:
    if mean <= 0:
        return 0
    if mean < 50:
        limit = math.exp(-mean)
        k = 0
        product = rng.random()
        while product > limit:
            k += 1
            product *= rng.random()
        return k
    return max(0, round(rng.gauss(mean, math.sqrt(mean))))


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def simulate_backlog(inp: BacklogInput) -> BacklogResult:
    inp.check()
    rng = random.Random(inp.seed)
    sigma2 = math.log(1.0 + inp.productivity_cv**2)
    sigma = math.sqrt(sigma2)
    mu = math.log(inp.productivity) - sigma2 / 2.0
    sd = inp.productivity * inp.productivity_cv
    present_share = 1.0 - inp.absence
    clear_days: list[int] = []
    remaining: list[float] = []
    by_day: list[list[float]] = [[] for _ in range(inp.days)]
    for _ in range(inp.trials):
        backlog = float(inp.backlog)
        cleared_on = 0 if backlog <= 0 else None
        for day in range(inp.days):
            present = _binomial(rng, inp.team, present_share)
            if present <= _EXACT_UP_TO:
                if sigma > 0:
                    done = math.fsum(rng.lognormvariate(mu, sigma) for _ in range(present))
                else:
                    done = present * inp.productivity
            else:
                done = max(0.0, rng.gauss(present * inp.productivity, sd * math.sqrt(present)))
            backlog = max(0.0, backlog + _poisson(rng, inp.arrivals_per_day) - done)
            by_day[day].append(backlog)
            if cleared_on is None and backlog <= 0:
                cleared_on = day + 1
        remaining.append(backlog if cleared_on is None else 0.0)
        if cleared_on is not None:
            clear_days.append(cleared_on)
    successes = len(clear_days)
    low, high = wilson(successes, inp.trials)
    clear_days.sort()

    def day_for(share: float) -> int | None:
        need = math.ceil(share * inp.trials)
        return clear_days[need - 1] if 0 < need <= successes else None

    remaining.sort()
    burn_mean, burn_p10, burn_p90 = [], [], []
    for values in by_day:
        values.sort()
        burn_mean.append(math.fsum(values) / len(values))
        burn_p10.append(_percentile(values, 0.1))
        burn_p90.append(_percentile(values, 0.9))
    return BacklogResult(
        inputs=inp,
        p_clear=successes / inp.trials,
        ci_low=low,
        ci_high=high,
        median_day=day_for(0.5),
        p90_day=day_for(0.9),
        remaining_mean=math.fsum(remaining) / inp.trials,
        remaining_p90=_percentile(remaining, 0.9),
        burn_mean=burn_mean,
        burn_p10=burn_p10,
        burn_p90=burn_p90,
    )


def headcount_for(inp: BacklogInput, confidence: float, *, max_team: int = 5000) -> BacklogResult:
    """Smallest team whose chance of clearing by the deadline is at least ``confidence``."""
    if not 0 < confidence < 1:
        raise StaffplanError("confidence must be between 0 and 1 (0.9 means 90%)")
    if max_team < 1:
        raise StaffplanError("the largest team to try must be at least 1")
    inp.check()

    def run(team: int) -> BacklogResult:
        return simulate_backlog(BacklogInput(**{**inp.__dict__, "team": team}))

    # Start from the team that would just keep up on average, then search.
    per_person = inp.productivity * (1.0 - inp.absence) * inp.days
    guess = math.ceil((inp.backlog + inp.arrivals_per_day * inp.days) / per_person)
    low, high = 0, max(1, min(max_team, guess))
    result = run(high)
    while result.p_clear < confidence:
        if high >= max_team:
            raise StaffplanError(
                f"even {max_team} people do not reach {confidence:.0%} confidence; "
                "the deadline is not achievable with these inputs"
            )
        low, high = high, min(max_team, high * 2)
        result = run(high)
    while high - low > 1:
        mid = (low + high) // 2
        trial = run(mid)
        if trial.p_clear >= confidence:
            high, result = mid, trial
        else:
            low = mid
    return result
