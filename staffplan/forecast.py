"""Demand forecasting from scratch, with an honest backtest.

Four methods, from the simplest up:

* ``seasonal_naive``: next Tuesday 10:00 will look like last Tuesday 10:00.
* ``seasonal_average``: the average of the last few Tuesdays at 10:00.
* ``moving_average``: the average of the last N intervals, as a flat line.
* ``holt_winters``: level + trend + seasonal pattern, each updated by
  exponential smoothing (additive form), with its three smoothing weights
  chosen to forecast a whole season ahead as well as possible.
* ``holt_winters_1step``: the same model with the weights chosen the textbook
  way, to forecast the very next interval as well as possible. Kept so the
  backtest can show what that choice costs at a week-ahead horizon.

``backtest`` replays history: stand at a past date, forecast the next week
using only what was known then, compare with what happened, move forward a
week, repeat. The method with the lowest error on data it had not seen wins,
and that is often one of the simple ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from staffplan.errors import StaffplanError

Z95 = 1.959963984540054
METHODS = (
    "seasonal_naive",
    "seasonal_average",
    "moving_average",
    "holt_winters",
    "holt_winters_1step",
)


@dataclass(frozen=True)
class Forecast:
    method: str
    mean: list[float]
    low: list[float]  # 95% prediction interval, never below zero
    high: list[float]
    sigma: float  # standard deviation of the one-step errors on the training data
    params: dict


def _check_series(y: list[float], m: int, horizon: int, min_seasons: int = 2) -> None:
    if m < 1:
        raise StaffplanError("the season length must be at least 1")
    if horizon < 1 or horizon > 100_000:
        raise StaffplanError("the forecast horizon must be between 1 and 100,000 intervals")
    if len(y) < min_seasons * m:
        raise StaffplanError(
            f"not enough history: need at least {min_seasons * m} intervals "
            f"({min_seasons} full seasons), got {len(y)}"
        )
    if any((not math.isfinite(v)) for v in y):
        raise StaffplanError("the history contains a value that is not a number")


def _sd(errors: list[float]) -> float:
    if not errors:
        return 0.0
    return math.sqrt(math.fsum(e * e for e in errors) / len(errors))


def _band(mean: list[float], sigma_h: list[float]) -> tuple[list[float], list[float]]:
    low = [max(0.0, f - Z95 * s) for f, s in zip(mean, sigma_h, strict=True)]
    high = [max(0.0, f + Z95 * s) for f, s in zip(mean, sigma_h, strict=True)]
    return low, high


def seasonal_naive(y: list[float], m: int, horizon: int) -> Forecast:
    _check_series(y, m, horizon)
    n = len(y)
    mean = [y[n - m + (h % m)] for h in range(horizon)]
    sigma = _sd([y[t] - y[t - m] for t in range(m, n)])
    # The error grows each time the forecast reuses the same season again.
    sigma_h = [sigma * math.sqrt(h // m + 1) for h in range(horizon)]
    low, high = _band(mean, sigma_h)
    return Forecast("seasonal_naive", mean, low, high, sigma, {"season": m})


def seasonal_average(y: list[float], m: int, horizon: int, seasons: int = 4) -> Forecast:
    if seasons < 1:
        raise StaffplanError("the number of seasons to average must be at least 1")
    _check_series(y, m, horizon)
    n = len(y)
    k = min(seasons, n // m)

    def average_at(end: int, phase: int) -> float:
        """Average of the last k values at this phase, using data before ``end``."""
        last = end - m + phase
        return math.fsum(y[last - j * m] for j in range(k)) / k

    mean = [average_at(n, h % m) for h in range(horizon)]
    errors = [y[t] - math.fsum(y[t - (j + 1) * m] for j in range(k)) / k for t in range(k * m, n)]
    sigma = _sd(errors) if errors else _sd([y[t] - y[t - m] for t in range(m, n)])
    sigma_h = [sigma] * horizon
    low, high = _band(mean, sigma_h)
    return Forecast("seasonal_average", mean, low, high, sigma, {"season": m, "seasons": k})


def moving_average(y: list[float], m: int, horizon: int, window: int | None = None) -> Forecast:
    _check_series(y, m, horizon)
    w = m if window is None else window
    if w < 1 or w > len(y):
        raise StaffplanError("the moving-average window must be between 1 and the history length")
    n = len(y)
    level = math.fsum(y[n - w :]) / w
    running = math.fsum(y[:w])
    errors = []
    for t in range(w, n):
        errors.append(y[t] - running / w)
        running += y[t] - y[t - w]
    sigma = _sd(errors)
    mean = [level] * horizon
    low, high = _band(mean, [sigma] * horizon)
    return Forecast("moving_average", mean, low, high, sigma, {"window": w})


def _hw_run(
    y: list[float],
    m: int,
    alpha: float,
    beta: float,
    gamma: float,
    trend_on: bool = True,
    horizon: int = 1,
):
    """One pass of additive Holt-Winters over the history.

    Returns (objective, one_step_sse, level, trend, seasonals, n_errors).
    With ``horizon`` 1 the objective is the usual one-step squared error. With
    a longer horizon it is the squared error of forecasts made at the start of
    every season for the next ``horizon`` steps: the error you actually care
    about when you plan a week ahead.
    """
    n = len(y)
    # Starting values from the first few seasons (up to four): the level is the
    # first season's average, the trend is the average change per step between
    # the first and last of those seasons, and each seasonal value is that
    # slot's average distance from its own season's mean.
    k = max(1, min(4, n // m))
    means = [math.fsum(y[j * m : (j + 1) * m]) / m for j in range(k)]
    level = means[0]
    trend = (means[-1] - means[0]) / ((k - 1) * m) if trend_on and k > 1 else 0.0
    season = [math.fsum(y[j * m + i] - means[j] for j in range(k)) / k for i in range(m)]
    sse = 0.0
    multi = 0.0
    multi_n = 0
    for t in range(m, n):
        if horizon > 1 and t % m == 0 and t >= 2 * m:
            for h in range(min(horizon, n - t)):
                error = y[t + h] - (level + (h + 1) * trend + season[(t + h) % m])
                multi += error * error
                multi_n += 1
        s = season[t % m]
        error = y[t] - (level + trend + s)
        sse += error * error
        new_level = alpha * (y[t] - s) + (1.0 - alpha) * (level + trend)
        season[t % m] = gamma * (y[t] - level - trend) + (1.0 - gamma) * s
        if trend_on:
            trend = beta * (new_level - level) + (1.0 - beta) * trend
        level = new_level
    objective = multi / multi_n if multi_n else sse / max(1, n - m)
    return objective, sse, level, trend, season, n - m


@dataclass(frozen=True)
class HWParams:
    alpha: float
    beta: float
    gamma: float
    trend: bool = True


def fit_holt_winters(y: list[float], m: int, *, horizon: int = 1) -> HWParams:
    """Choose alpha, beta, gamma and whether to keep a trend at all.

    A coarse grid first, then repeated small steps on one parameter at a time
    until nothing improves. Plain, slow and predictable. ``horizon`` picks
    what "best" means: 1 = best at the next interval (the textbook choice),
    a full season = best at forecasting a whole season ahead.
    """
    best = None
    for trend_on in (False, True):
        for a in (0.01, 0.05, 0.2, 0.5, 0.8):
            for g in (0.05, 0.2, 0.4, 0.7):
                for b in (0.01, 0.1) if trend_on else (0.0,):
                    value = _hw_run(y, m, a, b, g, trend_on, horizon)[0]
                    if best is None or value < best[0]:
                        best = (value, a, b, g, trend_on)
    value, a, b, g, trend_on = best
    step = 0.1
    while step > 0.003:
        improved = False
        for which in (0, 1, 2) if trend_on else (0, 2):
            for sign in (-1.0, 1.0):
                trial = [a, b, g]
                trial[which] = min(0.999, max(0.001, trial[which] + sign * step))
                got = _hw_run(y, m, trial[0], trial[1], trial[2], trend_on, horizon)[0]
                if got < value * (1.0 - 1e-9):
                    value, (a, b, g) = got, trial
                    improved = True
        if not improved:
            step /= 2.0
    return HWParams(a, b, g, trend_on)


def holt_winters(
    y: list[float],
    m: int,
    horizon: int,
    params: HWParams | None = None,
    *,
    tune_for_horizon: bool = True,
) -> Forecast:
    """Additive Holt-Winters. Tuned for the forecast horizon unless told otherwise."""
    _check_series(y, m, horizon)
    if params is None:
        params = fit_holt_winters(y, m, horizon=min(horizon, m) if tune_for_horizon else 1)
    alpha, beta, gamma = params.alpha, params.beta, params.gamma
    for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if not 0 <= value <= 1:
            raise StaffplanError(f"Holt-Winters {name} must be between 0 and 1")
    _, sse, level, trend, season, n_err = _hw_run(y, m, alpha, beta, gamma, params.trend)
    n = len(y)
    mean = [max(0.0, level + (h + 1) * trend + season[(n + h) % m]) for h in range(horizon)]
    sigma = math.sqrt(sse / n_err) if n_err else 0.0
    sigma_h = []
    # The variance formula is written with beta = alpha * beta-star.
    b = alpha * beta if params.trend else 0.0
    for step in range(1, horizon + 1):
        # Forecast variance of the additive model with additive errors.
        k = (step - 1) // m
        variance = (
            1.0
            + (step - 1) * (alpha**2 + alpha * b * step + b**2 * step * (2 * step - 1) / 6.0)
            + gamma * k * (2 * alpha + gamma + b * m * (k + 1))
        )
        sigma_h.append(sigma * math.sqrt(variance))
    low, high = _band(mean, sigma_h)
    return Forecast(
        "holt_winters" if tune_for_horizon else "holt_winters_1step",
        mean,
        low,
        high,
        sigma,
        {
            "alpha": round(alpha, 4),
            "beta": round(beta, 4) if params.trend else None,
            "gamma": round(gamma, 4),
            "trend": params.trend,
            "season": m,
        },
    )


def run_method(method: str, y: list[float], m: int, horizon: int) -> Forecast:
    if method == "seasonal_naive":
        return seasonal_naive(y, m, horizon)
    if method == "seasonal_average":
        return seasonal_average(y, m, horizon)
    if method == "moving_average":
        return moving_average(y, m, horizon)
    if method == "holt_winters":
        return holt_winters(y, m, horizon)
    if method == "holt_winters_1step":
        return holt_winters(y, m, horizon, tune_for_horizon=False)
    raise StaffplanError(f"unknown forecast method '{method}' (choose from: {', '.join(METHODS)})")


@dataclass(frozen=True)
class Score:
    """How a method did in the backtest."""

    method: str
    folds: int
    points: int
    mae: float
    rmse: float
    mape: float | None  # percent; None when every actual value was zero
    mape_skipped: int  # points left out of MAPE because the actual value was zero
    wape: float | None  # total absolute error / total actual, percent
    mase: float  # below 1 = better than "same as last season" was on the training data
    bias: float  # mean of (forecast - actual); positive = over-forecast
    coverage: float  # share of actual values inside the 95% interval

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def backtest(
    y: list[float],
    m: int,
    horizon: int,
    *,
    min_train: int | None = None,
    methods: tuple[str, ...] = METHODS,
    max_folds: int | None = None,
) -> list[Score]:
    """Rolling-origin backtest. Returns one Score per method, best (lowest MASE) first.

    ``max_folds`` keeps only the most recent folds (the training window still
    starts at the beginning of the history).
    """
    start = 4 * m if min_train is None else min_train
    if max_folds is not None:
        if max_folds < 1:
            raise StaffplanError("the number of backtest folds must be at least 1")
        possible = (len(y) - start) // horizon
        start += max(0, possible - max_folds) * horizon
    if start < 2 * m:
        raise StaffplanError("the first training window must cover at least two seasons")
    if len(y) < start + horizon:
        raise StaffplanError(
            f"not enough history to backtest: need {start + horizon} intervals, got {len(y)}"
        )
    _check_series(y, m, horizon)
    scores = []
    for method in methods:
        abs_errors: list[float] = []
        sq_sum = 0.0
        pct: list[float] = []
        scaled: list[float] = []
        bias = 0.0
        inside = 0
        skipped = 0
        folds = 0
        actual_total = 0.0
        origin = start
        while origin + horizon <= len(y):
            train = y[:origin]
            scale = math.fsum(abs(train[t] - train[t - m]) for t in range(m, origin)) / (origin - m)
            fc = run_method(method, train, m, horizon)
            for h in range(horizon):
                actual = y[origin + h]
                error = actual - fc.mean[h]
                abs_errors.append(abs(error))
                sq_sum += error * error
                bias += -error
                actual_total += abs(actual)
                if actual != 0:
                    pct.append(abs(error / actual) * 100.0)
                else:
                    skipped += 1
                if scale > 0:
                    scaled.append(abs(error) / scale)
                if fc.low[h] <= actual <= fc.high[h]:
                    inside += 1
            folds += 1
            origin += horizon
        n = len(abs_errors)
        scores.append(
            Score(
                method=method,
                folds=folds,
                points=n,
                mae=math.fsum(abs_errors) / n,
                rmse=math.sqrt(sq_sum / n),
                mape=math.fsum(pct) / len(pct) if pct else None,
                mape_skipped=skipped,
                wape=100.0 * math.fsum(abs_errors) / actual_total if actual_total > 0 else None,
                mase=math.fsum(scaled) / len(scaled) if scaled else math.inf,
                bias=bias / n,
                coverage=inside / n,
            )
        )
    scores.sort(key=lambda s: (s.mase, s.method))
    return scores


def verdict(scores: list[Score]) -> str:
    """One plain sentence on which method won and whether the fancy one was worth it."""
    best = scores[0]
    names = {
        "seasonal_naive": "copying the same interval from last week (seasonal naive)",
        "seasonal_average": "averaging the same interval over recent weeks (seasonal average)",
        "moving_average": "a flat moving average",
        "holt_winters": "Holt-Winters tuned for the full horizon",
        "holt_winters_1step": "Holt-Winters tuned the textbook one-step way",
    }
    text = f"Best on unseen data: {names.get(best.method, best.method)}, MASE {best.mase:.2f}"
    if best.wape is not None:
        text += f", total error {best.wape:.1f}% of volume"
    text += "."
    hw = min(
        (s for s in scores if s.method.startswith("holt_winters")),
        key=lambda s: s.mase,
        default=None,
    )
    if hw is not None and not best.method.startswith("holt_winters"):
        text += (
            f" The simple method beat Holt-Winters (MASE {hw.mase:.2f}), "
            "so the simple method is the one to use here."
        )
    elif hw is not None:
        simple = next((s for s in scores if not s.method.startswith("holt_winters")), None)
        if simple is not None:
            text += (
                f" Holt-Winters beat the best simple method "
                f"({simple.method}, MASE {simple.mase:.2f})."
            )
    return text
