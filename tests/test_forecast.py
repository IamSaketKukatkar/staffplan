import math
import random

import pytest

from staffplan.errors import StaffplanError
from staffplan.forecast import (
    METHODS,
    HWParams,
    backtest,
    fit_holt_winters,
    holt_winters,
    moving_average,
    run_method,
    seasonal_average,
    seasonal_naive,
    verdict,
)


def seasonal_series(seasons, m=12, trend=0.0, noise=0.0, seed=1, base=100.0):
    rng = random.Random(seed)
    return [
        base + trend * t + 30 * math.sin(2 * math.pi * (t % m) / m) + rng.gauss(0, noise)
        for t in range(seasons * m)
    ]


def test_seasonal_naive_repeats_the_last_season():
    y = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
    fc = seasonal_naive(y, 4, 6)
    assert fc.mean == [10.0, 20.0, 30.0, 40.0, 10.0, 20.0]
    # The interval widens by sqrt(2) once the forecast reuses the same season.
    assert (fc.high[4] - fc.mean[4]) == pytest.approx((fc.high[0] - fc.mean[0]) * math.sqrt(2))
    assert all(low >= 0 for low in fc.low)


def test_seasonal_average_averages_the_same_slot():
    y = [1.0, 100.0, 3.0, 200.0, 5.0, 300.0]
    fc = seasonal_average(y, 2, 2, seasons=3)
    assert fc.mean == [3.0, 200.0]
    assert seasonal_average(y, 2, 2, seasons=99).params["seasons"] == 3


def test_moving_average_is_a_flat_line():
    fc = moving_average([5.0, 5.0, 1.0, 2.0, 3.0, 6.0], 2, 3, window=3)
    assert fc.mean == [pytest.approx(11 / 3)] * 3
    assert fc.params == {"window": 3}


def test_perfectly_periodic_history_is_forecast_exactly():
    y = seasonal_series(6)
    for method in METHODS:
        if method == "moving_average":
            continue
        fc = run_method(method, y, 12, 12)
        for h in range(12):
            assert fc.mean[h] == pytest.approx(y[h], abs=1e-6), method


def test_holt_winters_follows_a_trend_that_naive_methods_miss():
    y = seasonal_series(10, trend=0.8, noise=2.0)
    train, future = y[:96], y[96:108]
    hw = holt_winters(train, 12, 12)
    naive = seasonal_naive(train, 12, 12)
    hw_error = sum(abs(a - f) for a, f in zip(future, hw.mean, strict=True))
    naive_error = sum(abs(a - f) for a, f in zip(future, naive.mean, strict=True))
    assert hw.params["trend"] is True
    assert hw_error < naive_error / 2


def test_fitted_holt_winters_weights_stay_in_range():
    y = seasonal_series(8, trend=0.3, noise=5.0, seed=4)
    for horizon in (1, 12):
        p = fit_holt_winters(y, 12, horizon=horizon)
        assert 0 < p.alpha < 1 and 0 <= p.beta < 1 and 0 < p.gamma < 1


def test_holt_winters_interval_follows_the_published_variance_formula():
    y = seasonal_series(6, noise=3.0)
    params = HWParams(0.3, 0.1, 0.2, True)
    fc = holt_winters(y, 12, 30, params)
    alpha, beta, gamma, m = 0.3, 0.3 * 0.1, 0.2, 12
    for h in (1, 7, 13, 30):
        k = (h - 1) // m
        variance = (
            1
            + (h - 1) * (alpha**2 + alpha * beta * h + beta**2 * h * (2 * h - 1) / 6)
            + gamma * k * (2 * alpha + gamma + beta * m * (k + 1))
        )
        half = fc.high[h - 1] - fc.mean[h - 1]
        assert half == pytest.approx(1.959963984540054 * fc.sigma * math.sqrt(variance))


def test_backtest_counts_folds_and_ranks_by_mase():
    y = seasonal_series(10, noise=4.0)
    scores = backtest(y, 12, 12, min_train=48)
    assert {s.method for s in scores} == set(METHODS)
    assert all(s.folds == 6 and s.points == 72 for s in scores)
    assert [s.mase for s in scores] == sorted(s.mase for s in scores)
    assert all(0 <= s.coverage <= 1 for s in scores)
    assert scores[-1].method == "moving_average"  # a flat line cannot follow a season
    recent = backtest(y, 12, 12, min_train=48, max_folds=2)
    assert all(s.folds == 2 for s in recent)


def test_backtest_never_peeks_at_the_future():
    y = seasonal_series(8, noise=4.0)
    changed = y[:84] + [v + 1000 for v in y[84:]]
    a = backtest(y, 12, 12, min_train=72, methods=("seasonal_naive",))[0]
    b = backtest(changed, 12, 12, min_train=72, methods=("seasonal_naive",))[0]
    # Only the last fold's actual values changed, so the error must change;
    # a forecast that had seen them would have followed them.
    assert b.mae > a.mae + 400


def test_mape_skips_zero_actuals_and_reports_how_many():
    y = [0.0, 10.0] * 8
    score = backtest(y, 2, 2, min_train=8, methods=("seasonal_naive",))[0]
    assert score.mape_skipped == 4
    assert score.mape == 0.0
    all_zero = backtest([0.0] * 16, 2, 2, min_train=8, methods=("seasonal_naive",))[0]
    assert all_zero.mape is None and all_zero.wape is None
    assert math.isinf(all_zero.mase)


def test_verdict_says_plainly_when_the_simple_method_wins():
    y = seasonal_series(10, noise=4.0)
    text = verdict(backtest(y, 12, 12, min_train=48))
    assert text.startswith("Best on unseen data")
    assert "MASE" in text


@pytest.mark.parametrize(
    "call",
    [
        lambda: seasonal_naive([1.0, 2.0, 3.0], 2, 1),  # under two seasons
        lambda: seasonal_naive([1.0] * 8, 0, 1),
        lambda: seasonal_naive([1.0] * 8, 4, 0),
        lambda: seasonal_naive([1.0, float("nan")] * 4, 4, 1),
        lambda: seasonal_average([1.0] * 8, 4, 1, seasons=0),
        lambda: moving_average([1.0] * 8, 4, 1, window=99),
        lambda: holt_winters([1.0] * 8, 4, 1, HWParams(1.5, 0.1, 0.1)),
        lambda: run_method("prophet", [1.0] * 8, 4, 1),
        lambda: backtest([1.0] * 8, 4, 4, min_train=4),
        lambda: backtest([1.0] * 10, 4, 4, min_train=8),
        lambda: backtest([1.0] * 40, 4, 4, min_train=8, max_folds=0),
    ],
)
def test_bad_inputs_raise_a_plain_error(call):
    with pytest.raises(StaffplanError):
        call()
