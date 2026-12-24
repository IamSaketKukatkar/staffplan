"""Real-data case study: staff a week of NYC 311 requests from a forecast.

Data: every 311 service request routed to the NYPD between two dates,
downloaded with ``staffplan fetch-311`` (public data from NYC Open Data).

What the script does:

1. counts arrivals per hour for 16 whole weeks;
2. hides the last week, and on the first 15 weeks runs a rolling backtest of
   the forecasting methods;
3. forecasts the hidden week with the winning method and builds a full plan
   (people per hour, shifts) for it;
4. scores that plan several ways: the Erlang formula, a simulation with random
   arrivals at the forecast rates, and a replay of the real timestamps of the
   hidden week, with exponential and with lognormal handling times;
5. repeats the comparison with "perfect foresight" staffing (computed from the
   real hourly counts) to separate forecast error from what the formula
   itself misses;
6. staffs for a busier week than forecast (the 80th percentile of the forecast
   range) to show what a safety margin costs and buys.

The 311 data has no handling times, so the handling time is a scenario input
and is labelled as such everywhere.

Run:  python scripts/case_study_311.py DATA.csv docs/results/case_study_311.json
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import sys
import time

from staffplan import erlang
from staffplan.data import load_arrival_times, load_history
from staffplan.forecast import backtest, run_method, verdict
from staffplan.plan import Demand, make_plan
from staffplan.scenario import Scenario
from staffplan.sim import AgentGroup, Dist, SimConfig, TaskClass, estimate, simulate

AHT = 180.0  # scenario input: 3 minutes to triage one request
TARGET_SL = 0.80
TARGET_TIME = 60.0
SHRINKAGE = 0.30
MAX_OCCUPANCY = 0.85
REPLICATIONS = 20
M = 168


def replay(times: list[float], staff: list[int], dist: Dist, reps: int) -> dict:
    """Simulate the real arrival times against a headcount per hour."""
    per_hour_arrived = [0] * M
    per_hour_ok = [0] * M
    levels, waits = [], []
    for r in range(reps):
        cfg = SimConfig(
            classes=[TaskClass("work", dist, target_time=TARGET_TIME)],
            groups=[AgentGroup("team", ("work",), tuple(staff))],
            intervals=M,
            arrival_times={"work": times},
            seed=500 + r,
        )
        result = simulate(cfg)
        levels.append(result.total.service_level)
        waits.append(result.total.mean_wait)
        for row in result.intervals:
            per_hour_arrived[row.index] += row.arrived
            per_hour_ok[row.index] += row.answered_in_target
    hourly = [
        per_hour_ok[i] / per_hour_arrived[i] if per_hour_arrived[i] else 1.0 for i in range(M)
    ]
    sl = estimate(levels)
    return {
        "service_level": sl.mean,
        "ci_low": sl.low,
        "ci_high": sl.high,
        "mean_wait": estimate(waits).mean,
        "hours_below_target": sum(1 for v in hourly if v < TARGET_SL),
        "hourly": hourly,
    }


def formula(counts: list[float], staff: list[int]) -> dict:
    total = ok = 0.0
    hourly = []
    for volume, n in zip(counts, staff, strict=True):
        m = erlang.mmc(n, volume / 3600.0, AHT, TARGET_TIME)
        hourly.append(m.service_level)
        ok += m.service_level * volume
        total += volume
    return {
        "service_level": ok / total,
        "hours_below_target": sum(1 for v in hourly if v < TARGET_SL),
        "hourly": hourly,
    }


def main(data_path: str, out_path: str) -> None:
    started = time.perf_counter()
    history = load_history(data_path, whole_weeks=True)
    y = [float(c) for c in history.counts]
    weeks = len(y) // M
    train, actual = y[: (weeks - 1) * M], y[(weeks - 1) * M :]
    scores = backtest(train, M, M, min_train=4 * M, max_folds=8)
    best = scores[0].method
    fc = run_method(best, train, M, M)

    scn = Scenario(
        name="NYC 311 requests routed to NYPD: triage desk (handling time is a scenario input)",
        per_interval=tuple(fc.mean),
        aht=AHT,
        target_sl=TARGET_SL,
        target_time=TARGET_TIME,
        max_occupancy=MAX_OCCUPANCY,
        shrinkage=SHRINKAGE,
        replications=REPLICATIONS,
    )
    demand = Demand(list(fc.mean), list(fc.low), list(fc.high), 60, best, scores, verdict(scores))
    plan = make_plan(scn, demand=demand)
    staff = [row.available for row in plan.intervals]

    week_start = history.time_of((weeks - 1) * M)
    times = load_arrival_times(data_path, week_start, week_start + dt.timedelta(days=7))

    abs_err = sum(abs(a - f) for a, f in zip(actual, fc.mean, strict=True))
    inside = sum(1 for a, lo, hi in zip(actual, fc.low, fc.high, strict=True) if lo <= a <= hi)
    peak_hour = max(range(M), key=lambda i: actual[i])
    # Are arrivals inside an hour as regular as a Poisson process? Count per
    # minute within each hour; for Poisson, variance / mean is about 1.
    per_minute = [0] * (M * 60)
    for t in times:
        per_minute[int(t // 60)] += 1
    ratios = []
    for h in range(M):
        chunk = per_minute[h * 60 : (h + 1) * 60]
        mean = sum(chunk) / 60
        if mean > 0:
            ratios.append(sum((c - mean) ** 2 for c in chunk) / 59 / mean)
    ratios.sort()

    # Staffing if the true hourly counts had been known in advance.
    perfect = [
        erlang.required_agents(a / 3600.0, AHT, TARGET_SL, TARGET_TIME).agents for a in actual
    ]
    exp, lognormal = Dist("exp", AHT), Dist("lognormal", AHT, 1.0)
    # The same plan again, but staffed for a busier week than the forecast: the
    # 80th percentile of the forecast range in every hour (mean + 0.84 sigma).
    buffered_demand = [
        mean + 0.8416 * (high - mean) / 1.96 for mean, high in zip(fc.mean, fc.high, strict=True)
    ]
    buffered = make_plan(
        scn.changed(per_interval=tuple(buffered_demand), replications=2),
        demand=Demand(buffered_demand, buffered_demand, buffered_demand, 60, best),
    )
    buffered_staff = [row.available for row in buffered.intervals]
    results = {
        "plan_formula_on_forecast": {
            "service_level": plan.formula_sl,
            "hours_below_target": sum(1 for r in plan.intervals if r.formula_sl < TARGET_SL),
        },
        "plan_sim_poisson_on_forecast": {
            "service_level": plan.sim["service_level"].mean,
            "ci_low": plan.sim["service_level"].low,
            "ci_high": plan.sim["service_level"].high,
            "mean_wait": plan.sim["mean_wait"].mean,
            "hours_below_target": sum(1 for r in plan.intervals if r.sim_sl < TARGET_SL),
        },
        "plan_formula_on_actual_counts": formula(actual, staff),
        "plan_replay_exponential": replay(times, staff, exp, REPLICATIONS),
        "plan_replay_lognormal_cv1": replay(times, staff, lognormal, REPLICATIONS),
        "buffered_formula_on_actual_counts": formula(actual, buffered_staff),
        "buffered_replay_exponential": replay(times, buffered_staff, exp, REPLICATIONS),
        "perfect_formula": formula(actual, perfect),
        "perfect_replay_exponential": replay(times, perfect, exp, REPLICATIONS),
        "perfect_replay_lognormal_cv1": replay(times, perfect, lognormal, REPLICATIONS),
    }
    # The hours where the replay falls furthest below what the formula promised.
    rep, form = results["plan_replay_exponential"]["hourly"], [r.formula_sl for r in plan.intervals]
    worst = sorted(range(M), key=lambda i: rep[i] - form[i])[:5]
    out = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "data": {
            "source": "NYC Open Data, 311 Service Requests from 2020 to Present (erm2-nwe9)",
            "filter": "agency = NYPD",
            "rows": history.rows_read,
            "first_hour": history.start.isoformat(),
            "weeks": weeks,
            "mean_per_hour": sum(y) / len(y),
            "max_per_hour": max(y),
            "min_per_hour": min(y),
        },
        "scenario": {
            "aht_seconds": AHT,
            "target_service_level": TARGET_SL,
            "target_seconds": TARGET_TIME,
            "shrinkage": SHRINKAGE,
            "max_occupancy": MAX_OCCUPANCY,
            "replications": REPLICATIONS,
        },
        "backtest_on_first_15_weeks": [s.to_dict() for s in scores],
        "chosen_method": best,
        "hidden_week": {
            "start": week_start.isoformat(),
            "actual_arrivals": sum(actual),
            "forecast_arrivals": sum(fc.mean),
            "wape_percent": 100.0 * abs_err / sum(actual),
            "hours_inside_95_range": inside,
            "peak_hour": plan.demand.label(peak_hour),
            "peak_actual": actual[peak_hour],
            "peak_forecast": fc.mean[peak_hour],
            "per_minute_dispersion_median": ratios[len(ratios) // 2],
            "per_minute_dispersion_p90": ratios[int(0.9 * len(ratios))],
        },
        "plan": {
            "peak_people": max(r.agents for r in plan.intervals),
            "min_people": min(r.agents for r in plan.intervals),
            "peak_on_rota": max(r.rostered for r in plan.intervals),
            "rota_hours_needed": sum(r.rostered for r in plan.intervals),
            "rota_hours_scheduled": sum(r.scheduled for r in plan.intervals),
            "rota_hours_if_flat_at_peak": max(r.rostered for r in plan.intervals) * M,
            "roster_cost": plan.roster.cost,
            "roster_method": plan.roster.method,
            "greedy_cost": plan.greedy_cost,
            "shift_assignments": plan.roster.people,
            "recommendation": plan.recommendation,
        },
        "buffered_plan": {
            "what": "staffed for the 80th percentile of the forecast range in every hour",
            "peak_people": max(r.agents for r in buffered.intervals),
            "rota_hours_scheduled": sum(r.scheduled for r in buffered.intervals),
            "roster_cost": buffered.roster.cost,
        },
        "perfect_foresight": {"peak_people": max(perfect), "person_hours": sum(perfect)},
        "results": {
            k: {kk: vv for kk, vv in v.items() if kk != "hourly"} for k, v in results.items()
        },
        "worst_hours_vs_formula": [
            {
                "hour": plan.demand.label(i),
                "forecast": fc.mean[i],
                "actual": actual[i],
                "people": staff[i],
                "formula_sl": form[i],
                "replay_sl": rep[i],
            }
            for i in worst
        ],
        "hourly": {
            "forecast": fc.mean,
            "actual": actual,
            "people_on_queue": staff,
            "formula_sl": form,
            "replay_sl": rep,
        },
        "seconds": round(time.perf_counter() - started, 1),
    }

    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(clean(out), handle, indent=1)
        handle.write("\n")
    for key, value in out["results"].items():
        print(f"{key:32s} SL {value['service_level']:.3f}  hours below target "
              f"{value['hours_below_target']}")  # fmt: skip
    print(f"took {out['seconds']} s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: case_study_311.py DATA.csv OUT.json")
    main(sys.argv[1], sys.argv[2])
