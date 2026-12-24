"""Measure speed and the greedy scheduler's distance from the best possible roster.

Every timing is the best of several repeats, because a laptop running other
programs makes single timings noisy. The load average is recorded so a reader
can tell how busy the machine was.

Run:  python scripts/bench.py examples/nyc311_nypd_hourly.csv docs/results/bench.json
"""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import sys
import time

from staffplan import erlang, schedule
from staffplan.data import load_history
from staffplan.errors import StaffplanError
from staffplan.forecast import seasonal_average
from staffplan.plan import make_plan
from staffplan.scenario import load_scenario
from staffplan.sim import AgentGroup, Dist, SimConfig, TaskClass, simulate, steady_config

REPEATS = 5


def best_of(fn, repeats=REPEATS):
    times = []
    value = None
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        times.append(time.perf_counter() - start)
    return min(times), statistics.median(times), value


def sim_speed() -> list[dict]:
    out = []
    simple = steady_config(20, 0.9 * 20 / 180, Dist("exp", 180), hours=1000, warmup_hours=10)
    n = 500
    busy = SimConfig(
        classes=[
            TaskClass("urgent", Dist("lognormal", 240, 0.8), priority=0, patience=300,
                      deadline=1800),
            TaskClass("standard", Dist("lognormal", 420, 1.2), priority=1, patience=1200,
                      deadline=28800),
        ],
        groups=[
            AgentGroup("seniors", ("urgent", "standard"), (6,) * n),
            AgentGroup("generalists", ("standard",), (30,) * n),
        ],
        intervals=n,
        rates={"urgent": [60] * n, "standard": [270] * n},
    )  # fmt: skip
    for name, cfg in (("one queue, exponential", simple), ("two classes, skills, patience", busy)):
        best, median, result = best_of(lambda cfg=cfg: simulate(cfg))
        out.append(
            {
                "case": name,
                "events": result.events,
                "best_seconds": best,
                "median_seconds": median,
                "events_per_second_best": result.events / best,
                "events_per_second_median": result.events / median,
            }
        )
    return out


def week_requirement(history_path: str) -> list[int]:
    """People needed on the rota for each hour of next week, from the real 311 counts."""
    history = load_history(history_path, whole_weeks=True)
    fc = seasonal_average([float(c) for c in history.counts], 168, 168)
    return [
        erlang.required_agents(v / 3600.0, 180.0, 0.8, 60.0, max_occupancy=0.85,
                               shrinkage=0.3).rostered
        for v in fc.mean
    ]  # fmt: skip


def schedule_speed(required: list[int]) -> dict:
    out = {"intervals": len(required), "person_hours_required": sum(required), "menus": []}
    for label, lengths in (
        ("4, 6 and 8 hour shifts, same hourly cost", {4: 4.0, 6: 6.0, 8: 8.0}),
        ("4, 6 and 8 hour shifts, short ones cost 10% and 5% more per hour",
         {4: 4.4, 6: 6.3, 8: 8.0}),
        ("8 hour shifts only", {8: 8.0}),
    ):  # fmt: skip
        shifts = schedule.make_shifts(len(required), lengths)
        g_best, _, quick = best_of(lambda s=shifts: schedule.greedy(required, s))
        f_best, _, best = best_of(lambda s=shifts: schedule.exact_flow(required, s))
        out["menus"].append(
            {
                "menu": label,
                "templates": len(shifts),
                "greedy_seconds": g_best,
                "exact_seconds": f_best,
                "greedy_cost": quick.cost,
                "optimal_cost": best.cost,
                "gap_percent": 100.0 * schedule.gap(quick, best),
                "simple_lower_bound": schedule.lower_bound(required, shifts),
            }
        )
    return out


def random_gaps(count: int = 200) -> dict:
    """Greedy against the proved optimum on random week-long demand curves."""
    rng = random.Random(2026)
    gaps = []
    lengths = {4: 4.4, 6: 6.3, 8: 8.0}
    shifts = schedule.make_shifts(168, lengths)
    for _ in range(count):
        base = rng.uniform(2, 12)
        swing = rng.uniform(0.2, 0.9)
        peak_hour = rng.randint(8, 20)
        day_factors = [1.0 + rng.uniform(-0.15, 0.15) for _ in range(7)]
        required = []
        for t in range(168):
            hour = t % 24
            distance = min(abs(hour - peak_hour), 24 - abs(hour - peak_hour))
            shape = 1.0 - swing * distance / 12.0
            level = base * day_factors[t // 24] * shape * 3
            required.append(max(0, round(level + rng.gauss(0, 0.7))))
        if not any(required):
            continue
        gaps.append(
            100.0
            * schedule.gap(schedule.greedy(required, shifts), schedule.exact_flow(required, shifts))
        )
    gaps.sort()
    return {
        "cases": len(gaps),
        "mean_gap_percent": statistics.fmean(gaps),
        "median_gap_percent": statistics.median(gaps),
        "p90_gap_percent": gaps[int(0.9 * len(gaps))],
        "max_gap_percent": gaps[-1],
        "optimal_found_by_greedy": sum(1 for g in gaps if g < 1e-9),
    }


def small_cases(count: int = 300) -> dict:
    """Both exact methods and greedy on small cases with a break in every shift."""
    rng = random.Random(7)
    agree = proved = 0
    gaps = []
    for _ in range(count):
        n = rng.randint(6, 9)
        required = [rng.randint(0, 3) for _ in range(n)]
        if not any(required):
            continue
        plain = schedule.make_shifts(n, {2: 2.3, 3: 3.2, 4: 4.0})
        a = schedule.exact_flow(required, plain)
        b = schedule.branch_and_bound(required, plain, max_nodes=300_000)
        agree += abs(a.cost - b.cost) < 1e-9 and b.optimal
        broken = schedule.make_shifts(n, {4: 3.0, 6: 5.0}, break_after=2)
        try:
            best = schedule.branch_and_bound(required, broken, max_nodes=300_000)
        except StaffplanError:
            continue  # no shift with a break can cover this case
        if best.optimal:
            proved += 1
            gaps.append(100.0 * schedule.gap(schedule.greedy(required, broken), best))
    return {
        "cases": count,
        "flow_and_search_agree": int(agree),
        "break_cases_proved_optimal": proved,
        "break_mean_gap_percent": statistics.fmean(gaps) if gaps else None,
        "break_max_gap_percent": max(gaps) if gaps else None,
    }


def main(history_path: str, out_path: str) -> None:
    started = time.perf_counter()
    required = week_requirement(history_path)
    big_c, _, value = best_of(lambda: erlang.erlang_c(10_000, 9_900.0))
    staffing_s, _, staffing = best_of(
        lambda: erlang.required_agents(5000 / 360.0, 360.0, 0.9, 10.0)
    )
    scenario = os.path.join(os.path.dirname(history_path), "scenario_311.toml")
    plan_s, _, plan = best_of(lambda: make_plan(load_scenario(scenario)), repeats=3)
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "load_average_at_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "cpu_count": os.cpu_count(),
        "repeats": REPEATS,
        "simulator": sim_speed(),
        "erlang": {
            "erlang_c_10000_servers_seconds": big_c,
            "erlang_c_10000_servers_value": value,
            "required_agents_5000_erlangs_seconds": staffing_s,
            "required_agents_5000_erlangs": staffing.agents,
        },
        "schedule_real_week": schedule_speed(required),
        "schedule_random_weeks": random_gaps(),
        "schedule_small_cases": small_cases(),
        "full_plan_seconds": plan_s,
        "full_plan_intervals": len(plan.intervals),
        "seconds": None,
    }
    result["seconds"] = round(time.perf_counter() - started, 1)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: bench.py HOURLY.csv OUT.json")
    main(sys.argv[1], sys.argv[2])
