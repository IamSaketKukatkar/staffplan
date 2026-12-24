"""Does the simulator agree with the Erlang formulas where the formulas are exact?

For a grid of team sizes and loads, run independent replications of a steady
M/M/c queue and check whether the Erlang C value falls inside the simulation's
95% confidence interval for three measures: the chance of waiting, the service
level within 20 seconds, and the average wait. If the simulator is right,
about 95% of those checks should pass (not 100%: a 95% interval is meant to
miss one time in twenty, and with only ten runs per cell the intervals are
themselves rough).

Then two things the formulas do not cover exactly:
* Erlang A (customers give up) against the simulator, and
* lognormal handling times against the exponential that Erlang C assumes.

Run:  python scripts/validate_sim.py docs/results/sim_validation.json
"""

from __future__ import annotations

import json
import platform
import sys
import time

from staffplan import erlang
from staffplan.sim import Dist, replicate, steady_config

AHT = 180.0
TARGET = 20.0
REPLICATIONS = 10
ARRIVALS_PER_RUN = 60_000
SERVERS = (1, 2, 5, 10, 20, 50, 100)
LOADS = (0.5, 0.7, 0.8, 0.9, 0.95)


def run_cell(servers: int, rho: float, dist: Dist, patience: float | None, seed: int) -> dict:
    rate = rho * servers / AHT
    # Busier queues take longer to settle, so they get longer runs.
    stretch = 1.0 if rho < 0.9 else 3.0 if rho < 0.95 else 6.0
    hours = stretch * ARRIVALS_PER_RUN / (rate * 3600.0)
    cfg = steady_config(
        servers,
        rate,
        dist,
        target_time=TARGET,
        patience=patience,
        hours=hours,
        warmup_hours=hours * 0.1,
        seed=seed,
    )
    est = replicate(cfg, REPLICATIONS)
    theory = erlang.metrics(servers, rate, AHT, TARGET, patience)
    row = {"servers": servers, "rho": rho, "hours_per_run": round(hours, 1)}
    for sim_name, theory_value in (
        ("p_wait", theory.p_wait),
        ("service_level", theory.service_level),
        ("asa", theory.asa),
        ("abandon_rate", theory.abandon_rate),
    ):
        e = est[sim_name]
        row[sim_name] = {
            "theory": theory_value,
            "sim": e.mean,
            "ci_low": e.low,
            "ci_high": e.high,
            # When waiting is so rare that no run saw it, every run returns
            # the same value and the interval has zero width. A formula value
            # within one in a million of it counts as agreement.
            "inside": e.contains(theory_value) or abs(theory_value - e.mean) < 1e-6,
        }
    return row


def main(path: str) -> None:
    started = time.perf_counter()
    grid = []
    seed = 1000
    for servers in SERVERS:
        for rho in LOADS:
            seed += 100
            grid.append(run_cell(servers, rho, Dist("exp", AHT), None, seed))
            print(f"M/M/{servers} rho={rho} done", file=sys.stderr)
    checks = [row[m]["inside"] for row in grid for m in ("p_wait", "service_level", "asa")]
    erlang_a = []
    for servers, rho, patience in ((10, 0.9, 120.0), (10, 1.1, 120.0), (50, 0.96, 360.0),
                                   (50, 1.2, 60.0), (100, 1.0, 180.0)):  # fmt: skip
        seed += 100
        row = run_cell(servers, rho, Dist("exp", AHT), patience, seed)
        row["patience"] = patience
        erlang_a.append(row)
        print(f"M/M/{servers}+M rho={rho} done", file=sys.stderr)
    a_checks = [
        row[m]["inside"] for row in erlang_a for m in ("p_wait", "service_level", "abandon_rate")
    ]
    lognormal = []
    for servers, rho in ((5, 0.8), (20, 0.9), (50, 0.95)):
        for cv in (0.5, 1.0, 2.0):
            seed += 100
            row = run_cell(servers, rho, Dist("lognormal", AHT, cv), None, seed)
            row["cv"] = cv
            lognormal.append(row)
            print(f"M/LN/{servers} rho={rho} cv={cv} done", file=sys.stderr)
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "aht_seconds": AHT,
        "target_seconds": TARGET,
        "replications": REPLICATIONS,
        "arrivals_per_run_base": ARRIVALS_PER_RUN,
        "mmc_grid": grid,
        "mmc_checks": len(checks),
        "mmc_checks_inside": sum(checks),
        "mmc_max_abs_diff_p_wait": max(
            abs(r["p_wait"]["sim"] - r["p_wait"]["theory"]) for r in grid
        ),
        "mmc_max_abs_diff_service_level": max(
            abs(r["service_level"]["sim"] - r["service_level"]["theory"]) for r in grid
        ),
        "mmc_max_rel_diff_asa": max(
            abs(r["asa"]["sim"] / r["asa"]["theory"] - 1.0)
            for r in grid
            if r["asa"]["theory"] > 1.0
        ),
        "erlang_a": erlang_a,
        "erlang_a_checks": len(a_checks),
        "erlang_a_checks_inside": sum(a_checks),
        "lognormal": lognormal,
        "seconds": round(time.perf_counter() - started, 1),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    print(
        f"M/M/c: {sum(checks)} of {len(checks)} formula values inside the simulated 95% interval; "
        f"Erlang A: {sum(a_checks)} of {len(a_checks)}; took {result['seconds']} s"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/results/sim_validation.json")
