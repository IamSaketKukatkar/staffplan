"""Turn results into text: terminal, Markdown and CSV views of a plan and its parts."""

from __future__ import annotations

from staffplan.erlang import QueueMetrics
from staffplan.forecast import Score
from staffplan.plan import PlanResult, WhatIf
from staffplan.report import md_escape, pct, secs, table, to_csv


def sensitivity_rows(rows: list[QueueMetrics], chosen: int | None) -> tuple[list[str], list[list]]:
    headers = ["People", "Service level", "Average wait", "Have to wait", "Occupancy"]
    if any(m.abandon_rate > 0 for m in rows):
        headers.append("Give up")
    out = []
    for m in rows:
        mark = " <- plan" if chosen is not None and m.servers == chosen else ""
        row = [
            f"{m.servers}{mark}",
            pct(m.service_level, 1) if m.stable else "0% (cannot keep up)",
            secs(m.mean_wait),
            pct(m.p_wait, 1),
            pct(m.occupancy, 1),
        ]
        if len(headers) == 6:
            row.append(pct(m.abandon_rate, 1))
        out.append(row)
    return headers, out


def backtest_rows(scores: list[Score]) -> tuple[list[str], list[list]]:
    headers = ["Method", "Weeks", "MASE", "Error % of volume", "MAPE", "Bias", "Inside 95% range"]
    rows = [
        [
            s.method,
            s.folds,
            f"{s.mase:.2f}",
            "n/a" if s.wape is None else f"{s.wape:.1f}%",
            "n/a" if s.mape is None else f"{s.mape:.1f}%",
            f"{s.bias:+.1f}",
            pct(s.coverage, 1),
        ]
        for s in scores
    ]
    return headers, rows


def _daily(plan: PlanResult) -> tuple[list[str], list[list]]:
    """One row per day: volume, peak, people-hours."""
    per_day = plan.demand.per_day
    rows = []
    for start in range(0, len(plan.intervals), per_day):
        day = plan.intervals[start : start + per_day]
        busiest = max(day, key=lambda r: (r.agents, r.demand))
        label = day[0].label.split(" ")[0] if " " in day[0].label else "day"
        arrived = sum(r.demand for r in day)
        sl = sum((r.sim_sl or 0.0) * r.demand for r in day) / arrived if arrived else 1.0
        rows.append(
            [
                label,
                f"{arrived:,.0f}",
                busiest.label.split(" ")[-1],
                busiest.agents,
                min(r.agents for r in day),
                sum(r.rostered for r in day),
                sum(r.scheduled for r in day),
                pct(sl, 1),
            ]
        )
    headers = [
        "Day",
        "Arrivals",
        "Busiest",
        "Peak people",
        "Fewest",
        "Rota needed",
        "Rota scheduled",
        "Simulated SL",
    ]
    return headers, rows


def interval_rows(plan: PlanResult) -> tuple[list[str], list[list]]:
    headers = [
        "interval",
        "expected_arrivals",
        "arrivals_low",
        "arrivals_high",
        "people_needed",
        "rota_needed",
        "rota_scheduled",
        "people_available",
        "formula_service_level",
        "simulated_service_level",
        "simulated_wait_seconds",
    ]
    rows = [
        [
            r.label,
            round(r.demand, 2),
            round(r.demand_low, 2),
            round(r.demand_high, 2),
            r.agents,
            r.rostered,
            r.scheduled,
            r.available,
            round(r.formula_sl, 4),
            None if r.sim_sl is None else round(r.sim_sl, 4),
            None if r.sim_wait is None else round(r.sim_wait, 2),
        ]
        for r in plan.intervals
    ]
    return headers, rows


def plan_csv(plan: PlanResult) -> str:
    return to_csv(*interval_rows(plan))


def plan_text(plan: PlanResult, *, markdown: bool = False) -> str:
    scn = plan.scenario
    peak = plan.intervals[plan.peak]
    name = md_escape(scn.name) if markdown else scn.name
    h1, h2, bullet = ("# ", "## ", "* ") if markdown else ("", "", "- ")
    out = [f"{h1}{name}", ""]
    out += [f"{bullet}{md_escape(line) if markdown else line}" for line in plan.recommendation]
    out += ["", f"{h2}What if, at the busiest interval ({peak.label})", ""]
    out.append(table(*sensitivity_rows(plan.sensitivity, peak.agents), markdown=markdown))
    out += ["", f"{h2}Day by day", ""]
    out.append(table(*_daily(plan), markdown=markdown))
    if plan.demand.scores:
        out += ["", f"{h2}Forecast methods, tested on weeks they had not seen", ""]
        out.append(table(*backtest_rows(plan.demand.scores), markdown=markdown))
    if markdown:
        used = [[k, v] for k, v in plan.roster.counts.items() if v]
        shifts = table(["Shift (start + length)", "People"], used, markdown=True)
        out += ["", f"{h2}Shifts", "", shifts]
        headers, rows = interval_rows(plan)
        out += ["", f"{h2}Every interval", "", table(headers, rows, markdown=True)]
    out.append("")
    verdict = "meets" if plan.meets_target else "MISSES"
    out.append(
        f"Result: the plan {verdict} the target of {pct(scn.target_sl)} within "
        f"{secs(scn.target_time)} (simulated {pct(plan.sim['service_level'].mean, 1)})."
    )
    return "\n".join(out) + "\n"


def whatif_text(result: WhatIf) -> str:
    rows = [list(r) for r in result.rows]
    return (
        f"What if: {result.label}\n\n"
        + table(["Measure", "Today", "What if"], rows)
        + "\n\n"
        + result.summary
        + "\n"
    )
