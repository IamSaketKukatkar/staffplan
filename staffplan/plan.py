"""The full plan: forecast -> people per interval -> shifts -> check by simulation.

This is the pipeline a workforce planner follows by hand, in one function:

1. forecast how much work arrives in each interval of the coming period;
2. for each interval, find the smallest team that hits the service target;
3. gross that up for shrinkage (leave, breaks, training);
4. find a low-cost set of shifts that covers it;
5. replay the period in the simulator with those shifts, because the formulas
   in step 2 treat every interval as if it stood alone;
6. say what it means in plain words, with a what-if table for the peak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from staffplan import erlang, schedule
from staffplan.data import History, load_history
from staffplan.errors import StaffplanError
from staffplan.forecast import Forecast, Score, backtest, run_method, verdict
from staffplan.report import clock, pct, secs
from staffplan.scenario import Scenario
from staffplan.sim import AgentGroup, Dist, Estimate, SimConfig, TaskClass, estimate, simulate

BACKTEST_MIN_WEEKS = 5


@dataclass
class Demand:
    mean: list[float]
    low: list[float]
    high: list[float]
    interval_minutes: int
    method: str  # how the numbers were produced
    scores: list[Score] = field(default_factory=list)
    verdict: str = ""
    history: History | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def per_day(self) -> int:
        return 24 * 60 // self.interval_minutes

    @property
    def is_week(self) -> bool:
        return len(self.mean) == 7 * self.per_day

    def label(self, index: int) -> str:
        text = clock(index, self.interval_minutes)
        if len(self.mean) > self.per_day:
            day = index // self.per_day
            name = schedule.DAY_NAMES[day] if self.is_week else f"day {day + 1}"
            return f"{name} {text}"
        return text

    def end_label(self, index: int) -> str:
        """Clock time at which interval ``index`` ends."""
        return clock(index + 1, self.interval_minutes)


def build_demand(scn: Scenario) -> Demand:
    """Arrivals per interval for the period to plan."""
    factor = 1.0 + scn.volume_change
    if scn.per_interval:
        values = [v * factor for v in scn.per_interval]
        return Demand(values, list(values), list(values), scn.interval_minutes, "given in scenario")
    history = load_history(
        scn.history,
        time_column=scn.time_column,
        interval_minutes=scn.interval_minutes,
        whole_weeks=True,
    )
    m = history.per_week
    weeks = len(history.counts) // m
    if weeks < 2:
        raise StaffplanError(
            "the history must cover at least two whole weeks (Monday to Sunday) to forecast"
        )
    y = [float(c) for c in history.counts]
    notes = []
    scores: list[Score] = []
    text = ""
    method = scn.forecast_method
    if weeks >= BACKTEST_MIN_WEEKS:
        scores = backtest(y, m, m, min_train=min(4, weeks - 1) * m, max_folds=8)
        text = verdict(scores)
        if method == "auto":
            method = scores[0].method
    elif method == "auto":
        method = "seasonal_naive"
        notes.append(
            f"Only {weeks} weeks of history, too few to compare forecast methods; "
            "using last week's pattern."
        )
    if history.rows_skipped:
        notes.append(f"{history.rows_skipped} rows had no readable time and were skipped.")
    fc: Forecast = run_method(method, y, m, m)
    return Demand(
        mean=[v * factor for v in fc.mean],
        low=[v * factor for v in fc.low],
        high=[v * factor for v in fc.high],
        interval_minutes=scn.interval_minutes,
        method=method,
        scores=scores,
        verdict=text,
        history=history,
        notes=notes,
    )


def staff_intervals(scn: Scenario, demand: list[float]) -> list[erlang.Staffing]:
    """Smallest team for each interval, each treated as a steady hour."""
    seconds = scn.interval_minutes * 60.0
    cache: dict[float, erlang.Staffing] = {}
    out = []
    for volume in demand:
        key = round(volume, 6)
        if key not in cache:
            cache[key] = erlang.required_agents(
                volume / seconds,
                scn.aht,
                scn.target_sl,
                scn.target_time,
                max_occupancy=scn.max_occupancy,
                shrinkage=scn.shrinkage,
                patience=scn.patience,
            )
        out.append(cache[key])
    return out


def build_shifts(scn: Scenario, intervals: int) -> list[schedule.Shift]:
    per_hour = 60 / scn.interval_minutes
    lengths = {}
    for hours in scn.shift_hours:
        length = hours * per_hour
        if abs(length - round(length)) > 1e-9:
            raise StaffplanError(
                f"a {hours:g} hour shift is not a whole number of {scn.interval_minutes} "
                "minute intervals"
            )
        cost = scn.shift_costs.get(f"{hours:g}", hours * scn.cost_per_hour)
        if round(length) <= intervals:
            lengths[round(length)] = cost
    if not lengths:
        raise StaffplanError("every shift is longer than the period being planned")
    step = scn.start_every_hours * per_hour
    if abs(step - round(step)) > 1e-9 or round(step) < 1:
        raise StaffplanError("shift start times must fall on interval boundaries")
    return schedule.make_shifts(
        intervals,
        lengths,
        starts=list(range(0, intervals, round(step))),
        interval_minutes=scn.interval_minutes,
    )


def build_roster(scn: Scenario, rostered: list[int]) -> schedule.Roster:
    shifts = build_shifts(scn, len(rostered))
    contiguous = all(schedule.is_contiguous(s) for s in shifts)
    if scn.schedule_method == "greedy" or (scn.schedule_method == "auto" and not contiguous):
        return schedule.greedy(rostered, shifts)
    return schedule.exact(rostered, shifts)


@dataclass
class IntervalPlan:
    index: int
    label: str
    demand: float
    demand_low: float
    demand_high: float
    agents: int  # needed on the queue
    rostered: int  # needed on the rota (after shrinkage)
    scheduled: int  # on the rota in the chosen roster
    available: int  # of those, expected to be on the queue
    formula_sl: float  # Erlang service level with ``available`` people
    formula_wait: float
    sim_sl: float | None = None
    sim_wait: float | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PlanResult:
    scenario: Scenario
    demand: Demand
    intervals: list[IntervalPlan]
    roster: schedule.Roster
    greedy_cost: float
    formula_sl: float  # volume-weighted across the period
    sim: dict[str, Estimate]
    peak: int  # index of the busiest interval
    block: tuple[int, int]  # first and last interval of the peak block
    sensitivity: list[erlang.QueueMetrics]
    recommendation: list[str]

    @property
    def meets_target(self) -> bool:
        return self.sim["service_level"].mean >= self.scenario.target_sl

    def to_dict(self) -> dict:
        scn = self.scenario
        return {
            "scenario": scn.name,
            "inputs": {
                "aht_seconds": scn.aht,
                "aht_cv": scn.aht_cv,
                "distribution": scn.distribution,
                "target_service_level": scn.target_sl,
                "target_seconds": scn.target_time,
                "patience_seconds": scn.patience,
                "max_occupancy": scn.max_occupancy,
                "shrinkage": scn.shrinkage,
                "interval_minutes": scn.interval_minutes,
                "volume_change": scn.volume_change,
            },
            "forecast": {
                "method": self.demand.method,
                "verdict": self.demand.verdict,
                "backtest": [s.to_dict() for s in self.demand.scores],
                "notes": self.demand.notes,
            },
            "recommendation": self.recommendation,
            "meets_target": self.meets_target,
            "formula_service_level": self.formula_sl,
            "simulation": {k: v.to_dict() for k, v in self.sim.items()},
            "roster": {**self.roster.to_dict(), "greedy_cost": self.greedy_cost},
            "sensitivity": [m.to_dict() for m in self.sensitivity],
            "intervals": [i.to_dict() for i in self.intervals],
        }


def check_by_simulation(
    scn: Scenario, demand: list[float], available: list[int]
) -> tuple[dict[str, Estimate], list[tuple[float, float]]]:
    """Simulate the whole period. Returns totals and (service level, wait) per interval."""
    n = len(demand)
    cfg = SimConfig(
        classes=[
            TaskClass(
                "work",
                Dist(scn.distribution, scn.aht, scn.aht_cv),
                patience=scn.patience,
                target_time=scn.target_time,
            )
        ],
        groups=[AgentGroup("team", ("work",), tuple(available))],
        interval=scn.interval_minutes * 60.0,
        intervals=n,
        rates={"work": list(demand)},
    )
    arrived = [0] * n
    in_target = [0] * n
    wait = [0.0] * n
    samples: dict[str, list[float]] = {
        "service_level": [],
        "asa": [],
        "mean_wait": [],
        "abandon_rate": [],
        "backlog_at_end": [],
    }
    for r in range(scn.replications):
        cfg.seed = scn.seed + r
        result = simulate(cfg)
        total = result.total
        samples["service_level"].append(total.service_level)
        samples["asa"].append(total.asa)
        samples["mean_wait"].append(total.mean_wait)
        samples["abandon_rate"].append(total.abandon_rate)
        samples["backlog_at_end"].append(float(result.backlog_at_end))
        for row in result.intervals:
            arrived[row.index] += row.arrived
            in_target[row.index] += row.answered_in_target
            wait[row.index] += row.wait_sum
    per_interval = [
        (in_target[i] / arrived[i], wait[i] / arrived[i]) if arrived[i] else (1.0, 0.0)
        for i in range(n)
    ]
    return {k: estimate(v) for k, v in samples.items()}, per_interval


def _peak_block(
    agents: list[int], demand: list[float], per_day: int
) -> tuple[int, tuple[int, int]]:
    peak = max(range(len(agents)), key=lambda i: (agents[i], demand[i]))
    low = high = peak
    floor = agents[peak] - 1
    day = peak // per_day
    while low - 1 >= 0 and agents[low - 1] >= floor and (low - 1) // per_day == day:
        low -= 1
    while high + 1 < len(agents) and agents[high + 1] >= floor and high - low < per_day - 1:
        high += 1
    return peak, (low, high)


def make_plan(scn: Scenario, *, demand: Demand | None = None) -> PlanResult:
    demand = demand or build_demand(scn)
    n = len(demand.mean)
    seconds = scn.interval_minutes * 60.0
    staffing = staff_intervals(scn, demand.mean)
    agents = [s.agents for s in staffing]
    rostered = [s.rostered for s in staffing]
    if max(rostered) == 0:
        raise StaffplanError("the demand is zero in every interval; there is nothing to plan")
    roster = build_roster(scn, rostered)
    greedy_cost = (
        roster.cost
        if roster.method == "greedy"
        else schedule.greedy(rostered, build_shifts(scn, n)).cost
    )
    available = [math.floor(c * (1.0 - scn.shrinkage) + 1e-9) for c in roster.coverage]
    sim_totals, sim_rows = check_by_simulation(scn, demand.mean, available)

    intervals = []
    weighted = 0.0
    for i in range(n):
        m = erlang.metrics(
            available[i], demand.mean[i] / seconds, scn.aht, scn.target_time, scn.patience
        )
        weighted += m.service_level * demand.mean[i]
        intervals.append(
            IntervalPlan(
                index=i,
                label=demand.label(i),
                demand=demand.mean[i],
                demand_low=demand.low[i],
                demand_high=demand.high[i],
                agents=agents[i],
                rostered=rostered[i],
                scheduled=roster.coverage[i],
                available=available[i],
                formula_sl=m.service_level,
                formula_wait=m.mean_wait,
                sim_sl=sim_rows[i][0],
                sim_wait=sim_rows[i][1],
            )
        )
    total_demand = math.fsum(demand.mean)
    formula_sl = weighted / total_demand if total_demand > 0 else 1.0
    peak, block = _peak_block(agents, demand.mean, demand.per_day)
    table = erlang.sensitivity(
        demand.mean[peak] / seconds, scn.aht, scn.target_time, agents[peak], patience=scn.patience
    )
    result = PlanResult(
        scenario=scn,
        demand=demand,
        intervals=intervals,
        roster=roster,
        greedy_cost=greedy_cost,
        formula_sl=formula_sl,
        sim=sim_totals,
        peak=peak,
        block=block,
        sensitivity=table,
        recommendation=[],
    )
    result.recommendation = _recommend(result)
    return result


def _people(n: int) -> str:
    return "1 person" if n == 1 else f"{n} people"


def _recommend(plan: PlanResult) -> list[str]:
    scn, demand = plan.scenario, plan.demand
    seconds = scn.interval_minutes * 60.0
    peak = plan.intervals[plan.peak]
    first, last = plan.block
    need = max(i.agents for i in plan.intervals[first : last + 1])
    lines = []
    when = f"from {demand.label(first)} to {demand.end_label(last)}"
    text = f"You need {_people(need)} working the queue {when}"
    if scn.shrinkage > 0:
        text += (
            f", which means {_people(erlang.rostered_for(need, scn.shrinkage))} on the rota "
            f"once {pct(scn.shrinkage)} shrinkage (leave, breaks, training) is allowed for"
        )
    lines.append(text + ".")

    rate = peak.demand / seconds
    at = erlang.metrics(peak.agents, rate, scn.aht, scn.target_time, scn.patience)
    fewer_n = max(0, peak.agents - 2)
    fewer = erlang.metrics(fewer_n, rate, scn.aht, scn.target_time, scn.patience)
    if fewer_n < peak.agents:
        if fewer.stable:
            lines.append(
                f"In the busiest interval ({peak.label}, about {peak.demand:.0f} arrivals), "
                f"with {fewer_n} instead of {peak.agents} the service level drops from "
                f"{pct(at.service_level)} to {pct(fewer.service_level)} and the average wait "
                f"rises from {secs(at.mean_wait)} to {secs(fewer.mean_wait)}."
            )
        else:
            lines.append(
                f"In the busiest interval ({peak.label}, about {peak.demand:.0f} arrivals), "
                f"{fewer_n} people cannot keep up at all: work arrives faster than "
                f"{fewer_n} people can finish it, so the queue grows for as long as the "
                f"peak lasts. With {peak.agents} the service level is {pct(at.service_level)}."
            )
    quiet = min(plan.intervals, key=lambda i: (i.agents, i.demand))
    lines.append(
        f"The quietest interval is {quiet.label} ({_people(quiet.agents)}). "
        f"Staffing every interval at the peak would roster "
        f"{max(i.rostered for i in plan.intervals) * len(plan.intervals):,} person-intervals; "
        f"following the demand needs {sum(i.rostered for i in plan.intervals):,}."
    )
    roster = plan.roster
    shifts_used = sum(1 for v in roster.counts.values() if v)
    how = {
        "greedy": "greedy search, not proved cheapest",
        "exact-flow": "proved cheapest for these shift lengths",
        "branch-and-bound": "proved cheapest" if roster.optimal else "search stopped early",
    }[roster.method]
    text = (
        f"Roster: {roster.people} shift assignments over {shifts_used} different shifts, "
        f"cost {roster.cost:,.1f} ({how})"
    )
    if roster.method != "greedy" and roster.optimal and roster.cost > 0:
        extra = plan.greedy_cost / roster.cost - 1.0
        text += f"; the quick greedy roster would cost {pct(extra, 1)} more"
    lines.append(text + ".")
    sl = plan.sim["service_level"]
    lines.append(
        f"Check by simulation ({sl.n} runs of the whole period, arrivals changing every "
        f"interval): service level {pct(sl.mean, 1)} (95% confidence {pct(sl.low, 1)} to "
        f"{pct(sl.high, 1)}), average wait {secs(plan.sim['mean_wait'].mean)}. "
        f"The Erlang formula predicted {pct(plan.formula_sl, 1)} for the same roster. "
        f"Target: {pct(scn.target_sl)} within {secs(scn.target_time)}."
    )
    if not plan.meets_target:
        lines.append(
            "The simulated service level is below target even though every interval was "
            "staffed to target by formula: queues left over from one interval spill into "
            "the next, which the formula cannot see. Add people around the steepest rise."
        )
    if demand.history is not None and peak.demand_high > peak.demand:
        top = erlang.required_agents(
            peak.demand_high / seconds,
            scn.aht,
            scn.target_sl,
            scn.target_time,
            max_occupancy=scn.max_occupancy,
            patience=scn.patience,
        )
        lines.append(
            f"Forecast risk: the busiest interval is forecast at {peak.demand:.0f} arrivals, "
            f"with a 95% range of {peak.demand_low:.0f} to {peak.demand_high:.0f}. At the top "
            f"of that range you would need {_people(top.agents)}, not {peak.agents}."
        )
    if demand.verdict:
        lines.append("Forecast: " + demand.verdict)
    lines.extend(demand.notes)
    return lines


# --- What-if ------------------------------------------------------------------


@dataclass
class WhatIf:
    label: str
    rows: list[tuple[str, str, str]]  # (measure, baseline, what-if)
    summary: str
    base_sl: float
    new_sl: float
    target: float

    def to_dict(self) -> dict:
        return {
            "change": self.label,
            "summary": self.summary,
            "baseline_service_level": self.base_sl,
            "whatif_service_level": self.new_sl,
            "rows": [{"measure": a, "baseline": b, "whatif": c} for a, b, c in self.rows],
        }


def _weighted(scn: Scenario, demand: list[float], staff: list[int]) -> tuple[float, float, float]:
    """(service level, average wait, worst interval service level), weighted by volume."""
    seconds = scn.interval_minutes * 60.0
    sl = wait = total = 0.0
    worst = 1.0
    for volume, n in zip(demand, staff, strict=True):
        if volume <= 0:
            continue
        m = erlang.metrics(n, volume / seconds, scn.aht, scn.target_time, scn.patience)
        sl += m.service_level * volume
        wait += (m.mean_wait if math.isfinite(m.mean_wait) else seconds) * volume
        total += volume
        worst = min(worst, m.service_level)
    if total == 0:
        return 1.0, 0.0, 1.0
    return sl / total, wait / total, worst


def what_if(
    scn: Scenario,
    demand: Demand,
    *,
    volume: float = 0.0,
    aht: float = 0.0,
    agents: int = 0,
    shrinkage: float | None = None,
    patience: float | None = None,
) -> WhatIf:
    """Compare the scenario with a changed version of itself.

    ``volume`` and ``aht`` are fractional changes (0.1 = +10%). ``agents`` adds
    or removes people in every interval. The comparison keeps today's staffing
    fixed, to show the damage, and separately works out the staffing that
    would restore the target.
    """
    if volume <= -1 or aht <= -1:
        raise StaffplanError("a change of -100% or more leaves nothing to plan")
    if shrinkage is not None and not 0 <= shrinkage < 1:
        raise StaffplanError("shrinkage must be at least 0 and less than 1")
    if patience is not None and patience <= 0:
        raise StaffplanError("patience must be greater than zero")
    hours = scn.interval_minutes / 60.0
    base_staff = [s.agents for s in staff_intervals(scn, demand.mean)]
    base_sl, base_wait, base_worst = _weighted(scn, demand.mean, base_staff)
    new = scn.changed(
        aht=scn.aht * (1.0 + aht),
        shrinkage=scn.shrinkage if shrinkage is None else shrinkage,
        patience=scn.patience if patience is None else patience,
    )
    new_demand = [v * (1.0 + volume) for v in demand.mean]
    # People on the queue if the rota stays as it is and only shrinkage changes.
    kept = []
    for n in base_staff:
        on_rota = erlang.rostered_for(n, scn.shrinkage)
        present = n if shrinkage is None else math.floor(on_rota * (1.0 - new.shrinkage) + 1e-9)
        kept.append(max(0, present + agents))
    new_sl, new_wait, new_worst = _weighted(new, new_demand, kept)
    needed = staff_intervals(new, new_demand)
    base_rota = sum(erlang.rostered_for(n, scn.shrinkage) for n in base_staff) * hours
    new_rota = sum(s.rostered for s in needed) * hours
    parts = []
    if volume:
        parts.append(f"volume {volume:+.0%}")
    if aht:
        parts.append(f"handling time {aht:+.0%}")
    if agents:
        parts.append(f"{agents:+d} people in every interval")
    if shrinkage is not None:
        parts.append(f"shrinkage {pct(shrinkage)}")
    if patience is not None:
        parts.append(f"patience {secs(patience)}")
    label = ", ".join(parts) or "no change"
    rows = [
        ("Service level, same people", pct(base_sl, 1), pct(new_sl, 1)),
        ("Average wait, same people", secs(base_wait), secs(new_wait)),
        ("Worst interval service level", pct(base_worst, 1), pct(new_worst, 1)),
        ("Peak people needed for target", str(max(base_staff)), str(max(s.agents for s in needed))),
        ("Rota hours needed for target", f"{base_rota:,.0f}", f"{new_rota:,.0f}"),
    ]
    direction = "falls" if new_sl < base_sl else "rises" if new_sl > base_sl else "stays"
    summary = (
        f"With {label} and the same people in every interval, the service level {direction} from "
        f"{pct(base_sl, 1)} to {pct(new_sl, 1)} and the average wait goes from "
        f"{secs(base_wait)} to {secs(new_wait)}. "
    )
    if base_rota > 0:
        change = new_rota / base_rota - 1.0
        summary += (
            f"To hold {pct(scn.target_sl)} within {secs(scn.target_time)} you would need "
            f"{new_rota:,.0f} rota hours instead of {base_rota:,.0f} ({change:+.1%})."
        )
    return WhatIf(label, rows, summary, base_sl, new_sl, scn.target_sl)
