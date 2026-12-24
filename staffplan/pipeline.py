"""Work that flows through stages: do the work, review it, rework what fails.

Quality-checked work is not one queue. Every item is worked, some or all of
it is reviewed, a share of the reviewed items fails and goes to rework, and
reworked items are reviewed again. The review and rework stages therefore
see more arrivals than "items per hour" suggests.

How much more follows from simple bookkeeping. If a share ``q`` of work is
reviewed and a share ``r`` of reviews fail:

* an item is reviewed ``q / (1 - r)`` times on average
  (once, plus again after every failure);
* an item is reworked ``q * r / (1 - r)`` times on average.

With exponential handling times each stage then behaves like its own Erlang C
queue fed at that higher rate (this is the Jackson network result), so each
stage is staffed with the same formulas as a single queue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from staffplan.erlang import Staffing, required_agents
from staffplan.errors import StaffplanError

STAGES = ("work", "review", "rework")


@dataclass(frozen=True)
class StagePlan:
    name: str
    visits: float  # average number of times one item passes through this stage
    arrival_rate: float  # per second, including repeats
    aht: float
    staffing: Staffing

    @property
    def time_per_visit(self) -> float:
        return self.staffing.metrics.asa + self.aht

    def to_dict(self) -> dict:
        return {
            "stage": self.name,
            "visits_per_item": self.visits,
            "arrivals_per_hour": self.arrival_rate * 3600.0,
            "aht": self.aht,
            "time_per_visit": self.time_per_visit,
            **self.staffing.to_dict(),
        }


@dataclass(frozen=True)
class PipelinePlan:
    stages: list[StagePlan]
    review_fraction: float
    rework_rate: float

    @property
    def agents(self) -> int:
        return sum(s.staffing.agents for s in self.stages)

    @property
    def rostered(self) -> int:
        return sum(s.staffing.rostered for s in self.stages)

    @property
    def flow_time(self) -> float:
        """Average time from arrival to finally leaving, waiting included."""
        return math.fsum(s.visits * s.time_per_visit for s in self.stages)

    @property
    def touch_time(self) -> float:
        """Average hands-on time per item across all stages."""
        return math.fsum(s.visits * s.aht for s in self.stages)

    def to_dict(self) -> dict:
        return {
            "review_fraction": self.review_fraction,
            "rework_rate": self.rework_rate,
            "agents": self.agents,
            "rostered": self.rostered,
            "flow_time": self.flow_time,
            "touch_time": self.touch_time,
            "stages": [s.to_dict() for s in self.stages],
        }


def visits(review_fraction: float, rework_rate: float) -> dict[str, float]:
    """Average passes through each stage for one item."""
    if not 0 <= review_fraction <= 1:
        raise StaffplanError("the review fraction must be between 0 and 1")
    if not 0 <= rework_rate < 1:
        raise StaffplanError("the rework rate must be at least 0 and less than 1")
    review = review_fraction / (1.0 - rework_rate)
    return {"work": 1.0, "review": review, "rework": review * rework_rate}


def plan_pipeline(
    arrival_rate: float,
    aht: dict[str, float],
    *,
    review_fraction: float = 1.0,
    rework_rate: float = 0.0,
    target_sl: float = 0.8,
    target_time: float = 60.0,
    max_occupancy: float = 1.0,
    shrinkage: float = 0.0,
) -> PipelinePlan:
    """Staff every stage for the arrivals it really sees."""
    passes = visits(review_fraction, rework_rate)
    stages = []
    for name in STAGES:
        if passes[name] <= 0:
            continue
        if name not in aht:
            raise StaffplanError(f"the handling time for the '{name}' stage is missing")
        rate = arrival_rate * passes[name]
        staffing = required_agents(
            rate,
            aht[name],
            target_sl,
            target_time,
            max_occupancy=max_occupancy,
            shrinkage=shrinkage,
        )
        stages.append(StagePlan(name, passes[name], rate, aht[name], staffing))
    return PipelinePlan(stages, review_fraction, rework_rate)
