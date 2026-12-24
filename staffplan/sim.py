"""A discrete-event simulator for a staffed queue.

The Erlang formulas assume one steady hour, exponential handling times and a
single kind of work. The simulator drops those assumptions. It supports:

* arrival rates that change every interval, or a replay of real timestamps;
* handling times that are exponential, lognormal or constant;
* several kinds of work (classes) with priorities, patience and deadlines;
* groups of people with different skills and a headcount that changes every
  interval (zero overnight is fine: the queue is carried to the next day);
* a backlog that is already waiting at the start;
* stages: finished work can be routed to another class (work, then review,
  then perhaps rework) with a given probability.

It is deterministic: the same configuration and seed give the same result on
every machine, because all randomness comes from one ``random.Random(seed)``.

Time is in seconds. The clock starts at zero.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field

from staffplan.errors import StaffplanError

_DEPART = 0
_ABANDON = 1
_STAFF = 2

_WAITING = 0
_IN_SERVICE = 1
_DONE = 2
_ABANDONED = 3

MAX_TASKS = 20_000_000


@dataclass(frozen=True)
class Dist:
    """A handling-time distribution: ``exp``, ``lognormal`` or ``const``."""

    kind: str
    mean: float
    cv: float = 1.0  # standard deviation / mean; only used by lognormal

    def __post_init__(self) -> None:
        if self.kind not in ("exp", "lognormal", "const"):
            raise StaffplanError("handling-time distribution must be exp, lognormal or const")
        if not math.isfinite(self.mean) or self.mean <= 0:
            raise StaffplanError("the average handling time must be greater than zero")
        if self.kind == "lognormal" and (not math.isfinite(self.cv) or self.cv <= 0):
            raise StaffplanError("the lognormal spread (cv) must be greater than zero")

    def sampler(self, rng: random.Random):
        if self.kind == "exp":
            rate = 1.0 / self.mean
            return lambda: rng.expovariate(rate)
        if self.kind == "lognormal":
            sigma2 = math.log(1.0 + self.cv * self.cv)
            mu = math.log(self.mean) - sigma2 / 2.0
            sigma = math.sqrt(sigma2)
            return lambda: rng.lognormvariate(mu, sigma)
        mean = self.mean
        return lambda: mean


@dataclass(frozen=True)
class TaskClass:
    """One kind of work."""

    name: str
    service: Dist
    priority: int = 0  # lower number is served first
    patience: float | None = None  # average time before giving up; None = never
    target_time: float = 20.0  # "answered within" target for the service level
    deadline: float | None = None  # must be finished this long after arriving
    # Where finished work goes next: (class name, probability) pairs. Whatever
    # probability is left over means "done, leaves the system".
    routes: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class AgentGroup:
    """People with the same skills. ``staff[i]`` is the headcount in interval i."""

    name: str
    skills: tuple[str, ...]
    staff: tuple[int, ...]


@dataclass
class SimConfig:
    classes: list[TaskClass]
    groups: list[AgentGroup]
    interval: float = 3600.0
    intervals: int = 24
    # Expected arrivals per interval for each class name ...
    rates: dict[str, list[float]] = field(default_factory=dict)
    # ... or exact arrival times in seconds for each class name (a replay).
    arrival_times: dict[str, list[float]] = field(default_factory=dict)
    initial_backlog: dict[str, int] = field(default_factory=dict)
    seed: int = 1
    warmup: float = 0.0  # tasks arriving before this are not counted
    drain: bool = False  # after the last interval, keep working until the queue is empty


@dataclass
class ClassResult:
    name: str
    arrived: int = 0
    answered: int = 0
    answered_in_target: int = 0
    waited: int = 0
    abandoned: int = 0
    completed: int = 0
    deadline_missed: int = 0
    left_waiting: int = 0
    wait_sum_answered: float = 0.0
    wait_sum_all: float = 0.0
    waits: list[float] = field(default_factory=list, repr=False)

    @property
    def service_level(self) -> float:
        return self.answered_in_target / self.arrived if self.arrived else 1.0

    @property
    def asa(self) -> float:
        return self.wait_sum_answered / self.answered if self.answered else 0.0

    @property
    def mean_wait(self) -> float:
        return self.wait_sum_all / self.arrived if self.arrived else 0.0

    @property
    def p_wait(self) -> float:
        return self.waited / self.arrived if self.arrived else 0.0

    @property
    def abandon_rate(self) -> float:
        return self.abandoned / self.arrived if self.arrived else 0.0

    @property
    def deadline_miss_rate(self) -> float:
        return self.deadline_missed / self.arrived if self.arrived else 0.0

    def wait_percentile(self, q: float) -> float:
        if not self.waits:
            return 0.0
        ordered = sorted(self.waits)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "arrived": self.arrived,
            "answered": self.answered,
            "abandoned": self.abandoned,
            "completed": self.completed,
            "left_waiting": self.left_waiting,
            "deadline_missed": self.deadline_missed,
            "service_level": self.service_level,
            "p_wait": self.p_wait,
            "asa": self.asa,
            "mean_wait": self.mean_wait,
            "wait_p90": self.wait_percentile(0.9),
            "abandon_rate": self.abandon_rate,
            "deadline_miss_rate": self.deadline_miss_rate,
        }


@dataclass
class IntervalResult:
    index: int
    arrived: int = 0
    answered_in_target: int = 0
    abandoned: int = 0
    wait_sum: float = 0.0
    queue_at_end: int = 0

    @property
    def service_level(self) -> float:
        return self.answered_in_target / self.arrived if self.arrived else 1.0

    @property
    def mean_wait(self) -> float:
        return self.wait_sum / self.arrived if self.arrived else 0.0

    def to_dict(self) -> dict:
        return {
            "interval": self.index,
            "arrived": self.arrived,
            "service_level": self.service_level,
            "mean_wait": self.mean_wait,
            "abandoned": self.abandoned,
            "queue_at_end": self.queue_at_end,
        }


@dataclass
class SimResult:
    classes: dict[str, ClassResult]
    intervals: list[IntervalResult]
    occupancy: dict[str, float]
    events: int
    end_time: float
    backlog_at_end: int
    finished: int = 0  # tasks that left the system for good
    flow_time_sum: float = 0.0  # total time from first arrival to leaving

    @property
    def flow_time(self) -> float:
        """Average time from first arriving to finally leaving, across all stages."""
        return self.flow_time_sum / self.finished if self.finished else 0.0

    @property
    def total(self) -> ClassResult:
        """All classes added together (service level uses each class's own target)."""
        out = ClassResult("all")
        for c in self.classes.values():
            out.arrived += c.arrived
            out.answered += c.answered
            out.answered_in_target += c.answered_in_target
            out.waited += c.waited
            out.abandoned += c.abandoned
            out.completed += c.completed
            out.deadline_missed += c.deadline_missed
            out.left_waiting += c.left_waiting
            out.wait_sum_answered += c.wait_sum_answered
            out.wait_sum_all += c.wait_sum_all
            out.waits.extend(c.waits)
        return out

    def to_dict(self) -> dict:
        return {
            "total": self.total.to_dict(),
            "classes": [c.to_dict() for c in self.classes.values()],
            "intervals": [i.to_dict() for i in self.intervals],
            "occupancy": self.occupancy,
            "events": self.events,
            "end_time": self.end_time,
            "backlog_at_end": self.backlog_at_end,
            "finished": self.finished,
            "flow_time": self.flow_time,
        }


def _validate(cfg: SimConfig) -> None:
    if not cfg.classes:
        raise StaffplanError("the simulation needs at least one kind of work")
    if not cfg.groups:
        raise StaffplanError("the simulation needs at least one group of people")
    if not math.isfinite(cfg.interval) or cfg.interval <= 0:
        raise StaffplanError("the interval length must be greater than zero")
    if cfg.intervals < 1 or cfg.intervals > 1_000_000:
        raise StaffplanError("the number of intervals must be between 1 and 1,000,000")
    if cfg.warmup < 0:
        raise StaffplanError("the warm-up time cannot be negative")
    names = [c.name for c in cfg.classes]
    if len(set(names)) != len(names):
        raise StaffplanError("two kinds of work have the same name")
    known = set(names)
    for c in cfg.classes:
        if c.patience is not None and (not math.isfinite(c.patience) or c.patience <= 0):
            raise StaffplanError(f"patience for '{c.name}' must be greater than zero")
        if c.deadline is not None and (not math.isfinite(c.deadline) or c.deadline <= 0):
            raise StaffplanError(f"the deadline for '{c.name}' must be greater than zero")
        if not math.isfinite(c.target_time) or c.target_time < 0:
            raise StaffplanError(f"the target time for '{c.name}' cannot be negative")
        if not any(c.name in g.skills for g in cfg.groups):
            raise StaffplanError(f"nobody has the skill to handle '{c.name}'")
        total = 0.0
        for target, share in c.routes:
            if target not in known:
                raise StaffplanError(f"'{c.name}' routes work to unknown stage '{target}'")
            if not math.isfinite(share) or share < 0:
                raise StaffplanError(f"routing shares for '{c.name}' must be zero or positive")
            total += share
        if total > 1.0 + 1e-9:
            raise StaffplanError(f"routing shares for '{c.name}' add up to more than 1")
    for g in cfg.groups:
        if not g.skills:
            raise StaffplanError(f"group '{g.name}' has no skills")
        for s in g.skills:
            if s not in known:
                raise StaffplanError(f"group '{g.name}' has an unknown skill '{s}'")
        if len(g.staff) != cfg.intervals:
            raise StaffplanError(
                f"group '{g.name}' has {len(g.staff)} headcounts but there are "
                f"{cfg.intervals} intervals"
            )
        if any((not isinstance(n, int)) or n < 0 for n in g.staff):
            raise StaffplanError(f"headcounts for group '{g.name}' must be whole numbers, 0 or up")
    for name, rates in cfg.rates.items():
        if name not in known:
            raise StaffplanError(f"arrival rates given for unknown kind of work '{name}'")
        if len(rates) != cfg.intervals:
            raise StaffplanError(
                f"'{name}' has {len(rates)} arrival rates but there are {cfg.intervals} intervals"
            )
        if any((not math.isfinite(r)) or r < 0 for r in rates):
            raise StaffplanError(f"arrival rates for '{name}' must be zero or positive numbers")
    for name in list(cfg.arrival_times) + list(cfg.initial_backlog):
        if name not in known:
            raise StaffplanError(f"arrivals given for unknown kind of work '{name}'")
    if any(n < 0 for n in cfg.initial_backlog.values()):
        raise StaffplanError("the starting backlog cannot be negative")


def generate_arrivals(rates: list[float], interval: float, rng: random.Random) -> list[float]:
    """Arrival times for a Poisson process whose rate is constant inside each interval."""
    out: list[float] = []
    for i, expected in enumerate(rates):
        if expected <= 0:
            continue
        start = i * interval
        end = start + interval
        rate = expected / interval
        t = start + rng.expovariate(rate)
        while t < end:
            out.append(t)
            t += rng.expovariate(rate)
    return out


def simulate(cfg: SimConfig) -> SimResult:
    """Run one replication."""
    _validate(cfg)
    rng = random.Random(cfg.seed)
    n_classes = len(cfg.classes)
    class_index = {c.name: i for i, c in enumerate(cfg.classes)}
    horizon = cfg.interval * cfg.intervals

    # 1. Build the arrival stream: (time, class) sorted by time.
    stream: list[tuple[float, int]] = []
    for c in cfg.classes:
        k = class_index[c.name]
        stream.extend((0.0, k) for _ in range(cfg.initial_backlog.get(c.name, 0)))
        if c.name in cfg.rates:
            stream.extend((t, k) for t in generate_arrivals(cfg.rates[c.name], cfg.interval, rng))
        for t in cfg.arrival_times.get(c.name, ()):
            if not math.isfinite(t) or t < 0:
                raise StaffplanError("arrival times must be zero or positive numbers")
            if t < horizon:
                stream.append((float(t), k))
    if len(stream) > MAX_TASKS:
        raise StaffplanError(f"too many tasks to simulate (more than {MAX_TASKS})")
    stream.sort()

    samplers = [c.service.sampler(rng) for c in cfg.classes]
    patience_rate = [1.0 / c.patience if c.patience else 0.0 for c in cfg.classes]
    targets = [c.target_time for c in cfg.classes]
    deadlines = [c.deadline for c in cfg.classes]
    routes = [tuple((class_index[name], share) for name, share in c.routes) for c in cfg.classes]

    # Which groups may take each class: least-skilled first, so that people who
    # can do everything are kept free for the work only they can do.
    order = sorted(range(len(cfg.groups)), key=lambda g: (len(cfg.groups[g].skills), g))
    groups_for = [
        [g for g in order if cfg.classes[k].name in cfg.groups[g].skills] for k in range(n_classes)
    ]
    # Which classes each group takes, most urgent first.
    classes_for = [
        sorted((class_index[s] for s in set(g.skills)), key=lambda k: (cfg.classes[k].priority, k))
        for g in cfg.groups
    ]
    priority = [c.priority for c in cfg.classes]
    capacity = [g.staff[0] for g in cfg.groups]
    busy = [0] * len(cfg.groups)
    busy_time = [0.0] * len(cfg.groups)
    queues: list[deque[int]] = [deque() for _ in range(n_classes)]

    arrive_at: list[float] = []
    origin_at: list[float] = []  # when the piece of work first entered the system
    task_class: list[int] = []
    state: list[int] = []
    finished = 0
    flow_time_sum = 0.0

    results = [ClassResult(c.name) for c in cfg.classes]
    per_interval = [IntervalResult(i) for i in range(cfg.intervals)]
    heap: list[tuple[float, int, int, int, int]] = []
    seq = 0
    for i in range(1, cfg.intervals):
        heap.append((i * cfg.interval, seq, _STAFF, i, 0))
        seq += 1
    heap.append((horizon, seq, _STAFF, cfg.intervals, 0))
    seq += 1
    heapq.heapify(heap)

    warmup = cfg.warmup
    interval = cfg.interval
    last_interval = cfg.intervals - 1
    push, pop = heapq.heappush, heapq.heappop
    events = 0
    now = 0.0

    def start_service(task: int, g: int, t: float) -> None:
        nonlocal seq
        k = task_class[task]
        state[task] = _IN_SERVICE
        busy[g] += 1
        duration = samplers[k]()
        busy_time[g] += duration
        push(heap, (t + duration, seq, _DEPART, g, task))
        seq += 1
        arrived = arrive_at[task]
        if arrived >= warmup:
            wait = t - arrived
            r = results[k]
            r.answered += 1
            r.wait_sum_answered += wait
            r.wait_sum_all += wait
            r.waits.append(wait)
            row = per_interval[min(last_interval, int(arrived / interval))]
            row.wait_sum += wait
            if wait > 1e-12:
                r.waited += 1
            if wait <= targets[k]:
                r.answered_in_target += 1
                row.answered_in_target += 1

    def next_task(g: int) -> int:
        """Most urgent waiting task this group can take, or -1."""
        best = -1
        best_key = None
        for k in classes_for[g]:
            q = queues[k]
            while q and state[q[0]] != _WAITING:
                q.popleft()
            if not q:
                continue
            key = (priority[k], arrive_at[q[0]])
            if best_key is None or key < best_key:
                best_key = key
                best = k
        if best < 0:
            return -1
        return queues[best].popleft()

    def fill(g: int, t: float) -> None:
        while busy[g] < capacity[g]:
            task = next_task(g)
            if task < 0:
                return
            start_service(task, g, t)

    def arrive(t: float, k: int, origin: float) -> None:
        nonlocal seq
        task = len(arrive_at)
        arrive_at.append(t)
        origin_at.append(origin)
        task_class.append(k)
        state.append(_WAITING)
        if t >= warmup:
            results[k].arrived += 1
            per_interval[min(last_interval, int(t / interval))].arrived += 1
        for g in groups_for[k]:
            if busy[g] < capacity[g]:
                start_service(task, g, t)
                return
        queues[k].append(task)
        if patience_rate[k]:
            push(heap, (t + rng.expovariate(patience_rate[k]), seq, _ABANDON, task, 0))
            seq += 1

    position = 0
    n_stream = len(stream)
    finished_horizon = False
    while True:
        next_arrival = stream[position][0] if position < n_stream else math.inf
        if heap and heap[0][0] <= next_arrival:
            now, _, kind, a, b = pop(heap)
            events += 1
            if kind == _DEPART:
                busy[a] -= 1
                state[b] = _DONE
                k = task_class[b]
                arrived = arrive_at[b]
                if arrived >= warmup:
                    r = results[k]
                    r.completed += 1
                    due = deadlines[k]
                    if due is not None and now - arrived > due:
                        r.deadline_missed += 1
                onward = -1
                if routes[k]:
                    draw = rng.random()
                    for k2, share in routes[k]:
                        draw -= share
                        if draw < 0:
                            onward = k2
                            break
                if onward >= 0:
                    events += 1
                    arrive(now, onward, origin_at[b])
                elif origin_at[b] >= warmup:
                    finished += 1
                    flow_time_sum += now - origin_at[b]
                if busy[a] < capacity[a]:
                    task = next_task(a)
                    if task >= 0:
                        start_service(task, a, now)
            elif kind == _ABANDON:
                if state[a] == _WAITING:
                    state[a] = _ABANDONED
                    arrived = arrive_at[a]
                    if arrived >= warmup:
                        k = task_class[a]
                        r = results[k]
                        wait = now - arrived
                        r.abandoned += 1
                        r.waited += 1
                        r.wait_sum_all += wait
                        row = per_interval[min(last_interval, int(arrived / interval))]
                        row.abandoned += 1
                        row.wait_sum += wait
            else:  # _STAFF: an interval boundary
                waiting = 0
                for q in queues:
                    waiting += sum(1 for task in q if state[task] == _WAITING)
                per_interval[a - 1].queue_at_end = waiting
                if a >= cfg.intervals:
                    finished_horizon = True
                    if not cfg.drain:
                        break
                else:
                    for g, group in enumerate(cfg.groups):
                        capacity[g] = group.staff[a]
                    for g in order:
                        fill(g, now)
        elif position < n_stream:
            now, k = stream[position]
            position += 1
            events += 1
            arrive(now, k, now)
        else:
            break
        if finished_horizon and position >= n_stream and not heap:
            break

    backlog = 0
    for task, st in enumerate(state):
        if st == _WAITING:
            backlog += 1
            if arrive_at[task] >= warmup:
                k = task_class[task]
                results[k].left_waiting += 1
                due = deadlines[k]
                if due is not None and now - arrive_at[task] > due:
                    results[k].deadline_missed += 1
        elif st == _IN_SERVICE and arrive_at[task] >= warmup:
            # Started but not finished when the clock stopped: late if already past due.
            due = deadlines[task_class[task]]
            if due is not None and now - arrive_at[task] > due:
                results[task_class[task]].deadline_missed += 1
    staffed = [sum(g.staff) * cfg.interval for g in cfg.groups]
    occupancy = {
        g.name: (min(1.0, busy_time[i] / staffed[i]) if staffed[i] > 0 else 0.0)
        for i, g in enumerate(cfg.groups)
    }
    return SimResult(
        classes={r.name: r for r in results},
        intervals=per_interval,
        occupancy=occupancy,
        events=events,
        end_time=now,
        backlog_at_end=backlog,
        finished=finished,
        flow_time_sum=flow_time_sum,
    )


# --- Replications -------------------------------------------------------------

# Two-sided 95% Student t values for 1 to 30 degrees of freedom.
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip


def t95(df: int) -> float:
    if df < 1:
        return math.inf
    return _T95[df - 1] if df <= 30 else 1.96


@dataclass(frozen=True)
class Estimate:
    """A mean over replications with a 95% confidence interval."""

    mean: float
    half_width: float
    n: int

    @property
    def low(self) -> float:
        return self.mean - self.half_width

    @property
    def high(self) -> float:
        return self.mean + self.half_width

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def to_dict(self) -> dict:
        return {"mean": self.mean, "ci_low": self.low, "ci_high": self.high, "n": self.n}


def estimate(values: list[float]) -> Estimate:
    n = len(values)
    if n == 0:
        raise StaffplanError("no replications to summarise")
    mean = math.fsum(values) / n
    if n == 1:
        return Estimate(mean, math.inf, 1)
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return Estimate(mean, t95(n - 1) * math.sqrt(var / n), n)


METRICS = ("service_level", "p_wait", "asa", "mean_wait", "abandon_rate", "deadline_miss_rate")


def replicate(cfg: SimConfig, replications: int) -> dict[str, Estimate]:
    """Run ``replications`` independent runs (seed, seed+1, ...) and summarise the totals."""
    if replications < 1 or replications > 100_000:
        raise StaffplanError("the number of replications must be between 1 and 100,000")
    samples: dict[str, list[float]] = {m: [] for m in METRICS}
    samples["occupancy"] = []
    samples["backlog_at_end"] = []
    samples["flow_time"] = []
    base_seed = cfg.seed
    try:
        for r in range(replications):
            cfg.seed = base_seed + r
            result = simulate(cfg)
            total = result.total
            for m in METRICS:
                samples[m].append(getattr(total, m))
            staffed = sum(sum(g.staff) for g in cfg.groups)
            weighted = sum(result.occupancy[g.name] * sum(g.staff) for g in cfg.groups)
            samples["occupancy"].append(weighted / staffed if staffed else 0.0)
            samples["backlog_at_end"].append(float(result.backlog_at_end))
            samples["flow_time"].append(result.flow_time)
    finally:
        cfg.seed = base_seed
    return {name: estimate(values) for name, values in samples.items()}


def steady_config(
    servers: int,
    arrival_rate: float,
    service: Dist,
    *,
    target_time: float = 20.0,
    patience: float | None = None,
    hours: float = 200.0,
    warmup_hours: float = 20.0,
    seed: int = 1,
) -> SimConfig:
    """One class, one group, constant rate: the setting the Erlang formulas describe."""
    if hours <= 0 or warmup_hours < 0 or warmup_hours >= hours:
        raise StaffplanError("simulated hours must be positive and longer than the warm-up")
    intervals = max(1, math.ceil(hours))
    return SimConfig(
        classes=[TaskClass("work", service, patience=patience, target_time=target_time)],
        groups=[AgentGroup("team", ("work",), (servers,) * intervals)],
        interval=3600.0,
        intervals=intervals,
        rates={"work": [arrival_rate * 3600.0] * intervals},
        seed=seed,
        warmup=warmup_hours * 3600.0,
        drain=True,
    )
