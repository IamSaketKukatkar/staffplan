"""Turn "people needed per interval" into shifts.

The problem: every interval needs at least ``required[t]`` people. A shift
covers a set of intervals and has a cost. Choose how many people to put on
each shift so that every interval is covered and the total cost is as low as
possible. (This is a set-covering integer programme.)

Three solvers:

* ``greedy``: keep adding the shift that covers the most still-missing work
  per unit of cost, then remove any shift that turned out not to be needed.
  Works for any shifts. Not guaranteed to be the cheapest.
* ``exact_flow``: when every shift is one unbroken block of intervals, the
  problem is a minimum-cost network flow, which can be solved exactly even
  for a whole week.
* ``branch_and_bound``: proves the cheapest answer for any shifts (breaks,
  shifts that wrap past midnight), but the work grows quickly, so it is for
  small cases.

``exact`` picks the flow solver when it applies and branch and bound otherwise.
"""

from __future__ import annotations

import heapq
import math
import sys
from dataclasses import dataclass

from staffplan.errors import StaffplanError

MAX_INTERVALS = 20_000
MAX_SHIFTS = 20_000
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Shift:
    """One shift pattern: which intervals it covers and what one person on it costs."""

    name: str
    covers: tuple[int, ...]
    cost: float


@dataclass
class Roster:
    counts: dict[str, int]  # shift name -> people
    cost: float
    coverage: list[int]  # people present per interval
    required: list[int]
    method: str
    optimal: bool  # True only when the exact solver finished and proved it
    nodes: int = 0
    lower_bound: float = 0.0

    @property
    def people(self) -> int:
        return sum(self.counts.values())

    @property
    def surplus_hours(self) -> int:
        """Person-intervals rostered beyond what was required."""
        return sum(c - r for c, r in zip(self.coverage, self.required, strict=True))

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "optimal": self.optimal,
            "cost": self.cost,
            "people": self.people,
            "surplus_person_intervals": self.surplus_hours,
            "lower_bound": self.lower_bound,
            "nodes": self.nodes,
            "shifts": [{"shift": k, "people": v} for k, v in self.counts.items() if v],
            "coverage": self.coverage,
            "required": self.required,
        }


def make_shifts(
    intervals: int,
    lengths: dict[int, float],
    *,
    starts: list[int] | None = None,
    wrap: bool = False,
    break_after: int | None = None,
    label: str = "",
    interval_minutes: int = 60,
) -> list[Shift]:
    """Build shift templates: every allowed start time x every allowed length.

    ``lengths`` maps a shift length in intervals to its cost per person.
    ``break_after`` puts a one-interval unpaid break that many intervals in.
    ``wrap`` lets a shift run past the end and continue from interval 0.
    """
    if intervals < 1 or intervals > MAX_INTERVALS:
        raise StaffplanError(f"the number of intervals must be between 1 and {MAX_INTERVALS}")
    if not lengths:
        raise StaffplanError("at least one shift length is needed")
    shifts = []
    for start in range(intervals) if starts is None else starts:
        if not 0 <= start < intervals:
            raise StaffplanError(f"shift start {start} is outside the planning period")
        for length, cost in sorted(lengths.items()):
            if length < 1 or length > intervals:
                raise StaffplanError("a shift length must be between 1 and the number of intervals")
            if not math.isfinite(cost) or cost <= 0:
                raise StaffplanError("a shift cost must be greater than zero")
            if break_after is not None and not 0 < break_after < length - 1:
                raise StaffplanError("the break must fall inside the shift")
            if start + length > intervals and not wrap:
                continue
            covers = tuple(
                (start + i) % intervals
                for i in range(length)
                if break_after is None or i != break_after
            )
            minutes = start * interval_minutes
            clock = f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"
            if intervals * interval_minutes > 1440:
                day = minutes // 1440
                week = intervals * interval_minutes == 7 * 1440
                clock = f"{DAY_NAMES[day] if week else f'day{day + 1}'} {clock}"
            hours = length * interval_minutes / 60
            shifts.append(Shift(f"{label}{clock}+{hours:g}h", covers, float(cost)))
    if len(shifts) > MAX_SHIFTS:
        raise StaffplanError(f"too many shift templates (more than {MAX_SHIFTS})")
    return shifts


def _validate(required: list[int], shifts: list[Shift]) -> None:
    if not required:
        raise StaffplanError("the list of required people is empty")
    if len(required) > MAX_INTERVALS:
        raise StaffplanError(f"too many intervals (more than {MAX_INTERVALS})")
    if any(isinstance(r, bool) or not isinstance(r, int) or r < 0 for r in required):
        raise StaffplanError("required people must be whole numbers, zero or more")
    if not shifts:
        raise StaffplanError("no shift templates were given")
    names = set()
    for s in shifts:
        if s.name in names:
            raise StaffplanError(f"two shifts are both called '{s.name}'")
        names.add(s.name)
        if not s.covers:
            raise StaffplanError(f"shift '{s.name}' covers nothing")
        if any(t < 0 or t >= len(required) for t in s.covers):
            raise StaffplanError(f"shift '{s.name}' covers an interval outside the planning period")
        if not math.isfinite(s.cost) or s.cost <= 0:
            raise StaffplanError(f"shift '{s.name}' must have a cost greater than zero")
    covered = set()
    for s in shifts:
        covered.update(s.covers)
    for t, need in enumerate(required):
        if need > 0 and t not in covered:
            raise StaffplanError(
                f"no shift covers interval {t}, which needs {need} people; add a shift template"
            )


def _roster(required, shifts, counts, method, optimal, nodes=0, bound=0.0) -> Roster:
    coverage = [0] * len(required)
    cost = 0.0
    for s, n in zip(shifts, counts, strict=True):
        if n:
            cost += n * s.cost
            for t in s.covers:
                coverage[t] += n
    return Roster(
        counts={s.name: n for s, n in zip(shifts, counts, strict=True)},
        cost=cost,
        coverage=coverage,
        required=list(required),
        method=method,
        optimal=optimal,
        nodes=nodes,
        lower_bound=bound,
    )


def lower_bound(required: list[int], shifts: list[Shift]) -> float:
    """A cost no roster can beat. Used to prune the search and to report a gap.

    Two simple arguments, take the larger:
    * the busiest interval alone needs ``required[t]`` people on shifts that
      cover it, each costing at least the cheapest such shift;
    * all the required person-intervals must be bought at the best price per
      covered interval that any shift offers.
    """
    cheapest_at = [math.inf] * len(required)
    best_rate = math.inf
    for s in shifts:
        best_rate = min(best_rate, s.cost / len(s.covers))
        for t in s.covers:
            if s.cost < cheapest_at[t]:
                cheapest_at[t] = s.cost
    peak = max((r * cheapest_at[t] for t, r in enumerate(required) if r > 0), default=0.0)
    return max(peak, sum(required) * best_rate)


def greedy(required: list[int], shifts: list[Shift]) -> Roster:
    """Greedy cover, then remove anything that is not needed."""
    _validate(required, shifts)
    residual = list(required)
    counts = [0] * len(shifts)
    remaining = sum(residual)
    while remaining > 0:
        best = -1
        best_score = 0.0
        best_copies = 0
        for i, s in enumerate(shifts):
            useful = 0
            copies = None
            for t in s.covers:
                r = residual[t]
                if r > 0:
                    useful += 1
                    if copies is None or r < copies:
                        copies = r
            if useful == 0:
                continue
            score = useful / s.cost
            if score > best_score * (1.0 + 1e-12):
                best, best_score, best_copies = i, score, copies
        # Add as many copies as stay fully useful: same choice the next round
        # would make anyway, in one step.
        s = shifts[best]
        counts[best] += best_copies
        for t in s.covers:
            if residual[t] > 0:
                taken = min(residual[t], best_copies)
                residual[t] -= taken
                remaining -= taken
    _prune(required, shifts, counts)
    return _roster(required, shifts, counts, "greedy", False, bound=lower_bound(required, shifts))


def _prune(required: list[int], shifts: list[Shift], counts: list[int]) -> None:
    """Drop shifts that can go without uncovering anything, most expensive first."""
    coverage = [0] * len(required)
    for s, n in zip(shifts, counts, strict=True):
        for t in s.covers:
            coverage[t] += n
    for i in sorted(range(len(shifts)), key=lambda i: -shifts[i].cost):
        s = shifts[i]
        while counts[i] > 0:
            spare = min(coverage[t] - required[t] for t in s.covers)
            if spare <= 0:
                break
            drop = min(spare, counts[i])
            counts[i] -= drop
            for t in s.covers:
                coverage[t] -= drop


def is_contiguous(shift: Shift) -> bool:
    """True when the shift is one unbroken run of intervals (no break, no wrap)."""
    covers = shift.covers
    return all(b == a + 1 for a, b in zip(covers, covers[1:], strict=False))


def exact_flow(required: list[int], shifts: list[Shift]) -> Roster:
    """Exact answer by minimum-cost flow. Needs every shift to be contiguous.

    Write "people present in interval t minus surplus = required[t]" for each
    interval and subtract each equation from the next. Every shift then shows
    up in exactly two equations, once with +1 (where it starts) and once with
    -1 (just after it ends). That is the shape of a network flow problem: a
    shift is an arc from "just after its end" back to its start, surplus is a
    free arc from each interval to the next, and each point in time needs a
    net inflow of ``required[t] - required[t-1]``. Flow problems with whole
    number demands have whole number optimal answers, so no rounding is needed.
    The flow is found by repeatedly sending people along the cheapest path
    (Dijkstra with node potentials, so costs stay non-negative).
    """
    _validate(required, shifts)
    if not all(is_contiguous(s) for s in shifts):
        raise StaffplanError("the flow solver needs shifts without breaks or wrap-around")
    n_t = len(required)
    source, sink = n_t + 1, n_t + 2
    n_nodes = n_t + 3
    # Arcs stored as parallel lists; arc i and arc i ^ 1 are a forward/backward pair.
    head: list[int] = []
    cap: list[float] = []
    cost: list[float] = []
    adjacent: list[list[int]] = [[] for _ in range(n_nodes)]

    def add(u: int, v: int, capacity: float, c: float) -> int:
        index = len(head)
        head.extend((v, u))
        cap.extend((capacity, 0))
        cost.extend((c, -c))
        adjacent[u].append(index)
        adjacent[v].append(index + 1)
        return index

    shift_arc = [add(s.covers[-1] + 1, s.covers[0], math.inf, s.cost) for s in shifts]
    for t in range(n_t):
        add(t, t + 1, math.inf, 0.0)
    needed = 0
    for v in range(n_t + 1):
        now = required[v] if v < n_t else 0
        before = required[v - 1] if v > 0 else 0
        demand = now - before
        if demand > 0:
            add(v, sink, demand, 0.0)
            needed += demand
        elif demand < 0:
            add(source, v, -demand, 0.0)
    potential = [0.0] * n_nodes
    sent = 0
    while sent < needed:
        dist = [math.inf] * n_nodes
        via = [-1] * n_nodes
        dist[source] = 0.0
        heap = [(0.0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for arc in adjacent[u]:
                if cap[arc] <= 0:
                    continue
                v = head[arc]
                nd = d + cost[arc] + potential[u] - potential[v]
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    via[v] = arc
                    heapq.heappush(heap, (nd, v))
        if dist[sink] == math.inf:
            raise StaffplanError("the shift templates cannot cover the required people")
        for v in range(n_nodes):
            if dist[v] < math.inf:
                potential[v] += dist[v]
        push = needed - sent
        v = sink
        while v != source:
            arc = via[v]
            push = min(push, cap[arc])
            v = head[arc ^ 1]
        v = sink
        while v != source:
            arc = via[v]
            cap[arc] -= push
            cap[arc ^ 1] += push
            v = head[arc ^ 1]
        sent += int(push)
    counts = [int(round(cap[arc ^ 1])) for arc in shift_arc]
    out = _roster(required, shifts, counts, "exact-flow", True)
    out.lower_bound = out.cost
    return out


def exact(required: list[int], shifts: list[Shift], *, max_nodes: int = 2_000_000) -> Roster:
    """The cheapest roster: by flow when every shift is contiguous, else by search."""
    _validate(required, shifts)
    if all(is_contiguous(s) for s in shifts):
        return exact_flow(required, shifts)
    return branch_and_bound(required, shifts, max_nodes=max_nodes)


def branch_and_bound(
    required: list[int], shifts: list[Shift], *, max_nodes: int = 2_000_000
) -> Roster:
    """Branch and bound. ``optimal`` is True only if the search finished.

    Take the first interval that is still short of people. Some shift covering
    it must be added, so branch on which one. To avoid trying the same set of
    shifts in a different order, once a shift has been passed over at a branch
    it may not be used deeper in that branch.
    """
    if max_nodes < 1:
        raise StaffplanError("the node limit must be at least 1")
    _validate(required, shifts)
    start = greedy(required, shifts)
    best_cost = start.cost
    best_counts = [start.counts[s.name] for s in shifts]
    n_t = len(required)
    order = sorted(range(len(shifts)), key=lambda i: shifts[i].cost / len(shifts[i].covers))
    covering: list[list[int]] = [[] for _ in range(n_t)]
    for i in order:
        for t in shifts[i].covers:
            covering[t].append(i)
    rate = min(s.cost / len(s.covers) for s in shifts)
    longest = max(len(s.covers) for s in shifts)
    min_cost = min(s.cost for s in shifts)
    residual = list(required)
    counts = [0] * len(shifts)
    banned = [0] * len(shifts)
    nodes = 0
    finished = True
    eps = 1e-9

    # Longest stretch any one shift spans. Two intervals at least this far
    # apart can never share a person, so their needs add up.
    span = max(_span(s, n_t) for s in shifts)

    def bound() -> float:
        total = 0
        for r in residual:
            if r > 0:
                total += r
        best = max(total * rate, math.ceil(total / longest) * min_cost)
        for offset in range(min(span, n_t)):
            apart = 0
            t = offset
            while t < n_t and t <= offset + n_t - span:
                if residual[t] > 0:
                    apart += residual[t]
                t += span
            if apart * min_cost > best:
                best = apart * min_cost
        return best

    def search(cost: float) -> None:
        nonlocal best_cost, best_counts, nodes, finished
        nodes += 1
        if nodes > max_nodes:
            finished = False
            return
        target = -1
        for t in range(n_t):
            if residual[t] > 0:
                target = t
                break
        if target < 0:
            if cost < best_cost - eps:
                best_cost = cost
                best_counts = list(counts)
            return
        if cost + bound() >= best_cost - eps:
            return
        options = [i for i in covering[target] if not banned[i]]
        tried = []
        for i in options:
            s = shifts[i]
            if cost + s.cost < best_cost - eps:
                counts[i] += 1
                for t in s.covers:
                    residual[t] -= 1
                search(cost + s.cost)
                counts[i] -= 1
                for t in s.covers:
                    residual[t] += 1
            banned[i] += 1
            tried.append(i)
            if not finished:
                break
        for i in tried:
            banned[i] -= 1

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, sum(required) + 1000))
    try:
        search(0.0)
    finally:
        sys.setrecursionlimit(old_limit)
    return _roster(
        required,
        shifts,
        best_counts,
        "branch-and-bound",
        finished,
        nodes=nodes,
        bound=best_cost if finished else lower_bound(required, shifts),
    )


def _span(shift: Shift, n: int) -> int:
    """Length of the shortest stretch of the (circular) period that holds the whole shift."""
    covers = sorted(shift.covers)
    if len(covers) == 1:
        return 1
    widest_hole = max(b - a for a, b in zip(covers, covers[1:], strict=False))
    widest_hole = max(widest_hole, covers[0] + n - covers[-1])
    return n - widest_hole + 1


def gap(heuristic: Roster, reference: Roster) -> float:
    """How much more the heuristic costs than the reference, as a fraction."""
    if reference.cost <= 0:
        return 0.0
    return heuristic.cost / reference.cost - 1.0
