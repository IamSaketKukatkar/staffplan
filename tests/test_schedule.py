import random

import pytest

from staffplan.errors import StaffplanError
from staffplan.schedule import (
    Shift,
    branch_and_bound,
    exact,
    exact_flow,
    gap,
    greedy,
    is_contiguous,
    lower_bound,
    make_shifts,
)


def covered(roster):
    return all(c >= r for c, r in zip(roster.coverage, roster.required, strict=True))


def test_tiny_case_by_hand():
    # Two 2-interval shifts cover [1, 1, 1, 1] for 2.0; nothing cheaper exists.
    shifts = [
        Shift("early", (0, 1), 1.0),
        Shift("late", (2, 3), 1.0),
        Shift("all", (0, 1, 2, 3), 2.5),
    ]
    for solve in (greedy, exact_flow, branch_and_bound):
        roster = solve([1, 1, 1, 1], shifts)
        assert roster.cost == 2.0
        assert roster.counts == {"early": 1, "late": 1, "all": 0}
        assert roster.surplus_hours == 0


def test_two_exact_methods_agree_on_random_cases():
    rng = random.Random(11)
    for _ in range(120):
        n = rng.randint(3, 8)
        required = [rng.randint(0, 3) for _ in range(n)]
        if not any(required):
            continue
        shifts = make_shifts(n, {2: 2.3, 3: 3.2} if n < 4 else {2: 2.3, 3: 3.2, 4: 4.0})
        flow = exact_flow(required, shifts)
        search = branch_and_bound(required, shifts)
        quick = greedy(required, shifts)
        assert flow.optimal and search.optimal
        assert flow.cost == pytest.approx(search.cost)
        assert covered(flow) and covered(search) and covered(quick)
        assert quick.cost >= flow.cost - 1e-9
        assert lower_bound(required, shifts) <= flow.cost + 1e-9
        assert gap(quick, flow) >= -1e-12


def test_greedy_can_be_beaten_and_the_gap_is_measured():
    required = [
        2,
        2,
        1,
        1,
        1,
        2,
        4,
        7,
        9,
        10,
        10,
        10,
        10,
        10,
        10,
        10,
        10,
        11,
        11,
        12,
        13,
        15,
        15,
        12,
    ]
    shifts = make_shifts(24, {4: 4.4, 6: 6.3, 8: 8.0})
    quick, best = greedy(required, shifts), exact(required, shifts)
    assert best.method == "exact-flow" and best.optimal
    assert covered(quick) and covered(best)
    assert best.cost < quick.cost
    assert 0 < gap(quick, best) < 0.15


def test_a_full_week_is_solved_exactly():
    day = [2, 2, 1, 1, 1, 2, 4, 7, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 12, 13, 15, 15, 12]
    required = day * 7
    shifts = make_shifts(168, {4: 4.4, 6: 6.3, 8: 8.0})
    assert len(shifts) == 165 + 163 + 161
    assert shifts[0].name == "Mon 00:00+4h" and shifts[-1].name.startswith("Sun ")
    best = exact(required, shifts)
    assert best.optimal and covered(best)
    assert greedy(required, shifts).cost >= best.cost


def test_shifts_with_breaks_need_the_search_solver():
    shifts = make_shifts(8, {4: 3.0, 6: 5.0}, break_after=2)
    assert not is_contiguous(shifts[0])
    assert shifts[0].covers == (0, 1, 3)
    with pytest.raises(StaffplanError, match="flow solver"):
        exact_flow([1] * 8, shifts)
    roster = exact([1, 2, 2, 1, 1, 2, 1, 1], shifts)
    assert roster.method == "branch-and-bound" and roster.optimal and covered(roster)
    assert roster.cost <= greedy([1, 2, 2, 1, 1, 2, 1, 1], shifts).cost


def test_wrapping_shifts_cover_the_night():
    shifts = make_shifts(24, {8: 8.0}, starts=[6, 14, 22], wrap=True)
    assert shifts[2].covers == (22, 23, 0, 1, 2, 3, 4, 5)
    roster = greedy([1] * 24, shifts)
    assert covered(roster) and roster.cost == 24.0
    no_wrap = make_shifts(24, {8: 8.0}, starts=[6, 14, 22])
    assert [s.name for s in no_wrap] == ["06:00+8h", "14:00+8h"]


def test_search_reports_when_it_runs_out_of_steps():
    rng = random.Random(2)
    required = [rng.randint(3, 6) for _ in range(12)]
    shifts = make_shifts(12, {3: 3.3, 4: 4.2, 6: 6.0}, break_after=1)
    roster = branch_and_bound(required, shifts, max_nodes=50)
    assert not roster.optimal
    assert covered(roster)  # still a valid roster: the greedy one or better
    assert roster.lower_bound <= roster.cost


def test_nothing_required_means_no_shifts():
    shifts = make_shifts(6, {2: 2.0})
    for solve in (greedy, exact):
        roster = solve([0] * 6, shifts)
        assert roster.cost == 0 and roster.people == 0


def test_half_hour_intervals_are_named_by_clock_time():
    shifts = make_shifts(48, {8: 4.0}, starts=[17], interval_minutes=30)
    assert shifts[0].name == "08:30+4h"
    two_days = make_shifts(48, {8: 8.0}, starts=[30])
    assert two_days[0].name == "day2 06:00+8h"


@pytest.mark.parametrize(
    "call",
    [
        lambda: greedy([], make_shifts(4, {2: 1.0})),
        lambda: greedy([1, -1], make_shifts(2, {2: 1.0})),
        lambda: greedy([1.5, 1], make_shifts(2, {2: 1.0})),
        lambda: greedy([1, 1], []),
        lambda: greedy([1, 1, 1], make_shifts(3, {2: 1.0}, starts=[0])),  # interval 2 uncovered
        lambda: greedy([1], [Shift("a", (0,), 1.0), Shift("a", (0,), 2.0)]),
        lambda: greedy([1], [Shift("a", (), 1.0)]),
        lambda: greedy([1], [Shift("a", (5,), 1.0)]),
        lambda: greedy([1], [Shift("a", (0,), 0.0)]),
        lambda: make_shifts(0, {1: 1.0}),
        lambda: make_shifts(4, {}),
        lambda: make_shifts(4, {9: 1.0}),
        lambda: make_shifts(4, {2: -1.0}),
        lambda: make_shifts(4, {2: 1.0}, starts=[7]),
        lambda: make_shifts(4, {2: 1.0}, break_after=1),
        lambda: branch_and_bound([1], make_shifts(1, {1: 1.0}), max_nodes=0),
    ],
)
def test_bad_inputs_raise_a_plain_error(call):
    with pytest.raises(StaffplanError):
        call()
