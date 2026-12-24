import math

import pytest

from staffplan import erlang
from staffplan.errors import StaffplanError
from staffplan.pipeline import plan_pipeline
from staffplan.sim import (
    AgentGroup,
    Dist,
    SimConfig,
    TaskClass,
    estimate,
    generate_arrivals,
    replicate,
    simulate,
    steady_config,
    t95,
)


def one_queue(staff, rates, **kwargs):
    extra = {k: kwargs.pop(k) for k in ("patience", "deadline", "target_time") if k in kwargs}
    service = kwargs.pop("service", Dist("exp", 300))
    return SimConfig(
        classes=[TaskClass("work", service, **extra)],
        groups=[AgentGroup("team", ("work",), tuple(staff))],
        intervals=len(staff),
        rates={"work": list(rates)},
        **kwargs,
    )


def test_same_seed_gives_identical_results():
    a = simulate(steady_config(5, 4 / 60, Dist("lognormal", 60, 1.5), hours=30, seed=42))
    b = simulate(steady_config(5, 4 / 60, Dist("lognormal", 60, 1.5), hours=30, seed=42))
    assert a.to_dict() == b.to_dict()
    c = simulate(steady_config(5, 4 / 60, Dist("lognormal", 60, 1.5), hours=30, seed=43))
    assert c.total.wait_sum_all != a.total.wait_sum_all


@pytest.mark.parametrize("servers,rho", [(1, 0.6), (5, 0.8), (20, 0.9)])
def test_steady_queue_agrees_with_erlang_c(servers, rho):
    aht = 60.0
    rate = rho * servers / aht
    hours = 40_000 / (rate * 3600)
    cfg = steady_config(servers, rate, Dist("exp", aht), hours=hours, warmup_hours=hours / 10)
    est = replicate(cfg, 6)
    theory = erlang.mmc(servers, rate, aht, 20)
    assert est["p_wait"].mean == pytest.approx(theory.p_wait, abs=0.03)
    assert est["service_level"].mean == pytest.approx(theory.service_level, abs=0.03)
    assert est["occupancy"].mean == pytest.approx(rho, abs=0.02)
    assert est["asa"].mean == pytest.approx(theory.asa, rel=0.2)


def test_steady_queue_with_abandonment_agrees_with_erlang_a():
    cfg = steady_config(20, 22 / 60, Dist("exp", 60), patience=90, hours=40, warmup_hours=4, seed=5)
    est = replicate(cfg, 6)
    theory = erlang.erlang_a(20, 22 / 60, 60, 90, 20)
    assert est["abandon_rate"].mean == pytest.approx(theory.abandon_rate, abs=0.015)
    assert est["service_level"].mean == pytest.approx(theory.service_level, abs=0.03)
    assert est["p_wait"].mean == pytest.approx(theory.p_wait, abs=0.03)


def test_handling_time_distributions_have_the_right_mean():
    import random

    rng = random.Random(1)
    for dist in (Dist("exp", 100), Dist("lognormal", 100, 0.5), Dist("lognormal", 100, 2.0)):
        draw = dist.sampler(rng)
        values = [draw() for _ in range(200_000)]
        assert sum(values) / len(values) == pytest.approx(100, rel=0.03)
    assert Dist("const", 7).sampler(rng)() == 7


def test_generated_arrivals_follow_the_hourly_rates():
    import random

    times = generate_arrivals([0, 600, 0, 60], 3600.0, random.Random(3))
    by_hour = [sum(1 for t in times if int(t // 3600) == h) for h in range(4)]
    assert by_hour[0] == 0 and by_hour[2] == 0
    assert 520 < by_hour[1] < 680
    assert 35 < by_hour[3] < 90
    assert times == sorted(times)


def test_replay_of_exact_arrival_times_with_constant_service():
    cfg = SimConfig(
        classes=[TaskClass("work", Dist("const", 10), target_time=5)],
        groups=[AgentGroup("team", ("work",), (1,))],
        intervals=1,
        arrival_times={"work": [0.0, 1.0, 2.0, 100.0]},
        drain=True,
    )
    result = simulate(cfg)
    work = result.classes["work"]
    # Waits: 0, 9, 18, 0 seconds.
    assert work.arrived == 4 and work.answered == 4
    assert work.wait_sum_all == pytest.approx(27.0)
    assert work.answered_in_target == 2
    assert work.waited == 2
    assert work.wait_percentile(0.99) == pytest.approx(18.0)
    assert result.events == 9  # 4 arrivals, 4 finishes, 1 interval boundary


def test_urgent_work_jumps_the_queue():
    cfg = SimConfig(
        classes=[
            TaskClass("urgent", Dist("exp", 300), priority=0),
            TaskClass("normal", Dist("exp", 300), priority=1),
        ],
        groups=[AgentGroup("team", ("urgent", "normal"), (10,) * 200)],
        intervals=200,
        rates={"urgent": [30] * 200, "normal": [80] * 200},
        seed=2,
    )
    result = simulate(cfg)
    assert result.classes["urgent"].mean_wait < result.classes["normal"].mean_wait / 3


def test_specialists_are_used_before_people_who_can_do_everything():
    cfg = SimConfig(
        classes=[TaskClass("a", Dist("const", 50)), TaskClass("b", Dist("const", 50))],
        groups=[AgentGroup("flex", ("a", "b"), (1,)), AgentGroup("only_a", ("a",), (1,))],
        intervals=1,
        arrival_times={"a": [0.0], "b": [1.0]},
        drain=True,
    )
    result = simulate(cfg)
    # The "a" task goes to the specialist, so the flexible person is free for "b".
    assert result.classes["b"].wait_sum_all == 0.0
    assert result.occupancy["only_a"] > 0


def test_missed_deadlines_are_counted():
    cfg = SimConfig(
        classes=[TaskClass("work", Dist("const", 100), deadline=150)],
        groups=[AgentGroup("team", ("work",), (1,))],
        intervals=1,
        arrival_times={"work": [0.0, 0.0, 0.0]},
        drain=True,
    )
    work = simulate(cfg).classes["work"]
    # Finish at 100 (on time), 200 and 300 (late).
    assert work.completed == 3
    assert work.deadline_missed == 2
    assert work.deadline_miss_rate == pytest.approx(2 / 3)


def test_queue_is_carried_through_a_night_with_nobody_on_shift():
    staff = [3] * 8 + [0] * 16 + [3] * 8
    rates = [40] * 8 + [10] * 16 + [0] * 8
    result = simulate(one_queue(staff, rates, seed=4))
    night_end = result.intervals[23].queue_at_end
    assert night_end > 100  # about 160 arrive overnight and nobody is there
    assert result.intervals[31].queue_at_end < night_end
    assert result.intervals[10].service_level == 0.0


def test_starting_backlog_is_worked_off():
    cfg = one_queue([2] * 10, [0] * 10, service=Dist("const", 600))
    cfg.initial_backlog = {"work": 50}
    result = simulate(cfg)
    # 2 people x 6 tasks an hour = 12 an hour; 50 tasks take just over 4 hours.
    assert result.intervals[0].queue_at_end == 50 - 2 - 10
    assert result.intervals[4].queue_at_end == 0
    assert result.classes["work"].completed == 50
    assert result.backlog_at_end == 0


def test_unfinished_work_is_reported_as_backlog_when_not_draining():
    result = simulate(one_queue([1], [100], seed=1))
    assert result.backlog_at_end > 50
    assert result.classes["work"].left_waiting == result.backlog_at_end
    drained = simulate(one_queue([1], [100], seed=1, drain=True))
    assert drained.backlog_at_end == 0
    assert drained.end_time > 3600


def test_customers_who_give_up_never_count_as_answered():
    result = simulate(one_queue([1] * 5, [200] * 5, patience=30, seed=9))
    work = result.classes["work"]
    assert work.abandoned > 0
    assert work.answered + work.abandoned + work.left_waiting == work.arrived
    assert work.service_level <= work.answered / work.arrived


def test_rework_loop_matches_the_pipeline_formula():
    pl = plan_pipeline(
        120 / 3600,
        {"work": 300, "review": 120, "rework": 240},
        rework_rate=0.2,
        target_sl=0.8,
        target_time=60,
    )
    n = 150
    cfg = SimConfig(
        classes=[
            TaskClass("work", Dist("exp", 300), routes=(("review", 1.0),)),
            TaskClass("review", Dist("exp", 120), routes=(("rework", 0.2),)),
            TaskClass("rework", Dist("exp", 240), routes=(("review", 1.0),)),
        ],
        groups=[AgentGroup(s.name, (s.name,), (s.staffing.agents,) * n) for s in pl.stages],
        intervals=n,
        rates={"work": [120] * n},
        warmup=10 * 3600,
        drain=True,
        seed=3,
    )
    result = simulate(cfg)
    work = result.classes["work"].arrived
    assert result.classes["review"].arrived / work == pytest.approx(1 / 0.8, rel=0.03)
    assert result.classes["rework"].arrived / work == pytest.approx(0.25, rel=0.08)
    assert result.flow_time == pytest.approx(pl.flow_time, rel=0.08)
    assert result.finished == pytest.approx(work, rel=0.02)


def test_warmup_tasks_are_left_out():
    full = simulate(one_queue([5] * 10, [50] * 10, seed=6))
    late = simulate(one_queue([5] * 10, [50] * 10, seed=6, warmup=5 * 3600.0))
    assert late.total.arrived < full.total.arrived
    assert sum(row.arrived for row in late.intervals[:5]) == 0


def test_zero_arrivals_is_fine():
    result = simulate(one_queue([2, 2], [0, 0]))
    assert result.total.arrived == 0
    assert result.total.service_level == 1.0
    assert result.occupancy["team"] == 0.0


def test_large_run_finishes(monkeypatch):
    cfg = steady_config(40, 0.6, Dist("exp", 60), hours=100, warmup_hours=1)
    result = simulate(cfg)
    assert result.total.arrived > 200_000
    assert result.events > 400_000


def test_estimate_and_t_values():
    e = estimate([1.0, 2.0, 3.0])
    assert e.mean == 2.0
    assert e.half_width == pytest.approx(4.303 * 1.0 / math.sqrt(3))
    assert e.contains(2.5) and not e.contains(10)
    assert math.isinf(estimate([5.0]).half_width)
    assert t95(1000) == 1.96 and t95(1) == 12.706
    with pytest.raises(StaffplanError):
        estimate([])


@pytest.mark.parametrize(
    "build",
    [
        lambda: SimConfig(classes=[], groups=[AgentGroup("t", ("w",), (1,))], intervals=1),
        lambda: SimConfig(classes=[TaskClass("w", Dist("exp", 1))], groups=[], intervals=1),
        lambda: one_queue([1, 1], [1]),  # wrong number of rates
        lambda: one_queue([-1], [1]),
        lambda: one_queue([1.5], [1]),
        lambda: one_queue([1], [-5]),
        lambda: one_queue([1], [1], interval=0),
        lambda: one_queue([1], [1], warmup=-1),
        lambda: one_queue([1], [1], patience=0),
        lambda: one_queue([1], [1], deadline=-3),
        lambda: SimConfig(
            classes=[TaskClass("w", Dist("exp", 1)), TaskClass("x", Dist("exp", 1))],
            groups=[AgentGroup("t", ("w",), (1,))],
            intervals=1,
        ),  # nobody can do "x"
        lambda: SimConfig(
            classes=[TaskClass("w", Dist("exp", 1))],
            groups=[AgentGroup("t", ("w", "ghost"), (1,))],
            intervals=1,
        ),
        lambda: SimConfig(
            classes=[TaskClass("w", Dist("exp", 1), routes=(("nowhere", 0.5),))],
            groups=[AgentGroup("t", ("w",), (1,))],
            intervals=1,
        ),
        lambda: SimConfig(
            classes=[TaskClass("w", Dist("exp", 1), routes=(("w", 0.7), ("w", 0.7)))],
            groups=[AgentGroup("t", ("w",), (1,))],
            intervals=1,
        ),
        lambda: SimConfig(
            classes=[TaskClass("w", Dist("exp", 1))],
            groups=[AgentGroup("t", ("w",), (1,))],
            intervals=1,
            arrival_times={"w": [-1.0]},
        ),
    ],
)
def test_bad_configurations_raise_a_plain_error(build):
    with pytest.raises(StaffplanError):
        simulate(build())


@pytest.mark.parametrize(
    "build",
    [
        lambda: Dist("weibull", 10),
        lambda: Dist("exp", 0),
        lambda: Dist("lognormal", 10, 0),
        lambda: steady_config(1, 1.0, Dist("exp", 1), hours=1, warmup_hours=2),
        lambda: replicate(steady_config(1, 0.1, Dist("exp", 1), hours=2, warmup_hours=0), 0),
    ],
)
def test_bad_distributions_and_run_lengths_raise(build):
    with pytest.raises(StaffplanError):
        build()
