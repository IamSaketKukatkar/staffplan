import pytest

from staffplan.backlog import BacklogInput, headcount_for, simulate_backlog, wilson
from staffplan.errors import StaffplanError
from staffplan.pipeline import plan_pipeline, visits


def test_no_randomness_gives_a_certain_answer():
    base = dict(backlog=100, team=2, productivity=10, productivity_cv=0.0, trials=100)
    made_it = simulate_backlog(BacklogInput(days=5, **base))
    assert made_it.p_clear == 1.0 and made_it.median_day == 5 and made_it.p90_day == 5
    assert made_it.burn_mean == [80, 60, 40, 20, 0]
    too_short = simulate_backlog(BacklogInput(days=4, **base))
    assert too_short.p_clear == 0.0 and too_short.median_day is None
    assert too_short.remaining_mean == 20 and too_short.remaining_p90 == 20


def test_same_seed_same_answer_and_bigger_team_does_better():
    inp = dict(backlog=4000, days=15, productivity=18, arrivals_per_day=60, absence=0.1)
    a = simulate_backlog(BacklogInput(team=20, **inp))
    b = simulate_backlog(BacklogInput(team=20, **inp))
    assert a.to_dict() == b.to_dict()
    assert 0.05 < a.p_clear < 0.95
    assert a.ci_low < a.p_clear < a.ci_high
    assert simulate_backlog(BacklogInput(team=24, **inp)).p_clear > a.p_clear
    assert simulate_backlog(BacklogInput(team=16, **inp)).p_clear < a.p_clear
    assert a.burn_p10[-1] <= a.burn_mean[-1] <= a.burn_p90[-1] + 1e-9


def test_headcount_search_finds_the_smallest_team():
    inp = BacklogInput(backlog=4000, team=0, days=15, productivity=18, arrivals_per_day=60,
                       absence=0.1)  # fmt: skip
    found = headcount_for(inp, 0.9)
    team = found.inputs.team
    assert found.p_clear >= 0.9
    smaller = simulate_backlog(BacklogInput(**{**inp.__dict__, "team": team - 1}))
    assert smaller.p_clear < 0.9


def test_large_teams_use_the_normal_shortcut_consistently():
    # 30 people are summed person by person, 31 use the normal approximation.
    # The two must tell the same story.
    kwargs = dict(days=10, productivity=10, productivity_cv=0.4, absence=0.1, trials=3000)
    exact = simulate_backlog(BacklogInput(backlog=2700, team=30, **kwargs))
    approx = simulate_backlog(BacklogInput(backlog=2790, team=31, **kwargs))
    assert approx.p_clear == pytest.approx(exact.p_clear, abs=0.08)


def test_impossible_deadline_is_reported_not_looped_on():
    inp = BacklogInput(backlog=10**7, team=1, days=1, productivity=1)
    with pytest.raises(StaffplanError, match="not achievable"):
        headcount_for(inp, 0.9, max_team=50)


def test_wilson_interval():
    low, high = wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(100, 100)[1] == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(backlog=-1),
        dict(team=-1),
        dict(days=0),
        dict(productivity=0),
        dict(productivity_cv=-0.1),
        dict(arrivals_per_day=-1),
        dict(absence=1.0),
        dict(trials=10),
    ],
)
def test_bad_backlog_inputs_raise(kwargs):
    base = dict(backlog=10, team=1, days=1, productivity=1)
    with pytest.raises(StaffplanError):
        simulate_backlog(BacklogInput(**{**base, **kwargs}))
    with pytest.raises(StaffplanError):
        headcount_for(BacklogInput(**base), 1.5)


def test_visits_through_review_and_rework():
    assert visits(1.0, 0.0) == {"work": 1.0, "review": 1.0, "rework": 0.0}
    v = visits(1.0, 0.2)
    assert v["review"] == pytest.approx(1.25) and v["rework"] == pytest.approx(0.25)
    v = visits(0.1, 0.5)  # 10% sampled, half fail
    assert v["review"] == pytest.approx(0.2) and v["rework"] == pytest.approx(0.1)


def test_pipeline_staffs_each_stage_for_what_it_really_sees():
    plan = plan_pipeline(
        120 / 3600,
        {"work": 300, "review": 120, "rework": 240},
        rework_rate=0.15,
        target_time=60,
        shrinkage=0.2,
    )
    assert [s.name for s in plan.stages] == ["work", "review", "rework"]
    review = plan.stages[1]
    assert review.arrival_rate * 3600 == pytest.approx(120 / 0.85)
    assert plan.agents == sum(s.staffing.agents for s in plan.stages)
    assert plan.rostered > plan.agents
    assert plan.touch_time == pytest.approx(300 + 120 / 0.85 + 240 * 0.15 / 0.85)
    assert plan.flow_time > plan.touch_time
    assert plan.to_dict()["stages"][1]["stage"] == "review"


def test_pipeline_without_review_or_rework_drops_those_stages():
    plan = plan_pipeline(60 / 3600, {"work": 300}, review_fraction=0.0)
    assert [s.name for s in plan.stages] == ["work"]
    no_rework = plan_pipeline(60 / 3600, {"work": 300, "review": 60})
    assert [s.name for s in no_rework.stages] == ["work", "review"]


@pytest.mark.parametrize(
    "call",
    [
        lambda: visits(1.5, 0.1),
        lambda: visits(1.0, 1.0),
        lambda: plan_pipeline(0.01, {"work": 300}, review_fraction=1.0),  # review time missing
        lambda: plan_pipeline(0.01, {"work": 300, "review": 60}, rework_rate=0.1),
    ],
)
def test_bad_pipeline_inputs_raise(call):
    with pytest.raises(StaffplanError):
        call()
