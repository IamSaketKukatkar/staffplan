import base64
import hashlib
import json
import os
import re

import pytest

from staffplan.errors import StaffplanError
from staffplan.html import CSS, render_plan
from staffplan.plan import build_demand, build_shifts, make_plan, staff_intervals, what_if
from staffplan.render import plan_csv, plan_text
from staffplan.report import to_json
from staffplan.scenario import load_scenario, parse_scenario

DAY = """
name = "Day"
[demand]
per_interval = [0, 0, 0, 0, 0, 0, 5, 20, 60, 110, 140, 150,
                130, 120, 135, 125, 100, 70, 40, 15, 5, 0, 0, 0]
[service]
aht_seconds = 300
target_service_level = 0.8
target_seconds = 120
max_occupancy = 0.85
shrinkage = 0.25
[shifts]
lengths_hours = [4, 8]
[simulation]
replications = 4
"""


@pytest.fixture(scope="module")
def day_plan():
    return make_plan(parse_scenario(DAY))


def test_plan_covers_every_interval_and_meets_the_target(day_plan):
    plan = day_plan
    assert len(plan.intervals) == 24
    for row in plan.intervals:
        assert row.scheduled >= row.rostered >= row.agents
        assert row.available >= row.agents  # shrinkage was grossed up correctly
        assert row.formula_sl >= 0.8 or row.demand == 0
    assert plan.intervals[plan.peak].label == "11:00"
    assert plan.roster.optimal and plan.roster.method == "exact-flow"
    assert plan.greedy_cost >= plan.roster.cost
    assert plan.meets_target
    assert 0.8 <= plan.formula_sl <= 1.0


def test_recommendation_is_plain_english_with_the_key_numbers(day_plan):
    lines = day_plan.recommendation
    peak = day_plan.intervals[day_plan.peak]
    assert lines[0].startswith(f"You need {peak.agents} people working the queue from ")
    assert "on the rota" in lines[0] and "25% shrinkage" in lines[0]
    assert f"with {peak.agents - 2} instead of {peak.agents}" in lines[1]
    assert "drops from" in lines[1] and "average wait rises from" in lines[1]
    assert any(line.startswith("Check by simulation") for line in lines)
    assert any("proved cheapest" in line for line in lines)


def test_plan_is_reproducible(day_plan):
    again = make_plan(parse_scenario(DAY))
    assert to_json(again.to_dict()) == to_json(day_plan.to_dict())
    assert json.loads(to_json(day_plan.to_dict()))["meets_target"] is True


def test_text_markdown_and_csv_views(day_plan):
    text = plan_text(day_plan)
    assert "<- plan" in text and "Result: the plan meets the target" in text
    md = plan_text(day_plan, markdown=True)
    assert md.startswith("# Day\n") and "| People |" in md and "## Every interval" in md
    lines = plan_csv(day_plan).splitlines()
    assert len(lines) == 25
    assert lines[0].startswith("interval,expected_arrivals,")
    assert lines[12].split(",")[0] == "11:00"


def test_real_history_drives_a_week_plan(examples, tmp_path):
    # Seven weeks of the real hourly counts keep the test quick.
    source = os.path.join(examples, "nyc311_nypd_hourly.csv")
    with open(source, encoding="utf-8") as handle:
        lines = handle.readlines()
    (tmp_path / "h.csv").write_text("".join(lines[: 1 + 7 * 168]), encoding="utf-8")
    scn = parse_scenario(
        '[demand]\nhistory = "h.csv"\n[service]\naht_seconds = 180\ntarget_seconds = 60\n'
        "shrinkage = 0.3\n[simulation]\nreplications = 2\n",
        str(tmp_path),
    )
    demand = build_demand(scn)
    assert demand.is_week and demand.history.rows_read > 200_000
    assert {s.method for s in demand.scores} >= {"seasonal_naive", "holt_winters"}
    assert demand.method == demand.scores[0].method
    plan = make_plan(scn, demand=demand)
    assert len(plan.intervals) == 168
    assert plan.intervals[0].label == "Mon 00:00"
    assert any(line.startswith("Forecast risk") for line in plan.recommendation)
    assert any(line.startswith("Forecast: Best on unseen data") for line in plan.recommendation)
    assert "Mon" in plan_text(plan)


def test_short_history_falls_back_to_last_week(examples, tmp_path):
    source = os.path.join(examples, "nyc311_nypd_hourly.csv")
    with open(source, encoding="utf-8") as handle:
        lines = handle.readlines()
    (tmp_path / "h.csv").write_text("".join(lines[: 1 + 2 * 168]), encoding="utf-8")
    demand = build_demand(parse_scenario('[demand]\nhistory = "h.csv"\n', str(tmp_path)))
    assert demand.method == "seasonal_naive" and not demand.scores
    assert "too few" in demand.notes[0]
    (tmp_path / "one.csv").write_text("".join(lines[: 1 + 168]), encoding="utf-8")
    with pytest.raises(StaffplanError, match="two whole weeks"):
        build_demand(parse_scenario('[demand]\nhistory = "one.csv"\n', str(tmp_path)))


def test_what_if_moves_in_the_right_direction():
    scn = parse_scenario(DAY)
    demand = build_demand(scn)
    more = what_if(scn, demand, volume=0.15)
    assert more.new_sl < more.base_sl
    assert "falls from" in more.summary and "rota hours" in more.summary
    slower = what_if(scn, demand, aht=0.2)
    assert slower.new_sl < slower.base_sl
    extra = what_if(scn, demand, agents=2)
    assert extra.new_sl > extra.base_sl and "rises" in extra.summary
    sick = what_if(scn, demand, shrinkage=0.4)
    assert sick.new_sl < sick.base_sl
    impatient = what_if(scn, demand, patience=60)
    assert impatient.label == "patience 1 min 00 s"
    same = what_if(scn, demand)
    assert same.label == "no change" and same.new_sl == pytest.approx(same.base_sl)
    assert more.to_dict()["rows"][0]["measure"] == "Service level, same people"
    for bad in (dict(volume=-1.0), dict(aht=-2.0), dict(shrinkage=1.0), dict(patience=0.0)):
        with pytest.raises(StaffplanError):
            what_if(scn, demand, **bad)


def test_plan_rejects_impossible_setups():
    with pytest.raises(StaffplanError, match="nothing to plan"):
        make_plan(parse_scenario("[demand]\nper_interval = [0, 0, 0, 0]\n"))
    scn = parse_scenario("[demand]\nper_interval = [5, 5]\n[shifts]\nlengths_hours = [4]\n")
    with pytest.raises(StaffplanError, match="longer than the period"):
        build_shifts(scn, 2)
    odd = parse_scenario("[demand]\nper_interval = [5, 5, 5, 5]\n[shifts]\nlengths_hours = [1.5]\n")
    with pytest.raises(StaffplanError, match="whole number"):
        build_shifts(odd, 4)


def test_staffing_cache_gives_same_answer_for_equal_demand():
    scn = parse_scenario(DAY)
    out = staff_intervals(scn, [100.0, 100.0, 50.0])
    assert out[0] is out[1] and out[2].agents < out[0].agents


def test_html_report_is_self_contained_and_locked_down(day_plan):
    page = render_plan(day_plan, "2026-12-24")
    assert page.startswith("<!doctype html>")
    digest = base64.b64encode(hashlib.sha256(CSS.encode()).digest()).decode()
    csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', page).group(1)
    assert "default-src &#x27;none&#x27;" in csp
    assert f"sha256-{digest}" in csp and "unsafe-inline" not in csp
    lowered = page.lower()
    assert "<script" not in lowered and "javascript:" not in lowered
    assert "http://" not in lowered and "https://" not in lowered  # nothing external
    assert " style=" not in lowered and " onclick" not in lowered and "<img" not in lowered
    assert page.count("<svg") == 3 and page.count("</svg>") == 3
    assert page.count('<div class="tw"><table>') == page.count("<table>") >= 3
    assert ".tw{overflow-x:auto}" in page and "overflow-wrap:anywhere" in page
    assert 'name="viewport"' in page


def test_html_escapes_hostile_scenario_text():
    hostile = DAY.replace(
        'name = "Day"', "name = '<script>alert(1)</script>\"><img src=x onerror=y>'"
    )
    page = render_plan(make_plan(parse_scenario(hostile)))
    assert "<script>" not in page and "<img" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    md = plan_text(make_plan(parse_scenario(hostile)), markdown=True)
    assert "<script>" not in md


def test_example_scenario_file_plans(examples):
    plan = make_plan(load_scenario(os.path.join(examples, "scenario_day.toml")))
    assert plan.scenario.distribution == "lognormal"
    assert plan.sim["service_level"].n == 20
