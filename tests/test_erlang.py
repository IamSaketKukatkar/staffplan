import json
import math
import os
import sys

import pytest

from staffplan import erlang
from staffplan.errors import StaffplanError

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
)
import check_erlang_table  # noqa: E402


def _reference(fixtures):
    with open(os.path.join(fixtures, "erlang_reference.json"), encoding="utf-8") as handle:
        return json.load(handle)


def test_erlang_b_matches_exact_fractions_to_12_digits(fixtures):
    cases = _reference(fixtures)["erlang_bc"]
    assert len(cases) == 70
    for case in cases:
        load = case["load"][0] / case["load"][1]
        assert erlang.erlang_b(case["servers"], load) == pytest.approx(
            float(case["erlang_b"]), rel=1e-12
        )


def test_erlang_c_matches_exact_fractions_to_12_digits(fixtures):
    checked = 0
    for case in _reference(fixtures)["erlang_bc"]:
        if case["erlang_c"] is None:
            continue
        load = case["load"][0] / case["load"][1]
        assert erlang.erlang_c(case["servers"], load) == pytest.approx(
            float(case["erlang_c"]), rel=1e-12
        )
        checked += 1
    assert checked == 56


def test_erlang_a_matches_exact_birth_death_chain(fixtures):
    for case in _reference(fixtures)["erlang_a"]:
        rate = case["arrival_rate"][0] / case["arrival_rate"][1]
        aht = case["aht"][0] / case["aht"][1]
        patience = case["patience"][0] / case["patience"][1]
        m = erlang.erlang_a(case["servers"], rate, aht, patience, 0.25)
        assert m.p_wait == pytest.approx(float(case["p_wait"]), rel=1e-10)
        assert m.queue_length == pytest.approx(float(case["queue_length"]), rel=1e-10)
        assert m.abandon_rate == pytest.approx(float(case["abandon_rate"]), rel=1e-10)


@pytest.mark.parametrize("kind", ["b", "c"])
def test_published_traffic_table(fixtures, kind):
    result = check_erlang_table.compare(os.path.join(fixtures, f"erlang_{kind}_table.txt"), kind)
    assert result["rows"] == 28
    assert result["cells"] == 335
    # Every readable cell agrees to within one unit of the last printed digit,
    # and at least 90% agree exactly after rounding.
    assert result["within_one_last_digit"] == result["cells"]
    assert result["exact"] >= 0.9 * result["cells"]


def test_published_erlang_c_and_a_example():
    # Garnett, Mandelbaum and Reiman (2002), Table 2: 50 agents, 48 calls a
    # minute, 1 minute service, 2 minutes patience. Times here are in seconds.
    c = erlang.mmc(50, 48 / 60, 60, 20)
    assert round(c.asa, 1) == 20.8
    assert round(erlang.mmc_wait_percentile(50, 48 / 60, 60, 0.9), 1) == 58.1
    assert round(c.queue_length) == 17
    assert round(c.occupancy * 100) == 96
    a = erlang.erlang_a(50, 48 / 60, 60, 120, 20)
    assert round(a.abandon_rate * 100, 1) == 3.1
    assert round(a.asa, 1) == 3.6
    assert round(a.queue_length) == 3
    assert round(a.occupancy * 100) == 93
    # The paper prints 12.5 s for the 90th percentile; this gives 12.4.
    assert erlang.erlang_a_wait_percentile(50, 48 / 60, 60, 120, 0.9) == pytest.approx(
        12.5, abs=0.1
    )


def test_textbook_formula_overflows_where_recursion_does_not():
    def textbook(servers, load):
        top = load**servers / math.factorial(servers)
        return top / sum(load**k / math.factorial(k) for k in range(servers + 1))

    assert textbook(100, 90.0) == pytest.approx(erlang.erlang_b(100, 90.0), rel=1e-9)
    with pytest.raises(OverflowError):
        textbook(200, 180.0)
    assert 0 < erlang.erlang_b(200, 180.0) < 1
    assert 0 < erlang.erlang_c(100_000, 99_900.0) < 1


def test_limits_and_edges():
    assert erlang.erlang_b(0, 5.0) == 1.0
    assert erlang.erlang_b(5, 0.0) == 0.0
    assert erlang.erlang_b(1, 1.0) == pytest.approx(0.5)
    assert erlang.erlang_c(1, 0.5) == pytest.approx(0.5)  # M/M/1: P(wait) = rho
    assert erlang.erlang_c(3, 3.0) == 1.0
    assert erlang.erlang_c(3, 0.0) == 0.0
    assert erlang.erlang_b(500, 1e-9) == 0.0  # underflows cleanly, no exception


def test_more_people_is_never_worse():
    previous = None
    for n in range(11, 40):
        m = erlang.mmc(n, 100 / 3600, 360, 20)
        if previous is not None:
            assert m.service_level >= previous.service_level
            assert m.asa <= previous.asa
        previous = m


def test_unstable_queue_reports_infinite_wait():
    m = erlang.mmc(5, 100 / 3600, 360, 20)
    assert not m.stable
    assert m.service_level == 0.0
    assert math.isinf(m.asa)
    assert math.isinf(erlang.mmc_wait_percentile(5, 100 / 3600, 360, 0.9))


def test_erlang_a_approaches_erlang_c_as_patience_grows():
    c = erlang.mmc(20, 0.3, 60, 20)
    a = erlang.erlang_a(20, 0.3, 60, 1e9, 20)
    assert a.p_wait == pytest.approx(c.p_wait, rel=1e-5)
    assert a.service_level == pytest.approx(c.service_level, rel=1e-5)
    assert a.abandon_rate < 1e-6


def test_erlang_a_handles_heavy_overload_without_overflow():
    m = erlang.erlang_a(5, 2.0, 60, 36_000, 20)  # 120 erlangs offered to 5 people
    assert m.p_wait == pytest.approx(1.0)
    # In overload, abandonment must balance the excess: lambda - c*mu.
    assert m.abandon_rate == pytest.approx((2.0 - 5 / 60) / 2.0, rel=1e-6)
    assert math.isfinite(m.queue_length)


def test_erlang_a_zero_servers_everyone_gives_up():
    m = erlang.erlang_a(0, 0.1, 60, 30, 20)
    assert m.abandon_rate == 1.0
    assert m.service_level == 0.0


def test_beta_inc_known_values():
    assert erlang.beta_inc(1, 1, 0.3) == pytest.approx(0.3)
    assert erlang.beta_inc(3, 1, 0.5) == pytest.approx(0.125)
    assert erlang.beta_inc(7.5, 7.5, 0.5) == pytest.approx(0.5)
    assert erlang.beta_inc(2, 3, 0.0) == 0.0
    assert erlang.beta_inc(2, 3, 1.0) == 1.0
    # I_x(2, 3) = 6x^2 - 8x^3 + 3x^4
    assert erlang.beta_inc(2, 3, 0.4) == pytest.approx(6 * 0.16 - 8 * 0.064 + 3 * 0.0256)


def test_required_agents_is_the_smallest_team_that_meets_the_target():
    for per_hour, aht in ((10, 300), (200, 300), (1500, 240), (37, 95)):
        rate = per_hour / 3600
        plan = erlang.required_agents(rate, aht, 0.8, 20)
        assert plan.metrics.service_level >= 0.8
        assert erlang.mmc(plan.agents - 1, rate, aht, 20).service_level < 0.8
        assert plan.binding == "service level"


def test_required_agents_large_system_is_fast_and_stable():
    plan = erlang.required_agents(50_000 / 3600, 360, 0.9, 10)  # 5000 erlangs
    assert 5000 < plan.agents < 5200
    assert plan.metrics.service_level >= 0.9


def test_occupancy_cap_can_be_the_binding_rule():
    rate = 3000 / 3600
    free = erlang.required_agents(rate, 300, 0.8, 20)
    capped = erlang.required_agents(rate, 300, 0.8, 20, max_occupancy=0.8)
    assert capped.agents > free.agents
    assert capped.binding == "occupancy cap"
    assert capped.metrics.occupancy <= 0.8 + 1e-9


def test_shrinkage_rounds_up_people_on_the_rota():
    assert erlang.rostered_for(21, 0.3) == 30
    assert erlang.rostered_for(7, 0.3) == 10  # 7 / 0.7 is exactly 10
    assert erlang.rostered_for(0, 0.5) == 0
    assert erlang.required_agents(200 / 3600, 300, 0.8, 20, shrinkage=0.3).rostered == 30


def test_patience_lowers_the_team_needed():
    rate = 600 / 3600
    without = erlang.required_agents(rate, 300, 0.8, 20)
    with_patience = erlang.required_agents(rate, 300, 0.8, 20, patience=60)
    assert with_patience.agents <= without.agents
    assert with_patience.metrics.model == "erlang-a"


def test_zero_demand_needs_nobody():
    plan = erlang.required_agents(0.0, 300, 0.8, 20)
    assert plan.agents == 0 and plan.rostered == 0


def test_sensitivity_table_is_centred_and_clipped_at_zero():
    rows = erlang.sensitivity(10 / 3600, 300, 20, 1, span=3)
    assert [m.servers for m in rows] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "call",
    [
        lambda: erlang.erlang_b(-1, 1.0),
        lambda: erlang.erlang_b(2.5, 1.0),
        lambda: erlang.erlang_b(True, 1.0),
        lambda: erlang.erlang_b(2, float("nan")),
        lambda: erlang.erlang_b(2, -1.0),
        lambda: erlang.erlang_b(10**7, 1.0),
        lambda: erlang.mmc(2, 1.0, 0.0, 20),
        lambda: erlang.mmc(2, 1.0, 60, -1),
        lambda: erlang.mmc(2, float("inf"), 60, 20),
        lambda: erlang.erlang_a(2, 1.0, 60, 0.0, 20),
        lambda: erlang.required_agents(1.0, 60, 1.0, 20),
        lambda: erlang.required_agents(1.0, 60, 0.8, 20, max_occupancy=0.0),
        lambda: erlang.required_agents(1.0, 60, 0.8, 20, shrinkage=1.0),
        lambda: erlang.required_agents(1e6, 600, 0.8, 20),
        lambda: erlang.erlang_b_load(0, 0.01),
        lambda: erlang.erlang_b_load(5, 1.5),
        lambda: erlang.erlang_c_load(5, 0.0),
        lambda: erlang.mmc_wait_percentile(5, 0.01, 60, 1.0),
        lambda: erlang.sensitivity(0.01, 60, 20, 5, span=-1),
    ],
)
def test_bad_inputs_raise_a_plain_error(call):
    with pytest.raises(StaffplanError):
        call()
