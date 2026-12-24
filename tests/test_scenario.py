import os

import pytest

from staffplan.errors import StaffplanError
from staffplan.scenario import load_scenario, parse_scenario
from staffplan.simfile import load_simfile, parse_simfile

GOOD = """
name = "Test"
[demand]
per_interval = [10, 20, 30]
[service]
aht_seconds = 120
"""


def test_example_scenarios_load(examples):
    week = load_scenario(os.path.join(examples, "scenario_311.toml"))
    assert week.history == os.path.join(examples, "nyc311_nypd_hourly.csv")
    assert week.aht == 180 and week.shrinkage == 0.3 and week.distribution == "lognormal"
    day = load_scenario(os.path.join(examples, "scenario_day.toml"))
    assert len(day.per_interval) == 24 and day.shift_costs == {"4": 4.4, "8": 8.0}


def test_defaults_and_relative_history_path(tmp_path):
    scn = parse_scenario(GOOD)
    assert scn.name == "Test" and scn.per_interval == (10.0, 20.0, 30.0)
    assert scn.target_sl == 0.8 and scn.patience is None and scn.replications == 20
    with_history = parse_scenario('[demand]\nhistory = "a.csv"\n', str(tmp_path))
    assert with_history.history == os.path.join(str(tmp_path), "a.csv")
    assert scn.changed(aht=5.0).aht == 5.0 and scn.aht == 120


def test_windows_line_endings_bom_and_unicode_name(tmp_path):
    path = tmp_path / "s.toml"
    path.write_bytes(
        b"\xef\xbb\xbf"
        + 'name = "Équipe de nuit 🌙"\r\n[demand]\r\nper_interval = [1, 2]\r\n'.encode()
    )
    assert load_scenario(str(path)).name == "Équipe de nuit 🌙"


@pytest.mark.parametrize(
    "text,match",
    [
        ("name = ", "not valid TOML"),
        ("[demand]\nper_interval = [1]\n[extra]\nx = 1\n", "unknown section"),
        ("[demand]\nper_interval = [1]\ncolour = 1\n", "unknown key"),
        ("demand = 5\n", "must be a section"),
        ("name = 5\n[demand]\nper_interval = [1]\n", "name must be text"),
        ("[service]\naht_seconds = 100\n", "exactly one"),
        ('[demand]\nper_interval = [1]\nhistory = "a.csv"\n', "exactly one"),
        ("[demand]\nper_interval = [1, -2]\n", "per_interval"),
        ('[demand]\nper_interval = ["a"]\n', "per_interval"),
        ("[demand]\nper_interval = [1]\ninterval_minutes = 20\n", "15, 30 or 60"),
        ('[demand]\nper_interval = [1]\nforecast = "magic"\n', "forecast"),
        ("[demand]\nper_interval = [1]\n[service]\naht_seconds = 0\n", "aht_seconds"),
        ('[demand]\nper_interval = [1]\n[service]\naht_seconds = "3"\n', "must be a number"),
        ("[demand]\nper_interval = [1]\n[service]\naht_seconds = true\n", "must be a number"),
        ("[demand]\nper_interval = [1]\n[service]\ntarget_service_level = 80\n", "between 0 and 1"),
        ("[demand]\nper_interval = [1]\n[service]\nshrinkage = 1.0\n", "shrinkage"),
        ("[demand]\nper_interval = [1]\n[service]\nmax_occupancy = 0\n", "max_occupancy"),
        ("[demand]\nper_interval = [1]\n[service]\npatience_seconds = 0\n", "patience"),
        ('[demand]\nper_interval = [1]\n[service]\ndistribution = "gamma"\n', "distribution"),
        ("[demand]\nper_interval = [1]\n[shifts]\nlengths_hours = []\n", "lengths_hours"),
        ("[demand]\nper_interval = [1]\n[shifts]\ncosts = { 4 = -1 }\n", "costs"),
        ('[demand]\nper_interval = [1]\n[shifts]\nmethod = "best"\n', "method"),
        ("[demand]\nper_interval = [1]\n[simulation]\nreplications = 1\n", "replications"),
        ("[demand]\nper_interval = [1]\n[simulation]\nseed = 1.5\n", "seed"),
    ],
)
def test_bad_scenarios_give_one_clear_error(text, match):
    with pytest.raises(StaffplanError, match=match):
        parse_scenario(text)


def test_scenario_file_problems(tmp_path):
    with pytest.raises(StaffplanError, match="not found"):
        load_scenario(str(tmp_path / "nope.toml"))
    with pytest.raises(StaffplanError, match="folder"):
        load_scenario(str(tmp_path))
    binary = tmp_path / "b.toml"
    binary.write_bytes(b"\xff\xfe\x00name")
    with pytest.raises(StaffplanError, match="UTF-8"):
        load_scenario(str(binary))
    big = tmp_path / "big.toml"
    big.write_bytes(b"# x\n" * 300_000)
    with pytest.raises(StaffplanError, match="too large"):
        load_scenario(str(big))


SIM = """
intervals = 2
[[class]]
name = "a"
aht_seconds = 60
arrivals = 10
routes = [{ to = "b", share = 0.5 }]
[[class]]
name = "b"
aht_seconds = 30
distribution = "lognormal"
aht_cv = 0.5
priority = 1
patience_seconds = 100
deadline_seconds = 900
backlog = 3
[[group]]
name = "g"
skills = ["a", "b"]
staff = [1, 2]
"""


def test_simulation_file_parses(examples):
    cfg, reps = parse_simfile(SIM)
    assert reps == 10 and cfg.intervals == 2
    assert cfg.rates == {"a": [10.0, 10.0]} and cfg.initial_backlog == {"b": 3}
    assert cfg.classes[0].routes == (("b", 0.5),)
    assert cfg.classes[1].patience == 100 and cfg.classes[1].deadline == 900
    assert cfg.groups[0].staff == (1, 2)
    cfg, reps = load_simfile(os.path.join(examples, "sim_multiskill.toml"))
    assert reps == 20 and len(cfg.classes) == 2 and len(cfg.groups) == 2 and cfg.intervals == 48


@pytest.mark.parametrize(
    "old,new,match",
    [
        ("intervals = 2", "intervals = 0", "intervals"),
        ("intervals = 2", "intervals = 2\ncolour = 1", "unknown key"),
        ("intervals = 2", "intervals = 2\nreplications = 0", "replications"),
        ("intervals = 2", "intervals = 2\nseed = -1", "seed"),
        ("intervals = 2", "intervals = 2\nwarmup_intervals = 2", "warmup"),
        ("intervals = 2", "intervals = 2\ninterval_minutes = 0", "interval_minutes"),
        ("aht_seconds = 60", "aht_seconds = 0", "aht_seconds"),
        ("arrivals = 10", "arrivals = [1, 2, 3]", "expected 2"),
        ("arrivals = 10", "arrivals = -4", "zero or more"),
        ("staff = [1, 2]", "staff = [1.5, 2]", "whole numbers"),
        ("staff = [1, 2]", "", "needs staff"),
        ('skills = ["a", "b"]', "skills = 5", "skills"),
        ("priority = 1", 'priority = "high"', "priority"),
        ("backlog = 3", "backlog = -3", "backlog"),
        ("patience_seconds = 100", "patience_seconds = 0", "patience"),
        ('{ to = "b", share = 0.5 }', '{ to = "b" }', "routes"),
        ('name = "g"', "", "needs a name"),
        ("aht_cv = 0.5", 'aht_cv = "wide"', "aht_cv"),
        ("priority = 1", "priority = 1\nshoe_size = 9", "unknown key"),
    ],
)
def test_bad_simulation_files_give_one_clear_error(old, new, match):
    assert old in SIM
    with pytest.raises(StaffplanError, match=match):
        parse_simfile(SIM.replace(old, new, 1))


def test_simulation_file_needs_classes_and_groups(tmp_path):
    with pytest.raises(StaffplanError, match="class"):
        parse_simfile("intervals = 1\n")
    with pytest.raises(StaffplanError, match="group"):
        parse_simfile('[[class]]\nname = "a"\naht_seconds = 1\n')
    with pytest.raises(StaffplanError, match="not valid TOML"):
        parse_simfile("[[class\n")
    with pytest.raises(StaffplanError, match="not found"):
        load_simfile(str(tmp_path / "x.toml"))
    with pytest.raises(StaffplanError, match="folder"):
        load_simfile(str(tmp_path))
