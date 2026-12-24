import csv
import io
import json
import os
import subprocess
import sys

import pytest

from staffplan import __version__, cli
from staffplan.cli import main

DAY = """
name = "Day"
[demand]
per_interval = [0, 0, 5, 40, 90, 120, 100, 60, 20, 0, 0, 0]
[service]
aht_seconds = 300
target_seconds = 120
shrinkage = 0.2
[shifts]
lengths_hours = [4, 6]
[simulation]
replications = 3
"""


def run(capsys, *args):
    code = main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def scenario(tmp_path):
    path = tmp_path / "day.toml"
    path.write_text(DAY, encoding="utf-8")
    return str(path)


def test_version_and_module_entry_point():
    out = subprocess.run(
        [sys.executable, "-m", "staffplan", "--version"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0 and out.stdout.strip() == f"staffplan {__version__}"


def test_no_command_prints_help_and_exits_2(capsys):
    code, out, _ = run(capsys)
    assert code == 2 and "erlang" in out and "whatif" in out


def test_erlang_finds_the_smallest_team(capsys):
    code, out, err = run(
        capsys, "erlang", "--arrivals-per-hour", "200", "--aht", "300", "--shrinkage", "0.3"
    )
    assert code == 0 and err == ""
    assert out.startswith("You need 21 people working the queue to answer 80% within 20 s")
    assert "put 30 on the rota" in out
    assert "With 19 the service level drops from 83% to 59%" in out
    assert "21 <- plan" in out


def test_erlang_checking_a_team_that_is_too_small_exits_1(capsys):
    args = ["erlang", "--arrivals-per-hour", "200", "--aht", "300", "--agents"]
    code, out, _ = run(capsys, *args, "19")
    assert code == 1 and "misses the target" in out and "you need 21" in out
    code, out, _ = run(capsys, *args, "25")
    assert code == 0 and "meets the target" in out
    code, out, _ = run(capsys, *args, "10")
    assert code == 1 and "cannot keep up" in out


def test_erlang_json_and_csv(capsys, tmp_path):
    code, out, _ = run(
        capsys,
        "erlang",
        "--arrivals-per-hour",
        "200",
        "--aht",
        "300",
        "--patience",
        "120",
        "--json",
    )
    data = json.loads(out)
    assert code == 0 and data["required"]["metrics"]["model"] == "erlang-a"
    assert len(data["sensitivity"]) == 7 and data["meets_target"] is True
    path = tmp_path / "t.csv"
    run(capsys, "erlang", "--arrivals-per-hour", "200", "--aht", "300", "--csv", str(path))
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    assert [r["people"] for r in rows] == ["18", "19", "20", "21", "22", "23", "24"]
    code, out, _ = run(capsys, "erlang", "--arrivals-per-hour", "200", "--aht", "300", "--csv", "-")
    assert code == 0 and out.startswith("people,service_level") and "You need" not in out


@pytest.mark.parametrize(
    "args",
    [
        ["erlang", "--arrivals-per-hour", "0", "--aht", "300"],
        ["erlang", "--arrivals-per-hour", "-5", "--aht", "300"],
        ["erlang", "--arrivals-per-hour", "abc", "--aht", "300"],
        ["erlang", "--arrivals-per-hour", "nan", "--aht", "300"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "0"],
        ["erlang", "--arrivals-per-hour", "10"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--target-sl", "1"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--target-sl", "80"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--shrinkage", "1"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--max-occupancy", "0"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--agents", "-1"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--agents", "2.5"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--span", "999"],
        ["erlang", "--arrivals-per-hour", "10", "--aht", "300", "--patience", "0"],
        [
            "pipeline",
            "--arrivals-per-hour",
            "10",
            "--aht-work",
            "300",
            "--aht-review",
            "60",
            "--rework-rate",
            "1",
        ],
        [
            "pipeline",
            "--arrivals-per-hour",
            "10",
            "--aht-work",
            "300",
            "--aht-review",
            "60",
            "--rework-rate",
            "0.2",
        ],
        ["simulate", "--arrivals-per-hour", "10"],
        ["simulate", "--arrivals-per-hour", "10", "--aht", "60", "--agents", "0"],
        [
            "simulate",
            "--arrivals-per-hour",
            "10",
            "--aht",
            "60",
            "--agents",
            "1",
            "--hours",
            "5",
            "--warmup-hours",
            "5",
        ],
        ["simulate", "--arrivals-per-hour", "10", "--aht", "60", "--agents", "1", "--dist", "x"],
        ["schedule"],
        ["schedule", "--required", "1,2", "--required-file", "x.csv"],
        ["schedule", "--required", "1,two,3"],
        ["schedule", "--required", "1,-2,3"],
        ["schedule", "--required", ""],
        ["schedule", "--required", "1,2,3", "--lengths", "0.7"],
        ["schedule", "--required", "1,2,3", "--lengths", "40"],
        ["schedule", "--required", "1,2,3,4", "--lengths", "2", "--break-after", "5"],
        ["schedule", "--required", "1,2,3", "--interval", "45"],
        ["backlog", "--backlog", "10", "--days", "5", "--productivity", "2"],
        [
            "backlog",
            "--backlog",
            "10",
            "--days",
            "5",
            "--productivity",
            "2",
            "--team",
            "1",
            "--find-team",
        ],
        ["backlog", "--backlog", "10", "--days", "0", "--productivity", "2", "--team", "1"],
        ["backlog", "--backlog", "10", "--days", "5", "--productivity", "0", "--team", "1"],
        [
            "backlog",
            "--backlog",
            "10",
            "--days",
            "5",
            "--productivity",
            "2",
            "--team",
            "1",
            "--trials",
            "5",
        ],
        [
            "backlog",
            "--backlog",
            "10",
            "--days",
            "5",
            "--productivity",
            "2",
            "--team",
            "1",
            "--confidence",
            "1.2",
        ],
        ["whatif", "missing.toml", "--volume", "ten percent"],
        ["whatif", "missing.toml", "--volume", "-100%"],
        ["fetch-311", "--start", "yesterday", "--end", "2026-01-02", "--out", "x.csv"],
        ["frobnicate"],
        ["plan"],
    ],
)
def test_invalid_usage_is_one_line_on_stderr_and_exit_2(capsys, args):
    with pytest.raises(SystemExit) as stop:
        code = main(args)
        raise SystemExit(code)
    captured = capsys.readouterr()
    assert stop.value.code == 2
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("staffplan: error: ")
    assert "Traceback" not in captured.err


def test_pipeline_command(capsys):
    code, out, _ = run(
        capsys, "pipeline", "--arrivals-per-hour", "120", "--aht-work", "300", "--aht-review",
        "120", "--aht-rework", "240", "--rework-rate", "0.15",
    )  # fmt: skip
    assert code == 0
    assert "120 new items an hour need 23 people across 3 stages" in out
    assert "the review stage sees 141.2 items an hour, not 120" in out
    code, out, _ = run(
        capsys, "pipeline", "--arrivals-per-hour", "60", "--aht-work", "300", "--aht-review",
        "60", "--json",
    )  # fmt: skip
    assert [s["stage"] for s in json.loads(out)["stages"]] == ["work", "review"]


def test_forecast_command_on_real_counts(capsys, examples, tmp_path):
    with open(os.path.join(examples, "nyc311_nypd_hourly.csv"), encoding="utf-8") as handle:
        lines = handle.readlines()
    short = tmp_path / "six_weeks.csv"
    short.write_text("".join(lines[: 1 + 6 * 168]), encoding="utf-8")
    code, out, _ = run(capsys, "forecast", str(short))
    assert code == 0
    assert "6 whole weeks from 2026-08-03" in out
    assert "Best on unseen data" in out and "seasonal_naive" in out and "holt_winters" in out
    assert "Forecast for the next week" in out and "Mon 14 Sep" in out
    out_csv = tmp_path / "fc.csv"
    code, out, _ = run(
        capsys,
        "forecast",
        str(short),
        "--method",
        "seasonal_naive",
        "--json",
        "--csv",
        str(out_csv),
    )
    data = json.loads(out)
    assert data["method"] == "seasonal_naive" and len(data["forecast"]) == 168
    assert data["forecast"][0]["start"] == "2026-09-14T00:00:00"
    assert len(out_csv.read_text(encoding="utf-8").splitlines()) == 169


def test_forecast_with_too_little_history(capsys, fixtures):
    code, _, err = run(capsys, "forecast", os.path.join(fixtures, "nyc311_nypd_sample.csv"))
    assert code == 2 and "whole" in err and len(err.strip().splitlines()) == 1


def test_fit_command(capsys, fixtures):
    path = os.path.join(fixtures, "nyc311_nypd_sample.csv")
    code, out, _ = run(capsys, "fit", path, "--handle-column", "seconds_to_close")
    assert code == 0 and "Fitted lognormal" in out and "cv 1.00" in out
    code, out, _ = run(capsys, "fit", path, "--handle-column", "seconds_to_close", "--json")
    assert json.loads(out)["n"] > 550
    code, _, err = run(capsys, "fit", path)
    assert code == 2 and "--handle-column" in err


def test_simulate_steady_queue_against_formula(capsys):
    args = ["simulate", "--arrivals-per-hour", "120", "--aht", "120", "--agents", "6",
            "--hours", "60", "--replications", "4", "--seed", "3"]  # fmt: skip
    code, out, _ = run(capsys, *args)
    assert code == 0 and "Erlang formula" in out and "Service level" in out
    code, out, _ = run(capsys, *args, "--json")
    data = json.loads(out)
    assert data["replications"] == 4
    assert abs(data["totals"]["service_level"]["mean"] - data["formula"]["service_level"]) < 0.08
    code, out, _ = run(capsys, *args, "--target-sl", "0.999")
    assert code == 1 and "Below the target" in out
    code, out, _ = run(capsys, *args, "--dist", "lognormal", "--cv", "2")
    assert code == 0 and "a difference is expected" in out


def test_simulate_from_a_file_with_skills_priorities_and_deadlines(capsys, examples):
    path = os.path.join(examples, "sim_multiskill.toml")
    code, out, _ = run(capsys, "simulate", "--config", path, "--replications", "2")
    assert code == 0
    assert "urgent" in out and "standard" in out and "seniors" in out
    assert "Missed deadline" in out and "Left in the queue at the end" in out
    code, _, err = run(capsys, "simulate", "--config", os.path.join(examples, "nope.toml"))
    assert code == 2 and "not found" in err


def test_schedule_command(capsys, tmp_path):
    required = "2,2,1,1,1,2,4,7,9,10,10,10,10,10,10,10,10,11,11,12,13,15,15,12"
    code, out, _ = run(capsys, "schedule", "--required", required)
    assert code == 0 and "Proved cheapest" in out and "cost 206.0" in out
    code, out, _ = run(capsys, "schedule", "--required", required, "--method", "greedy")
    assert code == 0 and "greedy search" in out and "at most" in out
    code, out, _ = run(capsys, "schedule", "--required", required, "--json")
    data = json.loads(out)
    assert data["optimal"] is True and data["greedy_cost"] >= data["cost"]
    assert all(c >= r for c, r in zip(data["coverage"], data["required"], strict=True))
    code, out, _ = run(capsys, "schedule", "--required", "1,2,2,1,1,2,1,1", "--lengths", "4,6",
                       "--break-after", "2", "--wrap")  # fmt: skip
    assert code == 0 and "greedy" in out
    needed = tmp_path / "needed.csv"
    needed.write_text("interval,required\r\n09:00,3\r\n10:00,4\r\n11:00,4\r\n12:00,2\r\n",
                      encoding="utf-8")  # fmt: skip
    out_csv = tmp_path / "shifts.csv"
    code, out, _ = run(capsys, "schedule", "--required-file", str(needed), "--lengths", "2,4",
                       "--csv", str(out_csv))  # fmt: skip
    assert code == 0 and out_csv.read_text(encoding="utf-8").startswith("shift,people\n")
    bad = tmp_path / "bad.csv"
    bad.write_text("required\nthree\n", encoding="utf-8")
    code, _, err = run(capsys, "schedule", "--required-file", str(bad))
    assert code == 2 and "not a number of people" in err


def test_backlog_command(capsys):
    base = ["backlog", "--backlog", "4000", "--days", "15", "--productivity", "18",
            "--arrivals-per-day", "60", "--absence", "0.1"]  # fmt: skip
    code, out, _ = run(capsys, *base, "--team", "20")
    assert code == 1 and "With 20 people, the chance of clearing 4,000 items" in out
    assert "try --find-team" in out
    code, out, _ = run(capsys, *base, "--team", "20", "--confidence", "0.2")
    assert code == 0
    code, out, _ = run(capsys, *base, "--find-team", "--json")
    data = json.loads(out)
    assert code == 0 and data["team"] >= 21 and data["meets_confidence"] is True
    assert len(data["burn_mean"]) == 15


def test_plan_command_writes_every_format(capsys, scenario, tmp_path):
    outputs = {k: str(tmp_path / f"plan.{k}") for k in ("json", "csv", "md", "html")}
    code, out, err = run(
        capsys, "plan", scenario, "--out-json", outputs["json"], "--csv", outputs["csv"],
        "--md", outputs["md"], "--html", outputs["html"],
    )  # fmt: skip
    assert code == 0 and err == ""
    assert out.startswith("Day\n\n- You need ") and "Result: the plan meets the target" in out
    with open(outputs["json"], encoding="utf-8") as handle:
        data = json.load(handle)
    assert len(data["intervals"]) == 12 and data["roster"]["optimal"] is True
    with open(outputs["html"], encoding="utf-8") as handle:
        assert "Content-Security-Policy" in handle.read()
    with open(outputs["md"], encoding="utf-8") as handle:
        assert handle.read().startswith("# Day")
    with open(outputs["csv"], encoding="utf-8") as handle:
        assert len(handle.read().splitlines()) == 13


def test_plan_to_stdout_and_json(capsys, scenario):
    code, out, _ = run(capsys, "plan", scenario, "--json")
    assert code == 0 and json.loads(out)["scenario"] == "Day"
    code, out, _ = run(capsys, "plan", scenario, "--csv", "-")
    assert code == 0 and out.startswith("interval,expected_arrivals") and "You need" not in out
    code, _, err = run(capsys, "plan", scenario, "--csv", "-", "--md", "-")
    assert code == 2 and "only one output" in err
    code, _, err = run(capsys, "plan", scenario, "--html", "-", "--json")
    assert code == 2 and "only one output" in err


def test_plan_reports_missing_and_broken_files(capsys, tmp_path, scenario):
    code, _, err = run(capsys, "plan", str(tmp_path / "nope.toml"))
    assert (
        code == 2
        and err.strip() == f"staffplan: error: scenario file not found: {tmp_path / 'nope.toml'}"
    )
    code, _, err = run(capsys, "plan", str(tmp_path))
    assert code == 2 and "folder" in err
    broken = tmp_path / "broken.toml"
    broken.write_text("[demand\n", encoding="utf-8")
    code, _, err = run(capsys, "plan", str(broken))
    assert code == 2 and "not valid TOML" in err
    code, _, err = run(capsys, "plan", scenario, "--html", str(tmp_path / "no" / "dir" / "p.html"))
    assert code == 2 and "does not exist" in err


def test_whatif_command(capsys, scenario):
    code, out, _ = run(capsys, "whatif", scenario, "--volume", "+20%", "--aht", "+10%")
    assert code == 1  # the unchanged rota no longer meets the target
    assert "What if: volume +20%, handling time +10%" in out and "falls from" in out
    code, out, _ = run(capsys, "whatif", scenario, "--agents", "2", "--json")
    data = json.loads(out)
    assert code == 0 and data["whatif_service_level"] > data["baseline_service_level"]


def test_fetch_command_uses_the_downloader(capsys, monkeypatch, tmp_path):
    seen = {}

    def fake(agency, start, end, out, progress=None):
        seen.update(agency=agency, start=start.isoformat(), end=end.isoformat(), out=out)
        progress("downloaded 5 rows")
        return 5

    monkeypatch.setattr("staffplan.fetch.fetch_311", fake)
    out_path = str(tmp_path / "d.csv")
    code, out, err = run(
        capsys, "fetch-311", "--start", "2026-08-03", "--end", "2026-08-10", "--out", out_path
    )
    assert code == 0 and "Wrote 5 rows" in out and "downloaded 5 rows" in err
    assert seen == {"agency": "NYPD", "start": "2026-08-03", "end": "2026-08-10", "out": out_path}


def test_ctrl_c_exits_130(capsys, monkeypatch):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_backlog", interrupted)
    code, _, err = run(
        capsys, "backlog", "--backlog", "1", "--days", "1", "--productivity", "1", "--team", "1"
    )
    assert code == 130 and err.strip() == "staffplan: interrupted"


def test_closed_pipe_is_not_an_error(monkeypatch, capsys):
    def broken(args):
        raise BrokenPipeError

    monkeypatch.setattr(cli, "cmd_backlog", broken)
    monkeypatch.setattr(sys.stdout, "close", lambda: None)
    assert (
        main(["backlog", "--backlog", "1", "--days", "1", "--productivity", "1", "--team", "1"])
        == 0
    )
