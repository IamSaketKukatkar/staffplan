import csv
import io
import json
import os

import pytest

from staffplan.errors import StaffplanError
from staffplan.report import (
    clock,
    csv_cell,
    md_escape,
    pct,
    secs,
    table,
    to_csv,
    to_json,
    write_text,
)


def test_csv_cells_that_look_like_formulas_are_defused():
    for text in ("=1+1", "+cmd", "-2+3", "@SUM(A1)", "\tx", "\rx", '=HYPERLINK("http://x")'):
        assert csv_cell(text) == "'" + text
    assert csv_cell("Mon 09:00") == "Mon 09:00"
    assert csv_cell(-5) == -5 and csv_cell(-0.25) == -0.25  # real numbers stay numbers
    assert csv_cell(None) == "" and csv_cell(True) == "yes"


def test_csv_round_trips_awkward_text():
    text = to_csv(["shift", "people"], [['=2+5,"x"', 3], ["naïve 🚀\nline", -1]])
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[1] == ['\'=2+5,"x"', "3"]
    assert rows[2] == ["naïve 🚀\nline", "-1"]


def test_durations_and_percentages_read_naturally():
    assert secs(0.2) == "under 1 s"
    assert secs(8.4) == "8 s"
    assert secs(125) == "2 min 05 s"
    assert secs(3 * 3600 + 600) == "3 h 10 min"
    assert secs(float("inf")).startswith("never")
    assert secs(float("nan")) == "n/a"
    assert pct(0.8) == "80%" and pct(0.8349, 1) == "83.5%" and pct(float("nan")) == "n/a"
    assert clock(0) == "00:00" and clock(13) == "13:00" and clock(3, 30) == "01:30"
    assert clock(24) == "00:00"


def test_tables_for_terminal_and_markdown():
    plain = table(["Name", "N"], [["a", 1], ["long name", 22]])
    assert plain.splitlines()[0] == "Name       N"
    assert plain.splitlines()[1] == "---------  --"
    md = table(["Name", "N"], [["a|b", "<b>x</b>"]], markdown=True)
    assert md.splitlines()[1] == "|---|---|"
    assert "a\\|b" in md and "&lt;b&gt;" in md


def test_markdown_escape_blocks_table_breakout():
    assert md_escape("a|b\nc`d<script>") == "a\\|b c'd&lt;script&gt;"


def test_json_has_no_nan_or_infinity():
    text = to_json({"a": float("inf"), "b": [float("nan"), 1.5], "c": {"d": (1, 2)}, 3: "x"})
    assert json.loads(text) == {"a": None, "b": [None, 1.5], "c": {"d": [1, 2]}, "3": "x"}


def test_write_text_is_atomic_and_handles_stdout(tmp_path, capsys):
    path = tmp_path / "out.txt"
    write_text(str(path), "one\n")
    write_text(str(path), "two ✓\n")
    assert path.read_text(encoding="utf-8") == "two ✓\n"
    assert os.listdir(tmp_path) == ["out.txt"]  # no temp file left behind
    write_text("-", "to stdout\n")
    assert capsys.readouterr().out == "to stdout\n"


def test_write_text_reports_bad_destinations(tmp_path):
    with pytest.raises(StaffplanError, match="does not exist"):
        write_text(str(tmp_path / "no" / "such" / "out.txt"), "x")
    with pytest.raises(StaffplanError, match="folder"):
        write_text(str(tmp_path), "x")
