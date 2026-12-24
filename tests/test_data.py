import datetime as dt
import math
import os
import random
import sys

import pytest

from staffplan.data import (
    fit_lognormal,
    load_arrival_times,
    load_history,
    parse_time,
)
from staffplan.errors import StaffplanError


def write(path, text, **kwargs):
    with open(path, "w", encoding=kwargs.pop("encoding", "utf-8"), newline="") as handle:
        handle.write(text)
    return str(path)


def test_real_311_sample_loads(fixtures):
    history = load_history(os.path.join(fixtures, "nyc311_nypd_sample.csv"))
    assert history.rows_read == 600
    assert history.rows_skipped == 0
    assert history.time_column == "created_date"
    assert history.start == dt.datetime(2026, 8, 3)
    assert len(history.counts) == 24
    assert sum(history.counts) == 600
    assert len(history.handle_times) == 0  # seconds_to_close is not picked up by default


def test_lognormal_fit_on_real_time_to_close(fixtures):
    path = os.path.join(fixtures, "nyc311_nypd_sample.csv")
    history = load_history(path, handle_column="seconds_to_close")
    assert len(history.handle_times) > 550
    fit = fit_lognormal(history.handle_times)
    assert fit.sigma > 0.5  # far more spread than a fixed duration
    assert 0 < fit.ks_distance < 0.15
    assert fit.to_dict()["n"] == len(history.handle_times)


def test_lognormal_fit_recovers_known_parameters():
    rng = random.Random(8)
    values = [rng.lognormvariate(5.0, 0.6) for _ in range(40_000)]
    fit = fit_lognormal(values)
    assert fit.mu == pytest.approx(5.0, abs=0.02)
    assert fit.sigma == pytest.approx(0.6, abs=0.02)
    assert fit.mean == pytest.approx(math.exp(5.0 + 0.18), rel=0.03)
    assert fit.ks_distance < 0.01
    assert fit.median == pytest.approx(math.exp(fit.mu))


def test_lognormal_fit_rejects_too_little_data():
    with pytest.raises(StaffplanError):
        fit_lognormal([5.0])
    with pytest.raises(StaffplanError):
        fit_lognormal([0.0, -1.0, float("nan")])
    assert fit_lognormal([7.0, 7.0, 7.0]).sigma == 0.0


def test_windows_line_endings_and_byte_order_mark(tmp_path):
    path = write(
        tmp_path / "crlf.csv",
        "﻿timestamp,handle_seconds\r\n2026-01-05 09:15:00,120\r\n2026-01-05T09:45:00,60\r\n"
        "2026-01-05 10:05:00,\r\n",
    )
    history = load_history(path)
    assert history.counts[9] == 2 and history.counts[10] == 1
    assert history.handle_times == [120.0, 60.0]


def test_unicode_and_emoji_in_other_columns(tmp_path):
    path = write(
        tmp_path / "unicode.csv",
        "note,created_at\nनमस्ते 👋,2026-01-05 00:10:00\n=cmd|' /C calc'!A0,2026-01-05 00:20:00\n",
    )
    assert load_history(path).counts[0] == 2


def test_pre_counted_file_uses_the_count_column(tmp_path):
    path = write(
        tmp_path / "hourly.csv",
        "created_date,count\n2026-01-05 00:00:00,7\n2026-01-05 02:00:00,3\n2026-01-05 03:00:00,x\n",
    )
    history = load_history(path)
    assert history.counts[:4] == [7, 0, 3, 0]
    assert history.rows_read == 10
    assert history.rows_skipped == 1


def test_intervals_of_15_and_30_minutes(tmp_path):
    path = write(tmp_path / "a.csv", "time\n2026-01-05 00:14:59\n2026-01-05 00:15:00\n")
    assert load_history(path, interval_minutes=15).counts[:2] == [1, 1]
    assert load_history(path, interval_minutes=30).counts[0] == 2
    assert load_history(path, interval_minutes=15).per_week == 672
    with pytest.raises(StaffplanError):
        load_history(path, interval_minutes=7)


def test_whole_weeks_start_on_monday_and_drop_the_partial_week(tmp_path):
    # 1 Jan 2026 is a Thursday. 20 days of data: Thu 1 Jan to Tue 20 Jan.
    rows = ["time"]
    for day in range(20):
        rows.append((dt.datetime(2026, 1, 1) + dt.timedelta(days=day, hours=12)).isoformat())
    path = write(tmp_path / "w.csv", "\n".join(rows) + "\n")
    history = load_history(path, whole_weeks=True)
    assert history.start == dt.datetime(2026, 1, 5)
    assert len(history.counts) == 2 * 168
    assert sum(history.counts) == 14
    with pytest.raises(StaffplanError):
        load_history(write(tmp_path / "s.csv", "time\n2026-01-01 10:00\n"), whole_weeks=True)


def test_bad_rows_are_skipped_and_counted(tmp_path):
    path = write(
        tmp_path / "bad.csv",
        "time\n2026-01-05 01:00\nnot a time\n\n2026-13-45 99:00\n"
        "2026-01-05 02:00\n2026-01-05 03:00\n",
    )
    history = load_history(path)
    assert history.rows_read == 3 and history.rows_skipped == 2


def test_mostly_unreadable_file_is_refused(tmp_path):
    path = write(tmp_path / "junk.csv", "time\n2026-01-05 01:00\nx\ny\nz\n")
    with pytest.raises(StaffplanError, match="more than half"):
        load_history(path)


@pytest.mark.parametrize(
    "content,match",
    [
        ("", "empty"),
        ("a,b\n1,2\n", "no time column"),
        ("time\n", "no rows"),
        ("time\nnope\n", "no rows"),
    ],
)
def test_unusable_files_give_one_clear_error(tmp_path, content, match):
    with pytest.raises(StaffplanError, match=match):
        load_history(write(tmp_path / "f.csv", content))


def test_named_column_must_exist(tmp_path):
    path = write(tmp_path / "f.csv", "when\n2026-01-05 01:00\n")
    assert load_history(path, time_column="WHEN").rows_read == 1
    with pytest.raises(StaffplanError, match="not in the file"):
        load_history(path, time_column="created")


def test_missing_file_folder_and_binary_file(tmp_path):
    with pytest.raises(StaffplanError, match="not found"):
        load_history(str(tmp_path / "missing.csv"))
    with pytest.raises(StaffplanError, match="folder"):
        load_history(str(tmp_path))
    binary = tmp_path / "bin.csv"
    binary.write_bytes(b"time\n\xff\xfe\xfa\x00\x81\n")
    with pytest.raises(StaffplanError, match="UTF-8"):
        load_history(str(binary))


@pytest.mark.skipif(sys.platform == "win32", reason="chmod does not remove read access on Windows")
def test_unreadable_file_reports_permission_denied(tmp_path):
    path = tmp_path / "locked.csv"
    path.write_text("time\n2026-01-05 01:00\n", encoding="utf-8")
    path.chmod(0)
    try:
        if os.access(str(path), os.R_OK):
            pytest.skip("running as a user that can read anything")
        with pytest.raises(StaffplanError, match="permission denied"):
            load_history(str(path))
    finally:
        path.chmod(0o600)


def test_large_file_is_read_quickly(tmp_path):
    start = dt.datetime(2026, 1, 5)
    lines = ["created_date,handle_seconds"]
    for i in range(150_000):
        lines.append(f"{(start + dt.timedelta(seconds=i * 20)).isoformat()},{30 + i % 400}")
    path = write(tmp_path / "big.csv", "\n".join(lines) + "\n")
    history = load_history(path)
    assert history.rows_read == 150_000
    assert history.counts[0] == 180
    assert len(history.handle_times) == 150_000


def test_parse_time_accepts_common_shapes():
    want = dt.datetime(2026, 3, 1, 14, 5, 9)
    for text in (
        "2026-03-01T14:05:09",
        "2026-03-01 14:05:09",
        " 2026-03-01T14:05:09.000 ",
        "2026-03-01T14:05:09Z",
        "2026-03-01T14:05:09+05:30",
    ):
        assert parse_time(text) == want
    assert parse_time("2026-03-01") == dt.datetime(2026, 3, 1)
    for text in ("", "   ", "yesterday", "03/01/2026", "2026-02-30 10:00"):
        assert parse_time(text) is None


def test_arrival_times_for_replay(fixtures, tmp_path):
    path = os.path.join(fixtures, "nyc311_nypd_sample.csv")
    start = dt.datetime(2026, 8, 3)
    times = load_arrival_times(path, start, start + dt.timedelta(hours=2))
    history = load_history(path)
    assert len(times) == history.counts[0] + history.counts[1]
    assert times == sorted(times) and times[0] == 1.0 and times[-1] < 7200
    with pytest.raises(StaffplanError):
        load_arrival_times(path, start, start)
    with pytest.raises(StaffplanError):
        load_arrival_times(write(tmp_path / "e.csv", ""), start, start + dt.timedelta(1))
