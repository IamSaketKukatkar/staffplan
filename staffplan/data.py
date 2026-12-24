"""Read history from CSV: when work arrived and, optionally, how long it took.

The reader is deliberately forgiving about the file (UTF-8 with or without a
byte-order mark, Windows line endings, extra columns, a few bad rows) and
strict about telling you what it skipped.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import os
from dataclasses import dataclass, field

from staffplan.errors import StaffplanError

MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024
MAX_BAD_ROW_SHARE = 0.5
_TIME_COLUMNS = ("created_date", "timestamp", "arrived_at", "created_at", "start_time", "time")
_HANDLE_COLUMNS = ("handle_seconds", "handle_time", "aht_seconds", "duration_seconds")
_COUNT_COLUMNS = ("count", "arrivals", "volume")
MAX_COUNT_PER_ROW = 10_000_000


def open_text(path: str):
    """Open a text file for reading with clear errors for the usual failures."""
    if os.path.isdir(path):
        raise StaffplanError(f"{path} is a folder, not a file")
    try:
        size = os.path.getsize(path)
        if size > MAX_FILE_BYTES:
            raise StaffplanError(f"{path} is larger than the 2 GB limit")
        return open(path, encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        raise StaffplanError(f"file not found: {path}") from None
    except PermissionError:
        raise StaffplanError(f"permission denied reading {path}") from None
    except OSError as exc:
        raise StaffplanError(f"cannot read {path}: {exc.strerror or exc}") from None


def parse_time(text: str) -> dt.datetime | None:
    """Parse an ISO-like timestamp. Returns None when the text is not a time.

    Time zone offsets are dropped: planning is done in the clock time the
    data was recorded in.
    """
    text = text.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1]
    try:
        parsed = dt.datetime.fromisoformat(text.replace(" ", "T", 1) if "T" not in text else text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


@dataclass
class History:
    """Arrivals counted per interval, plus any handling times found."""

    start: dt.datetime
    interval_minutes: int
    counts: list[int]
    handle_times: list[float] = field(default_factory=list, repr=False)
    rows_read: int = 0
    rows_skipped: int = 0
    time_column: str = ""

    def time_of(self, index: int) -> dt.datetime:
        return self.start + dt.timedelta(minutes=self.interval_minutes * index)

    @property
    def per_day(self) -> int:
        return 24 * 60 // self.interval_minutes

    @property
    def per_week(self) -> int:
        return 7 * self.per_day


def _pick(header: list[str], wanted: str | None, candidates: tuple[str, ...]) -> int | None:
    lowered = [h.strip().lower() for h in header]
    if wanted is not None:
        if wanted.strip().lower() not in lowered:
            found = ", ".join(header)
            raise StaffplanError(f"column '{wanted}' is not in the file (found: {found})")
        return lowered.index(wanted.strip().lower())
    for name in candidates:
        if name in lowered:
            return lowered.index(name)
    return None


def load_history(
    path: str,
    *,
    time_column: str | None = None,
    handle_column: str | None = None,
    interval_minutes: int = 60,
    whole_weeks: bool = False,
) -> History:
    """Count arrivals per interval from a CSV with one row per task.

    A file that is already counted works too: if it has a ``count`` (or
    ``arrivals`` or ``volume``) column, each row adds that many arrivals at
    its time instead of one.

    The first interval starts at midnight of the first day in the file, so
    "interval 0" is always 00:00. Intervals with no rows count as zero.
    With ``whole_weeks`` the series starts on the first Monday and ends on a
    Sunday, which is what a weekly pattern needs.
    """
    if interval_minutes not in (15, 30, 60):
        raise StaffplanError("the interval must be 15, 30 or 60 minutes")
    times: list[dt.datetime] = []
    weights: list[int] = []
    handles: list[float] = []
    skipped = 0
    with open_text(path) as handle:
        try:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise StaffplanError(f"{path} is empty")
            t_col = _pick(header, time_column, _TIME_COLUMNS)
            if t_col is None:
                raise StaffplanError(
                    f"no time column found in {path}; name one with --time-column "
                    f"(columns are: {', '.join(header)})"
                )
            h_col = _pick(header, handle_column, _HANDLE_COLUMNS)
            c_col = _pick(header, None, _COUNT_COLUMNS)
            for row in reader:
                if not row:
                    continue
                when = parse_time(row[t_col]) if t_col < len(row) else None
                weight = 1
                if when is not None and c_col is not None:
                    try:
                        weight = int(float(row[c_col])) if c_col < len(row) else -1
                    except (ValueError, OverflowError):
                        weight = -1
                if when is None or not 0 <= weight <= MAX_COUNT_PER_ROW:
                    skipped += 1
                    continue
                times.append(when)
                weights.append(weight)
                if h_col is not None and h_col < len(row):
                    try:
                        seconds = float(row[h_col])
                    except ValueError:
                        continue
                    if math.isfinite(seconds) and seconds > 0:
                        handles.append(seconds)
        except UnicodeDecodeError:
            raise StaffplanError(f"{path} is not UTF-8 text") from None
        except csv.Error as exc:
            raise StaffplanError(f"{path} is not a valid CSV file: {exc}") from None
    if not times:
        raise StaffplanError(f"{path} has no rows with a readable time")
    if skipped > MAX_BAD_ROW_SHARE * (skipped + len(times)):
        raise StaffplanError(
            f"more than half of the rows in {path} have no readable time; check --time-column"
        )
    first, last = min(times), max(times)
    start = dt.datetime.combine(first.date(), dt.time())
    end = dt.datetime.combine(last.date(), dt.time()) + dt.timedelta(days=1)
    if whole_weeks:
        start += dt.timedelta(days=(7 - start.weekday()) % 7)
        days = max(0, (end - start).days)
        end = start + dt.timedelta(days=days - days % 7)
        if end <= start:
            raise StaffplanError("the history does not contain one whole Monday-to-Sunday week")
    step = interval_minutes * 60
    n = int((end - start).total_seconds()) // step
    if n > 5_000_000:
        raise StaffplanError("the history spans too many intervals; check the time column")
    counts = [0] * n
    for when, weight in zip(times, weights, strict=True):
        index = int((when - start).total_seconds() // step)
        if 0 <= index < n:
            counts[index] += weight
    return History(
        start=start,
        interval_minutes=interval_minutes,
        counts=counts,
        handle_times=handles,
        rows_read=sum(weights),
        rows_skipped=skipped,
        time_column=header[t_col],
    )


@dataclass(frozen=True)
class LognormalFit:
    """A lognormal fitted to handling times by maximum likelihood."""

    n: int
    mu: float  # mean of log(seconds)
    sigma: float  # standard deviation of log(seconds)
    sample_mean: float
    sample_cv: float
    ks_distance: float  # largest gap between the data and the fitted curve, 0 to 1

    @property
    def mean(self) -> float:
        return math.exp(self.mu + self.sigma**2 / 2.0)

    @property
    def cv(self) -> float:
        return math.sqrt(math.expm1(self.sigma**2))

    @property
    def median(self) -> float:
        return math.exp(self.mu)

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "mu": self.mu,
            "sigma": self.sigma,
            "fitted_mean": self.mean,
            "fitted_cv": self.cv,
            "fitted_median": self.median,
            "sample_mean": self.sample_mean,
            "sample_cv": self.sample_cv,
            "ks_distance": self.ks_distance,
        }


def fit_lognormal(values: list[float]) -> LognormalFit:
    """Fit a lognormal to positive durations and report how well it fits."""
    clean = [v for v in values if math.isfinite(v) and v > 0]
    if len(clean) < 2:
        raise StaffplanError("need at least two positive handling times to fit a distribution")
    logs = [math.log(v) for v in clean]
    n = len(logs)
    mu = math.fsum(logs) / n
    sigma = math.sqrt(math.fsum((x - mu) ** 2 for x in logs) / n)
    mean = math.fsum(clean) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in clean) / n)
    ks = 0.0
    if sigma > 0:
        logs.sort()
        root2 = math.sqrt(2.0)
        for i, x in enumerate(logs):
            cdf = 0.5 * (1.0 + math.erf((x - mu) / (sigma * root2)))
            ks = max(ks, abs(cdf - i / n), abs(cdf - (i + 1) / n))
    return LognormalFit(n, mu, sigma, mean, sd / mean, ks)


def load_arrival_times(
    path: str,
    start: dt.datetime,
    end: dt.datetime,
    *,
    time_column: str | None = None,
) -> list[float]:
    """Exact arrival times between ``start`` and ``end``, as seconds after ``start``.

    Used to replay real arrivals through the simulator instead of generating
    random ones from hourly averages.
    """
    if end <= start:
        raise StaffplanError("the end of the replay period must be after its start")
    out: list[float] = []
    with open_text(path) as handle:
        try:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise StaffplanError(f"{path} is empty")
            t_col = _pick(header, time_column, _TIME_COLUMNS)
            if t_col is None:
                raise StaffplanError(f"no time column found in {path}")
            for row in reader:
                when = parse_time(row[t_col]) if t_col < len(row) else None
                if when is not None and start <= when < end:
                    out.append((when - start).total_seconds())
        except UnicodeDecodeError:
            raise StaffplanError(f"{path} is not UTF-8 text") from None
        except csv.Error as exc:
            raise StaffplanError(f"{path} is not a valid CSV file: {exc}") from None
    out.sort()
    return out
