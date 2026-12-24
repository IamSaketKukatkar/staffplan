"""Plain output helpers: tables for the terminal and Markdown, CSV, JSON, files."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import tempfile

from staffplan.errors import StaffplanError

_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def pct(value: float, digits: int = 0) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def secs(value: float) -> str:
    """A duration a person can read: '8 s', '2 min 05 s', '3 h 10 min'."""
    if value is None or math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "never (the queue keeps growing)"
    if value < 0.95:
        return "under 1 s"
    if value < 60:
        return f"{value:.0f} s"
    if value < 3600:
        minutes, rest = divmod(round(value), 60)
        return f"{minutes} min {rest:02d} s"
    hours, rest = divmod(round(value / 60), 60)
    return f"{hours} h {rest:02d} min"


def clock(interval: int, interval_minutes: int = 60) -> str:
    minutes = interval * interval_minutes
    return f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"


def table(headers: list[str], rows: list[list], *, markdown: bool = False) -> str:
    cells = [[str(c) for c in row] for row in rows]
    if markdown:
        lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |"]
        lines.append("|" + "|".join("---" for _ in headers) + "|")
        lines += ["| " + " | ".join(md_escape(c) for c in row) + " |" for row in cells]
        return "\n".join(lines)
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip()]
    lines.append("  ".join("-" * w for w in widths))
    for row in cells:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    return "\n".join(lines)


def md_escape(text: str) -> str:
    """Keep user text from breaking a Markdown table or injecting markup."""
    out = str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    return out.replace("<", "&lt;").replace(">", "&gt;").replace("`", "'")


def csv_cell(value):
    """Guard against spreadsheet formula injection.

    A text cell starting with = + - @ (or a tab or carriage return) is run as
    a formula by Excel and Google Sheets. Such cells get a leading apostrophe
    so they are shown as text. Real numbers are passed through untouched.
    """
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return ""
    if isinstance(value, int | float):
        return value
    text = str(value)
    if text.startswith(_FORMULA_STARTS):
        return "'" + text
    return text


def to_csv(headers: list[str], rows: list[list]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([csv_cell(h) for h in headers])
    for row in rows:
        writer.writerow([csv_cell(c) for c in row])
    return buffer.getvalue()


def _clean(value):
    """JSON has no Infinity or NaN; write them as null so any parser can read the file."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def to_json(data) -> str:
    return json.dumps(_clean(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_text(path: str, text: str) -> None:
    """Write a file in one step (temp file, then rename). ``-`` means standard output."""
    if path == "-":
        sys.stdout.write(text)
        return
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.isdir(path):
        raise StaffplanError(f"cannot write {path}: it is a folder")
    if not os.path.isdir(folder):
        raise StaffplanError(f"cannot write {path}: the folder {folder} does not exist")
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".staffplan-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp, path)
        tmp = None
    except OSError as exc:
        raise StaffplanError(f"cannot write {path}: {exc.strerror or exc}") from None
    finally:
        if tmp is not None and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
