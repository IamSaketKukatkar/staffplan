"""Compare the package with published Erlang B and Erlang C traffic tables.

A table lists, for N servers and a probability B (of being blocked for
Erlang B, of having to wait for Erlang C), the largest offered load in
erlangs that keeps the probability at or below B. It prints four significant
digits. This script recomputes every cell and counts how many
agree exactly, and how many differ by one unit in the last printed digit
(which happens when a table rounds a value that sits on a rounding boundary).

Input: a text file with one row per line: ``N v1 v2 ... v12``, with a header
line ``N/B 0.01 0.05 ...`` giving B in percent.

Run:  python scripts/check_erlang_table.py b tests/fixtures/erlang_b_table.txt
      python scripts/check_erlang_table.py c tests/fixtures/erlang_c_table.txt
"""

from __future__ import annotations

import sys
from decimal import ROUND_HALF_EVEN, Decimal

from staffplan.erlang import erlang_b_load, erlang_c_load


def read_table(path: str) -> tuple[list[float], list[tuple[int, list[str]]]]:
    blocking: list[float] = []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts or line.startswith("#"):
                continue
            if parts[0] == "N/B":
                blocking = [float(p) / 100.0 for p in parts[1:]]
            elif parts[0].isdigit() and len(parts) == len(blocking) + 1:
                rows.append((int(parts[0]), parts[1:]))
    return blocking, rows


def last_digit_units(printed: str, value: float) -> float:
    """Distance between ``value`` and the printed number, in units of its last digit."""
    digits = len(printed.split(".")[1]) if "." in printed else 0
    unit = Decimal(1).scaleb(-digits)
    return float(abs(Decimal(repr(value)) - Decimal(printed)) / unit)


def same_when_rounded(printed: str, value: float) -> bool:
    digits = len(printed.split(".")[1]) if "." in printed else 0
    rounded = Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_EVEN)
    return rounded == Decimal(printed)


def compare(path: str, kind: str = "b") -> dict:
    inverse = erlang_b_load if kind == "b" else erlang_c_load
    blocking, rows = read_table(path)
    cells = exact = within_one = unreadable = 0
    worst = 0.0
    worst_cell = None
    for n, values in rows:
        for b, printed in zip(blocking, values, strict=True):
            try:
                float(printed)
            except ValueError:
                unreadable += 1  # a cell the source file itself garbles
                continue
            load = inverse(n, b)
            cells += 1
            if same_when_rounded(printed, load):
                exact += 1
            distance = last_digit_units(printed, load)
            if distance <= 1.0:
                within_one += 1
            if distance > worst:
                worst, worst_cell = distance, (n, b, printed, load)
    return {
        "rows": len(rows),
        "cells": cells,
        "unreadable": unreadable,
        "exact": exact,
        "within_one_last_digit": within_one,
        "worst_units": worst,
        "worst_cell": worst_cell,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("b", "c"):
        sys.exit("usage: check_erlang_table.py b|c TABLE.txt")
    result = compare(sys.argv[2], sys.argv[1])
    print(
        f"{result['rows']} rows, {result['cells']} readable cells "
        f"({result['unreadable']} unreadable): {result['exact']} equal to the printed value "
        f"after rounding, {result['within_one_last_digit']} within one unit of the last "
        f"printed digit. Largest difference: {result['worst_units']:.2f} units at "
        f"{result['worst_cell']}."
    )
