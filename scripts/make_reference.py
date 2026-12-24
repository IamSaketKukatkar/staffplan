"""Compute Erlang reference values with exact arithmetic and save them as test fixtures.

This is deliberately a different method from the package:

* Erlang B and C here use the textbook sums ``load**k / k!`` with Python
  ``fractions.Fraction`` (exact rational numbers, no rounding at all), then
  print 30 significant digits with ``decimal``.
* Erlang A here builds the birth-death chain state by state with Fractions
  and sums it until the remaining terms are below 1e-45.

The package uses the inverse recursion and log-space sums in floating point.
If two different methods agree to 12 digits, both are very likely right.

Run:  python scripts/make_reference.py tests/fixtures/erlang_reference.json
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 60


def text(value: Fraction) -> str:
    return format(Decimal(value.numerator) / Decimal(value.denominator), ".30e")


def erlang_b_c(servers: int, load: Fraction) -> tuple[Fraction, Fraction | None]:
    term = Fraction(1)
    total = Fraction(1)
    for k in range(1, servers + 1):
        term = term * load / k
        total += term
    blocking = term / total
    if load >= servers:
        return blocking, None
    last = term * servers / (servers - load)
    waiting = last / (total - term + last)
    return blocking, waiting


def erlang_a(servers: int, lam: Fraction, mu: Fraction, theta: Fraction) -> dict:
    """Exact steady state of M/M/c+M. Returns P(wait), mean queue length, P(abandon)."""
    weight = Fraction(1)
    total = Fraction(1)
    busy = Fraction(0)
    queue = Fraction(0)
    n = 0
    tiny = Fraction(1, 10**45)
    while True:
        n += 1
        death = min(n, servers) * mu + max(0, n - servers) * theta
        weight = weight * lam / death
        total += weight
        if n >= servers:
            busy += weight
            queue += (n - servers) * weight
        if n > servers and weight < tiny * total and lam < death:
            break
        # Keep the fractions from growing without bound: 80 digits is far more
        # than the 30 that are printed.
        if n % 50 == 0:
            weight = weight.limit_denominator(10**80)
            total = total.limit_denominator(10**80)
            busy = busy.limit_denominator(10**80)
            queue = queue.limit_denominator(10**80)
    mean_queue = queue / total
    return {
        "p_wait": text(busy / total),
        "queue_length": text(mean_queue),
        "abandon_rate": text(theta * mean_queue / lam),
    }


def main(path: str) -> None:
    cases = []
    for servers in (1, 2, 3, 5, 10, 20, 50, 100, 170, 171, 200, 500, 1000, 2000):
        for num, den in ((1, 2), (4, 5), (19, 20), (99, 100), (6, 5)):
            load = Fraction(servers * num, den)
            blocking, waiting = erlang_b_c(servers, load)
            cases.append(
                {
                    "servers": servers,
                    "load": [load.numerator, load.denominator],
                    "erlang_b": text(blocking),
                    "erlang_c": None if waiting is None else text(waiting),
                }
            )
    a_cases = []
    # (servers, arrivals per minute, handling minutes, patience minutes)
    for servers, lam, aht, patience in (
        (50, Fraction(48), Fraction(1), Fraction(2)),  # Garnett et al. (2002), Table 2
        (5, Fraction(4), Fraction(1), Fraction(1)),
        (10, Fraction(12), Fraction(1), Fraction(1, 2)),  # overloaded
        (100, Fraction(98), Fraction(1), Fraction(5)),
        (200, Fraction(220), Fraction(1), Fraction(3)),  # overloaded, large
        (1, Fraction(1, 2), Fraction(1), Fraction(10)),
    ):
        exact = erlang_a(servers, lam, 1 / aht, 1 / patience)
        a_cases.append(
            {
                "servers": servers,
                "arrival_rate": [lam.numerator, lam.denominator],
                "aht": [aht.numerator, aht.denominator],
                "patience": [patience.numerator, patience.denominator],
                **exact,
            }
        )
    data = {
        "note": (
            "Exact values computed with fractions.Fraction by scripts/make_reference.py; "
            "30 significant digits. Times in minutes for the Erlang A cases."
        ),
        "erlang_bc": cases,
        "erlang_a": a_cases,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
        handle.write("\n")
    print(f"wrote {len(cases)} Erlang B/C cases and {len(a_cases)} Erlang A cases to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/erlang_reference.json")
