"""Erlang B, Erlang C and Erlang A, written so they stay accurate at any size.

Words used here:

* ``load`` (offered load, in erlangs) = arrivals per second x average handling
  time in seconds. A load of 12 means "12 people's worth of work if nobody
  ever waited and nobody was ever idle".
* ``servers`` = the number of people actually working the queue.

The textbook formulas contain ``load ** servers / servers!``. Both parts
overflow a floating point number once the team passes about 170 people, so
nothing here uses them. Erlang B uses the inverse recursion
``1/B(n) = 1 + (n/load) * 1/B(n-1)``, and Erlang C and Erlang A are built on
top of Erlang B.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from staffplan.errors import StaffplanError

MAX_SERVERS = 1_000_000
_MAX_QUEUE_TERMS = 2_000_000


def _check(servers: int, load: float) -> None:
    if isinstance(servers, bool) or not isinstance(servers, int):
        raise StaffplanError("the number of people must be a whole number")
    if servers < 0 or servers > MAX_SERVERS:
        raise StaffplanError(f"the number of people must be between 0 and {MAX_SERVERS}")
    if not math.isfinite(load) or load < 0:
        raise StaffplanError("the offered load must be zero or a positive number")


def erlang_b(servers: int, load: float) -> float:
    """Probability that an arrival finds every server busy when there is no queue."""
    _check(servers, load)
    if load == 0:
        return 1.0 if servers == 0 else 0.0
    inverse = 1.0
    for n in range(1, servers + 1):
        inverse = 1.0 + inverse * n / load
    return 1.0 / inverse


def erlang_c(servers: int, load: float) -> float:
    """Probability that an arrival has to wait (M/M/c, nobody gives up)."""
    _check(servers, load)
    if load == 0:
        return 0.0
    if load >= servers:
        return 1.0
    blocking = erlang_b(servers, load)
    rho = load / servers
    return blocking / (1.0 - rho * (1.0 - blocking))


def erlang_b_load(servers: int, blocking: float) -> float:
    """The offered load at which Erlang B equals ``blocking`` (the way tables are printed)."""
    if servers < 1:
        raise StaffplanError("the number of people must be at least 1")
    if not 0 < blocking < 1:
        raise StaffplanError("blocking must be between 0 and 1")
    low, high = 0.0, float(servers)
    while erlang_b(servers, high) < blocking:
        high *= 2.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if erlang_b(servers, mid) < blocking:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def erlang_c_load(servers: int, waiting: float) -> float:
    """The offered load at which Erlang C (the chance of waiting) equals ``waiting``."""
    if servers < 1:
        raise StaffplanError("the number of people must be at least 1")
    if not 0 < waiting < 1:
        raise StaffplanError("the chance of waiting must be between 0 and 1")
    low, high = 0.0, float(servers)
    for _ in range(200):
        mid = (low + high) / 2.0
        if erlang_c(servers, mid) < waiting:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


@dataclass(frozen=True)
class QueueMetrics:
    """What a team of ``servers`` people delivers for one steady hour."""

    model: str
    servers: int
    load: float
    stable: bool
    p_wait: float
    service_level: float
    asa: float  # average wait of those who were answered
    mean_wait: float  # average time in queue of everyone, including those who gave up
    occupancy: float
    queue_length: float
    abandon_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


def mmc(servers: int, arrival_rate: float, aht: float, target_time: float) -> QueueMetrics:
    """Erlang C metrics. Rates are per second, times are in seconds."""
    _check_inputs(arrival_rate, aht, target_time)
    load = arrival_rate * aht
    _check(servers, load)
    if load == 0:
        return QueueMetrics("erlang-c", servers, 0.0, True, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if load >= servers:
        return QueueMetrics(
            "erlang-c", servers, load, False, 1.0, 0.0, math.inf, math.inf, 1.0, math.inf, 0.0
        )
    p_wait = erlang_c(servers, load)
    spare = (servers - load) / aht
    return QueueMetrics(
        model="erlang-c",
        servers=servers,
        load=load,
        stable=True,
        p_wait=p_wait,
        service_level=1.0 - p_wait * math.exp(-spare * target_time),
        asa=p_wait / spare,
        mean_wait=p_wait / spare,
        occupancy=load / servers,
        queue_length=p_wait * load / (servers - load),
        abandon_rate=0.0,
    )


def mmc_wait_percentile(servers: int, arrival_rate: float, aht: float, q: float) -> float:
    """The wait that a fraction ``q`` of arrivals stay under (Erlang C)."""
    if not 0 < q < 1:
        raise StaffplanError("the percentile must be between 0 and 1")
    load = arrival_rate * aht
    if load >= servers:
        return math.inf
    p_wait = erlang_c(servers, load)
    if p_wait <= 1.0 - q:
        return 0.0
    return math.log(p_wait / (1.0 - q)) * aht / (servers - load)


def _check_inputs(arrival_rate: float, aht: float, target_time: float) -> None:
    if not math.isfinite(arrival_rate) or arrival_rate < 0:
        raise StaffplanError("the arrival rate must be zero or a positive number")
    if not math.isfinite(aht) or aht <= 0:
        raise StaffplanError("the average handling time must be greater than zero")
    if not math.isfinite(target_time) or target_time < 0:
        raise StaffplanError("the target answer time must be zero or a positive number")


# --- Erlang A ---------------------------------------------------------------


def beta_inc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b), by continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _beta_cf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _beta_cf(b, a, 1.0 - x) / b


def _beta_cf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 100_000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _queue_weights(servers: int, arrival_rate: float, aht: float, patience: float):
    """Relative weights of 'all busy and j waiting', j = 0, 1, 2, ...

    Returns (weights, scale_log). weights[j] * exp(scale_log) is the chance of
    j waiting divided by the chance of exactly ``servers`` busy and none
    waiting. Working in logs keeps an overloaded queue from overflowing.
    """
    service_rate = servers / aht
    theta = 1.0 / patience
    logs = [0.0]
    log_term = 0.0
    peak = 0.0
    j = 0
    while True:
        j += 1
        log_term += math.log(arrival_rate / (service_rate + j * theta))
        logs.append(log_term)
        if log_term > peak:
            peak = log_term
        elif log_term < peak - 46.0:
            break
        if j >= _MAX_QUEUE_TERMS:
            raise StaffplanError(
                "the queue would grow past two million waiting; patience is too long "
                "for this overload, use more people or a shorter patience"
            )
    return [math.exp(v - peak) for v in logs], peak


def erlang_a(
    servers: int, arrival_rate: float, aht: float, patience: float, target_time: float
) -> QueueMetrics:
    """Erlang A (M/M/c+M): like Erlang C, but waiting customers give up.

    ``patience`` is the average time a customer is willing to wait, in seconds.
    Service level here means "answered within the target time, as a share of
    everyone who arrived", so a customer who gives up never counts as a success.
    """
    _check_inputs(arrival_rate, aht, target_time)
    if not math.isfinite(patience) or patience <= 0:
        raise StaffplanError("patience must be greater than zero")
    load = arrival_rate * aht
    _check(servers, load)
    if load == 0:
        return QueueMetrics("erlang-a", servers, 0.0, True, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if servers == 0:
        return QueueMetrics(
            "erlang-a", 0, load, True, 1.0, 0.0, 0.0, patience, 0.0, arrival_rate * patience, 1.0
        )
    weights, peak = _queue_weights(servers, arrival_rate, aht, patience)
    # States with a free server, relative to "exactly all busy": 1/B - 1.
    inverse_b = 1.0
    for n in range(1, servers + 1):
        inverse_b = 1.0 + inverse_b * n / load
    below = (inverse_b - 1.0) * math.exp(-peak) if math.isfinite(inverse_b) else math.inf
    busy = math.fsum(weights)
    total = below + busy
    if not math.isfinite(total):
        return QueueMetrics(
            "erlang-a", servers, load, True, 0.0, 1.0, 0.0, 0.0, load / servers, 0.0, 0.0
        )
    p_wait = busy / total
    queue_length = math.fsum(j * w for j, w in enumerate(weights)) / total
    abandon = min(1.0, queue_length / (patience * arrival_rate))
    x = (servers / aht) * patience
    u = -math.expm1(-target_time / patience)
    # Someone who finds j waiting is answered with chance x / (x + j + 1), and
    # then has waited patience * (1/(x+1) + ... + 1/(x+j+1)) on average.
    in_time, wait_parts = [], []
    harmonic = 0.0
    for j, w in enumerate(weights):
        harmonic += 1.0 / (x + j + 1.0)
        if w < 1e-18:
            continue
        served = w * x / (x + j + 1.0)
        wait_parts.append(served * harmonic)
        if u > 0.0:
            in_time.append(served * beta_inc(j + 1.0, x + 1.0, u))
    answered_in_time = math.fsum(in_time) / total
    answered = 1.0 - abandon
    asa = patience * math.fsum(wait_parts) / total / answered if answered > 0 else 0.0
    return QueueMetrics(
        model="erlang-a",
        servers=servers,
        load=load,
        stable=True,
        p_wait=p_wait,
        service_level=min(1.0, (1.0 - p_wait) + answered_in_time),
        asa=asa,
        mean_wait=queue_length / arrival_rate,
        occupancy=min(1.0, load * (1.0 - abandon) / servers),
        queue_length=queue_length,
        abandon_rate=abandon,
    )


def erlang_a_wait_percentile(
    servers: int, arrival_rate: float, aht: float, patience: float, q: float
) -> float:
    """The time in queue (until answered or given up) that a share ``q`` stay under."""
    if not 0 < q < 1:
        raise StaffplanError("the percentile must be between 0 and 1")
    weights, peak = _queue_weights(servers, arrival_rate, aht, patience)
    load = arrival_rate * aht
    below = (1.0 / erlang_b(servers, load) - 1.0) * math.exp(-peak)
    total = below + math.fsum(weights)
    x = (servers / aht) * patience

    def tail(t: float) -> float:
        u = -math.expm1(-t / patience)
        still = math.fsum(
            w * (1.0 - beta_inc(j + 1.0, x, u)) for j, w in enumerate(weights) if w >= 1e-18
        )
        return math.exp(-t / patience) * still / total

    if tail(0.0) <= 1.0 - q:
        return 0.0
    low, high = 0.0, patience
    while tail(high) > 1.0 - q:
        high *= 2.0
    for _ in range(60):
        mid = (low + high) / 2.0
        if tail(mid) > 1.0 - q:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


# --- Staffing ---------------------------------------------------------------


def metrics(
    servers: int,
    arrival_rate: float,
    aht: float,
    target_time: float,
    patience: float | None = None,
) -> QueueMetrics:
    """Erlang A when a patience is given, otherwise Erlang C."""
    if patience is None:
        return mmc(servers, arrival_rate, aht, target_time)
    return erlang_a(servers, arrival_rate, aht, patience, target_time)


@dataclass(frozen=True)
class Staffing:
    """The answer to "how many people for this hour"."""

    agents: int  # people who must be working the queue
    rostered: int  # people to put on the rota, after shrinkage
    metrics: QueueMetrics
    binding: str  # which rule set the number: "service level" or "occupancy cap"

    def to_dict(self) -> dict:
        return {
            "agents": self.agents,
            "rostered": self.rostered,
            "binding": self.binding,
            "metrics": self.metrics.to_dict(),
        }


def rostered_for(agents: int, shrinkage: float) -> int:
    """People to roster so that ``agents`` are really available after shrinkage."""
    if not 0 <= shrinkage < 1:
        raise StaffplanError("shrinkage must be at least 0 and less than 1")
    return math.ceil(agents / (1.0 - shrinkage) - 1e-9)


def required_agents(
    arrival_rate: float,
    aht: float,
    target_sl: float,
    target_time: float,
    *,
    max_occupancy: float = 1.0,
    shrinkage: float = 0.0,
    patience: float | None = None,
) -> Staffing:
    """Smallest team that meets the service level without exceeding the occupancy cap."""
    _check_inputs(arrival_rate, aht, target_time)
    if not 0 < target_sl < 1:
        raise StaffplanError("the service level target must be between 0 and 1 (0.8 means 80%)")
    if not 0 < max_occupancy <= 1:
        raise StaffplanError("the occupancy cap must be greater than 0 and at most 1")
    load = arrival_rate * aht
    if load == 0:
        zero = metrics(0, 0.0, aht, target_time, patience)
        return Staffing(0, 0, zero, "service level")
    if load > MAX_SERVERS / 2:
        raise StaffplanError("the offered load is too large to plan (over 500,000 erlangs)")

    def good(n: int) -> bool:
        m = metrics(n, arrival_rate, aht, target_time, patience)
        return m.stable and m.service_level >= target_sl

    low = 0 if patience is not None else max(0, math.floor(load))
    high = max(1, low * 2, math.ceil(load) + 1)
    while not good(high):
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        if good(mid):
            high = mid
        else:
            low = mid
    by_service = high
    by_occupancy = by_service
    if max_occupancy < 1.0:
        while (
            metrics(by_occupancy, arrival_rate, aht, target_time, patience).occupancy
            > max_occupancy + 1e-12
        ):
            by_occupancy += 1
    agents = by_occupancy
    binding = "occupancy cap" if by_occupancy > by_service else "service level"
    return Staffing(
        agents=agents,
        rostered=rostered_for(agents, shrinkage),
        metrics=metrics(agents, arrival_rate, aht, target_time, patience),
        binding=binding,
    )


def sensitivity(
    arrival_rate: float,
    aht: float,
    target_time: float,
    centre: int,
    *,
    span: int = 3,
    patience: float | None = None,
) -> list[QueueMetrics]:
    """Metrics for ``centre - span`` to ``centre + span`` people: the what-if table."""
    if span < 0 or span > 1000:
        raise StaffplanError("the span of the sensitivity table must be between 0 and 1000")
    return [
        metrics(n, arrival_rate, aht, target_time, patience)
        for n in range(max(0, centre - span), centre + span + 1)
    ]
