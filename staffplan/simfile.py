"""Read a simulation file (TOML) describing several kinds of work and groups of people."""

from __future__ import annotations

import math
import os
import tomllib

from staffplan.errors import StaffplanError
from staffplan.sim import AgentGroup, Dist, SimConfig, TaskClass

_TOP = {
    "interval_minutes",
    "intervals",
    "replications",
    "seed",
    "warmup_intervals",
    "class",
    "group",
    "name",
}
_CLASS = {
    "name",
    "aht_seconds",
    "distribution",
    "aht_cv",
    "priority",
    "patience_seconds",
    "target_seconds",
    "deadline_seconds",
    "arrivals",
    "backlog",
    "routes",
}
_GROUP = {"name", "skills", "staff"}


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _per_interval(value, n: int, what: str, whole: bool) -> list:
    """A single number means "the same in every interval"; a list must have one per interval."""
    items = [value] * n if not isinstance(value, list) else value
    if len(items) != n:
        raise StaffplanError(f"simulation file: {what} has {len(items)} values, expected {n}")
    for v in items:
        if not _is_number(v) or v < 0 or (whole and not isinstance(v, int)):
            kind = "whole numbers" if whole else "numbers"
            raise StaffplanError(f"simulation file: {what} must be {kind}, zero or more")
    return list(items)


def parse_simfile(text: str) -> tuple[SimConfig, int]:
    """Returns the configuration and the number of replications asked for."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise StaffplanError(f"simulation file is not valid TOML: {exc}") from None
    for key in raw:
        if key not in _TOP:
            raise StaffplanError(f"simulation file: unknown key '{key}'")
    minutes = raw.get("interval_minutes", 60)
    if not _is_number(minutes) or minutes <= 0 or minutes > 1440:
        raise StaffplanError("simulation file: interval_minutes must be between 1 and 1440")
    n = raw.get("intervals", 24)
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 100_000:
        raise StaffplanError("simulation file: intervals must be a whole number from 1 to 100000")
    reps = raw.get("replications", 10)
    if isinstance(reps, bool) or not isinstance(reps, int) or not 1 <= reps <= 10_000:
        raise StaffplanError("simulation file: replications must be from 1 to 10000")
    seed = raw.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise StaffplanError("simulation file: seed must be a whole number, zero or more")
    warm = raw.get("warmup_intervals", 0)
    if isinstance(warm, bool) or not isinstance(warm, int) or not 0 <= warm < n:
        raise StaffplanError("simulation file: warmup_intervals must be from 0 to intervals - 1")
    classes_raw = raw.get("class", [])
    groups_raw = raw.get("group", [])
    if not isinstance(classes_raw, list) or not classes_raw:
        raise StaffplanError("simulation file: add at least one [[class]] (a kind of work)")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise StaffplanError("simulation file: add at least one [[group]] (a group of people)")
    classes, rates, backlog = [], {}, {}
    for item in classes_raw:
        for key in item:
            if key not in _CLASS:
                raise StaffplanError(f"simulation file: unknown key '{key}' in [[class]]")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise StaffplanError("simulation file: every [[class]] needs a name")
        aht = item.get("aht_seconds")
        if not _is_number(aht) or aht <= 0:
            raise StaffplanError(f"simulation file: class '{name}' needs aht_seconds above zero")
        optional = {}
        for key in ("patience_seconds", "deadline_seconds"):
            value = item.get(key)
            if value is not None and (not _is_number(value) or value <= 0):
                raise StaffplanError(f"simulation file: {key} for '{name}' must be above zero")
            optional[key] = None if value is None else float(value)
        target = item.get("target_seconds", 20)
        if not _is_number(target) or target < 0:
            raise StaffplanError(f"simulation file: target_seconds for '{name}' cannot be negative")
        priority = item.get("priority", 0)
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise StaffplanError(f"simulation file: priority for '{name}' must be a whole number")
        cv = item.get("aht_cv", 1.0)
        if not _is_number(cv):
            raise StaffplanError(f"simulation file: aht_cv for '{name}' must be a number")
        routes = []
        for route in item.get("routes", []):
            if not isinstance(route, dict) or set(route) != {"to", "share"}:
                raise StaffplanError(
                    f"simulation file: routes for '{name}' must look like "
                    '{ to = "review", share = 0.2 }'
                )
            if not isinstance(route["to"], str) or not _is_number(route["share"]):
                raise StaffplanError(f"simulation file: bad route for '{name}'")
            routes.append((route["to"], float(route["share"])))
        classes.append(
            TaskClass(
                name=name,
                service=Dist(str(item.get("distribution", "exp")), float(aht), float(cv)),
                priority=priority,
                patience=optional["patience_seconds"],
                target_time=float(target),
                deadline=optional["deadline_seconds"],
                routes=tuple(routes),
            )
        )
        if "arrivals" in item:
            values = _per_interval(item["arrivals"], n, f"arrivals for '{name}'", False)
            rates[name] = [float(v) for v in values]
        pile = item.get("backlog", 0)
        if isinstance(pile, bool) or not isinstance(pile, int) or pile < 0:
            raise StaffplanError(f"simulation file: backlog for '{name}' must be 0 or more")
        if pile:
            backlog[name] = pile
    groups = []
    for item in groups_raw:
        for key in item:
            if key not in _GROUP:
                raise StaffplanError(f"simulation file: unknown key '{key}' in [[group]]")
        name = item.get("name")
        skills = item.get("skills")
        if not isinstance(name, str) or not name:
            raise StaffplanError("simulation file: every [[group]] needs a name")
        if not isinstance(skills, list) or not all(isinstance(s, str) for s in skills):
            raise StaffplanError(f"simulation file: group '{name}' needs a list of skills")
        if "staff" not in item:
            raise StaffplanError(f"simulation file: group '{name}' needs staff")
        staff = _per_interval(item["staff"], n, f"staff for '{name}'", True)
        groups.append(AgentGroup(name, tuple(skills), tuple(staff)))
    cfg = SimConfig(
        classes=classes,
        groups=groups,
        interval=float(minutes) * 60.0,
        intervals=n,
        rates=rates,
        initial_backlog=backlog,
        seed=seed,
        warmup=warm * float(minutes) * 60.0,
    )
    return cfg, reps


def load_simfile(path: str) -> tuple[SimConfig, int]:
    if os.path.isdir(path):
        raise StaffplanError(f"{path} is a folder, not a simulation file")
    try:
        with open(path, "rb") as handle:
            data = handle.read(1024 * 1024 + 1)
    except FileNotFoundError:
        raise StaffplanError(f"simulation file not found: {path}") from None
    except PermissionError:
        raise StaffplanError(f"permission denied reading {path}") from None
    except OSError as exc:
        raise StaffplanError(f"cannot read {path}: {exc.strerror or exc}") from None
    if len(data) > 1024 * 1024:
        raise StaffplanError(f"{path} is too large to be a simulation file (over 1 MB)")
    try:
        return parse_simfile(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise StaffplanError(f"{path} is not UTF-8 text") from None
