"""Read and check a scenario file (TOML)."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field, replace

from staffplan.errors import StaffplanError
from staffplan.forecast import METHODS

MAX_SCENARIO_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Scenario:
    name: str = "Scenario"
    # demand
    history: str | None = None
    time_column: str | None = None
    interval_minutes: int = 60
    forecast_method: str = "auto"
    per_interval: tuple[float, ...] = ()  # arrivals per interval, given directly
    volume_change: float = 0.0
    # service
    aht: float = 300.0
    aht_cv: float = 1.0
    distribution: str = "exp"
    target_sl: float = 0.8
    target_time: float = 20.0
    patience: float | None = None
    max_occupancy: float = 1.0
    shrinkage: float = 0.0
    # shifts
    shift_hours: tuple[float, ...] = (4.0, 6.0, 8.0)
    cost_per_hour: float = 1.0
    shift_costs: dict = field(default_factory=dict)  # hours (as text) -> cost per person
    start_every_hours: float = 1.0
    schedule_method: str = "auto"
    # simulation
    replications: int = 20
    seed: int = 1

    def changed(self, **kwargs) -> Scenario:
        return replace(self, **kwargs)


_SECTIONS = {
    "demand": {
        "history",
        "time_column",
        "interval_minutes",
        "forecast",
        "per_interval",
        "volume_change",
    },
    "service": {
        "aht_seconds",
        "aht_cv",
        "distribution",
        "target_service_level",
        "target_seconds",
        "patience_seconds",
        "max_occupancy",
        "shrinkage",
    },
    "shifts": {"lengths_hours", "cost_per_hour", "costs", "start_every_hours", "method"},
    "simulation": {"replications", "seed"},
}


def _number(table: dict, key: str, default, *, low=None, high=None, low_open=False, where=""):
    if key not in table:
        return default
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise StaffplanError(f"scenario: {where}{key} must be a number")
    too_low = low is not None and (value <= low if low_open else value < low)
    if too_low or (high is not None and value > high):
        bound = f"greater than {low}" if low_open else f"at least {low}"
        upper = f" and at most {high}" if high is not None else ""
        raise StaffplanError(f"scenario: {where}{key} must be {bound}{upper}")
    return value


def parse_scenario(text: str, base_dir: str = ".") -> Scenario:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise StaffplanError(f"scenario file is not valid TOML: {exc}") from None
    for key, value in raw.items():
        if key == "name":
            continue
        if key not in _SECTIONS:
            raise StaffplanError(f"scenario: unknown section or key '{key}'")
        if not isinstance(value, dict):
            raise StaffplanError(f"scenario: [{key}] must be a section")
        for inner in value:
            if inner not in _SECTIONS[key]:
                raise StaffplanError(f"scenario: unknown key '{inner}' in [{key}]")
    name = raw.get("name", "Scenario")
    if not isinstance(name, str):
        raise StaffplanError("scenario: name must be text")
    demand = raw.get("demand", {})
    service = raw.get("service", {})
    shifts = raw.get("shifts", {})
    simulation = raw.get("simulation", {})

    history = demand.get("history")
    if history is not None:
        if not isinstance(history, str) or not history:
            raise StaffplanError("scenario: demand.history must be a file path")
        if not os.path.isabs(history):
            history = os.path.join(base_dir, history)
    per_interval = demand.get("per_interval", [])
    if not isinstance(per_interval, list) or any(
        isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0
        for v in per_interval
    ):
        raise StaffplanError("scenario: demand.per_interval must be a list of numbers, 0 or more")
    if (history is None) == (not per_interval):
        raise StaffplanError(
            "scenario: give exactly one of demand.history (a CSV file) or demand.per_interval"
        )
    interval = demand.get("interval_minutes", 60)
    if interval not in (15, 30, 60):
        raise StaffplanError("scenario: demand.interval_minutes must be 15, 30 or 60")
    method = demand.get("forecast", "auto")
    if method != "auto" and method not in METHODS:
        raise StaffplanError(
            f"scenario: demand.forecast must be auto or one of: {', '.join(METHODS)}"
        )
    time_column = demand.get("time_column")
    if time_column is not None and not isinstance(time_column, str):
        raise StaffplanError("scenario: demand.time_column must be text")

    distribution = service.get("distribution", "exp")
    if distribution not in ("exp", "lognormal", "const"):
        raise StaffplanError("scenario: service.distribution must be exp, lognormal or const")
    patience = _number(service, "patience_seconds", None, low=0, low_open=True, where="service.")

    lengths = shifts.get("lengths_hours", [4, 6, 8])
    if (
        not isinstance(lengths, list)
        or not lengths
        or any(isinstance(v, bool) or not isinstance(v, int | float) or v <= 0 for v in lengths)
    ):
        raise StaffplanError("scenario: shifts.lengths_hours must be a list of positive numbers")
    costs = shifts.get("costs", {})
    if not isinstance(costs, dict) or any(
        isinstance(v, bool) or not isinstance(v, int | float) or v <= 0 for v in costs.values()
    ):
        raise StaffplanError("scenario: shifts.costs must map a shift length to a positive cost")
    schedule_method = shifts.get("method", "auto")
    if schedule_method not in ("auto", "greedy", "exact"):
        raise StaffplanError("scenario: shifts.method must be auto, greedy or exact")
    replications = simulation.get("replications", 20)
    seed = simulation.get("seed", 1)
    for label, value, low, high in (
        ("replications", replications, 2, 10_000),
        ("seed", seed, 0, 2**63),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise StaffplanError(
                f"scenario: simulation.{label} must be a whole number from {low} to {high}"
            )
    return Scenario(
        name=name,
        history=history,
        time_column=time_column,
        interval_minutes=interval,
        forecast_method=method,
        per_interval=tuple(float(v) for v in per_interval),
        volume_change=_number(demand, "volume_change", 0.0, low=-0.99, high=10, where="demand."),
        aht=_number(service, "aht_seconds", 300.0, low=0, low_open=True, where="service."),
        aht_cv=_number(service, "aht_cv", 1.0, low=0, low_open=True, high=20, where="service."),
        distribution=distribution,
        target_sl=_check_share(service, "target_service_level", 0.8),
        target_time=_number(service, "target_seconds", 20.0, low=0, where="service."),
        patience=patience,
        max_occupancy=_number(
            service, "max_occupancy", 1.0, low=0, low_open=True, high=1, where="service."
        ),
        shrinkage=_number(service, "shrinkage", 0.0, low=0, high=0.95, where="service."),
        shift_hours=tuple(float(v) for v in lengths),
        cost_per_hour=_number(shifts, "cost_per_hour", 1.0, low=0, low_open=True, where="shifts."),
        shift_costs={str(k): float(v) for k, v in costs.items()},
        start_every_hours=_number(
            shifts, "start_every_hours", 1.0, low=0, low_open=True, high=24, where="shifts."
        ),
        schedule_method=schedule_method,
        replications=replications,
        seed=seed,
    )


def _check_share(table: dict, key: str, default: float) -> float:
    value = _number(table, key, default, where="service.")
    if not 0 < value < 1:
        raise StaffplanError(f"scenario: service.{key} must be between 0 and 1 (0.8 means 80%)")
    return value


def load_scenario(path: str) -> Scenario:
    if os.path.isdir(path):
        raise StaffplanError(f"{path} is a folder, not a scenario file")
    try:
        if os.path.getsize(path) > MAX_SCENARIO_BYTES:
            raise StaffplanError(f"{path} is too large to be a scenario file (over 1 MB)")
        with open(path, "rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        raise StaffplanError(f"scenario file not found: {path}") from None
    except PermissionError:
        raise StaffplanError(f"permission denied reading {path}") from None
    except OSError as exc:
        raise StaffplanError(f"cannot read {path}: {exc.strerror or exc}") from None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise StaffplanError(f"{path} is not UTF-8 text") from None
    return parse_scenario(text, os.path.dirname(os.path.abspath(path)))
