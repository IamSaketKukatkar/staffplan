"""The ``staffplan`` command."""

from __future__ import annotations

import argparse
import datetime as dt
import math
import sys

from staffplan import __version__, erlang, schedule
from staffplan.backlog import BacklogInput, headcount_for, simulate_backlog
from staffplan.data import fit_lognormal, load_history, open_text
from staffplan.errors import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_TARGET_MISSED,
    EXIT_USAGE,
    StaffplanError,
)
from staffplan.forecast import METHODS, backtest, run_method, verdict
from staffplan.report import clock, pct, secs, table, to_csv, to_json, write_text

DESCRIPTION = (
    "Capacity and staffing planner for teams that work a queue. "
    "Answers: how many people do I need each hour, what happens if I have fewer, "
    "and what is the cheapest set of shifts that covers the demand."
)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(EXIT_USAGE, f"staffplan: error: {message}\n")


def _float(low=None, high=None, low_open=False, high_open=False, name="value"):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
        bad = not math.isfinite(value)
        if low is not None:
            bad = bad or (value <= low if low_open else value < low)
        if high is not None:
            bad = bad or (value >= high if high_open else value > high)
        if bad:
            lower = "" if low is None else f"{'above' if low_open else 'at least'} {low:g}"
            upper = "" if high is None else f"{'below' if high_open else 'at most'} {high:g}"
            rule = " and ".join(part for part in (lower, upper) if part)
            raise argparse.ArgumentTypeError(f"{name} must be {rule} (got {text})")
        return value

    return parse


def _int(low=None, high=None, name="value"):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None
        if (low is not None and value < low) or (high is not None and value > high):
            raise argparse.ArgumentTypeError(
                f"{name} must be a whole number from {low} to {high} (got {text})"
            )
        return value

    return parse


def _change(text: str) -> float:
    """'+10%', '-5%' or '0.1' -> a fraction."""
    raw = text.strip()
    try:
        value = float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"'{text}' is not a change; write +10% or -5% or 0.1"
        ) from None
    if not math.isfinite(value) or value <= -1 or value > 10:
        raise argparse.ArgumentTypeError("a change must be above -100% and at most +1000%")
    return value


def _date(text: str) -> dt.date:
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a date; write YYYY-MM-DD") from None


def _number_list(text: str, whole: bool) -> list:
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part) if whole else float(part))
        except ValueError:
            kind = "whole number" if whole else "number"
            raise StaffplanError(f"'{part}' is not a {kind}") from None
    return out


share = _float(0, 1, low_open=True, high_open=True, name="a share")
positive = _float(0, None, low_open=True, name="the value")


def _service_args(p, sl_default=0.8, time_default=20.0):
    p.add_argument(
        "--target-sl",
        type=share,
        default=sl_default,
        metavar="SHARE",
        help=f"service level target, 0 to 1 (default {sl_default})",
    )
    p.add_argument(
        "--target-seconds",
        type=_float(0, name="the target time"),
        default=time_default,
        metavar="SEC",
        help=f"answer within this many seconds (default {time_default:g})",
    )
    p.add_argument(
        "--shrinkage",
        type=_float(0, 1, high_open=True, name="shrinkage"),
        default=0.0,
        help="share of paid time not on the queue: leave, breaks, training",
    )
    p.add_argument(
        "--max-occupancy",
        type=_float(0, 1, low_open=True, name="the occupancy cap"),
        default=1.0,
        help="do not plan anyone busier than this share of the time",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="staffplan", description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"staffplan {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command", parser_class=_Parser)

    p = sub.add_parser("erlang", help="how many people for one steady hour")
    p.add_argument("--arrivals-per-hour", type=positive, required=True, metavar="N")
    p.add_argument(
        "--aht",
        type=positive,
        required=True,
        metavar="SEC",
        help="average handling time in seconds",
    )
    _service_args(p)
    p.add_argument(
        "--agents",
        type=_int(0, 1_000_000, "the number of people"),
        help="check this team size instead of finding the smallest",
    )
    p.add_argument(
        "--patience",
        type=positive,
        metavar="SEC",
        help="average time before a waiting customer gives up (uses Erlang A)",
    )
    p.add_argument(
        "--span",
        type=_int(0, 50, "the span"),
        default=3,
        help="rows above and below in the what-if table (default 3)",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--csv", metavar="PATH", help="write the what-if table as CSV (- for stdout)")
    p.set_defaults(func=cmd_erlang)

    p = sub.add_parser("pipeline", help="staff a work -> review -> rework pipeline")
    p.add_argument("--arrivals-per-hour", type=positive, required=True, metavar="N")
    p.add_argument("--aht-work", type=positive, required=True, metavar="SEC")
    p.add_argument("--aht-review", type=positive, required=True, metavar="SEC")
    p.add_argument("--aht-rework", type=positive, metavar="SEC")
    p.add_argument(
        "--review-fraction",
        type=_float(0, 1, name="the review fraction"),
        default=1.0,
        help="share of finished work that is reviewed (default 1)",
    )
    p.add_argument(
        "--rework-rate",
        type=_float(0, 1, high_open=True, name="the rework rate"),
        default=0.0,
        help="share of reviews that fail and need rework",
    )
    _service_args(p, time_default=60.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("forecast", help="forecast next week's arrivals and test the methods")
    p.add_argument("history", help="CSV with one row per task and a time column")
    p.add_argument("--time-column", metavar="NAME")
    p.add_argument("--interval", type=int, choices=(15, 30, 60), default=60, metavar="MIN")
    p.add_argument("--method", choices=("auto", *METHODS), default="auto")
    p.add_argument("--json", action="store_true")
    p.add_argument("--csv", metavar="PATH", help="write the forecast as CSV (- for stdout)")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("fit", help="fit a lognormal curve to handling times in a CSV")
    p.add_argument("history")
    p.add_argument("--handle-column", metavar="NAME")
    p.add_argument("--time-column", metavar="NAME")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("simulate", help="simulate a queue and compare with the formula")
    p.add_argument(
        "--config", metavar="FILE", help="simulation file (TOML) with classes and groups"
    )
    p.add_argument("--arrivals-per-hour", type=positive, metavar="N")
    p.add_argument("--aht", type=positive, metavar="SEC")
    p.add_argument("--agents", type=_int(1, 100_000, "the number of people"))
    p.add_argument("--dist", choices=("exp", "lognormal", "const"), default="exp")
    p.add_argument("--cv", type=positive, default=1.0, help="spread of lognormal handling times")
    p.add_argument("--patience", type=positive, metavar="SEC")
    p.add_argument("--target-seconds", type=_float(0, name="the target time"), default=20.0)
    p.add_argument(
        "--target-sl", type=share, help="exit with code 1 if the simulation is below this"
    )
    p.add_argument("--hours", type=_float(1, 100_000, name="hours"), default=200.0)
    p.add_argument("--warmup-hours", type=_float(0, 100_000, name="warm-up hours"), default=10.0)
    p.add_argument("--replications", type=_int(1, 10_000, "replications"))
    p.add_argument("--seed", type=_int(0, 2**62, "the seed"))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("schedule", help="find low-cost shifts that cover the people needed")
    p.add_argument("--required", metavar="LIST", help="people needed per interval: 2,2,3,5,...")
    p.add_argument(
        "--required-file",
        metavar="PATH",
        help="CSV whose 'required' (or last) column has people needed",
    )
    p.add_argument("--interval", type=int, choices=(15, 30, 60), default=60, metavar="MIN")
    p.add_argument(
        "--lengths",
        default="4,6,8",
        metavar="HOURS",
        help="allowed shift lengths in hours (default 4,6,8)",
    )
    p.add_argument("--cost-per-hour", type=positive, default=1.0)
    p.add_argument("--start-every", type=positive, default=1.0, metavar="HOURS")
    p.add_argument(
        "--break-after",
        type=positive,
        metavar="HOURS",
        help="one unpaid interval off, this many hours into each shift",
    )
    p.add_argument(
        "--wrap",
        action="store_true",
        help="let shifts run past the last interval into the first (a repeating day)",
    )
    p.add_argument("--method", choices=("auto", "greedy", "exact"), default="auto")
    p.add_argument("--max-nodes", type=_int(1, 10**9, "the node limit"), default=2_000_000)
    p.add_argument("--json", action="store_true")
    p.add_argument("--csv", metavar="PATH", help="write the shifts as CSV (- for stdout)")
    p.set_defaults(func=cmd_schedule)

    p = sub.add_parser("backlog", help="chance of clearing a backlog by a deadline")
    p.add_argument("--backlog", type=_int(0, 10**9, "the backlog"), required=True)
    p.add_argument(
        "--days", type=_int(1, 3650, "days"), required=True, help="working days until the deadline"
    )
    p.add_argument(
        "--productivity",
        type=positive,
        required=True,
        help="items one person finishes per day, on average",
    )
    p.add_argument("--team", type=_int(0, 100_000, "the team size"))
    p.add_argument(
        "--find-team", action="store_true", help="find the smallest team that reaches --confidence"
    )
    p.add_argument("--confidence", type=share, default=0.9)
    p.add_argument(
        "--cv",
        type=_float(0, 10, name="the spread"),
        default=0.3,
        help="day-to-day spread of one person's output (default 0.3)",
    )
    p.add_argument("--arrivals-per-day", type=_float(0, name="arrivals"), default=0.0)
    p.add_argument("--absence", type=_float(0, 1, high_open=True, name="absence"), default=0.0)
    p.add_argument("--trials", type=_int(100, 1_000_000, "trials"), default=2000)
    p.add_argument("--seed", type=_int(0, 2**62, "the seed"), default=1)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_backlog)

    p = sub.add_parser("plan", help="full plan from a scenario file")
    p.add_argument("scenario", help="scenario file (TOML)")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("--out-json", metavar="PATH")
    p.add_argument("--csv", metavar="PATH", help="one row per interval (- for stdout)")
    p.add_argument("--md", metavar="PATH", help="Markdown report")
    p.add_argument("--html", metavar="PATH", help="self-contained HTML report with charts")
    p.add_argument("--no-fail", action="store_true", help="exit 0 even if the target is missed")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("whatif", help="change volume, handling time or staff and compare")
    p.add_argument("scenario", help="scenario file (TOML)")
    p.add_argument("--volume", type=_change, default=0.0, metavar="CHANGE", help="e.g. +10%%")
    p.add_argument("--aht", type=_change, default=0.0, metavar="CHANGE", help="e.g. +15%%")
    p.add_argument(
        "--agents",
        type=_int(-100_000, 100_000, "the change in people"),
        default=0,
        help="add or remove people in every interval, e.g. -2",
    )
    p.add_argument("--shrinkage", type=_float(0, 1, high_open=True, name="shrinkage"))
    p.add_argument("--patience", type=positive, metavar="SEC")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_whatif)

    p = sub.add_parser("fetch-311", help="download a slice of public NYC 311 data")
    p.add_argument("--agency", default="NYPD")
    p.add_argument("--start", type=_date, required=True, metavar="YYYY-MM-DD")
    p.add_argument(
        "--end", type=_date, required=True, metavar="YYYY-MM-DD", help="first day NOT included"
    )
    p.add_argument("--out", required=True, metavar="PATH")
    p.set_defaults(func=cmd_fetch)
    return parser


# --- commands -----------------------------------------------------------------


def cmd_erlang(args) -> int:
    from staffplan.render import sensitivity_rows

    rate = args.arrivals_per_hour / 3600.0
    plan = erlang.required_agents(
        rate,
        args.aht,
        args.target_sl,
        args.target_seconds,
        max_occupancy=args.max_occupancy,
        shrinkage=args.shrinkage,
        patience=args.patience,
    )
    chosen = plan.agents if args.agents is None else args.agents
    now = erlang.metrics(chosen, rate, args.aht, args.target_seconds, args.patience)
    rows = erlang.sensitivity(
        rate, args.aht, args.target_seconds, chosen, span=args.span, patience=args.patience
    )
    met = now.stable and now.service_level >= args.target_sl
    target = f"{pct(args.target_sl)} within {secs(args.target_seconds)}"
    if args.agents is None:
        lines = [
            f"You need {plan.agents} people working the queue to answer {target} "
            f"({args.arrivals_per_hour:g} arrivals an hour, {secs(args.aht)} each)."
        ]
        if plan.binding == "occupancy cap":
            lines.append(
                f"The occupancy cap of {pct(args.max_occupancy)} sets this number; "
                "the service level alone would need fewer."
            )
        if args.shrinkage > 0:
            lines.append(f"With {pct(args.shrinkage)} shrinkage, put {plan.rostered} on the rota.")
        lines.append(
            f"That gives a service level of {pct(now.service_level, 1)}, an average wait of "
            f"{secs(now.mean_wait)} and people busy {pct(now.occupancy)} of the time."
        )
        fewer = erlang.metrics(
            max(0, chosen - 2), rate, args.aht, args.target_seconds, args.patience
        )
        if chosen >= 2 and fewer.stable:
            lines.append(
                f"With {chosen - 2} the service level drops from {pct(now.service_level)} to "
                f"{pct(fewer.service_level)} and the average wait rises from "
                f"{secs(now.mean_wait)} to {secs(fewer.mean_wait)}."
            )
        elif chosen >= 2:
            lines.append(
                f"With {chosen - 2} the team cannot keep up: work arrives faster than it "
                "can be finished and the queue keeps growing."
            )
    elif not now.stable:
        lines = [
            f"{chosen} people cannot keep up: the work needs {now.load:.1f} people's worth of "
            f"time every hour. You need {plan.agents} to answer {target}."
        ]
    else:
        lines = [
            f"With {chosen} people: service level {pct(now.service_level, 1)}, average wait "
            f"{secs(now.mean_wait)}, busy {pct(now.occupancy)} of the time. "
            + (
                f"This meets the target of {target}."
                if met
                else f"This misses the target of {target}; you need {plan.agents}."
            )
        ]
    headers, cells = sensitivity_rows(rows, chosen)
    if args.csv:
        raw_headers = [
            "people",
            "service_level",
            "mean_wait_seconds",
            "p_wait",
            "occupancy",
            "abandon_rate",
            "stable",
        ]
        raw = [
            [
                m.servers,
                m.service_level,
                m.mean_wait,
                m.p_wait,
                m.occupancy,
                m.abandon_rate,
                m.stable,
            ]
            for m in rows
        ]
        write_text(args.csv, to_csv(raw_headers, raw))
    if args.json:
        sys.stdout.write(
            to_json(
                {
                    "required": plan.to_dict(),
                    "checked": now.to_dict(),
                    "meets_target": met,
                    "summary": lines,
                    "sensitivity": [m.to_dict() for m in rows],
                }
            )
        )
    elif args.csv != "-":
        print("\n".join(lines))
        print()
        print(table(headers, cells))
    return EXIT_OK if met else EXIT_TARGET_MISSED


def cmd_pipeline(args) -> int:
    from staffplan.pipeline import plan_pipeline

    if args.rework_rate > 0 and args.aht_rework is None:
        raise StaffplanError("--aht-rework is needed when --rework-rate is above zero")
    aht = {"work": args.aht_work, "review": args.aht_review}
    if args.aht_rework is not None:
        aht["rework"] = args.aht_rework
    result = plan_pipeline(
        args.arrivals_per_hour / 3600.0,
        aht,
        review_fraction=args.review_fraction,
        rework_rate=args.rework_rate,
        target_sl=args.target_sl,
        target_time=args.target_seconds,
        max_occupancy=args.max_occupancy,
        shrinkage=args.shrinkage,
    )
    if args.json:
        sys.stdout.write(to_json(result.to_dict()))
        return EXIT_OK
    rows = [
        [
            s.name,
            f"{s.visits:.2f}",
            f"{s.arrival_rate * 3600:.1f}",
            secs(s.aht),
            s.staffing.agents,
            s.staffing.rostered,
            pct(s.staffing.metrics.service_level, 1),
            secs(s.staffing.metrics.asa),
        ]
        for s in result.stages
    ]
    print(
        f"{args.arrivals_per_hour:g} new items an hour need {result.agents} people across "
        f"{len(result.stages)} stages ({result.rostered} on the rota)."
    )
    review = next((s for s in result.stages if s.name == "review"), None)
    if review is not None and args.rework_rate > 0:
        print(
            f"Because {pct(args.rework_rate)} of reviews fail, the review stage sees "
            f"{review.arrival_rate * 3600:.1f} items an hour, not "
            f"{args.arrivals_per_hour * args.review_fraction:g}."
        )
    print(
        f"An item takes {secs(result.flow_time)} from arrival to done on average, of which "
        f"{secs(result.touch_time)} is hands-on work."
    )
    print()
    print(
        table(
            [
                "Stage",
                "Passes per item",
                "Arrivals/hour",
                "Handling time",
                "People",
                "On rota",
                "Service level",
                "Average wait",
            ],
            rows,
        )
    )
    return EXIT_OK


def cmd_forecast(args) -> int:
    from staffplan.render import backtest_rows

    history = load_history(
        args.history, time_column=args.time_column, interval_minutes=args.interval, whole_weeks=True
    )
    m = history.per_week
    weeks = len(history.counts) // m
    if weeks < 2:
        raise StaffplanError("the history must cover at least two whole Monday-to-Sunday weeks")
    y = [float(c) for c in history.counts]
    scores = []
    method = args.method
    if weeks >= 5:
        scores = backtest(y, m, m, min_train=4 * m, max_folds=8)
        if method == "auto":
            method = scores[0].method
    elif method == "auto":
        method = "seasonal_naive"
    fc = run_method(method, y, m, m)
    first = history.time_of(len(y))
    stamps = [first + dt.timedelta(minutes=args.interval * i) for i in range(m)]
    if args.csv:
        write_text(
            args.csv,
            to_csv(
                ["interval_start", "forecast", "low_95", "high_95"],
                [
                    [
                        stamps[i].isoformat(sep=" "),
                        round(fc.mean[i], 2),
                        round(fc.low[i], 2),
                        round(fc.high[i], 2),
                    ]
                    for i in range(m)
                ],
            ),
        )
    if args.json:
        sys.stdout.write(
            to_json(
                {
                    "history": {
                        "rows": history.rows_read,
                        "rows_skipped": history.rows_skipped,
                        "start": history.start.isoformat(),
                        "weeks": weeks,
                        "interval_minutes": args.interval,
                    },
                    "method": method,
                    "params": fc.params,
                    "backtest": [s.to_dict() for s in scores],
                    "verdict": verdict(scores) if scores else "",
                    "forecast": [
                        {
                            "start": stamps[i].isoformat(),
                            "mean": fc.mean[i],
                            "low": fc.low[i],
                            "high": fc.high[i],
                        }
                        for i in range(m)
                    ],
                }
            )
        )
        return EXIT_OK
    if args.csv == "-":
        return EXIT_OK
    print(
        f"History: {history.rows_read:,} rows, {weeks} whole weeks from "
        f"{history.start.date().isoformat()}, counted every {args.interval} minutes."
    )
    if history.rows_skipped:
        print(f"Skipped {history.rows_skipped:,} rows with no readable time.")
    if scores:
        print()
        print(
            "Each method forecast a week it had not seen; this was repeated "
            f"{scores[0].folds} times."
        )
        print(table(*backtest_rows(scores)))
        print()
        print(verdict(scores))
        print("MASE below 1 means better than copying last week was on the training data.")
    else:
        print(f"Only {weeks} whole weeks: too few to test the methods against each other.")
    per_day = history.per_day
    rows = []
    for d in range(7):
        day = range(d * per_day, (d + 1) * per_day)
        busiest = max(day, key=lambda i: fc.mean[i])
        rows.append(
            [
                stamps[d * per_day].strftime("%a %d %b"),
                f"{sum(fc.mean[i] for i in day):,.0f}",
                clock(busiest - d * per_day, args.interval),
                f"{fc.mean[busiest]:.0f}",
                f"{fc.low[busiest]:.0f} to {fc.high[busiest]:.0f}",
            ]
        )
    print()
    print(f"Forecast for the next week, using {method}:")
    print(table(["Day", "Arrivals", "Busiest", "Arrivals then", "95% range"], rows))
    return EXIT_OK


def cmd_fit(args) -> int:
    history = load_history(
        args.history, time_column=args.time_column, handle_column=args.handle_column
    )
    if not history.handle_times:
        raise StaffplanError(
            "no handling-time column found; name one with --handle-column (seconds per task)"
        )
    fit = fit_lognormal(history.handle_times)
    if args.json:
        sys.stdout.write(to_json(fit.to_dict()))
        return EXIT_OK
    print(
        f"{fit.n:,} handling times. Average {secs(fit.sample_mean)}, "
        f"median {secs(fit.median)}, spread (cv) {fit.sample_cv:.2f}."
    )
    print(
        f"Fitted lognormal: average {secs(fit.mean)}, cv {fit.cv:.2f} "
        f"(mu {fit.mu:.3f}, sigma {fit.sigma:.3f})."
    )
    quality = "close" if fit.ks_distance < 0.05 else "rough" if fit.ks_distance < 0.1 else "poor"
    print(
        f"Fit is {quality}: the largest gap between the data and the curve is "
        f"{pct(fit.ks_distance, 1)}."
    )
    print("An exponential curve (what Erlang assumes) would have cv 1.00.")
    return EXIT_OK


def cmd_simulate(args) -> int:
    from staffplan import sim
    from staffplan.simfile import load_simfile

    if args.config:
        cfg, reps = load_simfile(args.config)
        if args.replications is not None:
            reps = args.replications
        if args.seed is not None:
            cfg.seed = args.seed
        formula = None
    else:
        missing = [
            flag
            for flag, value in (
                ("--arrivals-per-hour", args.arrivals_per_hour),
                ("--aht", args.aht),
                ("--agents", args.agents),
            )
            if value is None
        ]
        if missing:
            raise StaffplanError(f"give --config FILE, or all of: {', '.join(missing)}")
        if args.warmup_hours >= args.hours:
            raise StaffplanError("--warmup-hours must be shorter than --hours")
        rate = args.arrivals_per_hour / 3600.0
        cfg = sim.steady_config(
            args.agents,
            rate,
            sim.Dist(args.dist, args.aht, args.cv),
            target_time=args.target_seconds,
            patience=args.patience,
            hours=args.hours,
            warmup_hours=args.warmup_hours,
            seed=1 if args.seed is None else args.seed,
        )
        reps = 10 if args.replications is None else args.replications
        formula = erlang.metrics(args.agents, rate, args.aht, args.target_seconds, args.patience)
    first = sim.simulate(cfg)
    totals = sim.replicate(cfg, reps)
    sl = totals["service_level"]
    met = args.target_sl is None or sl.mean >= args.target_sl
    if args.json:
        sys.stdout.write(
            to_json(
                {
                    "replications": reps,
                    "totals": {k: v.to_dict() for k, v in totals.items()},
                    "first_run": first.to_dict(),
                    "formula": None if formula is None else formula.to_dict(),
                    "meets_target": met,
                }
            )
        )
        return EXIT_OK if met else EXIT_TARGET_MISSED

    def ci(e, fmt):
        if e.n < 2:
            return fmt(e.mean)
        return f"{fmt(e.mean)} ({fmt(e.low)} to {fmt(e.high)})"

    def as_pct(v):
        return pct(max(0.0, min(1.0, v)), 1)

    rows = [
        ["Service level", ci(sl, as_pct)],
        ["Have to wait", ci(totals["p_wait"], as_pct)],
        ["Average wait of those answered", ci(totals["asa"], lambda v: secs(max(0.0, v)))],
        ["Occupancy", ci(totals["occupancy"], as_pct)],
    ]
    headers = ["Measure", f"Simulated ({reps} runs, 95% range)"]
    if any(c.patience for c in cfg.classes):
        rows.append(["Gave up", ci(totals["abandon_rate"], as_pct)])
    if any(c.deadline for c in cfg.classes):
        rows.append(["Missed deadline", ci(totals["deadline_miss_rate"], as_pct)])
    if any(c.routes for c in cfg.classes):
        rows.append(["Start to finish", ci(totals["flow_time"], lambda v: secs(max(0.0, v)))])
    if not cfg.drain:
        rows.append(
            [
                "Left in the queue at the end",
                ci(totals["backlog_at_end"], lambda v: f"{max(0.0, v):.0f}"),
            ]
        )
    if formula is not None:
        headers.append("Erlang formula")
        values = [
            pct(formula.service_level, 1),
            pct(formula.p_wait, 1),
            secs(formula.asa),
            pct(formula.occupancy, 1),
            pct(formula.abandon_rate, 1),
        ]
        for row, value in zip(rows, values, strict=False):
            row.append(value)
    print(table(headers, rows))
    if len(cfg.classes) > 1 or len(cfg.groups) > 1:
        print()
        print(f"By kind of work (run 1 of {reps}):")
        print(
            table(
                [
                    "Work",
                    "Arrived",
                    "Service level",
                    "Average wait",
                    "Gave up",
                    "Missed deadline",
                    "Left waiting",
                ],
                [
                    [
                        c.name,
                        c.arrived,
                        pct(c.service_level, 1),
                        secs(c.mean_wait),
                        c.abandoned,
                        c.deadline_missed,
                        c.left_waiting,
                    ]
                    for c in first.classes.values()
                ],
            )
        )
        print()
        print(
            table(
                ["Group", "Busy share of paid time"],
                [[k, pct(v, 1)] for k, v in first.occupancy.items()],
            )
        )
    if formula is not None and args.dist != "exp":
        print()
        print(
            "The formula assumes exponential handling times; the simulation used "
            f"{args.dist}, so a difference is expected."
        )
    if not met:
        print()
        print(f"Below the target of {pct(args.target_sl)}.")
    return EXIT_OK if met else EXIT_TARGET_MISSED


def _read_required(args) -> list[int]:
    if (args.required is None) == (args.required_file is None):
        raise StaffplanError("give exactly one of --required or --required-file")
    if args.required is not None:
        values = _number_list(args.required, whole=True)
    else:
        import csv

        values = []
        with open_text(args.required_file) as handle:
            try:
                rows = [row for row in csv.reader(handle) if row]
            except csv.Error as exc:
                raise StaffplanError(
                    f"{args.required_file} is not a valid CSV file: {exc}"
                ) from None
            except UnicodeDecodeError:
                raise StaffplanError(f"{args.required_file} is not UTF-8 text") from None
        if not rows:
            raise StaffplanError(f"{args.required_file} is empty")
        header = [h.strip().lower() for h in rows[0]]
        column = len(rows[0]) - 1
        for name in ("required", "rota_needed", "people_needed"):
            if name in header:
                column = header.index(name)
                break
        body = rows[1:] if not rows[0][column].strip().lstrip("-").isdigit() else rows
        for row in body:
            try:
                values.append(int(float(row[column])))
            except (ValueError, IndexError):
                raise StaffplanError(
                    f"{args.required_file}: '{row[column] if column < len(row) else ''}' "
                    "is not a number of people"
                ) from None
    if not values:
        raise StaffplanError("the list of people needed is empty")
    if any(v < 0 for v in values):
        raise StaffplanError("people needed cannot be negative")
    return values


def cmd_schedule(args) -> int:
    required = _read_required(args)
    per_hour = 60 / args.interval
    lengths = {}
    for hours in _number_list(args.lengths, whole=False):
        length = hours * per_hour
        if hours <= 0 or abs(length - round(length)) > 1e-9:
            raise StaffplanError(
                f"a shift of {hours:g} hours is not a whole number of {args.interval} "
                "minute intervals"
            )
        if round(length) <= len(required):
            lengths[round(length)] = hours * args.cost_per_hour
    if not lengths:
        raise StaffplanError("every shift length is longer than the period given")
    step = args.start_every * per_hour
    if abs(step - round(step)) > 1e-9:
        raise StaffplanError("--start-every must be a whole number of intervals")
    break_after = None
    if args.break_after is not None:
        break_after = args.break_after * per_hour
        if abs(break_after - round(break_after)) > 1e-9:
            raise StaffplanError("--break-after must be a whole number of intervals")
        break_after = round(break_after)
        lengths = {k: v for k, v in lengths.items() if break_after < k - 1}
        if not lengths:
            raise StaffplanError("the break does not fit inside any of the shift lengths")
    shifts = schedule.make_shifts(
        len(required),
        lengths,
        starts=list(range(0, len(required), round(step))),
        wrap=args.wrap,
        break_after=break_after,
        interval_minutes=args.interval,
    )
    quick = schedule.greedy(required, shifts)
    contiguous = all(schedule.is_contiguous(s) for s in shifts)
    if args.method == "greedy" or (args.method == "auto" and not contiguous):
        roster = quick
    else:
        roster = schedule.exact(required, shifts, max_nodes=args.max_nodes)
    used = [[name, people] for name, people in roster.counts.items() if people]
    if args.csv:
        write_text(args.csv, to_csv(["shift", "people"], used))
    if args.json:
        sys.stdout.write(to_json({**roster.to_dict(), "greedy_cost": quick.cost}))
        return EXIT_OK
    if args.csv == "-":
        return EXIT_OK
    if roster.method == "greedy":
        proof = (
            f"Found by greedy search. No roster can cost less than {roster.lower_bound:,.1f}, "
            f"so this is at most {pct(roster.cost / roster.lower_bound - 1, 1)} above the best."
        )
    elif roster.optimal:
        proof = (
            "Proved cheapest. The quick greedy roster costs "
            f"{quick.cost:,.1f} ({pct(quick.cost / roster.cost - 1, 1)} more)."
        )
    else:
        proof = (
            f"The exact search stopped after {roster.nodes:,} steps without proof; "
            "this is the best roster found so far."
        )
    print(
        f"{roster.people} shift assignments over {len(used)} shift patterns, cost "
        f"{roster.cost:,.1f}. {proof}"
    )
    print(
        f"Covers {sum(required)} needed person-intervals with {sum(roster.coverage)} "
        f"scheduled ({roster.surplus_hours} spare)."
    )
    print()
    print(table(["Shift (start + length)", "People"], used))
    return EXIT_OK


def cmd_backlog(args) -> int:
    if args.find_team == (args.team is not None):
        raise StaffplanError("give exactly one of --team N or --find-team")
    inp = BacklogInput(
        backlog=args.backlog,
        team=args.team or 0,
        days=args.days,
        productivity=args.productivity,
        productivity_cv=args.cv,
        arrivals_per_day=args.arrivals_per_day,
        absence=args.absence,
        trials=args.trials,
        seed=args.seed,
    )
    result = headcount_for(inp, args.confidence) if args.find_team else simulate_backlog(inp)
    met = result.p_clear >= args.confidence
    if args.json:
        sys.stdout.write(
            to_json({**result.to_dict(), "confidence": args.confidence, "meets_confidence": met})
        )
        return EXIT_OK if met else EXIT_TARGET_MISSED
    team = result.inputs.team
    chance = (
        f"{pct(result.p_clear, 1)} (95% range {pct(result.ci_low, 1)} to "
        f"{pct(result.ci_high, 1)}, from {args.trials:,} simulated futures)"
    )
    if args.find_team:
        print(
            f"You need {team} people to clear {args.backlog:,} items in {args.days} working "
            f"days with at least {pct(args.confidence)} confidence. With {team} the chance is "
            f"{chance}."
        )
    else:
        print(
            f"With {team} people, the chance of clearing {args.backlog:,} items in "
            f"{args.days} working days is {chance}."
        )
    if result.median_day is not None:
        late = f"day {result.p90_day}" if result.p90_day is not None else "after the deadline"
        print(
            f"In half of the futures it is clear by day {result.median_day}; "
            f"in 9 out of 10, by {late}."
        )
    if result.p_clear < 1:
        print(
            f"Left at the deadline: {result.remaining_mean:,.0f} items on average, "
            f"{result.remaining_p90:,.0f} in a bad case (1 in 10)."
        )
    if not met and not args.find_team:
        print(f"That is below the {pct(args.confidence)} confidence asked for; try --find-team.")
    return EXIT_OK if met else EXIT_TARGET_MISSED


def cmd_plan(args) -> int:
    from staffplan.html import render_plan
    from staffplan.plan import make_plan
    from staffplan.render import plan_csv, plan_text
    from staffplan.scenario import load_scenario

    plan = make_plan(load_scenario(args.scenario))
    stdout_taken = False
    for path, build in (
        (args.out_json, lambda: to_json(plan.to_dict())),
        (args.csv, lambda: plan_csv(plan)),
        (args.md, lambda: plan_text(plan, markdown=True)),
        (args.html, lambda: render_plan(plan, dt.date.today().isoformat())),
    ):
        if path:
            if path == "-":
                if stdout_taken:
                    raise StaffplanError("only one output can go to standard output (-)")
                stdout_taken = True
            write_text(path, build())
    if args.json:
        if stdout_taken:
            raise StaffplanError("only one output can go to standard output (-)")
        sys.stdout.write(to_json(plan.to_dict()))
    elif not stdout_taken:
        sys.stdout.write(plan_text(plan))
    return EXIT_OK if plan.meets_target or args.no_fail else EXIT_TARGET_MISSED


def cmd_whatif(args) -> int:
    from staffplan.plan import build_demand, what_if
    from staffplan.render import whatif_text
    from staffplan.scenario import load_scenario

    scn = load_scenario(args.scenario)
    result = what_if(
        scn,
        build_demand(scn),
        volume=args.volume,
        aht=args.aht,
        agents=args.agents,
        shrinkage=args.shrinkage,
        patience=args.patience,
    )
    if args.json:
        sys.stdout.write(to_json(result.to_dict()))
    else:
        sys.stdout.write(whatif_text(result))
    return EXIT_OK if result.new_sl >= result.target else EXIT_TARGET_MISSED


def cmd_fetch(args) -> int:
    from staffplan.fetch import fetch_311

    rows = fetch_311(
        args.agency,
        args.start,
        args.end,
        args.out,
        progress=lambda message: print(message, file=sys.stderr),
    )
    print(f"Wrote {rows:,} rows to {args.out}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if not getattr(args, "func", None):
            parser.print_help()
            return EXIT_USAGE
        return args.func(args)
    except StaffplanError as exc:
        print(f"staffplan: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("staffplan: interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        # The reader (for example `head`) closed the pipe; that is not an error.
        try:
            sys.stdout.close()
        except OSError:
            pass
        return EXIT_OK
