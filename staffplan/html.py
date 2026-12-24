"""A self-contained HTML report: no scripts, no external files, inline SVG charts.

Safety rules followed here:

* every piece of text that comes from a file or the command line goes through
  ``html.escape`` before it is placed in the page;
* the page carries a Content-Security-Policy that allows nothing except its
  own stylesheet (pinned by hash), so even if markup slipped through it could
  not run a script or load anything from the network;
* there are no links, images or fonts fetched from elsewhere.
"""

from __future__ import annotations

import base64
import hashlib
import math
from html import escape

from staffplan.plan import PlanResult
from staffplan.report import pct, secs

CSS = """
:root{--bg:#fff;--fg:#1b1f24;--muted:#5c6570;--line:#d5dae0;--card:#f5f7f9;
--a:#1f6fb2;--b:#c2571a;--c:#2e7d4f;--band:#1f6fb233;--warn:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#14171a;--fg:#e6e9ec;--muted:#9aa4ae;
--line:#333a41;--card:#1c2126;--a:#6db3ee;--b:#f0955a;--c:#6fcf97;--band:#6db3ee33;--warn:#ff8a80}}
*{box-sizing:border-box}
body{margin:0;padding:24px 16px 48px;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto}
h1{font-size:1.6rem;margin:0 0 4px;overflow-wrap:anywhere}
h2{font-size:1.15rem;margin:32px 0 8px}
p.sub{color:var(--muted);margin:0 0 16px}
ul.rec{padding-left:20px;margin:8px 0}
ul.rec li{margin:6px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.tile b{display:block;font-size:1.35rem}
.tile span{color:var(--muted);font-size:.85rem}
.miss b{color:var(--warn)}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
td,th{overflow-wrap:anywhere;padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
tr.pick td{font-weight:700;background:var(--card)}
svg{width:100%;height:auto;display:block;margin:6px 0 2px}
.ax{stroke:var(--line);stroke-width:1}
.tick{fill:var(--muted);font-size:11px}
.sa{fill:none;stroke:var(--a);stroke-width:2}
.sb{fill:none;stroke:var(--b);stroke-width:2}
.sc{fill:none;stroke:var(--c);stroke-width:2;stroke-dasharray:5 4}
.band{fill:var(--band);stroke:none}
.ka{fill:var(--a)}.kb{fill:var(--b)}.kc{fill:var(--c)}
.leg{fill:var(--fg);font-size:12px}
footer{margin-top:36px;color:var(--muted);font-size:.85rem}
"""


def _csp() -> str:
    digest = base64.b64encode(hashlib.sha256(CSS.encode("utf-8")).digest()).decode("ascii")
    return (
        f"default-src 'none'; style-src 'sha256-{digest}'; img-src data:; "
        "base-uri 'none'; form-action 'none'"
    )


def _num(value: float) -> str:
    return f"{value:.1f}"


def _nice_top(value: float) -> float:
    if value <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(value))
    for step in (1, 1.2, 1.6, 2, 2.4, 3.2, 4, 6, 8, 10):  # each splits into 4 clean ticks
        if value <= step * power:
            return step * power
    return 10 * power


def chart(
    title: str,
    series: list[tuple[str, list[float], str, bool]],
    x_ticks: list[tuple[int, str]],
    *,
    band: tuple[list[float], list[float]] | None = None,
    y_format=lambda v: f"{v:g}",
    y_max: float | None = None,
) -> str:
    """An SVG line chart. ``series`` items are (name, values, css class, stepped)."""
    width, height, left, right, top, bottom = 900, 280, 52, 12, 34, 28
    n = max(len(values) for _, values, _, _ in series)
    peak = max(max(values) for _, values, _, _ in series)
    if band is not None:
        peak = max(peak, max(band[1]))
    top_value = y_max if y_max is not None else _nice_top(peak)
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(i: float) -> float:
        return left + plot_w * i / n

    def y(v: float) -> float:
        return top + plot_h * (1.0 - min(v, top_value) / top_value)

    def path(values: list[float], stepped: bool) -> str:
        parts = []
        for i, v in enumerate(values):
            if stepped:
                parts.append(f"{'M' if i == 0 else 'L'}{_num(x(i))} {_num(y(v))}")
                parts.append(f"L{_num(x(i + 1))} {_num(y(v))}")
            else:
                parts.append(f"{'M' if i == 0 else 'L'}{_num(x(i + 0.5))} {_num(y(v))}")
        return "".join(parts)

    out = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title, quote=True)}">',
        f"<title>{escape(title)}</title>",
    ]
    for k in range(5):
        value = top_value * k / 4
        out.append(
            f'<line class="ax" x1="{left}" x2="{width - right}" y1="{_num(y(value))}" '
            f'y2="{_num(y(value))}"/>'
            f'<text class="tick" x="{left - 6}" y="{_num(y(value) + 4)}" text-anchor="end">'
            f"{escape(y_format(value))}</text>"
        )
    for index, label in x_ticks:
        out.append(
            f'<line class="ax" x1="{_num(x(index))}" x2="{_num(x(index))}" y1="{top + plot_h}" '
            f'y2="{top + plot_h + 4}"/>'
            f'<text class="tick" x="{_num(x(index) + 3)}" y="{height - 8}">{escape(label)}</text>'
        )
    if band is not None:
        low, high = band
        forward = "".join(
            f"{'M' if i == 0 else 'L'}{_num(x(i + 0.5))} {_num(y(v))}" for i, v in enumerate(high)
        )
        back = "".join(
            f"L{_num(x(i + 0.5))} {_num(y(low[i]))}" for i in range(len(low) - 1, -1, -1)
        )
        out.append(f'<path class="band" d="{forward}{back}Z"/>')
    for _, values, css, stepped in series:
        out.append(f'<path class="{css}" d="{path(values, stepped)}"/>')
    key_x = left
    for name, _, css, _ in series:
        out.append(
            f'<rect class="k{css[-1]}" x="{key_x}" y="10" width="12" height="12" rx="2"/>'
            f'<text class="leg" x="{key_x + 17}" y="21">{escape(name)}</text>'
        )
        key_x += 30 + 7 * len(name)
    out.append("</svg>")
    return "".join(out)


def _table(headers: list[str], rows: list[list[str]], pick: int | None = None) -> str:
    out = ['<div class="tw"><table><thead><tr>']
    out += [f"<th>{escape(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for i, row in enumerate(rows):
        out.append('<tr class="pick">' if i == pick else "<tr>")
        out += [f"<td>{escape(str(c))}</td>" for c in row]
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _ticks(plan: PlanResult) -> list[tuple[int, str]]:
    demand = plan.demand
    n = len(plan.intervals)
    per_day = demand.per_day
    if n > per_day:
        return [(i, demand.label(i).split(" ")[0]) for i in range(0, n, per_day)]
    step = max(1, per_day // 8)
    return [(i, demand.label(i)) for i in range(0, n, step)]


def render_plan(plan: PlanResult, generated: str = "") -> str:
    """The whole report as one HTML document."""
    scn = plan.scenario
    rows = plan.intervals
    ticks = _ticks(plan)
    sl = plan.sim["service_level"]
    tiles = [
        ("", str(max(r.agents for r in rows)), "people needed at the peak"),
        ("", str(max(r.rostered for r in rows)), "on the rota at the peak"),
        (
            "" if plan.meets_target else "miss",
            pct(sl.mean, 1),
            f"simulated service level (target {pct(scn.target_sl)})",
        ),
        ("", pct(plan.formula_sl, 1), "Erlang formula says"),
        ("", secs(plan.sim["mean_wait"].mean), "average wait (simulated)"),
        ("", f"{plan.roster.cost:,.1f}", "roster cost"),
    ]
    body = [
        f"<h1>{escape(scn.name)}</h1>",
        '<p class="sub">Staffing plan: '
        f"{escape(pct(scn.target_sl))} answered within {escape(secs(scn.target_time))}, "
        f"average handling time {escape(secs(scn.aht))}, "
        f"shrinkage {escape(pct(scn.shrinkage))}, "
        f"occupancy cap {escape(pct(scn.max_occupancy))}.</p>",
        '<div class="tiles">',
    ]
    for css, big, small in tiles:
        body.append(
            f'<div class="tile {css}"><b>{escape(big)}</b><span>{escape(small)}</span></div>'
        )
    body.append('</div><h2>What to do</h2><ul class="rec">')
    body += [f"<li>{escape(line)}</li>" for line in plan.recommendation]
    body.append("</ul>")

    body.append("<h2>Expected arrivals per interval</h2>")
    has_band = any(r.demand_high > r.demand for r in rows)
    name = "Expected arrivals" + (" (shaded: 95% range)" if has_band else "")
    band = ([r.demand_low for r in rows], [r.demand_high for r in rows]) if has_band else None
    body.append(
        chart(
            "Expected arrivals per interval with the 95% range",
            [(name, [r.demand for r in rows], "sa", False)],
            ticks,
            band=band,
        )
    )
    body.append("<h2>People on the rota: needed and scheduled</h2>")
    body.append(
        chart(
            "People needed on the rota and people scheduled, per interval",
            [
                ("Scheduled", [float(r.scheduled) for r in rows], "sb", True),
                ("Needed", [float(r.rostered) for r in rows], "sa", True),
            ],
            ticks,
        )
    )
    body.append("<h2>Service level per interval</h2>")
    body.append(
        chart(
            "Service level per interval: simulation, formula and target",
            [
                ("Simulated", [r.sim_sl or 0.0 for r in rows], "sa", False),
                ("Erlang formula", [r.formula_sl for r in rows], "sb", False),
                ("Target", [scn.target_sl] * len(rows), "sc", False),
            ],
            ticks,
            y_format=lambda v: f"{v * 100:.0f}%",
            y_max=1.0,
        )
    )

    peak = rows[plan.peak]
    body.append(f"<h2>What if, at the busiest interval ({escape(peak.label)})</h2>")
    table_rows = []
    pick = None
    for i, m in enumerate(plan.sensitivity):
        if m.servers == peak.agents:
            pick = i
        table_rows.append(
            [
                str(m.servers),
                pct(m.service_level, 1),
                secs(m.mean_wait),
                pct(m.p_wait, 1),
                pct(m.occupancy, 1),
            ]
        )
    body.append(
        _table(
            ["People", "Service level", "Average wait", "Have to wait", "Occupancy"],
            table_rows,
            pick,
        )
    )
    if plan.demand.scores:
        body.append("<h2>Forecast methods, tested on weeks they had not seen</h2>")
        body.append(
            _table(
                ["Method", "Weeks tested", "MASE", "Error, % of volume", "MAPE", "In 95% range"],
                [
                    [
                        s.method,
                        str(s.folds),
                        f"{s.mase:.2f}",
                        "n/a" if s.wape is None else f"{s.wape:.1f}%",
                        "n/a" if s.mape is None else f"{s.mape:.1f}%",
                        pct(s.coverage, 1),
                    ]
                    for s in plan.demand.scores
                ],
                0,
            )
        )
    used = [(k, v) for k, v in plan.roster.counts.items() if v]
    body.append(f"<h2>Shifts ({len(used)} patterns, {plan.roster.people} assignments)</h2>")
    body.append(_table(["Shift (start + length)", "People"], [[k, str(v)] for k, v in used]))
    body.append("<h2>Every interval</h2>")
    body.append(
        _table(
            ["Interval", "Arrivals", "Needed", "On rota", "Scheduled", "Formula SL", "Sim SL"],
            [
                [
                    r.label,
                    f"{r.demand:.0f}",
                    str(r.agents),
                    str(r.rostered),
                    str(r.scheduled),
                    pct(r.formula_sl),
                    pct(r.sim_sl) if r.sim_sl is not None else "n/a",
                ]
                for r in rows
            ],
        )
    )
    note = f" Generated {escape(generated)}." if generated else ""
    body.append(
        "<footer>Made by staffplan. Queueing formulas assume steady arrivals within each "
        f"interval; the simulation does not.{note}</footer>"
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{escape(_csp(), quote=True)}">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="referrer" content="no-referrer">'
        f"<title>{escape(scn.name)} - staffing plan</title><style>{CSS}</style></head>"
        f"<body><main>{''.join(body)}</main></body></html>\n"
    )
