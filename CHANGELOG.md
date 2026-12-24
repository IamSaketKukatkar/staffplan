# Changelog

## 0.1.0 - 2026-12-24

First version.

* Erlang B, Erlang C and Erlang A, computed with recursions that stay accurate
  for teams of any size; staffing with shrinkage and an occupancy cap; a
  work, review and rework pipeline.
* A seeded discrete-event simulator: arrival rates that change every interval
  or a replay of real timestamps, lognormal handling times, priorities,
  patience, deadlines, groups with different skills, a backlog carried
  through hours with nobody on shift, and routing between stages.
* Forecasting: seasonal naive, seasonal average, moving average and
  Holt-Winters, compared with a rolling backtest (MASE, MAPE, coverage of the
  95% range).
* Shift scheduling: a greedy heuristic, an exact minimum-cost-flow solver for
  unbroken shifts and branch and bound for small cases with breaks.
* Backlog burn-down: the chance of clearing a backlog by a deadline and the
  team needed for a chosen confidence.
* `plan` and `whatif` commands with terminal, JSON, CSV, Markdown and
  self-contained HTML output.
* `fetch-311` to download public NYC 311 data for the worked example.
