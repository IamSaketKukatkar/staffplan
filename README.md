# staffplan

![CI](https://github.com/IamSaketKukatkar/staffplan/actions/workflows/ci.yml/badge.svg)

**How many people does a team need each hour to keep up with a queue of work,
and what happens if it has fewer?** staffplan answers that in plain English,
from your own history file, and shows its working.

```
You need 21 people working the queue to answer 80% within 20 s (200 arrivals an hour, 5 min 00 s each).
With 30% shrinkage, put 30 on the rota.
With 19 the service level drops from 83% to 59% and the average wait rises from 16 s to 1 min 02 s.
```

It is one Python package with no dependencies. It is for anyone who runs a
team that works a queue: a contact centre, a back-office processing team, a
review or approvals desk, a support inbox.

## Why this exists

Staffing a queue goes wrong in two predictable ways. Staff to the *average*
workload and the team drowns, because work arrives in bursts and a team that
is busy 100% of the time has a queue that never clears. Staff to the *peak*
all day and you pay for people to wait. The right number is in between, it
changes hour by hour, and it is not intuitive: in the example above, two
people fewer (a 10% cut) takes the service level from 83% to 59%.

The maths for this is a century old (the Erlang formulas), but spreadsheet
versions break on large teams, ignore the fact that the forecast is a guess,
and cannot say what a busy hour does to the hour after it. staffplan does the
formulas properly, checks them with a simulator, tests its own forecasts on
weeks it has not seen, and tells you which numbers to trust.

## What question does each command answer?

| You ask | Command |
| --- | --- |
| How many people do I need for this hour's workload? What if I have two fewer? | `staffplan erlang` |
| Work is reviewed and some of it comes back. How many people at each stage? | `staffplan pipeline` |
| How busy will next week be, hour by hour, and how far can I trust that? | `staffplan forecast` |
| How long do tasks really take, and how variable is that? | `staffplan fit` |
| What actually happens over a day with priorities, deadlines and different skills? | `staffplan simulate` |
| What is the cheapest set of shifts that covers the people I need? | `staffplan schedule` |
| We have a pile of 4,000 items. Will we clear it by the deadline? How many people to be 90% sure? | `staffplan backlog` |
| Give me the whole plan for next week as a report. | `staffplan plan` |
| What if volume is 10% higher, or tasks take longer, or two people are off? | `staffplan whatif` |

## Quick start

Needs Python 3.11 or newer. Nothing else is installed.

```
git clone https://github.com/IamSaketKukatkar/staffplan.git
cd staffplan
python -m venv .venv
.venv/bin/pip install -e .          # Windows: .venv\Scripts\pip install -e .

staffplan erlang --arrivals-per-hour 200 --aht 300 --shrinkage 0.3
staffplan plan examples/scenario_311.toml --html plan.html
```

`--aht` is the average handling time in seconds: how long one task takes one
person. Every command has `--help`, and most take `--json`.

## A worked example on real data

All numbers below come from runs on 24 December 2026 on an Apple M5 laptop
(10 cores, macOS 26.6, Python 3.12.16). The outputs are saved in
[`docs/results/`](docs/results) and the scripts that made them are in
[`scripts/`](scripts).

### The data

* **Source:** NYC Open Data, "311 Service Requests from 2020 to Present",
  dataset `erm2-nwe9`, downloaded from
  <https://data.cityofnewyork.us/resource/erm2-nwe9.csv>. It has one
  row per request made to New York City's 311 line, with the time it was
  created to the second.
* **Slice used:** requests routed to the NYPD (mostly noise and parking
  complaints) created from Monday 3 August 2026 to Sunday 22 November 2026:
  16 whole weeks, **551,832 rows**, 54.6 MB as CSV, downloaded on
  24 December 2026 with `staffplan fetch-311`. No duplicate request keys.
* **Licence:** the dataset's metadata lists no licence. It is published on the
  city's open data portal for public use, and the city's general terms of use
  (<https://www.nyc.gov/main/terms-of-use>) provide it "as is". This project
  only reads it.
* **What is in this repository:** the raw file is too large to commit. The
  repository has the hourly counts derived from it
  ([`examples/nyc311_nypd_hourly.csv`](examples/nyc311_nypd_hourly.csv),
  2,688 rows, 64 KB) and the first 600 raw rows
  ([`tests/fixtures/nyc311_nypd_sample.csv`](tests/fixtures/nyc311_nypd_sample.csv)).
  To get the raw file again:
  `staffplan fetch-311 --start 2026-08-03 --end 2026-11-23 --out nypd.csv`.
* **What is real and what is not:** the arrival times are real. The 311 data
  does not record how long a person spent on each request, so the handling
  time (3 minutes), the target (80% answered within 60 seconds), shrinkage
  (30%) and the occupancy cap (85%) are **scenario inputs chosen for the
  example**. Read the results as "what staffing would this real arrival
  pattern need if each request took three minutes", not as a description of
  how 311 or the NYPD is staffed.

### Step 1. Forecast, and test the forecast

```
$ staffplan forecast examples/nyc311_nypd_hourly.csv
History: 551,832 rows, 16 whole weeks from 2026-08-03, counted every 60 minutes.

Each method forecast a week it had not seen; this was repeated 8 times.
Method              Weeks  MASE  Error % of volume  MAPE   Bias    Inside 95% range
------------------  -----  ----  -----------------  -----  ------  ----------------
seasonal_average    8      0.75  13.5%              14.0%  +1.1    96.9%
seasonal_naive      8      0.98  17.6%              17.6%  -3.6    96.5%
holt_winters        8      1.05  19.0%              19.7%  -13.5   86.6%
moving_average      8      1.72  31.0%              43.0%  -3.6    97.1%
holt_winters_1step  8      2.90  52.2%              57.7%  -101.9  96.9%

Best on unseen data: averaging the same interval over recent weeks (seasonal average), MASE 0.75, total error 13.5% of volume. The simple method beat Holt-Winters (MASE 1.05), so the simple method is the one to use here.
MASE below 1 means better than copying last week was on the training data.
```

**The simple method won.** Averaging the same hour over the last four weeks
beat Holt-Winters, the most sophisticated method here, on every measure.
Holt-Winters was also over-confident: its "95%" range contained the real
value only 86.6% of the time. `holt_winters_1step` is Holt-Winters tuned the
textbook way (to predict the next hour); it is poor at forecasting a week
ahead, which is why the default version is tuned for the week-ahead job
instead. These are results for this implementation on this dataset, not a
general verdict on the method.

### Step 2. The plan

```
$ staffplan plan examples/scenario_311.toml --html plan.html
311 requests routed to NYPD: triage desk, next week

- You need 30 people working the queue from Sat 22:00 to 00:00, which means 43 people on the rota once 30% shrinkage (leave, breaks, training) is allowed for.
- In the busiest interval (Sat 22:00, about 507 arrivals), with 28 instead of 30 the service level drops from 94% to 79% and the average wait rises from 11 s to 34 s.
- The quietest interval is Thu 03:00 (5 people). Staffing every interval at the peak would roster 7,224 person-intervals; following the demand needs 3,166.
- Roster: 481 shift assignments over 182 different shifts, cost 3,200.0 (proved cheapest for these shift lengths); the quick greedy roster would cost 1.4% more.
- Check by simulation (20 runs of the whole period, arrivals changing every interval): service level 88.0% (95% confidence 87.4% to 88.7%), average wait 20 s. The Erlang formula predicted 86.9% for the same roster. Target: 80% within 1 min 00 s.
- Forecast risk: the busiest interval is forecast at 507 arrivals, with a 95% range of 412 to 602. At the top of that range you would need 36 people, not 30.

What if, at the busiest interval (Sat 22:00)

People      Service level  Average wait  Have to wait  Occupancy
----------  -------------  ------------  ------------  ---------
27          61.7%          1 min 12 s    66.4%         93.9%
28          79.0%          34 s          50.7%         90.5%
29          88.7%          19 s          38.1%         87.4%
30 <- plan  94.0%          11 s          28.2%         84.5%
31          96.9%          7 s           20.5%         81.8%
32          98.4%          4 s           14.6%         79.2%
33          99.2%          2 s           10.2%         76.8%
```

(Output shortened: the full report also has a day-by-day table and, in the
HTML version, charts of demand, staffing and service level for all 168
hours. The HTML report from this run is saved as
[`docs/example_plan.html`](docs/example_plan.html).) The plan's 30 people at the peak is more than the 28 or 29 the
service level alone would need, because of the 85% occupancy cap: nobody
sustains being busy 90% of every hour.

### Step 3. Was the plan any good? A test against a week it never saw

The honest test of a plan is a week that was not used to make it.
[`scripts/case_study_311.py`](scripts/case_study_311.py) hides the last week
(16 to 22 November), builds the plan from the first 15 weeks only, and then
replays the hidden week's **real arrival timestamps**, all 35,361 of them,
through the simulator against that plan.

The forecast itself was good: 34,188 requests forecast against 35,361 actual
(3.3% low), hourly error 12.5% of volume, 158 of 168 hours inside the 95%
range, and the peak hour forecast at 514 against an actual 518. And yet:

| Staffing | Judged by | Service level (target 80%) | Hours below 80% |
| --- | --- | --- | --- |
| Plan from the forecast | Erlang formula on the forecast | 87.5% | 0 of 168 |
| Plan from the forecast | Simulation, random arrivals at the forecast rate | 87.5% (86.7 to 88.2) | 13 |
| Plan from the forecast | **Replay of the real week** | **67.2%** (66.5 to 68.0), average wait 6 min 31 s | 63 |
| Plan from the 80th percentile of the forecast range (+17% rota hours) | Replay of the real week | 83.9% (83.5 to 84.2) | 21 |
| Staffing from the real hourly counts (perfect foresight, no cap or shrinkage) | Erlang formula | 86.3% | 0 |
| Staffing from the real hourly counts | Replay of the real week | 84.9% (84.4 to 85.4) | 33 |

Brackets are 95% confidence intervals over 20 simulation runs. Service level
is over the whole week.

What happened to the plan: on Sunday evening the real week had 396 to 408
requests an hour between 19:00 and 21:00 where the forecast said 256 to 319.
The team of 16 to 20 was overloaded, a queue built up, and it was still there
hours later. At Sunday 22:00 the real volume (312) was *below* forecast and
the formula says 91% for that hour taken alone, but the replay gave 0%,
because everyone was still working through the queue from the hours before.

### What a manager should take from this

1. **The plan is only as good as the forecast, and a forecast that is right
   on average is not enough.** A week that came in 3% above forecast overall
   still broke the plan, because the extra volume landed in a few hours. Do
   not staff to the single forecast number. Staffing to the 80th percentile
   of the forecast range cost 17% more rota hours and brought the hidden week
   back above target (83.9%).
2. **When the hourly volume is known, the Erlang formula is close.** With
   perfect foresight the formula said 86.3% and the replay of real arrivals
   gave 84.9%. Real arrivals within an hour looked like the random (Poisson)
   arrivals the formula assumes: the variance-to-mean ratio of per-minute
   counts had a median of 0.99 across the 168 hours.
3. **The weekly figure hides bad hours.** Even with perfect foresight, 33 of
   168 hours fell below 80% in the replay while the formula said none would.
   The formula treats each hour as a fresh start; in reality a hard hour
   hands its queue to the next one.
4. **A simple forecast can beat a clever one.** Check on your own history
   with `staffplan forecast` before trusting either.
5. **Small headcount changes near the edge have large effects.** At the peak,
   going from 30 people to 28 takes the service level from 94% to 79%; one
   more below that and it is 62%.

## Is it correct?

Three independent checks. Details and the saved outputs are in
[`docs/results/`](docs/results).

**1. Erlang formulas against exact arithmetic and published tables.**

* Against exact fractions. [`scripts/make_reference.py`](scripts/make_reference.py)
  computes Erlang B and C from the textbook sums with Python's `Fraction`
  type (no rounding at all), a different method from the package's. Across 70
  cases from 1 to 2,000 servers, the largest relative difference was
  **2.4e-15 for Erlang B and 3.4e-15 for Erlang C**. For Erlang A (6 cases)
  it was 4.4e-16. The textbook formula in ordinary floating point fails
  above 170 servers, because 171! is too large to store; a test confirms
  that and that the package does not.
* Against a published table. Every cell of the 100-row Erlang B and Erlang C
  traffic tables at <https://sites.pitt.edu/~dtipper/2110/erlang-table.pdf>
  was compared with the package's own answer
  ([`scripts/check_erlang_table.py`](scripts/check_erlang_table.py)). Erlang
  B: 1,199 readable cells, 1,140 identical after rounding to the printed
  digits, **all 1,199 within one unit of the last printed digit**. Erlang C:
  1,199 readable cells, 1,136 identical, all 1,199 within one unit. (One cell
  in each table is garbled in the PDF and was skipped.) The differences in
  the last digit look like rounding in the published table. An extract of
  both tables is in `tests/fixtures/` and is checked on every test run.
* Against a published worked example. Table 2 of Garnett, Mandelbaum and
  Reiman (2002), for 50 agents, 48 calls a minute, 1 minute of service and 2
  minutes of patience: Erlang C average wait 20.8 s, 90th percentile 58.1 s,
  queue of 17 and 96% utilisation all reproduced; Erlang A abandonment 3.1%,
  average wait 3.6 s, queue of 3 and 93% utilisation all reproduced. One
  figure differs in the last digit: the 90th percentile of the wait under
  Erlang A is 12.4 s here against 12.5 s printed.

**2. The simulator against the formulas**
([`scripts/validate_sim.py`](scripts/validate_sim.py), ten runs per case).
Where the formulas are exact, the simulation should contain the formula's
value inside its 95% confidence interval about 95% of the time.

* M/M/c (Erlang C), 35 cases: teams of 1, 2, 5, 10, 20, 50 and 100 at 50%,
  70%, 80%, 90% and 95% load, three measures each. **97 of 105 formula values
  (92%) fell inside the simulated 95% interval.** Eight misses where about
  five are expected; with ten runs per case the intervals are themselves rough. The largest difference in
  service level or chance of waiting was 0.8 percentage points. The largest
  difference in average wait was 8.3% (20 people at 80% load: 10.6 s
  simulated against 11.5 s).
* With abandonment (Erlang A), 5 cases up to 100 people and up to 120% load:
  15 of 15 inside the interval.
* Where the formula should *not* match: with lognormal handling times of the
  same average, 50 people at 95% load, the formula says the average wait is
  45 s. The simulation gives 30 s when handling times are steadier than the
  formula assumes (spread cv 0.5), 43 s at cv 1.0 and 93 s at cv 2.0. More
  variable work means longer waits than Erlang C says.

**3. The two exact scheduling methods against each other.** On 300 random
small cases, the minimum-cost-flow solver and the branch-and-bound search
found the same optimal cost in all 300.

## How fast is it?

Measured with [`scripts/bench.py`](scripts/bench.py), best of 5 runs, same
date and machine. Other heavy jobs were running on the laptop at the time
(load average 12 to 17 on 10 cores), so treat these as conservative.

| What | Result |
| --- | --- |
| Simulator, one queue of 20 people | **448,000 events a second** (720,138 events in 1.61 s; median run 419,000) |
| Simulator, two kinds of work, two skill groups, patience, deadlines | 419,000 events a second (median 379,000) |
| Schedule a week (168 hours, 489 possible shifts): greedy | 0.036 s |
| Schedule a week: exact (proved cheapest) | 0.038 s |
| Whole `plan` for the 311 week (backtest, staffing, roster, 20 simulated weeks) | 6.1 s |
| Erlang C for 10,000 servers | 0.7 ms |

**How far is the greedy roster from the best possible?** Measured, not
assumed, against the proved optimum:

* The real 311 week: 1.4% above optimal with 4, 6 and 8 hour shifts at the
  same hourly cost; 2.3% when short shifts cost more per hour; 2.7% with 8
  hour shifts only.
* 200 random week-long demand curves: 3.2% above optimal on average (median
  2.8%, 9 in 10 within 5.1%, worst 9.5%). Greedy never found the optimum.
* 300 small cases where every shift has a break (optimum proved by branch and
  bound): 4.9% above on average, worst 38%. Small rosters make large
  percentages: one extra person on a three-person roster is 33%.

So `plan` uses the exact method whenever shifts are unbroken, and falls back
to greedy only when they have breaks.

## More examples

A work, review and rework pipeline:

```
$ staffplan pipeline --arrivals-per-hour 120 --aht-work 300 --aht-review 120 --aht-rework 240 --rework-rate 0.15
120 new items an hour need 23 people across 3 stages (23 on the rota).
Because 15% of reviews fail, the review stage sees 141.2 items an hour, not 120.
An item takes 8 min 53 s from arrival to done on average, of which 8 min 04 s is hands-on work.
```

A backlog and a deadline:

```
$ staffplan backlog --backlog 4000 --days 15 --productivity 18 --arrivals-per-day 60 --absence 0.1 --find-team
You need 21 people to clear 4,000 items in 15 working days with at least 90% confidence. With 21 the chance is 92.8% (95% range 91.6% to 93.9%, from 2,000 simulated futures).
```

A what-if on the 311 plan:

```
$ staffplan whatif examples/scenario_311.toml --volume +10%
With volume +10% and the same people in every interval, the service level falls from 86.6% to 67.5% and the average wait goes from 22 s to 1 min 04 s. To hold 80% within 1 min 00 s you would need 3,447 rota hours instead of 3,166 (+8.9%).
```

A day with two kinds of work, two skill groups, priorities, deadlines, a
backlog from yesterday and nobody on shift overnight:
`staffplan simulate --config examples/sim_multiskill.toml`.

## Your own data

**History** is a CSV with one row per task and a column holding the time it
arrived (named `created_date`, `timestamp`, `arrived_at`, `created_at`, `start_time`
or `time`; or pass `--time-column`). Pre-counted rows work too if there is a `count`
column. Rows whose time cannot be read are skipped and counted in the output.

**A scenario** is a small text file. This is the whole of
[`examples/scenario_311.toml`](examples/scenario_311.toml):

```toml
name = "311 requests routed to NYPD: triage desk, next week"

[demand]
history = "nyc311_nypd_hourly.csv"
forecast = "auto"            # test the methods and use the best

[service]
aht_seconds = 180            # scenario input: 3 minutes to triage one request
distribution = "lognormal"   # used by the simulation check
aht_cv = 1.0
target_service_level = 0.80
target_seconds = 60
max_occupancy = 0.85
shrinkage = 0.30             # leave, breaks, training

[shifts]
lengths_hours = [4, 6, 8]
cost_per_hour = 1.0

[simulation]
replications = 20
seed = 1
```

Without history, give the expected arrivals directly:
`per_interval = [0, 0, 5, 20, 60, ...]` (see
[`examples/scenario_day.toml`](examples/scenario_day.toml)).

**Outputs** from `plan`: the terminal report, `--json` (or `--out-json FILE`),
`--csv FILE`, `--md FILE`, `--html FILE`. Use `-` as the file name to write to
standard output. The HTML report is a single file with its charts drawn
inline; it loads nothing from the internet and runs no scripts.

## How it works

The short version; [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md) explains every
file.

1. **Forecast** next week's arrivals per hour from history. Four methods are
   scored on past weeks they were not shown; the best is used.
2. **People per hour.** For each hour, the smallest team that meets the
   service level (Erlang C, or Erlang A if customers give up), then more if
   needed to respect the occupancy cap, then divided by (1 - shrinkage) to
   get the number on the rota.
3. **Shifts.** The cheapest set of shifts that covers the rota requirement in
   every hour.
4. **Check.** Simulate the whole week with those shifts, arrivals changing
   every hour and queues carrying over, 20 times, and report the service
   level with a confidence interval next to what the formula predicted.
5. **Explain.** Write the recommendation, the what-if table and the forecast
   risk in sentences.

## Design decisions

* **No dependencies.** The formulas, simulator, forecasting and solvers are
  written from scratch on the Python standard library. It installs anywhere
  and every step can be read. The cost is speed: a compiled simulator would
  be many times faster.
* **Stable formulas.** Erlang B is computed with the recursion
  `1/B(n) = 1 + (n/a) / B(n-1)` and Erlang C from Erlang B, so there are no
  factorials or large powers to overflow. Erlang A sums its queue states in
  logarithms.
* **Two meanings of "average wait" are kept apart.** With abandonment, the
  average wait of *answered* customers (ASA) and of *everyone* differ. Both
  are reported. This was found by comparing with the published example,
  which uses the first.
* **The simulator is deterministic.** One seed, one event order, no reliance
  on dictionary order or the clock. The same scenario gives the same report
  on any machine, so a plan can be reproduced and a test can assert exact
  values.
* **Forecast methods compete, and the report says who won.** Including when
  the winner is the simplest one.
* **Exact scheduling where it is cheap.** For unbroken shifts the covering
  problem turns into a minimum-cost flow, which has whole-number optimal
  solutions, so the roster is provably cheapest in milliseconds. For shifts
  with breaks there is a greedy method, and a branch and bound that can
  prove the optimum only for small cases; it says so when it runs out of
  steps instead of pretending.
* **Honest exit codes.** `plan`, `erlang --agents`, `simulate --target-sl`,
  `backlog --team` and `whatif` exit with 1 when the target is missed, so the
  tool can gate a script.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success, and the target (if one was checked) is met |
| 1 | The run worked, but the staffing checked misses its target |
| 2 | Usage or input error: bad option, missing or unreadable file, invalid value |
| 130 | Interrupted with Ctrl-C |

Errors are one plain line on standard error, for example
`staffplan: error: scenario file not found: plan.toml`.

## Limitations

* **Erlang assumptions.** The formulas assume arrivals are random at a steady
  rate within each interval, handling times follow an exponential curve,
  everyone can do every task, and each interval starts fresh. Real handling
  times are usually more variable than that, and the check above shows waits
  can be double what Erlang C says when they are. The simulation check in
  `plan` relaxes these assumptions; the per-hour staffing numbers do not.
* **Erlang A assumes patience is exponential** and needs a patience figure
  that most teams have to estimate.
* **Forecasts are uncertain** and this one knows nothing about holidays,
  weather, campaigns or outages. It needs at least two whole weeks of history
  and at least five to test the methods. The worked example shows a plan
  missing its target in a week the forecast got 3% wrong overall. The
  prediction ranges assume errors are roughly bell-shaped.
* **No labour rules.** The scheduler does not know about maximum weekly
  hours, minimum rest between shifts, days off, contracts or preferences. It
  says how many people are needed on each shift pattern, not which named
  person works when.
* **Shifts in `plan` cannot run past the end of the period**, so the last
  hours of Sunday night are covered by shifts that start earlier. The
  `schedule` command has `--wrap` for a repeating day.
* **Shifts with breaks are not solved exactly at full size.** Greedy only,
  with the measured gap above.
* **Single site, single queue in `plan`.** Multiple skills, priorities and
  deadlines exist in `simulate` but `plan` staffs one pooled team.
* **Shrinkage is a flat percentage** in every interval.
* **The real-data example has one hidden week.** That is one sample, not a
  study. Its handling time and targets are scenario inputs, not measurements.
* **Speed.** Pure Python: fine for a week of a 50-person team in seconds, not
  for simulating a 5,000-seat operation thousands of times.
* **Tested on macOS** with Python 3.12 on the date above. The CI workflow
  also runs Linux and Windows on Python 3.11 to 3.13.

## Project layout

```
staffplan/
  erlang.py     Erlang B, C and A; staffing; sensitivity
  pipeline.py   work -> review -> rework staffing
  sim.py        discrete-event simulator, replications, confidence intervals
  data.py       read history CSVs; fit handling times
  forecast.py   four forecasting methods and the rolling backtest
  schedule.py   greedy, minimum-cost flow and branch-and-bound scheduling
  backlog.py    backlog burn-down and deadline risk
  scenario.py   scenario TOML files
  simfile.py    simulation TOML files
  plan.py       the full plan and what-ifs
  report.py     formatting, CSV, JSON and safe file writing
  render.py     terminal, Markdown and CSV views of a plan
  html.py       self-contained HTML report with inline SVG charts
  fetch.py      download public NYC 311 data
  cli.py        command line
scripts/        reference values, validation, benchmark, case study
examples/       scenarios and the real hourly counts
tests/          311 tests; fixtures include real data and published tables
docs/           WALKTHROUGH.md and saved results
```

## Running the tests

```
.venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest -q
```

The tests never use the network; downloads are tested with a fake server.

If `fetch-311` reports a certificate error on macOS, Python is not finding
the system's trusted certificates. Point it at a certificate bundle with the
`SSL_CERT_FILE` environment variable. staffplan never turns certificate
checking off.

## Sources

Each link was opened while building this, on 24 December 2026.

* Erlang B and C formulas and the recursion for Erlang B: "Erlang (unit)",
  Wikipedia, <https://en.wikipedia.org/wiki/Erlang_(unit)>.
* Gans, N., Koole, G. and Mandelbaum, A. (2003). "Telephone Call Centers:
  Tutorial, Review, and Research Prospects." *Manufacturing & Service
  Operations Management* 5(2), 79-141.
  <https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/Gans-Koole-Mandelbaum-CCReview.pdf>.
  Used for: Erlang C as the standard model applied to half-hour or hour
  intervals and what that assumes (sections 3.2 and 4.3), abandonment and
  Erlang A (4.2), and shift scheduling as a set-covering problem that becomes
  easy when shifts have no breaks (4.5).
* Garnett, O., Mandelbaum, A. and Reiman, M. (2002). "Designing a Call Center
  with Impatient Customers." The authors' version at
  <https://aviman.technion.ac.il/files/References/abandon02.pdf> was the one
  read; Table 2 is the worked example reproduced above. (The publisher's page
  for the journal version returned "403 Forbidden" and was not read.)
* Hyndman, R.J. and Athanasopoulos, G. (2021). *Forecasting: Principles and
  Practice*, 3rd edition. Holt-Winters: <https://otexts.com/fpp3/holt-winters.html>.
  MASE, MAPE and rolling-origin testing: <https://otexts.com/fpp3/accuracy.html>.
  Prediction interval formulas: <https://otexts.com/fpp3/ets-forecasting.html>.
* Erlang B and C traffic tables: <https://sites.pitt.edu/~dtipper/2110/erlang-table.pdf>.
* NYC 311 data: <https://data.cityofnewyork.us/resource/erm2-nwe9.csv>;
  metadata at <https://data.cityofnewyork.us/api/views/erm2-nwe9.json>.
* A call-centre dataset with real handling times (the Technion SEE lab's
  call-centre data) would have been a better fit for the handling-time
  side. Its site did not load on 24 December 2026, so it was not used.

## Licence

MIT. See [LICENSE](LICENSE).
