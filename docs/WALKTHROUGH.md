# Walkthrough

How staffplan works, file by file, in the order a plan flows through it:
history -> forecast -> people per hour -> shifts -> check by simulation ->
report. Each section says what the file is for, the key functions, and the one
idea worth being able to explain out loud.

Words used throughout:

* **AHT** (average handling time): how long one task takes a person, in seconds.
* **Offered load**, in erlangs: arrivals per second x AHT. "12 erlangs" means
  12 people's worth of work if nobody ever waited and nobody was ever idle.
* **Service level**: the share of tasks picked up within a target time, for
  example "80% within 20 seconds".
* **ASA** (average speed of answer): the average wait of the tasks that were
  picked up.
* **Occupancy**: the share of time people on the queue are busy.
* **Shrinkage**: the share of paid time people are *not* on the queue (leave,
  breaks, training, meetings). With 30% shrinkage, 21 people on the queue
  means 30 on the rota.

## 1. `erlang.py`: the queueing formulas

### Erlang B, the building block

`erlang_b(servers, load)` is the chance that an arrival finds everyone busy
when there is no waiting room. The textbook formula is

```
B = (load^n / n!) / (1 + load + load^2/2! + ... + load^n/n!)
```

`load^n` and `n!` are both astronomically large for big teams. In floating
point, `171!` is already too big to store, so the textbook formula crashes
for any team over 170 people. The function uses a recursion instead:

```python
inverse = 1.0
for n in range(1, servers + 1):
    inverse = 1.0 + inverse * n / load
return 1.0 / inverse
```

It follows from dividing the formula for `n` servers by the one for `n - 1`:
`1/B(n) = 1 + (n / load) * 1/B(n-1)`, starting from `1/B(0) = 1`. Every
number in the loop is a ratio of similar-sized things, so nothing overflows,
and each step only adds and multiplies positive numbers, so rounding errors
do not grow. If `inverse` does reach infinity (a huge team with almost no
work), `1/inf` is `0.0`, which is the right answer.

### Erlang C from Erlang B

`erlang_c` is the chance an arrival has to wait when there *is* a queue and
nobody gives up (the M/M/c model). It does not need its own sum:

```python
rho = load / servers
return blocking / (1.0 - rho * (1.0 - blocking))
```

So Erlang C inherits Erlang B's stability. `mmc()` then gives everything a
manager asks for, each a one-line formula once the chance of waiting `C` is
known. With `spare = (servers - load) / aht` (how fast the queue drains when
everyone is busy):

* average wait = `C / spare`
* service level within T seconds = `1 - C * exp(-spare * T)`
* queue length = `C * load / (servers - load)`

If `load >= servers` the queue grows forever; the function says so
(`stable=False`, infinite wait) instead of returning a nonsense number.

### Erlang A: people give up

`erlang_a` adds patience: each waiting customer leaves after a random time
(exponential, with a mean you provide). There is no short closed formula.
The states are "n in the system", and the chance of each state relative to
its neighbour is a simple ratio:

* below `servers` busy: same ratios as Erlang B, so their total (relative to
  "exactly all busy") is `1/B - 1`. That reuses the stable recursion.
* above: each extra person waiting multiplies the weight by
  `arrival_rate / (servers/aht + j/patience)`. `_queue_weights` adds these up
  **in logs** and rescales by the largest, because in a badly overloaded
  queue the raw weights overflow.

The two less obvious results:

* **Service level.** Someone who arrives to find `j` people waiting gets
  served after `j + 1` "departures from ahead", and the rate of those is
  `servers/aht + k/patience` with `k` going from `j` down to 0. That is the
  same as waiting for the `(j+1)`-th of `x + j` identical exponential clocks
  to ring, where `x = servers * patience / aht`. Order statistics of
  exponentials have a Beta distribution, so the chance of being served within
  T is an incomplete beta function: `x/(x+j+1) * I_u(j+1, x+1)` with
  `u = 1 - exp(-T/patience)`. `beta_inc` computes it with the standard
  continued fraction. This works when `x` is not a whole number too.
* **ASA of those answered** uses the same idea: given `j` ahead, the expected
  wait of someone who is served is `patience * (1/(x+1) + ... + 1/(x+j+1))`.

Tests check these against a completely different method (section 12).

### Staffing

`required_agents` finds the smallest team that meets the service level, then
adds people until the occupancy cap is respected, then divides by
`1 - shrinkage` and rounds up (`rostered_for`). Service level only improves
with more people, so it uses doubling and then bisection: about 2*log2(n)
formula evaluations instead of n. The result says which rule set the number
(`binding`: "service level" or "occupancy cap"), because a manager will ask.

`sensitivity` is the what-if table: the same metrics for a few people fewer
and a few more.

## 2. `pipeline.py`: work, review, rework

One function of bookkeeping, `visits(review_fraction, rework_rate)`: if a
share `q` of finished work is reviewed and a share `r` of reviews fail and
come back after rework, an item is reviewed `q / (1 - r)` times and reworked
`q * r / (1 - r)` times on average (a geometric series: once, plus again
after each failure).

`plan_pipeline` multiplies the arrival rate by those numbers and staffs each
stage with `required_agents`. Treating each stage as its own Erlang C queue
is exact when handling times are exponential (the Jackson network result),
and the test `test_rework_loop_matches_the_pipeline_formula` checks it against
the simulator, where the routing really happens task by task.

## 3. `sim.py`: the discrete-event simulator

The formulas describe one steady hour with one kind of work. The simulator
has none of those limits.

**How a discrete-event simulation works.** Nothing happens between events, so
the clock jumps from one event to the next. Events here are: a task arrives,
a task is finished, a waiting customer gives up, an interval boundary is
reached (headcount changes).

* Arrivals are generated up front (`generate_arrivals`) or supplied as exact
  timestamps (a replay of real data), then sorted. Inside an interval the
  rate is constant, so gaps between arrivals are exponential; restarting the
  draw at each interval boundary is exact because the exponential has no
  memory.
* Everything else goes in a heap (`heapq`) ordered by time. Each entry is
  `(time, sequence number, kind, a, b)`. The sequence number breaks ties in
  a fixed order, which is part of what makes runs reproducible.
* The main loop compares the next arrival with the top of the heap and
  handles whichever is earlier.

**Choosing who does what.**

* When a task arrives, `groups_for[class]` lists the groups that can take
  it, least-skilled first. So a specialist is used before someone who can do
  everything, keeping the flexible person free.
* When a person becomes free, `next_task` looks at the head of each queue
  that person can serve and takes the most urgent class (lowest `priority`
  number), oldest first within the same priority.
* Giving up is handled lazily: when a task joins the queue an "abandon"
  event is scheduled; if the task has been picked up by then, the event does
  nothing. Queues may contain tasks that already left; they are skipped when
  they reach the front.
* At an interval boundary the headcount changes. If it went down, nobody is
  interrupted: people finish their current task and are not given another.
  If it is zero (a night with nobody on shift), the queue simply waits, which
  is how a backlog is carried from one day to the next.
* `routes` on a class send finished work on to another class with a given
  probability (work -> review -> rework -> review).

**What is measured.** Per class: arrived, answered, answered within target,
gave up, completed, missed deadline, still waiting at the end, waits. Per
interval: the same, plus the queue length at the end. Per group: busy time
divided by paid time.

**Determinism.** One `random.Random(seed)` drives everything, events are
ordered by `(time, sequence)`, and nothing depends on dictionary order or
wall-clock time. The same configuration and seed give the same result on any
machine (`test_same_seed_gives_identical_results`).

**Replications and confidence intervals.** One run is one sample. `replicate`
runs seeds `seed, seed+1, ...` and `estimate` reports the mean with a 95%
interval using Student's t (a small table for up to 30 degrees of freedom).

## 4. `data.py`: reading history

`load_history` reads a CSV with one row per task (or pre-counted rows with a
`count` column) and counts arrivals per interval. It finds the time column by
name, accepts a byte-order mark and Windows line endings, skips rows whose
time cannot be read and reports how many, and refuses the file if more than
half the rows are unreadable (that usually means the wrong column).
`whole_weeks=True` trims the series to start on a Monday and end on a Sunday,
which is what a weekly pattern needs.

`fit_lognormal` fits a lognormal to durations by maximum likelihood (the mean
and standard deviation of the logs) and reports the largest gap between the
data and the fitted curve (the Kolmogorov-Smirnov distance), so "it fits" is
a number, not a feeling.

`load_arrival_times` returns exact arrival times for a period, for replaying
real arrivals through the simulator.

## 5. `forecast.py`: forecasting and the backtest

Four methods:

* `seasonal_naive`: next Tuesday 10:00 = last Tuesday 10:00.
* `seasonal_average`: the average of the last four Tuesdays at 10:00.
* `moving_average`: a flat line at the recent average. Included as the
  method that ignores the daily pattern, to show what that costs.
* `holt_winters`: keeps a level, a trend and a seasonal value per slot, each
  updated by exponential smoothing (`_hw_run` is the textbook additive
  recurrences). `fit_holt_winters` picks the three smoothing weights by a
  coarse grid then one-parameter-at-a-time refinement.

Two things about Holt-Winters learned from real data:

* The textbook way to choose the weights minimises the error of forecasting
  the **next interval**. For hourly data that picks a level that chases the
  last few hours, which is the wrong starting point for a forecast 168 hours
  long. `holt_winters` therefore tunes for the horizon it will be used at
  (the squared error of week-ahead forecasts made at each week boundary).
  The textbook version is kept as `holt_winters_1step` so the backtest can
  show the difference.
* The fit also tries "no trend at all" and keeps it if it does better.

`backtest` is the honest part. It stands at a past week boundary, forecasts
the next week using only earlier data, scores it, moves forward one week and
repeats (a rolling forecasting origin). Scores:

* **MASE**: the average error divided by the average error of "copy last
  week" on the training data. Below 1 means better than that simple rule.
  Unlike MAPE it does not blow up when an hour has few or zero arrivals.
* **MAPE** and total error as a share of volume, because managers ask for a
  percentage. Hours with zero arrivals are left out of MAPE and counted.
* **Coverage**: how often the real value fell inside the 95% range. If a
  "95%" range only covers 85%, it is too narrow, and the table says so.

`verdict` writes the conclusion in a sentence, including "the simple method
beat Holt-Winters" when that is what happened.

## 6. `schedule.py`: shifts

The problem: each interval needs at least `required[t]` people; each shift
covers some intervals and has a cost; choose how many people to put on each
shift at the lowest total cost. This is a set-covering integer programme.

* `greedy`: repeatedly add the shift that covers the most still-missing
  intervals per unit cost, then `_prune` removes any shift that is no longer
  needed. Works for any shift shape; not guaranteed cheapest.
* `exact_flow`: when every shift is one unbroken block, subtracting each
  interval's equation from the next leaves every shift in exactly two
  equations (+1 where it starts, -1 just after it ends). That is a network
  flow problem: time points are nodes, a shift is an arc from "just after it
  ends" back to "where it starts" with its cost, surplus is a free arc
  forward in time. Flow problems with whole-number demands have whole-number
  optimal solutions, so the answer is exact with no rounding. It is solved by
  sending flow along the cheapest path repeatedly (Dijkstra, with node
  potentials so adjusted costs stay non-negative).
* `branch_and_bound`: for shifts with breaks or that wrap past the end, where
  the flow trick does not apply. Take the first under-covered interval; some
  shift covering it must be added; branch on which. A shift passed over at a
  branch is banned deeper in that branch, so the same roster is never built
  twice in a different order. Branches are cut when cost so far plus a lower
  bound cannot beat the best roster found. It reports `optimal=False` if it
  hits its step limit.

Having two exact methods is useful: on small cases they must agree
(`test_two_exact_methods_agree_on_random_cases`), and the flow solver lets the
README report the greedy heuristic's real gap on a full week.

## 7. `backlog.py`: will we clear the pile by the deadline?

`simulate_backlog` plays out thousands of possible futures day by day. Each
day some people are absent, each person present finishes a random number of
items, new items arrive, and the backlog moves. The share of futures that
reach zero by the deadline is the probability, reported with a Wilson
confidence interval (`wilson`), which behaves well near 0% and 100%.
`headcount_for` searches for the smallest team that reaches the confidence
asked for. For teams over 30, the sum of individual outputs is drawn from a
normal distribution (central limit theorem) instead of person by person; a
test checks the two agree where they meet.

## 8. `scenario.py` and `simfile.py`: inputs

Both read TOML with `tomllib` and check every value: unknown keys are errors
(a typo should not be silently ignored), numbers have ranges, and every
message names the key. `Scenario` is a frozen dataclass; `changed()` returns a
copy, which is how what-ifs are made.

## 9. `plan.py`: putting it together

`make_plan` is the whole pipeline in order:

1. `build_demand`: forecast next week from history (running the backtest and
   choosing the best method when `forecast = "auto"`), or take the numbers
   given in the scenario.
2. `staff_intervals`: `required_agents` for every interval.
3. `build_roster`: shifts that cover the rota requirement (exact when shifts
   are unbroken, greedy otherwise).
4. People actually on the queue = scheduled x (1 - shrinkage), rounded down.
5. `check_by_simulation`: simulate the whole period with arrivals changing
   every interval and those people. This catches what step 2 cannot see:
   queues left over from one interval spill into the next.
6. `_recommend`: the plain-English lines, including "with 2 fewer the service
   level drops from X to Y".

`what_if` keeps today's staffing fixed, changes volume, handling time,
headcount, shrinkage or patience, and reports the damage and what it would
take to restore the target.

## 10. `report.py`, `render.py`, `html.py`: output

* `report.py`: small helpers. `csv_cell` puts an apostrophe in front of text
  that starts with `= + - @` so a spreadsheet shows it instead of running it
  as a formula (real numbers are left alone). `write_text` writes to a
  temporary file and renames it, so a crash never leaves half a report; `-`
  means standard output. `to_json` writes `null` for infinity and NaN, which
  JSON does not have.
* `render.py`: the terminal, Markdown and CSV views.
* `html.py`: one self-contained page with inline SVG charts. No JavaScript.
  All text is escaped. The Content-Security-Policy is `default-src 'none'`
  with the stylesheet allowed by its SHA-256 hash, so nothing else can load
  or run even if hostile text got into the page.

## 11. `fetch.py` and `cli.py`

`fetch.py` downloads NYC 311 data for the example: https only, one allowed
host, redirects refused, a timeout, a size cap per response, at most five
attempts with exponential backoff, `Retry-After` honoured (capped at 60 s),
and the agency name checked against a strict pattern before it goes into the
query. The file is written under a temporary name and renamed at the end.

`cli.py` is argparse. Every number is validated where it is parsed, so a bad
value gives one line on stderr and exit code 2. Expected failures raise
`StaffplanError` and are printed the same way; a traceback would mean a bug.

## 12. How correctness is checked

* **Exact arithmetic.** `scripts/make_reference.py` computes Erlang B and C
  from the textbook sums using `fractions.Fraction` (no rounding at all), and
  Erlang A by building the chain of states with Fractions. The package uses
  a different method (recursions and log-space sums in floating point). The
  tests require agreement to 12 significant digits for B and C and 10 for A,
  up to 2,000 servers.
* **Published tables.** An extract of a published Erlang B and Erlang C
  traffic table is in `tests/fixtures/`; every readable cell must match to
  within one unit of its last printed digit.
* **A published worked example.** Table 2 of Garnett, Mandelbaum and Reiman
  (2002) gives Erlang C and Erlang A results for 50 agents; the tests
  reproduce them.
* **Simulation against formula.** Where the formulas are exact, the
  simulator must agree with them (`scripts/validate_sim.py` for the full
  grid, a smaller version in the tests).

## Five likely interview questions

**1. Why not just use the Erlang C formula from a textbook?**
The textbook form has `load^n / n!`, which overflows a floating point number
above 170 servers, and loses precision before that. I use the recursion
`1/B(n) = 1 + (n/load)/B(n-1)` and get Erlang C from Erlang B. I checked it
against exact rational arithmetic: the largest relative error across 70 cases
up to 2,000 servers was about 3e-15.

**2. If you have the formulas, why write a simulator?**
The formulas assume a steady hour, exponential handling times, one kind of
work and independent hours. Real demand changes hour to hour, an overloaded
hour leaves a queue for the next one, and real teams have priorities and
skills. In my NYC 311 example, staffing each hour to the formula's 80% target
using the true hourly counts gave 84.9% overall when the real arrivals were
replayed, close to the formula's 86.3%, but 33 of 168 hours were below 80%.
The simulator is also how I know the formulas are implemented correctly,
because the two agree where they should.

**3. How do you know the forecast is any good?**
A rolling backtest: forecast each past week using only earlier data, compare
with what happened. I report MASE (error relative to "copy last week") and
how often the 95% range contained the truth. On the 311 data the simple
seasonal average won and Holt-Winters lost, and the tool says that. The
honest limit: one hidden week is one sample, and holidays are not modelled.

**4. Is the roster optimal?**
For shifts without breaks, yes, provably: the covering problem becomes a
minimum-cost flow, which has whole-number optimal solutions. For shifts with
breaks I only have greedy plus a branch and bound that proves optimality on
small cases. I measured the greedy gap against the exact answer instead of
guessing it. It does not handle labour rules (rest between shifts, maximum
hours, days off) or assign named people.

**5. What would you do differently for a real operation?**
Plan against forecast uncertainty instead of the single forecast (my example
shows a plan that looked like 87% on paper delivering 67% in a week that came
in busier on Sunday evening); model handling times from real data; add
breaks and labour rules to the scheduler with a proper integer-programming
solver; and feed actuals back each day to re-plan the rest of the week.
