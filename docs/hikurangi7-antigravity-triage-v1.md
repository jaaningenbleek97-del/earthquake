# Hikurangi-7 — Antigravity review triage (v1)

**Status: research-only triage and a new comparator. No predictor fitted, no issued
card, ledger, model, recipe or schedule touched. No existing result rewritten.**

- Review under test: `data/eval/research/hikurangi7_antigravity_readback/local_earthquake_tests_review_reply.md`
- Triage receipt: `data/eval/research/hikurangi7_antigravity_triage_v1/`
- Comparator receipt: `data/eval/research/hikurangi7_clock_comparator_v1/`
- Scripts: `scripts/research/hikurangi7_antigravity_triage.py`,
  `scripts/research/hikurangi7_clock_comparator_v1.py`
- Tests: `tests/test_hikurangi7_antigravity_triage.py` (7),
  `tests/test_hikurangi7_clock_comparator.py` (11)
- Branch / HEAD at run: `laptop-backup-2026-10-27` / working tree (uncommitted research files)

The archived reply does not record which composer or model tier produced it. **No
finding below is attributed to a model selection**; every claim is tested against
the local code, a saved receipt or a minimal fixture.

## Verdict

All four high-priority concerns reproduce in some form. They are **not equally
relevant to the next Hikurangi experiment**:

| rank | finding | status | effect on the next Hikurangi experiment |
|---:|---|---|---|
| 1 | Outcome clock: occurrence label vs availability closure | **confirmed**, with a real-data count | Blocks any claim that a closed 7-day window was *knowable* at close. A single run-wide `as_of` creates retroactive hits and false misses. This is the only finding that changes how a Hikurangi score must be produced. |
| 2 | `carbon_timing_v2` maturity proxy | **confirmed exactly** | The proxy buys 2 h 14 m, not 48 h, and certifies 2 extra start days. It is not Phase-0's closure rule, so it does not contaminate the Hikurangi label — but it must not be cited as a closure certificate. |
| 3 | Synthetic detection-power oracle | **confirmed** | The published 0.5–1σ floor applies only to a 100 %-prevalence, fixed-14-day, **positive** bump on an isolated-event subsample. It cannot bound a negative, intermittent or variable-lead driver. Do not use it to retire such a driver. |
| 4 | Davidson raw-calendar prefix bound | **confirmed >2 days; the quoted 24 not reproduced** | The raw series is not 2-day-causal (measured 14-day prefix, 16-day information bound), but the issued `+40 d` feature absorbs it. Current holdout alarm is not contaminated; the doc/test claim is still false. |

The two lower-priority review items I could check (`excluded_unavailable_events:
30`, the `MAG_GRACE` tolerance maturity) are either explained or numerically
trivial; see §5.

## 1. Outcome clock — the blocker

### What the review said

> `grade_calls()` applies a **single run-wide `as_of = coverage_end`** … to all
> calls from 2019–2026 rather than `item["end"] + lag` per window … turning a
> late-versioned event in a newly "matured" window into `"miss"` instead of
> `"unknown"`. — review §1.1, Defect 1

That is accurate at the code level: `carbon_grading_v2.grade_calls` sets one
`as_of` for every call (`scripts/research/carbon_grading_v2.py:407-420`), and
`known_catalog` filters the *whole* catalogue by that one cut. The same codebase
also grades a different lane on the **report clock**: `catalog_card._as_reported`
overwrites `observed_at = available_at` before `fresh_hits`
(`src/eqpred/eval/catalog_card.py:58-64`, called from
`scripts/research/carbon_catalog_v2.py:346`).

So the repository contains three defensible-sounding but mutually inconsistent
answers to "was this window a hit?":

1. **Occurrence**, judged at the window's own close (`end + lag`).
2. **Occurrence**, judged with the run's latest `as_of` (carbon-grading v2).
3. **Report time**, window membership by `available_at` (catalog-card lane).

### Isolated fixture

One window `[2020-01-01, 2020-01-08)`, one M5.2 at `2020-01-06 12:00Z`, first
available `2020-02-11 12:00Z` (36 days late):

| scheme | verdict |
|---|---|
| carbon-grading with `as_of` at the window's close | **miss** (event dropped by `known_catalog`) |
| carbon-grading with the run-wide `as_of` after publication | **hit** |
| report-clock membership | **miss** |
| occurrence label + availability certificate (correct) | **unknown** |

The correct answer for a window whose only event was not available by
`end + lag` is **unknown**, not miss and not hit: the event occurred in the
window, but it was not knowable when the window closed. A second fixture pins
the other direction: with `as_of = 2020-01-20` the same window is graded `miss`
even though its maturity reason is `closed`, because `known_catalog` silently
drops the not-yet-available event. That is the review's "miss instead of
unknown" claim, reproduced.

### Real Hikurangi check

On the canonical (version-aware) catalogue, 62 Hikurangi M5+ events from
2019-04-27 to 2026-10-15, v2 first-mainshock labels, 7-day windows:

| basis | graded windows | occurrence positives | rate | report-clock positives | flips |
|---|---:|---:|---:|---:|---:|
| canonical `load_comcat` | 413 | 33 | 7.99 % | 33 | **4** |
| raw parquet `available_at` | 411 | 31 (33 before 2 unknowns) | 7.54 % | 33 | **8** |

- On the raw basis the report clock moves four events across a window edge: 8
  flips = 4 windows lose an occurrence hit and the 4 adjacent windows gain one
  (1.9 % of windows). On the canonical basis it moves two events (4 flips). In
  the wider any-M5+ check (38 positives) the same convention changes 5/38 =
  13.2 % of positives. This is a boundary effect, not a different earthquake
  set.
- On the raw basis, **2 of 33 occurrence positives (6.1 %)** are not certifiable
  at their own close: `us70003uu4` (2019-06-03 17:24, M5.3) and `us60006pm8`
  (2019-12-09 23:58, M5.2) both occur in the last day of their window and have a
  first availability later than `end + 24 h` in that basis. A strict comparator
  returns `unknown`; the naive occurrence label returns `hit`.
- On the canonical basis those two events are pulled to exactly `+24 h` by the
  first-version rule, so the strict check passes. That pass is **not independent
  evidence**: the closure lag and the availability model are both
  `REPORT_DELAY_HOURS`. The raw basis is the only check here that can fail, and
  it does.

### Corrected comparator (new, versioned, research-only)

`scripts/research/hikurangi7_clock_comparator_v1.py`:

- strict half-open UTC windows, `[start, start + 7 d)`, start inclusive;
- **occurrence clock** (`observed_at`) for label membership;
- **predictor availability** (`available_at <= start`) reported separately and
  never used to move the label;
- **certification**: `queried_through >= end + 24 h`, and a positive window must
  have at least one in-window mainshock with `available_at <= end + 24 h`;
  otherwise `unknown` with a reason (`late_first_availability`,
  `frontier_before_window_close`, or `uncertified_input`);
- **fail closed** if `queried_through`, `available_at` or the catalogue is
  missing; no availability time is invented;
- both availability bases are written, because the raw column and
  `load_comcat` disagree on **18,027 of 301,630 events** (max 816 h).

Receipts: `results.json`, `windows.csv`, `windows_raw_basis.csv`,
`execution.log`, `tests_green.log`, `tests_red.log`.

This is a comparator, not a replacement verdict. It does not write a new label
into `data/eval` or change Phase 0.

### Effect on baseline certification

Phase 0's closure rule is **already the right clock**:

> `window_end + 24 h ≤ queried_through` — `docs/hikurangi7-phase0.md` §1, and
> `closed_mask()` in `scripts/research/hikurangi7_phase0.py:198-201`.

It correctly refuses to use the last event as coverage, unlike
`carbon_grading_v2.catalog_coverage`, which takes
`coverage_end = min(observed_at_max, queried_through)` (lines 197-206). With the
last event ~1.2 h before the frontier this costs nothing today, but on a quiet tail
it discards up to the full gap. Phase 0's **labels** are occurrence labels and
its **closure** is a query-frontier test; that combination is the one the
comparator formalises. What Phase 0 does not certify is per-event first
availability, and the comparator shows that this is the residual gap: 2 of 33
occurrence positives fail it on the raw basis.

The Phase-0 base rate is not overturned: 33/413 = 7.99 % (canonical) and
31/411 = 7.54 % (raw) are within about one standard error of the reported
2020–2026 7.22 % / 1990–2026 7.01 % range. The 2 downgraded windows change
their *status*, not the rate, and they cannot move the NO-GO power verdict.

## 2. Canceling maturity proxy

### What the review said

> `available_end = available.max()` = **`2026-12-04T15:46:03Z` (nearly 44 hours
> in the future!)** … `conservative_end = available_end - 2.0d` =
> **`2026-12-02T15:46:03Z`** … leaving **only 2 h 14 m** of buffer — review §3.1

Reproduced from the saved `timing_masks.json`:

| quantity | value |
|---|---|
| `effective_end` (query frontier) | `2026-12-02T18:00:22Z` |
| `available_end` | `2026-12-04T15:46:03Z` |
| `available_end − effective_end` | **45.76 h in the future** |
| `conservative_end` | `2026-12-02T15:46:03Z` |
| buffer before the frontier | **2.24 h** |
| intended lag | 48 h |
| `mature_days` legacy / conservative | **22,952 / 22,952** |

The algebra is exact: `max(observed + lag) − lag = max(observed)`. A synthetic
fixture with a 2-day delay reproduces `conservative_end == max(observed)` and a
**0.0 h** buffer. The tie is calendar flooring: both bounds fall on the same
UTC day, so the 30-day window count is identical. The review's "guaranteed tie"
is correct.

The corrected rule, using the successful-query frontier, certifies **22,950**
days rather than 22,952 — the bug overstates maturity by **2 start days**. Small
in a 63-year record, but it is the difference between "we waited for the
reporting lag" and "we waited for the last event's timestamp".

### Effect

This is not Phase-0's rule and does not touch the Hikurangi label. It matters if
the Davidson/SPF battery is cited as a closed replay: the replay's own
`maturity` string says `max(available_at) − measured publication lag`, which is
not a bound. The Hikurangi comparator uses `queried_through + 24 h` instead.

## 3. Davidson prefix / change bound

### What the review said

> `significant_windows()` sets `lo, hi = max(0, idx - half), min(n, idx + half +
> 1); on[lo:hi] = True` … writing **backward** `14` days before `idx` … Combined
> with `i+2`, raw-calendar lookahead is up to **~24 days** — review §1.2, Defect 2

Code confirmed: `src/eqpred/features/davidson.py:176-178` and `192-194` write
`on[idx-half : idx+half+1]`, and `_local_extrema` reads `values[i-2:i+3]`.

Minimal fixture (daily SPF, one loud peak, average field held constant to
suppress the separate un-gated average-reversal branch):

| cut | measured prefix lookahead |
|---|---:|
| at the peak | **14 days** |
| peak − 1 d | 13 |
| peak − 3 d | 11 |
| peak − 5 d | 9 |
| peak − 9 d | 5 |
| peak − 15 d | 0 |

- The **2-day structural bound is false**. A flag on day `t` can be set by a peak
  14 days later; the information bound is 16 days (`14 + 2`).
- The review's **~24 days is not reproduced**. 24 is a plausible upper bound if
  the 15-day SPF interpolation is additive to the 14-day backward write, but
  this fixture measures 14 (prefix) / 16 (information). I did not construct a
  case that reaches 24; treat 24 as unverified and 16 as the local lower bound.
- The **issued series is still causal**: truncating raw SPF at `cut − 40 d`
  leaves every issued flag up to `cut` unchanged (`differing_days = 0`). The
  measured slack is 26 days (40 − 14); the information slack is 24 days
  (40 − 16). The quoted **38 days is wrong** either way.

Saved `battery_v2.json` shows why the existing test passed: the three chosen
cuts (`2019-06-01`, `2022-01-01`, `2025-01-01`) all report
`max_lookahead_days: 0`. Those dates are quiet; the test never places a cut
within 14 days after a loud peak. The doc's sentence "no flag on day *t* reads
data after *t* (proved by the prefix test)" (`docs/carbon-timing-v2.md:141-146`)
is therefore not proved by the test it cites. The narrower true statement is:
**the issued `+40 d` feature is causal; the raw calendar is not.**

### Effect

No contamination of the current holdout alarm or of any feature in
`data/features/global_daily.parquet`. A future experiment that uses the *raw*
`spf_significant_window` (unshifted) would leak up to 16 days and must not.

## 4. Synthetic detection-power oracle

### What the review said

> Because `refute_edge` is one-sided (`auroc < 0.5 -> "inverted"`), even a
> `100%`-prevalence `-5σ` negative precursor has **0% recovery** under this
> oracle. — review §3.2

Confirmed at code level (`scripts/research/causal_refute.py:131-137`) and with a
fixture: a perfect `+1σ` bump SURVIVES (`AUROC 1.0`); the same bump with
negative polarity is `refuted` / `inverted` (`AUROC 0.0`), recovery 0/1.

Two further idealisations are confirmed:

- **Isolated-event selection.** `select_nonoverlapping` drops an event whose
  support overlaps an earlier kept event. Fixture: 5 of 7 clustered events
  dropped. Saved receipt: Global `203/491 = 41.3 %`, Hikurangi `27/143 =
  18.9 %`, Alpine `5/52 = 9.6 %`, Kermadec `27/136 = 19.9 %`. The surviving
  sample is selected for isolation, so the measured floor is a floor for
  isolated mainshocks, not for the catalogue.
- **100 % prevalence / fixed lead.** Saved params: `lead_days = 14.0`,
  `fwhm_days = 7.0`, every injection uses the same lead (`detection_power_v2.py:
  517`, `571`). Fixture: holding all 8 event labels and thinning the bump to
  50 % and 25 % of events drops AUROC from 1.000 to 0.743 to 0.620 and the
  battery moves from SURVIVED to `refuted` (`surrogate`). An intermittent
  precursor is therefore invisible at the same amplitude that is recovered at
  100 % prevalence.

The review's own qualifier is the important one: these results establish a
software power conditional, not physical evidence and not prospective skill.
Its "so the driver refutations are not vacuous" (`docs/detection-power-oracle-v2.md:108-110`)
is true only for positive, 100 %-prevalence, fixed-lead precursors. For the
negative-polarity solar arms already on record (`low_flux`, `southward_bz`) the
oracle would have assigned 0 % recovery by construction.

### Effect on the next experiment

Do **not** use the 0.5–1σ floor as a prior that a negatively signed, intermittent
or variable-lead Hikurangi driver is undetectable. Use it only as a statement
about the battery's sensitivity to an idealised positive bump. This is a
decision-rule correction, not a change to any saved score.

## 5. Review claims that overreach or do not reproduce

| review claim | local result |
|---|---|
| `available_end` "nearly 44 hours in the future" | Direction correct; actual **45.76 h**. Minor understatement. |
| `excluded_unavailable_events: 30` identical for both bundles is a counting defect | **Not a numeric error.** The metric is the count of events in the bundle's global `[min(issue), max(end)]` span with `available_at > as_of`. Both bundles' spans include the Sep–Dec 2026 tail, so both see the same 30. It is a labelling/semantics issue, not evidence of a wrong count. |
| `MAG_GRACE` demotes 5 mature rows (`346 -> 341`) | **Verified.** Saved summary: closure-confirmed 346, matched 341, tolerance unknown 315 vs 310. The 5 rows move to `unknown`; the 45 hits and the 13.2 % rate do not change. Low impact. |
| `carbon_grading` `coverage_end` is the last event (`2026-12-02T16:51:04Z`) | **Verified static defect.** `min(observed_max, queried_through)` uses the last event. No current numeric effect for the scored bundles (the last event is ~1.2 h before the frontier), but it contradicts Phase 0's explicit "last event is not coverage" rule and would bite on a quiet tail. |
| Davidson lookahead "~24 days" | **Not reproduced.** Measured 14-day prefix / 16-day information bound. The 2-day claim is refuted; the exact 24 is not established here. |
| `score_series()` leaves `m8` untrimmed and mismatches `draws` | **Not tested.** Out of the Hikurangi scope; the current snapshot has no post-2026-01-09 M8, so it is benign here. Marked unverified. |
| `solar-carbon` prose "no arm improves both" | **Not tested in this pass.** Leave as a separate lane; no number from it is used here. |

## 6. What this means for Phase 0 and the next experiment

1. **Do not relabel Phase 0.** Its occurrence labels and query-frontier closure
   are the correct pair. The comparator confirms 7.99 % (canonical) / 7.54 %
   (raw) on 2019+, consistent with the reported 7.01 % over 1990–2026.
2. **Add the per-window availability certificate** before a prospective score:
   a window is scoreable only if the frontier covers `end + lag` and a positive
   window has an in-window event available by `end + lag`; otherwise `unknown`.
   The comparator is the working implementation.
3. **State the two-clock distinction in the next protocol**: label by
   `observed_at`, predictors by `available_at <= issue`, closure by
   `queried_through`. Do not use one run-wide `as_of` and do not move the label
   to report time.
4. **Do not inherit the timing replay's `mature` flag** or its 38-day slack
   claim. Use the query frontier.
5. **Do not use the oracle floor to screen negative/intermittent drivers.** If
   the next experiment is solar/geomagnetic and negatively signed, the published
   floor is not a bound.
6. The Phase-0 **NO-GO power verdict is unchanged**. Two label-status
   downgrades in 33 positives cannot move an MDE of RR 2.81 / 38 % power.

## 7. Reproduce

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_antigravity_triage.py tests/test_hikurangi7_clock_comparator.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_antigravity_triage.py --emit
.venv/Scripts/python.exe scripts/research/hikurangi7_clock_comparator_v1.py --run
```

Receipts are append-only new files; the earlier runs are not edited. The
comparator's `tests_red.log` records the real construction failures (wrong
availability basis, fixture unit bug, wrong prevalence null) rather than a
manufactured TDD red.

## 8. Files

| item | path |
|---|---|
| triage script | `scripts/research/hikurangi7_antigravity_triage.py` |
| comparator script | `scripts/research/hikurangi7_clock_comparator_v1.py` |
| triage tests (7) | `tests/test_hikurangi7_antigravity_triage.py` |
| comparator tests (11) | `tests/test_hikurangi7_clock_comparator.py` |
| triage receipt | `data/eval/research/hikurangi7_antigravity_triage_v1/{results.json, execution.log, tests_green.log, tests_red.log}` |
| comparator receipt | `data/eval/research/hikurangi7_clock_comparator_v1/{results.json, windows.csv, windows_raw_basis.csv, execution.log, tests_green.log, tests_red.log}` |

Not done, deliberately: no edits to `src/`, `docs/` (other than this new file),
`scripts/research/README.md`, issued cards, frozen models, the ledger or the
schedules. Davidson and oracle are diagnostics only; a CPU-bounded corrected
oracle (both signs, diluted prevalence, continuous lead) and a Davidson
causal test are separate follow-up lanes.
