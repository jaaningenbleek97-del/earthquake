# Carbon timing v2 — overlap repair and Davidson vintage/lag replay

Status: **offline research export.** Two versioned outputs, no live artefact
touched. `src/`, schedules, models, recipes, the ledger and every frozen research
output (including `data/eval/battery.json`) are byte-identical before and after.

- Runner: `scripts/research/carbon_timing_v2.py`
- Tests: `tests/test_carbon_timing_v2.py` (14 hermetic tests, synthetic fixtures)
- Outputs: `data/eval/research/carbon_timing_v2/timing_masks.json`,
  `battery_v2.json`, `tests_red.log`, `tests_green.log`
- Branch/HEAD at run time: `laptop-backup-2026-10-27` / `d200862`

## Summary

| # | Repair | Result |
|---|---|---|
| 1 | Overlapping windows: date-axis, sorted, deduplicated, non-overlapping selection with no fallback | confirm 1 068 daily → **36** strided mornings, 0 overlaps, power limit stated (min detectable \|ρ\| = 0.45) |
| 2 | Conservative label maturity | rule now uses the *published* catalogue end (max `available_at` − 2 d lag); same 22 952 mature days today, so the change is to the rule, not to the count |
| 3 | Davidson threshold vintage | `significant_windows(..., train_end="2018-12-31")` in the replay; battery-style 9.51 % → locked 9.28 % alarm |
| 4 | +40 d publication shift and fit-only budget | issued replay 2.84 % holdout alarm — **exactly** the issued feature column (4 090 alarm days, 0 mismatches over 22 983 days) |
| 5 | Prefix causality | 3 cuts × 2 variants, 0 differing days before the required margin; shift is exactly the 40.0 d `available_at` lag (1 795/1 795 rows) |

The M8 verdict does not move: 0 of 5 holdout M8s in window for every variant.
What moves is the alarm width, and therefore the null expectation the battery is
compared against.

## 1. Overlapping windows

`honest.week_mask` strides *positions* and silently returns the daily mask when
the strided sample is under `MIN_WEEKLY`. Both halves are replaced here:

- selection is on the **date axis**: `days` must be non-decreasing, duplicate
  rows collapse to one day, and a day is kept only when it is at least
  `HORIZON_DAYS` (30) after the previous kept day, so no two 30-day label
  windows share a day;
- a short sample is reported, never filled: `insufficient` / `power_limited`
  are set, `fallback_used` is always `false`.

Real counts (feature calendar 1964-01-01…2026-12-03, 22 983 rows, 0 duplicates,
sorted; catalogue effective end 2026-12-02T18:00Z):

| stage | candidate days | legacy `week_mask` kept | repaired kept | min gap | overlap violations |
|---|---|---|---|---|---|
| discover | 18 963 | 633 | 633 | 30 d | 0 |
| **confirm** | **1 068** | **1 068** | **36** | 30 d | **0** |
| replay | 2 863 | 96 | 96 | 30 d | 0 |

Discover and replay were never wrong by count; confirm was. Each 30-day confirm
label window contains a mean of **29.59** candidate mornings (max 30), so the
legacy 1 068 spans only **37 independent windows** — a 29.7× inflation, not a
bigger sample.

**Power limit, stated rather than repaired.** With 36 non-overlapping mornings,
a two-sided Spearman test at α = 0.05 has 80 % power only for |ρ| ≥ **0.452**.
No new confirm-stage hunt score was run: at that power it would not separate a
real effect from noise, and the rule is not to raise the count by relaxing the
stride. `timing_masks.json` records the count, the inflation factor and the
detectable effect size instead.

**Maturity.** A label is only counted once its window closes inside published
coverage: `day + 30 d ≤ max(available_at) − lag`, with the lag measured from the
catalogue itself (2.0 d). Today the conservative and legacy cuts land on the
same calendar day (22 952 mature days), so no era count changes; the rule change
matters when the tail moves inside 30 days of the fetch.

The positional-stride overlap is pinned by
`test_naive_positional_stride_overlaps_on_duplicated_calendar`: on a frame where
each day appears twice, `mask[::30]` keeps 2020-01-01 and 2020-01-16 (15-day gap,
overlapping labels) while the repaired selector keeps only 2020-01-01.

## 2. Davidson vintage, shift and budget

Replay recipe, in the order `build_features` uses it:

1. `significant_windows(spf, quakes, version="v2", train_end="2018-12-31")` —
   p95 and peak quantiles from the training era only;
2. shift every raw day to its publication day (+40 d);
3. `apply_train_budget` — strongest 20 % **of the training era**, locked and
   applied forward.

Holdout 2019-01-01…2026-01-09 (the raw SPF record ends 2026-01-09), M8 ≥ 8.0,
5 events, every variant scored on that same 2 566-day calendar:

| variant | time in alarm | M8 in window | note |
|---|---|---|---|
| battery (`train_end=None`) | 9.51 % | 0/5 | thresholds see the holdout |
| locked `train_end` | 9.28 % | 0/5 | vintage fixed, no shift or budget |
| locked + fit-only budget, no shift | 0.78 % | 0/5 | budget on the SPF calendar |
| locked + shift + budget, SPF calendar | 0.78 % | 0/5 | the audit's "issued recipe" row |
| **locked + shift + budget, feature calendar** | **2.84 %** | 0/5 | **exact reproduction of the issued column** |
| issued feature column (`spf_significant_window`) | 2.84 % | 0/5 | reference |

### 2.1 The audit's issued-alarm row was not the issued product

`apply_train_budget` divides `max_frac` by **calendar** days, not by days that
can actually be window days. In `build_features` the shift is applied and the
series is reindexed to the feature calendar *before* the budget, so the
pre-SPF padding is inside the denominator:

| quantity | value |
|---|---|
| feature-calendar training days (< 2018-12-31) | 20 088 |
| of which before the shifted SPF record starts | 4 574 |
| eligible training window days (non-NaN strength) | 4 391 |
| `n_keep` = 20 % of calendar days | 4 017 |
| `n_keep` = 20 % of SPF-calendar days | 3 102 |
| strength cutoff, padded calendar | 31.2 |
| strength cutoff, SPF calendar | 102.4 |
| holdout alarm, padded calendar | **2.84 %** |
| holdout alarm, SPF calendar | 0.78 % |

So the issued alarm is **3.6× wider** than the SPF-calendar replay, and the
battery's 9.51 % is **3.3×** the issued alarm — not the 12× reported in
`docs/carbon-high-audit-v1.md` finding 6, which compared the battery against a
stream-calendar replay the build never issues.

This is not a leak: every padded day is 1964–1976 history that is always known
at issue time, and the cutoff is still fit only on the training era. It is a
difference between "20 % of days" and "20 % of possible alarm days", and the
issued feature uses the former.

### 2.2 Exact recipe emulation vs causally proved replay

Both are established separately, because they answer different questions.

- **Exact emulation.** The build-calendar replay matches
  `global_daily.parquet:spf_significant_window` on all 22 983 shared days:
  4 090 alarm days each, 0 over-flags, 0 under-flags, 0 mismatches, and the
  feature column is 0 after the shifted SPF record ends (2026-02-18 onward).
  The replay is the issued series, not an approximation of it.
- **Causal proof.** The +40 d shift is not a fudge: `available_at − observed_at`
  is exactly 40.0 days on all 1 795 SPF rows, so shifting the index *is* moving
  each value to the day it became public. Truncating the raw sources at
  `cut − 40 d` and re-running the whole recipe leaves every issued flag up to
  `cut − 3 d` unchanged at cuts 2019-06-01, 2022-01-01 and 2025-01-01
  (0 differing days; raw drive tested separately at the same cuts, also 0).
  `_local_extrema` reads two days forward, so the structural bound is 2 days,
  and the shift leaves 38 days of slack between the newest raw value used and
  the issue day. **Observed lookahead at the tested cuts: 0 days.**

**Forward spread is not leakage.** A peak opens a window up to 14 days
(`peak_half 8 + peak_extra ≤ 6`) past the peak, and an M8 within 100 days
relocates it by 10–20 days. Those are alarms *ahead of* the event, computed
from past extrema; no flag on day *t* reads data after *t* (proved by the prefix
test). The centered peak test is the only forward read, and it is inside the
40-day lag.

## 3. What this changes elsewhere

- `docs/carbon-high-audit-v1.md` finding 6: the "issued recipe 0.77 %" row is a
  SPF-calendar computation; the issued alarm is 2.84 %. The width comparison
  becomes 3.3×, not 12×. The repair direction (pass `train_end`, apply shift and
  budget) is unchanged.
- Finding 3: the repair keeps 36 confirm mornings; the power limit is now
  quantified (29.6 labels per window, \|ρ\| ≥ 0.45), and no fallback is used.
- Finding 10: the threshold vintage is causal by construction once `train_end`
  is passed; the remaining prefix risk is the 2-day centered extrema inside the
  40-day publication lag.
- `battery.py` itself is untouched. Wiring the corrected call is a separate
  change against `data/eval/battery.json`, which must stay frozen.

## 4. Limits

- No new hunt score. Confirm is underpowered by construction, and the export
  says so instead of reporting a confirm p-value.
- The Monte Carlo p keeps `battery.py`'s day-level resampling (seed 7) for
  comparability; it ignores serial dependence and is not a calibrated p. All
  variants return 1.0 because none contains an M8.
- Maturity is day-granular: the 2-day availability lag can move the coverage cut
  by two days, and today it does not change the day set.
- The raw SPF feed ends 2026-01-09 (+40 d → issued through 2026-02-18), so the
  replay cannot say anything about the rest of 2026. Those feature days are 0.
- `budget_then_shift` differs from `shift_then_budget` by 1 alarm day on this
  record (cutoffs 102.3 vs 102.4); the pinned synthetic test shows the order can
  matter much more when the strength distribution is steeper.

## Reproduce

```
.venv/Scripts/python.exe -m pytest tests/test_carbon_timing_v2.py -q          # GREEN
.venv/Scripts/python.exe scripts/research/carbon_timing_v2.py                 # both exports
.venv/Scripts/python.exe scripts/research/carbon_timing_v2.py --quick         # timing only
```

`tests_red.log` is the run against the unimplemented stub (13 failures,
`NotImplementedError`); the 14th test — the budget-denominator regression — was
added with the finding and is covered by `tests_green.log` (14 passed).
