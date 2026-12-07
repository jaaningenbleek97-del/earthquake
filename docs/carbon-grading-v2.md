# Carbon grading v2 — versioned offline re-grade

Repairs the scoring/provenance defects recorded as findings **1, 2, 11 and 12**
of `docs/carbon-high-audit-v1.md`, in new files only:

- runner: `scripts/research/carbon_grading_v2.py`
- tests: `tests/test_carbon_grading_v2.py` (32 hermetic tests, TDD red→green)
- outputs: `data/eval/research/carbon_grading_v2/runs/<run_id>/`
- this document

Inputs are opened read-only. No `src/` module, scheduled script, ledger,
prediction batch, model, recipe or frozen research output was **written** by
this work, and no commit was made. The frozen ledger is a live file: the daily
ops job appended to it during the session (632 → 656 entries), so the run pins
the exact bytes and hash it read (`manifest.json` → `inputs`).

## What each finding became

| # | Defect in v1 | Repair in v2 | Evidence |
|---|---|---|---|
| 1 | `alpine_fault` (display name) is not a `REGIONS` key, so a call is silently "waiting" forever | `canonical_region_key()` resolves keys **and** display names to one canonical key; an unknown or ambiguous value raises, so grading aborts instead of inventing an open window | 2 857 cards carried `alpine_fault`; all resolved to `alpine`, 0 unresolved, 0 silent waits |
| 2 | the answer key is chosen from the model-id prefix (`v2.*` → v2, everything else → v1) and defaults to v1 elsewhere | every `fresh_hits` call passes `label_version=` explicitly and emits **two** verdicts (`first_shock_v1`, `first_shock_v2`); a context-manager test proves ambient `use_label_version` cannot change either | 707 of 11 391 matched cards differ v1↔v2; the frozen ledger still shows 0 flips |
| 11 | frozen prospective calls were graded v1 unless the id started with `v2.` | re-graded in a parallel, clearly-labelled view; original ids/content kept, nothing reopened or rewritten | 656 frozen entries → 341 matched rows; 45 hits under both keys |
| 12 | `score.py`'s tolerance hit and `saved_calls_score`'s first-shock hit are both called "hit" | three separately named verdicts, never collapsed: `first_shock_v1`, `first_shock_v2`, `tolerance` | 27 cards are tolerance-hit but not v1-hit; 734 are tolerance-hit but not v2-hit |

## The three verdicts

| name | meaning | implementation |
|---|---|---|
| `first_shock_v1` | first shock under `LABEL_V1`: causal decluster, 200 km / 10 days, same box | `fresh_hits(..., label_version=LABEL_V1)` |
| `first_shock_v2` | `LABEL_V2`: also an earlier, at-least-as-large quake outside the box within its magnitude-scaled Uhrhammer window | `fresh_hits(..., label_version=LABEL_V2)` |
| `tolerance` | tolerance-box hit used by `score.py` (in-box, in-window, magnitude ≥ floor; near misses do not count) | `nearmiss.grade_card` |

Each is `hit`, `miss` or `unknown`. There is no bare "hit" column and no
precedence rule that lets one semantics stand in for another.

## Grading rules

**Exact catalog coverage.** `coverage_end = min(last observed event, ComCat
`queried_through`)`. Both extents are recorded per run; a quiet tail that was
never queried cannot become a miss. On this run:
`observed_at_max = 2026-12-02T16:51:04Z`, `queried_through =
2026-12-02T18:00:22Z`, so `coverage_end = 2026-12-02T16:51:04Z` (301 624 events,
1964-01-01 → 2026-12-02).

**Strict window maturity.** A window ending at `T` is graded only when the
catalog covers `T + reporting_lag(magnitude)` — 6 h for M7, 24 h for M5–6. The
tolerance grader uses the same rule at `magnitude - 0.5`. Anything short of that
is `unknown`: the row keeps its window, never becomes `miss`. This is stricter
than the audit's `issue + horizon <= catalog_end`: 356 frozen rows are
naive-closed but only 341 are matched, and 10 are held as `unknown` purely by
the reporting lag.

**Point-in-time outcomes.** Only events with `observed_at <= as_of` **and**
`available_at <= as_of` enter the graded catalogue. A later catalogue revision
cannot create a hit. 30 events fall inside the graded windows but were not yet
available at the cut; they are excluded and counted per run.

**Matched rows only.** Every rate and disagreement is computed on rows whose
three verdicts are all resolved (`n_matched`). Unknown rows are reported
separately (`n_unknown`) and never in the denominator.

**Independent verification.** Two independent checks, both recorded:

1. *Closure*: maturity needs two independently recorded extents, and each row
   lists which extents confirmed it (`confirmed_by`).
2. *Outcome*: a second first-shock implementation (per-window candidate scan,
   no shared decluster/window helper) recomputes both label versions. Any
   disagreement would be listed by `original_id` in `verification`.

**Append-only output.** Each run writes a new `runs/<UTC timestamp>-<git sha>/`
directory and appends one line to `index.jsonl`; `write_json_exclusive` refuses
to overwrite an existing file. `checksums.json` hashes every file in the run.

## Real offline run

- Run `20261202T195304Z-d200862c`, branch `laptop-backup-2026-10-27`, HEAD
  `d200862cbeb19cfff8952cc4e9d8076d33723e6c`
- Frozen ledger: `data/eval/frozen/ledger.json`, 758 448 bytes,
  `sha256 dbb93a54…f4196fce`, mtime 2026-12-02T19:49:15Z
- Catalogue: `data/raw/usgs.comcat/20261202T180020Z-c1eb0029.parquet`,
  `sha256 dcb8c380…38cd1a9e`; versions
  `20261202T180022Z-3c533c6a.parquet`, `sha256 67167d1f…740e8090`
- Archived cards: 35 `batch-*.json` files (per-file hashes in `manifest.json`)
- Policy files (regions, decluster, nearmiss, catalog, runner, tests) hashed in
  `manifest.json` → `policy_files`

### Frozen prospective ledger

| metric | value |
|---|---|
| entries in the pinned file | 656 |
| naive-closed (`issue + horizon ≤ coverage`) | 356 |
| **matched** (all three verdicts resolved) | **341** |
| unknown | 310 (v1/v2), 315 (tolerance) |
| hits — v1 / v2 / tolerance | 45 / 45 / 45 (13.20 % of matched) |
| disagreements (matched rows) | v1↔v2 **0**, tolerance↔v1 **0** |
| closure confirmed by both extents | 346 rows |
| independent comparisons | 692 (346 rows × 2 keys), **0 disagreements** |

This reproduces the audit's finding 11: the name-based rule is a real latent
defect (the unit test flips a synthetic pair), but on the live prospective
sample the two keys still agree. Reporting a live hit-rate change here would be
false.

### Archived cards (`fresh.mainshock.v1`, 2019-2026)

| semantics | hits | hit rate | disagreement with tolerance | disagreement with v1 |
|---|---|---|---|---|
| `first_shock_v1` | 3 930 | 34.50 % | 27 (0.24 %) | — |
| `first_shock_v2` | 3 223 | 28.29 % | 734 (6.44 %) | 707 (6.21 %) |
| `tolerance` | 3 957 | 34.74 % | — | 27 |

11 506 cards, 11 391 matched (114 v1/v2-unknown, 115 tolerance-unknown; 112
windows still open at the cut). Independent verification: 22 784 comparisons,
0 disagreements.

The audit measured 11 390 cards with 27 / 707 / 734 disagreements and hit rates
34.73 / 34.50 / 28.29 %. The one-card difference is a card that matured between
runs; the disagreement counts and rates reproduce to 2 dp. The picture is
unambiguous: `grade_card` behaves like v1, not v2. The answer key alone moves
6.2 % of historical verdicts and 6.2 percentage points of hit rate.

Disagreements are concentrated where the v2 rule is supposed to bite:
v1≠v2 — Kermadec 442, global 181, Hikurangi 84, Alpine 0. Tolerance≠v1 —
Kermadec 17, Hikurangi 10.

### Alias resolution

| stored string | canonical key | rows |
|---|---|---|
| `global` | `global` | 2 935 |
| `hikurangi` | `hikurangi` | 2 857 |
| `alpine_fault` | `alpine` | 2 857 |
| `kermadec` | `kermadec` | 2 857 |

The stored string is preserved on every row (`region_stored`) next to the key
used (`region_key`), so the repair is auditable and no ledger column is
rewritten.

## Limits

- **This is not a prospective skill estimate.** It re-grades calls that were
  already issued, on matched rows, under three semantics. `summary.json` records
  `prospective_skill: false`; no forecast was made or scored forward.
- The catalogue is the final bulletin in `data/raw/usgs.comcat`. Outcomes are
  point-in-time only through the modelled `available_at` gate — not through a
  truly archived point-in-time catalogue snapshot.
- Strict maturity deliberately converts 10 naive-closed frozen rows into
  `unknown`. That is a reduction in usable sample, not a change in outcome.
- Region resolution is exact (strip + key/display-name match). Case-insensitive
  or fuzzy matching is refused on purpose.
- The independent scanner verifies the *implementation* of both label rules; it
  does not validate the rules as science.
- The frozen ledger is live: it grew from 632 to 656 entries during this work
  (the daily ops job appends prospective calls). Counts quoted here belong to
  the pinned hash above; a later run will legitimately differ.

## Reproduce

```
.venv/Scripts/python.exe -m pytest tests/test_carbon_grading_v2.py -q
.venv/Scripts/python.exe scripts/research/carbon_grading_v2.py
.venv/Scripts/python.exe scripts/research/carbon_grading_v2.py --quick   # frozen ledger only
```

Logs for the run: `runs/<run_id>/execution.log`; suite logs
`tests_red.log` / `tests_green.log` in this directory.

## Files

- `data/eval/research/carbon_grading_v2/runs/20261202T195304Z-d200862c/manifest.json`
- `…/summary.json`, `…/verdicts_frozen_ledger.jsonl`,
  `…/verdicts_archived_cards.jsonl`, `…/execution.log`, `…/checksums.json`
- `data/eval/research/carbon_grading_v2/index.jsonl` (append-only run index)
- `data/eval/research/carbon_grading_v2/tests_red.log`, `tests_green.log`
