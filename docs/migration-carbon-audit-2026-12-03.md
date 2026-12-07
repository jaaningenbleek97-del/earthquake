# Migration Carbon audit — GeoNet lineage and active-cluster selection

Date: 2026-12-03 (NZ). Status: research only. No issued card, model, ledger or
schedule was written. No file was deleted or replaced.

Protocol declared before any score: `data/eval/research/migration_carbon_audit_20261203/PROTOCOL.md`
(`protocol.json`, declared 2026-12-02T12:06:27Z, config SHA-256
`c88ccad7d665e8b80735abc019575a36ba9243a84927bc25bcdf25b698e6fda4`).

## TL;DR

1. **The historical NZ sequence result was not built from the preserved GeoNet
   bytes.** The preserved `sequence_hunt_frame.parquet` reproduces the **ComCat
   fallback branch exactly** for both NZ boxes on all 1,701 discover+confirm
   weekly rows. The cause is `load_sequence_catalogs(root=None)` skipping
   `load_migration_catalogs` and calling `catalogs_from_quakes`. On 2003-09-03
   the same row is `seq_n_alpine = 602` with the checkout root and `29` with
   `root=None`; the cache says 29.
2. **No preserved GeoNet snapshot proves pre-2016 input for the September runs.**
   The first five snapshots (2026-09-05..2026-09-21) contain 2016+ origins only.
   Full 1964+ rows first appear on 2026-10-19. `hunt_sequence.json` (2026-09-17)
   and `foreshock.json` (2026-09-21) were built before that.
3. **The latest-event seed is a real structural bug, and the fixed selector
   repairs it, but the repair does not create forecast skill.** On the 2016-2026
   grid the old selector misses 28–37 % of admissible active mornings. In the
   matched 3/7-day v2 replay both selectors lose to the dumb per-box climatology;
   fixed-vs-old differences are within the block-bootstrap noise (7-day fixed is
   slightly worse, 3-day essentially tied).
4. The 15 “confirmed” sequence rows in `hunt_sequence.json` are **all Alpine**
   and are five collinear count variants repeated at three lags — one signal, not
   fifteen independent precursors. On the preserved ComCat inputs that signal's
   discover rho is 0.147, not the historical 0.227, so the historical number is
   not reproducible from preserved inputs.

## 1. Input lineage

### 1.1 Preserved GeoNet snapshots

64 `data/raw/geonet.fdsn/*.parquet` snapshots exist. Per-file hashes, sizes and
coverage are in `snapshot_lineage.csv`.

| Group | Count | Min origin | Pre-2016 rows |
|---|---:|---|---:|
| 2026-09-05 .. 2026-09-21 | 5 | 2016-01-01 | **0** |
| 2026-10-19 .. 2026-12-02 | 59 | 1964-01-01 | 125,214 |

The latest snapshot has 163,349 rows (1964-01-01 .. 2026-12-01), of which
125,214 predate 2016. `present-day files` therefore prove **current** GeoNet
content, not what the September runs could read.

Snapshot stability for the only era the snapshots can prove: the first and
latest snapshots contain the same 34,798 event IDs for 2016-2025; 0 IDs are only
in the first, 0 only in the latest, 0 magnitudes changed (max change 0.0). That
is why the primary replay starts in 2016. It proves input *presence and
stability* across the preserved window, not first-report latency.

Build-time join (`artifact_lineage` in `coverage_audit.json`):

| Artifact | Built (UTC) | Newest snapshot before build | Pre-2016 rows in that snapshot |
|---|---|---|---:|
| `data/eval/hunt_sequence.json` | 2026-09-17T03:09:38Z | `20260916T074412Z-6940ed6b` | 0 |
| `data/eval/foreshock.json` | 2026-09-21T11:03:55Z | `20260921T072328Z-70b67ecb` | 0 |
| `data/eval/sequence_hunt_frame.parquet` | 2026-12-01T18:57:37Z | `20261201T180920Z-2b704903` | 125,214 |

Impact on the current cache: of its 18,993 pre-2016 issue days, **8,569 carry a
nonzero `n_geonet_m3_7d`** and **340 carry a nonzero NZ `seq_n`** (110
hikurangi, 230 alpine). None of those values could have been computed from the
September snapshots; they exist only because the full-history file was fetched
later or because the sequence column took the ComCat branch.

### 1.2 Era coverage of the migration universe

Shallow (≤70 km) M3.5+ counts per box, latest snapshot. These are the rows
`_prepare_catalog(..., GEONET_MAG)` would keep; the three era counts sum to the
15,732 hikurangi / 12,868 alpine events that `load_migration_catalogs` returns,
which independently validates the bucketing.

| Box | Era | All rows | M3.5+ | Shallow M3.5+ | Max M |
|---|---|---:|---:|---:|---:|
| hikurangi | 1964-1989 | 12,044 | 9,009 | 4,318 | 6.6 |
| hikurangi | 1990-2015 | 45,238 | 20,025 | 9,288 | 7.2 |
| hikurangi | 2016-2026 | 7,522 | 2,661 | 2,126 | 6.2 |
| alpine | 1964-1989 | 5,443 | 3,766 | 3,023 | 7.1 |
| alpine | 1990-2015 | 24,512 | 8,917 | 7,419 | 7.8 |
| alpine | 2016-2026 | 6,003 | 2,565 | 2,426 | 7.8 |

GeoNet–ComCat M4.5+ cross-match (120 s, 100 km):

| Box / era | GeoNet events | ComCat events | GeoNet matched | ComCat matched |
|---|---:|---:|---:|---:|
| hikurangi 1964-1989 | 1,088 | 144 | 12 % | 88 % |
| hikurangi 1990-2015 | 1,474 | 630 | 30 % | 68 % |
| hikurangi 2016-2026 | 325 | 385 | 70 % | 57 % |
| alpine 1964-1989 | 450 | 44 | 9 % | 91 % |
| alpine 1990-2015 | 859 | 532 | 48 % | 66 % |
| alpine 2016-2026 | 403 | 210 | 49 % | 79 % |

Labels come from ComCat. A GeoNet event without a ComCat counterpart can shape a
cluster feature but cannot be a hit. The 1964-1989 rows are genuinely sparse in
ComCat; the primary replay therefore starts in 2016 (see protocol), not because
GeoNet rows are absent, but because no preserved snapshot proves their presence
before the 2026 fetch.

### 1.3 The sequence cache is ComCat, not GeoNet

`load_sequence_catalogs` only tries `load_migration_catalogs` when `root is not
None`; with `root=None` it takes `catalogs_from_quakes(quakes)`, which is ComCat.
The hunt path defaults to `root=None`.

Evidence in `lineage_divergence.json`:

- On all 1,701 weekly discover/confirm rows, `seq_n_hikurangi` and
  `seq_n_alpine` in the preserved cache are **exactly equal** to the ComCat-only
  rebuild (`cache_equals_comcat_exact: {hikurangi: true, alpine: true}`).
- Single-date probe, 2003-09-03, `seq_n_alpine`: checkout root **602**, root=None
  **29**, preserved cache **29**.
- The two sources diverge materially:

| Box / era | Rows | Nonzero cache/ComCat | Nonzero GeoNet | Disagreeing rows | Max abs diff |
|---|---:|---:|---:|---:|---:|
| alpine discover | 633 | 7 | 71 | 72 | 573 |
| alpine confirm | 1,068 | 20 | 230 | 230 | 934 |
| hikurangi discover | 633 | 4 | 92 | 93 | 1,921 |
| hikurangi confirm | 1,068 | 42 | 132 | 134 | 153 |

The same trial (`seq_n_alpine`, lag 0, Alpine M5, 30-day v1 hit) gives discover
rho **0.147** on the preserved ComCat inputs and **0.106** on GeoNet. The
historical `hunt_sequence.json` reports 0.227, so even today's preserved inputs
do not reproduce the historical discovery number.

### 1.4 What the September sequence result actually contains

- `hunt_sequence.json`: 22 confirmed, 15 `seq_*`; **every confirmed row is
  Alpine**, including `seq_n_*`, `seq_n_1d_*`, `seq_n_7d_*`, `seq_hours_*` and
  `seq_active_*`.
- Within each lag those five variants are near-duplicates (confirm rho range
  ≤6e-4: 0.317095–0.317113 at lag 0, 0.29833–0.29862 at lag 1,
  0.27955–0.28015 at lag 2). They are one collinear “cluster size” signal, not
  independent evidence.
- Because the cache is the ComCat branch, the preserved sequence result is a
  ComCat sequence result. No preserved evidence shows the intended GeoNet
  overlay entering it; no snapshot before 2026-10-19 had pre-2016 rows, and a
  2016-only GeoNet branch would have made the pre-2016 Alpine discovery
  impossible.

This is the quantitative confirmation of the Carbon flag. It is also why the
historical result was not retired here by re-running the same hunt: a re-run
today would use a different input source and would not be the same experiment.

## 2. Latest-event cluster trap

`active_cluster()` sorts the visible window and seeds `in_cluster[-1] = True`,
then single-link grows from that row. If the newest row is an isolated quake, the
cluster is that one event and the morning is reported inactive even when a real
4+ event sequence sits in the same 14-day window. The fixed selector walks
seeds newest-to-oldest and returns the newest component with at least 4 events.
It is deterministic and uses only visible events.

Synthetic reproduction (`test_newest_supported_cluster_skips_isolated_latest_event`):
four nearby events plus one distant newest event. Old raw cluster = 1 event;
fixed cluster = 4; the stray event is excluded.

Real 2016-2026 grid (`trap_reproduction.json`):

| Box | H | Rows | v2 hits | Old active | Fixed active | Trap rows | Trap hits | Trap rate | Base rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hikurangi | 7 | 568 | 41 | 55 | 87 | 32 | 5 | 15.6 % | 7.2 % |
| alpine | 7 | 568 | 12 | 47 | 68 | 21 | 0 | 0 % | 2.1 % |
| hikurangi | 3 | 1,324 | 41 | 126 | 195 | 69 | 2 | 2.9 % | 3.1 % |
| alpine | 3 | 1,324 | 12 | 121 | 169 | 48 | 1 | 2.1 % | 0.9 % |

The fix recovers 28–37 % more admissible active mornings. But the recovered rows
are not reliably enriched in v2 hits: 5/32 at hikurangi 7-day over the full grid,
0/21 at alpine 7-day, 2/69 and 1/48 at 3-day. The 7-day hikurangi rate is
suggestive with n=5 hits; it is not evidence of forecast skill.

A second, unfixed pathology is visible in the current feature matrix: single
linkage chains through dense aftershock clouds.

| Box | Max cluster n | Max abs along (km/day) | Max abs up-dip (km/day) | Rows >100 km/day |
|---|---:|---:|---:|---:|
| hikurangi | 2,045 | 353 | 417 | 20 |
| alpine | 1,063 | 789 | 1,228 | 24 |

Those slopes are not tectonic migration; they are the geometry of a component
that spans an entire aftershock sequence. The fixed selector inherits the
linkage and can return the same mega-cluster, so it is a seed fix, not a
clustering fix.

## 3. Matched 3/7-day v2 replay

### 3.1 Declared design

Written before the score in `PROTOCOL.md`:

- Boxes hikurangi + alpine, GeoNet-only catalogs, **no ComCat fallback**.
- Issues 2016-01-01 .. 2026-11-15, stride = horizon, so v2 label windows do not
  overlap. Train ≤2018; walk-forward eval 2019-2026 with a refit each 1 January
  on earlier closed issues.
- Labels: v2 causal first/mainshock from the ComCat final bulletin.
- Availability: `available_at <= issue`; GeoNet availability is the app's locked
  origin + reporting delay (no GeoNet revision feed).
- Arms: old = component containing the newest row; fixed = newest component with
  ≥4 events.
- Features per arm: active, log1p(n) (n=0 when the arm selects nothing),
  clip(along/50, −3, 3), box indicator. Same L2 logistic (C=0.1) for both arms,
  probabilities clipped to [1e-4, 0.5].
- Baseline: per-box train-era v2 base rate on the identical rows.
- Uncertainty: paired Brier/log-loss deltas, 2,000-rep block bootstrap (13 weekly
  / 30 three-daily issue blocks), seed 20260812.
- Support gate declared in advance: ≥25 eval v2 hits and ≥300 eval rows pooled.

Support passed, so the score is reported: **822 rows / 41 hits** at 7 days and
**1,916 rows / 41 hits** at 3 days. `positive_runs` equals positives at both
horizons, confirming the non-overlapping grid.

### 3.2 Scores

| H | Arm | Rows | Hits | Brier | Log loss | Mean p | Base rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | old | 822 | 41 | 0.047063 | 0.194888 | 0.04803 | 0.04988 |
| 7 | fixed | 822 | 41 | 0.047116 | 0.195185 | 0.04732 | 0.04988 |
| 7 | baseline | 822 | 41 | **0.046775** | **0.190679** | 0.04648 | 0.04988 |
| 3 | old | 1,916 | 41 | 0.020899 | 0.102527 | 0.02036 | 0.02140 |
| 3 | fixed | 1,916 | 41 | 0.020892 | 0.102226 | 0.02026 | 0.02140 |
| 3 | baseline | 1,916 | 41 | **0.020829** | **0.100330** | 0.01990 | 0.02140 |

Paired deltas (negative = first arm better):

| H | Comparison | Δ Brier [95 % CI] | Δ log loss [95 % CI] |
|---|---:|---|---|
| 7 | fixed − old | +0.000053 [−0.000074, +0.000189] | +0.000297 [−0.001601, +0.002035] |
| 7 | fixed − base | +0.000340 [+0.000011, +0.000682] | +0.004506 [+0.000213, +0.008608] |
| 7 | old − base | +0.000287 [−0.000034, +0.000622] | +0.004209 [−0.000370, +0.008836] |
| 3 | fixed − old | −0.0000075 [−0.0000246, +0.0000085] | −0.000300 [−0.000901, +0.000242] |
| 3 | fixed − base | +0.000063 [+0.0000045, +0.000128] | +0.001897 [+0.000409, +0.003573] |
| 3 | old − base | +0.000071 [−0.0000004, +0.000147] | +0.002197 [+0.000305, +0.004335] |

Per-box Brier is in `replay_3d.json` / `replay_7d.json`. Hikurangi carries 33 of
the 41 eval hits and dominates the pooled result.

### 3.3 Activation diagnostics

| H | Box | Arm | Active rows | Active hits | Hit rate |
|---|---:|---|---:|---:|---:|
| 7 | hikurangi | old | 32 | 1 | 3.1 % |
| 7 | hikurangi | fixed | 55 | 3 | 5.5 % |
| 7 | alpine | old | 15 | 1 | 6.7 % |
| 7 | alpine | fixed | 24 | 1 | 4.2 % |
| 3 | hikurangi | old | 79 | 3 | 3.8 % |
| 3 | hikurangi | fixed | 122 | 3 | 2.5 % |
| 3 | alpine | old | 40 | 1 | 2.5 % |
| 3 | alpine | fixed | 65 | 2 | 3.1 % |

The old selector's active rows are not worse than the fixed selector's; the fixed
selector adds many inactive-like rows. In this evaluation window the v2 hit rate
on active rows is close to the base rate (7-day hikurangi: 8.4 % inactive vs
3.1–5.5 % active), so “sequence active” is not a useful discriminator here.

### 3.4 Verdict

- The **structural** trap is confirmed and quantified: the old selector suppresses
  real sequences on a large minority of mornings.
- The **forecast** claim is not supported: fixing the seed does not beat the
  per-box climatology at 3 or 7 days; 7-day fixed is slightly worse, 3-day is a
  statistical tie. The recovered trap rows are too few (and not consistently
  enriched) to move the score.
- The replay is descriptive and underpowered: 41 positive windows at each
  horizon, five fitted coefficients, one Alpine box contributing only 8 eval
  hits. Wide intervals are the correct reading, not “no effect proven”.

## 4. What changed / what did not

Created (all new, no deletions or replacements):

- `scripts/research/migration_carbon_audit.py` — selectors, timed as-of window,
  scoring primitives, component-based selector equivalence.
- `scripts/research/migration_carbon_audit_run.py` — protocol declaration,
  snapshot/era/lineage audit, ComCat-vs-GeoNet divergence, trap reproduction,
  matched replay, hashes.
- `tests/test_migration_carbon_audit.py` — 12 tests (all pass; RED then GREEN logs
  in the results directory).
- `data/eval/research/migration_carbon_audit_20261203/` — protocol, coverage,
  lineage, trap, replay rows/scores, logs and hashes.
- This document.

Not changed: `src/eqpred/**` (including the `load_sequence_catalogs(root=None)`
fallback and `active_cluster`), frozen cards/models/ledger, schedules, existing
`data/eval` outputs. The parent may decide whether to fix the production
fallback; this audit only proves it and measures its consequence.

## 5. Reproduction

```bash
.venv/Scripts/python.exe -m pytest tests/test_migration_carbon_audit.py -q
.venv/Scripts/python.exe scripts/research/migration_carbon_audit_run.py --declare-protocol
.venv/Scripts/python.exe scripts/research/migration_carbon_audit_run.py --coverage
.venv/Scripts/python.exe scripts/research/migration_carbon_audit_run.py --lineage
.venv/Scripts/python.exe scripts/research/migration_carbon_audit_run.py --trap
.venv/Scripts/python.exe scripts/research/migration_carbon_audit_run.py --score
```

`--score` refuses to run if `protocol.json` is missing or its config hash does
not match. `hashes.json` covers every output in the results directory;
`manifest.json` adds the code, test and doc hashes.

## 6. Limits

- GeoNet has no revision feed in this app. `available_at = origin + reporting
  delay` is an assumption. The audit proves input *source* and *era coverage*,
  not first-report latency.
- ComCat supplies labels; the 2016-2026 GeoNet→ComCat M4.5+ match is 49–70 %, so
  feature and label universes overlap only partly.
- The primary era starts in 2016 because no preserved snapshot proves pre-2016
  rows were present earlier. The 1964-2015 rows exist today but are informational
  only. A replay on them would be a different, counterfactual experiment.
- The fit is thin: 12 train positives at the first refit (46 by the last), 41
  eval positives. The point estimates are not a calibrated probability and the
  intervals are wide. Per-refit row/positive counts are in the replay JSON.
- Single-linkage chaining remains. The fixed selector is a seed fix, not a
  density-based cluster definition; a future test should cap component size or
  use a DBSCAN-style core before claiming migration velocities.
