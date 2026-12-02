# InSAR Stage C-0 — spatial-location probe (v1)

Status: **DONE — NULL.** Retrospective and **previously explored** (the InSAR modality
has four earlier scored nulls); the specific peak-location statistic is new, the family
is not. This is **not** a vision model, **not** a precursor claim and **not** a warning.
Nothing frozen (labels, models, cards, ledger, schedules) was modified; no data was
downloaded; no live table was written.

Question: does the **spatial location** of the peak absolute finite LOS in cached
LiCSAR interferograms carry 30-day first/mainshock information beyond frozen catalog
climatology — information the scalar chain, the small-baseline inversion and the
`std_mm`/`grad_mm` pattern summaries already failed to find?

## 1. Why this probe, and what it deliberately is not

Earlier InSAR work scored four nulls on the full archive: the frame-average chain, the
small-baseline inversion (`docs/insar-imagery.md` §6–7), the spatial `std_mm`/`grad_mm`
pattern and the gap-repaired network (`docs/insar-gap-score.md`). All of those throw
away, or average over, *where* the deformation is. Stage C-0 keeps only that location:
the along-frame row and column of the strongest |phase| pixel in each interferogram.

It is deterministic and CPU-only. It reuses no scored feature — not `los_mm`, not
`std_mm`, not `grad_mm` — and fits no image model. Stage C-1 (2-D rasters → vision
model) remains untested and is unaffected by this result.

## 2. Protocol (sealed before the first raster read)

Written to `data/eval/research/insar_spatial_c0_v1/protocol.json` and hashed
**before** extraction; `protocol.json` mtime precedes `results.json` by 33 minutes.

### Data
The local LiCSAR cache `data/eval/research/insar_raw/{track}/{frame}/*.geo.unw.tif`,
unwrapped phase in radians. Alpine `52/052A_13183_181613` (1 459 pairs, 83.1 GB) and
Hikurangi `175/175D_12845_111312` (637 pairs, 9.7 GB). **No download was attempted and
none was needed**; free disk was 43 GiB at the start of the run and never approached
the 25 GiB floor. Hawke's Bay is inventoried only and never scored (no frozen regional
label).

### Per-pair extraction
- finite = `isfinite(unw)`; usable = finite and non-zero (zero is the product fill).
- a pair with fewer than **200 usable pixels** is dropped as *no usable phase* — a peak
  from a thin sliver is not a location.
- peak = `argmax |unw|` over finite pixels; record `(row, col)`, `peak_abs`, `n_finite`,
  `finite_frac`, `n_usable`, `usable_frac`.
- pixel → km from the GeoTIFF `ModelPixelScaleTag` and `ModelTiepointTag` at the frame
  latitude centre (alpine ≈ 0.0557 km/row, hikurangi ≈ 0.1113 km/row).

### Per-epoch statistic
Epoch = the pair **right endpoint** `d2` (the standing InSAR convention). Only epochs
with **≥ 4 usable pairs** get a value, so one interferogram cannot define a location.
Primary predictor `peak_disp_km` = median over those pairs of the distance (km) from
each peak to the epoch's coordinate-wise median peak. Low = peaks recur in one place
(localised), high = they scatter (atmosphere/unwrapping dominated). The logistic is
direction-free, so the sign is learned from history and never assumed.

Pre-declared secondaries: `peak_conc` (max fraction of peaks within 25 km of a common
peak), `peak_row_km`, `peak_col_km`, lag 14/60 days, every 5th row.

### Forward join and publication lag
At issue `T` use the newest epoch with `epoch + 30 d ≤ T`; no interpolation; the
last value is forward-filled and its age is reported. The 30-day lag is a **declared
assumption**, not a measured LiCSAR product vintage (none exists locally). Realised
ages: alpine mean 67.6 d (max 451), hikurangi mean 45.3 d (max 121).

### Issues, labels, baseline
Weekly issues, one shared grid per lane:
alpine 2015-02-12 → 2024-03-28 (477 candidate rows, 433 scored);
hikurangi 2020-01-13 → 2025-02-10 (266 candidate, 222 scored).
Hikurangi starts in 2020 because the ≥4-pair gate first holds at its 2019-12-14
right endpoint; the 2016–2019 network is too thin at pair level (see §5).

Labels: frozen v2 first/mainshock tape `strategy_tape_2008_v2`, `30_{region}_y`
(`fresh_hits` → `decluster_causal_v2`, 200 km / 10 d), horizon `[T, T+30d)`, mag ≥ 5.0,
frozen boxes `alpine_fault` and `hikurangi`. Baseline: frozen point-in-time 5-year
catalog climatology `30_{region}_c` on **identical rows**.

### Probability rule and inference
Identical to the standing gap score: expanding single-predictor logistic, history only
from rows whose 30-day label had closed by `T`, history-only standardisation, `z`
clipped ±3, ridge 1e-3 on the slope, linear predictor clipped ±6, ready at ≥ 40 history
rows with ≥ 6 positives and ≥ 6 negatives. Moving-block bootstrap (5 weekly rows,
2 000 resamples, seed 0), 95 % percentile interval on the per-row model − baseline
difference. The primary comparison is that paired delta; the absolute Brier level also
depends on the declared calibration rule.

### Declared limits (before scores)
Retrospective; two frames; overlapping labels; small event counts (38 / 69 positives).
Peak |LOS| is sensitive to unwrapping outliers and to the per-file reference offset of
pre-2020 products, so the location is noisy and not offset-invariant across eras. The
30-day lag is assumed. The label includes an event exactly at `T`. Secondaries are
descriptive, not independent evidence (multiplicity). A Brier win would not have been a
validated warning; a loss does not prove InSAR is uninformative.

## 3. Integrity checks (all passed)

| check | result |
|---|---|
| protocol sealed before extraction | sha256 `55d91ecc…6bff77`, written 20:32, results 21:05 |
| epoch == pair right endpoint | 0 / 2 093 mismatches |
| forward join lag | min age 30 d exactly, 0 violations |
| baseline on identical rows | every scored model row has a baseline value |
| usable pairs | alpine 1 458 / 1 459 (1 `no_usable_phase`), hikurangi 635 / 637 (2) |
| epochs with a value | alpine 186, hikurangi 100 |
| scored rows / positives | 655 / 107 |

Skipped pairs are listed in `skipped_alpine.csv` and `skipped_hikurangi.csv`; all three
are `no_usable_phase`, not reader failures. `pairs.csv` holds 2 093 unique pair rows.

## 4. Result — null

### Coverage

| lane | cached | usable | epochs ≥4 pairs | first → last epoch | rows | pos | runs |
|---|---|---|---|---|---|---|---|
| alpine | 1 459 | 1 458 | 186 | 2015-01-13 → 2024-03-02 | 433 | 38 | 9 |
| hikurangi | 637 | 635 | 100 | 2019-12-14 → 2025-01-16 | 222 | 69 | 11 |

Peak dispersion (km) across epochs: alpine median 55.4 (range 1.0–151.9), hikurangi
median 40.6 (8.1–107.9). Pairs per epoch: alpine 4–16 (median 7), hikurangi 4–9
(median 4). Dispersion is not a proxy for network size (r = 0.045 alpine, 0.121
hikurangi).

### Primary (weekly, 30-day lag, identical rows for model and baseline)

| lane | rows | pos | Brier model | Brier catalog | logloss model | logloss catalog | AUROC (model p) |
|---|---|---|---|---|---|---|---|
| alpine | 433 | 38 | 0.08756 | **0.07981** | 0.32375 | **0.29659** | 0.473 |
| hikurangi | 222 | 69 | 0.23073 | **0.22551** | 0.66570 | **0.64645** | 0.307 |

Paired delta, model − catalog (negative would mean the model is better):

| lane | ΔBrier [95 % CI] | Δlogloss [95 % CI] |
|---|---|---|
| alpine | +0.00775 [−0.00135, +0.01532] | **+0.02715 [+0.00194, +0.04857]** |
| hikurangi | +0.00521 [−0.00438, +0.01741] | +0.01925 [−0.01045, +0.06277] |

No cell improves on climatology. Alpine is significantly *worse* on logloss (CI
excludes zero) and worse on Brier in point estimate; hikurangi is worse in point
estimate with intervals that admit zero. The alpine gap is largely the declared
calibration rule, not the feature: the expanding fit carries the high 2016 rate
forward and averages `p = 0.151` against a realised 0.088, while the 5-year rolling
climatology tracks the decline (`p = 0.112`) — the same mechanism reported in
`docs/insar-gap-score.md`.

Raw-feature rank AUROC (descriptive, direction not flipped): alpine 0.517,
hikurangi 0.414. Mean dispersion with vs without a label: alpine 65.3 vs 62.4 km,
hikurangi 40.4 vs 45.2 km. The hikurangi direction is weakly inverted (lower
dispersion before events) but is one of many descriptive cells, at n = 222, and did
not survive calibration: it is not read as a signal.

### Declared secondaries (descriptive only)

Brier model / catalog; Δlogloss mean [95 % CI].

| lane | cell | n | pos | Brier | catalog | Δlogloss |
|---|---|---|---|---|---|---|
| alpine | peak_conc | 433 | 38 | 0.08588 | 0.07981 | +0.02243 [+0.00282, +0.03951] |
| alpine | peak_row_km | 433 | 38 | 0.08598 | 0.07981 | +0.02265 [−0.00787, +0.04929] |
| alpine | peak_col_km | 433 | 38 | 0.08957 | 0.07981 | +0.03280 [+0.00761, +0.05557] |
| alpine | lag 14 d | 433 | 40 | 0.09085 | 0.08341 | +0.02552 [+0.00328, +0.04652] |
| alpine | lag 60 d | 433 | 39 | 0.08645 | 0.08131 | +0.01514 [−0.00965, +0.03613] |
| alpine | every 5th row | 87 | 7 | 0.08844 | 0.07448 | — |
| hikurangi | peak_conc | 222 | 69 | 0.22228 | 0.22551 | −0.00481 [−0.03187, +0.02183] |
| hikurangi | peak_row_km | 222 | 69 | 0.22764 | 0.22551 | +0.00761 [−0.01011, +0.02962] |
| hikurangi | peak_col_km | 222 | 69 | 0.23023 | 0.22551 | +0.01865 [−0.01675, +0.06386] |
| hikurangi | lag 14 d | 222 | 68 | 0.22615 | 0.22384 | +0.00933 [−0.01185, +0.03387] |
| hikurangi | lag 60 d | 214 | 67 | 0.23451 | 0.22588 | +0.11569 [−0.03462, +0.33245] |
| hikurangi | every 5th row | 45 | 14 | 0.22630 | 0.22416 | — |

The single negative Δlogloss (hikurangi `peak_conc`, −0.005) sits inside one of twelve
secondary cells with an interval spanning zero and a Brier that is worse than the
baseline; it is not evidence.

## 5. Reading the null honestly

- **The probe is weak on purpose.** A single peak pixel is the least robust summary of
  a 2-D phase field: SNAPHU spikes and low-coherence outliers can own it. The spatial
  dispersion of those peaks is therefore an atmosphere/unwrapping statistic as much as
  a deformation statistic. A null here refutes *this cheap location proxy*, not the
  2-D pattern.
- **Coverage is uneven.** Hikurangi is scored on 2020–2025 only: its cached network has
  0 pairs in 2018 and few in 2016–2019, and the ≥4-pair gate pushes the first valued
  epoch to 2019-12. Alpine has no 2022 pairs at all in the cache and stops in March
  2024. Neither lane has a pristine holdout.
- **The reference-offset confound remains.** Pre-2020 products were not
  reference-corrected; a per-file constant offset moves the `argmax |unw|` location.
  Within-epoch dispersion is only partially protected (pairs ending at the same epoch
  can have different `d1` eras).
- **Mixed alpine resolution.** 13 early alpine pairs (2015–2017) are half-resolution
  (4 189 × 4 437, 0.001°/px) against 8 378 × 8 874 (0.0005°/px) for the rest. The km
  conversion uses each file's own geotransform, so locations stay comparable, but the
  finite-fraction gate is looser on the half-resolution grid.
- **No improvement is the result.** Both lanes lose to frozen climatology in point
  estimate, alpine significantly so on logloss under the declared expanding rule. The
  paired deltas are the honest comparison and none is negative with a CI excluding
  zero.
- **Stage C-1 is still untested.** The 2-D raster → vision model angle (off-fault
  strain localisation, locking zones) is not what this probe measured and is not
  refuted here. It still needs a GPU/Colab run.

## 6. Artifacts and reproduction

| artifact | path |
|---|---|
| protocol (sealed before extraction) | `data/eval/research/insar_spatial_c0_v1/protocol.json` |
| results | `data/eval/research/insar_spatial_c0_v1/results.json` |
| per-issue predictions | `data/eval/research/insar_spatial_c0_v1/rows.csv` |
| score table (all cells) | `data/eval/research/insar_spatial_c0_v1/scores.csv` |
| per-pair peak locations | `data/eval/research/insar_spatial_c0_v1/pairs.csv` |
| per-epoch statistic | `data/eval/research/insar_spatial_c0_v1/epochs.csv` |
| hashes | `data/eval/research/insar_spatial_c0_v1/hashes.json` |
| skipped pairs | `data/eval/research/insar_spatial_c0_v1/skipped_{alpine,hikurangi}.csv` |
| red / green / execution logs | `tests_red.log`, `tests_green.log`, `execution.log` |
| script | `scripts/research/insar_spatial_c0.py` |
| tests | `tests/test_insar_spatial_c0.py` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_insar_spatial_c0.py -q   # 19 passed
.venv/Scripts/python.exe scripts/research/insar_spatial_c0.py \
    --workers-alpine 1 --workers-hikurangi 2
```

The run took 33 min on the local cache (alpine extraction ≈ 0.8 pairs/s; hikurangi
≈ 3.5 pairs/s); a rerun with `pairs.csv` present skips all raster reads.

Recorded hashes: protocol `55d91ecc…6bff77`, results `dbb4014f…7947e6`,
rows `c71812b5…5f8c06`, scores `8a4fb7ef…d4082d`, pairs `82523724…fb990b`,
epochs `3f620a9f…571a69`, script `7bb96065…6620ee`.
