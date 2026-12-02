# InSAR gap repair — matched score (v1)

Research only. Post-hoc retrospective re-scoring of the **already computed** InSAR
spatial-pattern series; nothing frozen (labels, models, cards, ledger, schedules) is
modified, no data is downloaded and no live table is written.

Question: does the gap-repaired InSAR pair network (`*_gappatched`) carry more
mainshock information than the original network (`*`), at the **same issue dates** and
under the **same scoring rule**?

## 0. Protocol (declared before scoring)

Recorded here, and written to `data/eval/research/insar_gap_score_v1/protocol.json`
with a sha256 of the config + input files by `scripts/research/insar_gap_score.py`
*before* any score is computed. If the numbers below were ever produced by a different
rule, that protocol file is the authority, not this prose.

### Endpoint
Brier score and log loss of a 30-day first/mainshock probability, per region, per
feature, per arm (original / gap-patched), **plus** the same two scores for the frozen
catalog-climatology baseline on the identical rows. Primary comparison: the paired
per-row difference patched − original, with a moving-block bootstrap CI.

### Labels
Frozen v2 first/mainshock labels, 30-day horizon, read from the frozen tape
`data/eval/strategy_tape_2008_v2/tape.npz` as `30_{region}_y` (label_version 2,
`fresh_hits` → `decluster_causal_v2`, space 200 km / time 10 d). Region definitions are
the frozen `REGIONS` boxes: `alpine_fault` (mag ≥ 5.0) and `hikurangi` (mag ≥ 5.0).
The window is `[T, T+30d)` — the standing label convention, unchanged here.

**Hawke's Bay has no frozen regional label.** It is therefore *not scored*; its series
is reported descriptively only (coverage, changed epochs, feature spread). The only
frozen superset is the Hikurangi box, and the hawkes frame footprint (173.87–177.63°E,
−40.33 to −37.23°S, read from the cached GeoTIFF geotransform) is mostly inside that
box, but the box is much larger than the frame and the label would be dominated by
events the frame cannot see. Mapping hawkes → hikurangi is *not* adopted as a Hawke's
Bay test.

### Issue dates
One shared set per region, used by both arms and by the baseline:
- daily candidates from `max(first epoch of either arm) + lag` to
  `max(last epoch of either arm) + lag`, then every 7th day from the first eligible
  date (weekly cadence), so overlapping 30-day labels are still handled explicitly;
- a row is eligible only if **both** arms have a usable as-of value (below) **and**
  both arms' calibrators are ready (below) **and** `T + 30d ≤ catalog_end`
  (2026-11-28).

### Strictly forward join + publication lag
The per-epoch value in `insar_los_pattern_{slug}_{feature}[_gappatched].csv` is the mean
feature over pairs whose **right endpoint** is that epoch. That is verified at run time
by recomputing each epoch's mean from the pair caches (`insar_pat_{slug}[_gappatch].csv`)
and requiring agreement (max abs diff < 1e-9) and that the epoch equals the pair's `d2`
— recorded in `results.json`.

At issue date `T` the arm may only use the newest epoch `e` with `e + 30d ≤ T`
(**conservative assumed publication lag of 30 days** — no point-in-time LiCSAR product
vintage exists locally). No interpolation: the last usable epoch is forward-filled, and
its age (`T − e`) is reported per arm. 30 days is a stated assumption, not a measurement;
sensitivity at 14 and 60 days is reported as a declared secondary, not as the primary.

### Probability rule (identical for both arms and both features)
Single-predictor logistic calibration, strictly expanding:
- history = earlier rows of the same arm whose 30-day label window has closed by `T`
  (`issue + 30d ≤ T`);
- predictor standardised with the history mean/sd only, `z` clipped to ±3;
- IRLS logistic, weak ridge 1e-3 on the slope, linear predictor clipped to ±6;
- ready only when the history has ≥ 40 rows, ≥ 6 positive and ≥ 6 negative labels;
  otherwise the row is dropped (both arms must be ready, so the row set stays identical).
The catalog baseline is the frozen point-in-time climatology `30_{region}_c` (5-year
shifted rolling hit rate, already used by the standing desk) at the same dates.

This is a direction-free fit: if the feature is inverted, the arm will learn the
inverted sign and the score says so. It is a calibration, not a tuned classifier — no
hyper-parameter is chosen from the scored window.

### Inference
Moving-block bootstrap, block = 5 consecutive weekly rows (covers 30-day label overlap),
2 000 resamples, seed 0, 95% percentile interval on the mean per-row difference
(negative ⇒ patched better). No multiplicity correction across 2 regions × 2 features;
all four primary cells are reported.

### Secondary, pre-declared
- "both fresh" subset: rows where both arms' as-of age ≤ 45 days — isolates the value
  change from the availability/freshness change.
- lag sensitivity: lag = 14 and 60 days, same rows rule applied per lag.
- non-overlapping robustness: every 5th row (≥ 35-day spacing).

### Declared limits (before seeing scores)
Retrospective and post-hoc, not prospective. Two frames, 4 primary cells, small event
counts; the two arms share labels and overlap in time, so the effective N is much
smaller than the row count. InSAR spatial std/gradient is atmosphere-sensitive and
reference-offset-invariant only for a constant shift. A 30-day assumed lag is not a
product vintage. The 30-day label includes an event exactly at `T` (standing
convention). Brier/logloss compare a fitted arm against a fixed climatology — a win is
not a validated warning, and a loss does not prove InSAR is uninformative.

## 1. Result — null: the repair changes the data, not the forecast

Protocol sealed at `sha256 6b1fb12115ebfed1071bfd267585c82bca8ecaf528df0cf80957c097f9991def`
before any score was computed (`protocol.json` mtime precedes `results.json`). Run is
deterministic: re-running reproduces the same bytes.

**Integrity checks passed.** Every epoch of all six series/arms reproduces its
pair-cache mean exactly (max abs diff 2.8e-14, 0 mismatched epochs), so the forward
join really uses pair right endpoints. Both features in a lane share identical
issue-date and label rows (`results.json` → `checks.row_identity`).

Primary (30-day lag, weekly, identical rows for both arms and the baseline):

| lane | feature | rows | pos | runs | Brier orig | Brier patched | Brier catalog | logloss orig | logloss patched | logloss catalog |
|---|---|---|---|---|---|---|---|---|---|---|
| alpine | std_mm | 443 | 40 | 9 | 0.09168 | 0.09173 | **0.08198** | 0.33404 | 0.33411 | 0.30295 |
| alpine | grad_mm | 443 | 40 | 9 | 0.09493 | 0.09532 | **0.08198** | 0.34640 | 0.34573 | 0.30295 |
| hikurangi | std_mm | 389 | 114 | 19 | 0.22110 | 0.22115 | **0.21491** | 0.65193 | 0.65205 | 0.62344 |
| hikurangi | grad_mm | 389 | 114 | 19 | 0.21842 | 0.21843 | **0.21491** | 0.63245 | 0.63248 | 0.62344 |

Spans: alpine 2015-10-06 → 2024-03-26, hikurangi 2017-09-09 → 2025-02-15.

**Patched − original** (moving-block bootstrap, 5 weekly rows, 2 000 reps):

| lane | feature | ΔBrier [95% CI] | Δlogloss [95% CI] |
|---|---|---|---|
| alpine | std_mm | +0.000047 [−0.000424, +0.000516] | +0.00007 [−0.00108, +0.00123] |
| alpine | grad_mm | +0.000393 [−0.003100, +0.002922] | −0.00067 [−0.02326, +0.01541] |
| hikurangi | std_mm | +0.000046 [−0.000001, +0.000140] | +0.00012 [−0.000002, +0.00036] |
| hikurangi | grad_mm | +0.000012 [−0.000001, +0.000038] | +0.00003 [−0.000002, +0.00010] |

Every interval admits zero. The repair moves Brier by less than ±0.003 in the worst
cell and by ~5e-5 where the network changed most (alpine). Hikurangi's intervals
essentially touch zero (lower bound −7e-7 Brier, −2e-6 logloss) because exactly **one**
epoch value changed (638 vs 637 pair rows), so the arm difference is a rounding-level
nudge, not a signal.

**Both arms lose to the frozen catalog climatology** on the primary rows (Brier skill
−0.118 / −0.163 alpine std / grad; −0.029 / −0.016 hikurangi). The mechanism is shared,
not repair-specific: the expanding logistic inherits the higher 2015–17 alpine rate and
averages `p ≈ 0.166` against a realised 0.090, while the 5-year rolling catalog baseline
adapts (`mean p = 0.113`). So the arm-vs-climatology gap is a property of the declared
calibration rule; the repaired-vs-original question rests on the paired delta, which is
flat.

Support (what the repair did): alpine original 162 epochs / 1 492 pair rows (1 043 finite
features) ending 2021-12-13; patched 208 epochs / 1 907 pair rows (1 458 finite) ending
2024-03-02; **61 of 162 common epochs changed**. Hikurangi 173 epochs both arms
(637 → 638 pair rows), 1 changed epoch. Hawke's Bay 215 epochs both arms (803 → 806),
3 changed epochs. 120 of 443 alpine rows (27%) fall after the original network's last
epoch; there the original arm is on average 418 days stale against 129 for the patched
arm — and the score still does not improve.

### Declared secondaries

Both-fresh subset (as-of age ≤ 45 d, 268 alpine / 264 hikurangi rows): alpine std
0.10411 / 0.10418 / 0.09029, grad 0.10696 / 0.10741 / 0.09029; hikurangi std
0.20974 / 0.20980 / 0.21239, grad 0.20961 / 0.20963 / 0.21239 (orig / patched /
catalog). No patched advantage.

Non-overlapping (every 5th row, 89 alpine / 78 hikurangi rows): alpine std
0.10006 / 0.10018 / 0.09051, grad 0.10017 / 0.10118 / 0.09051; hikurangi std
0.21032 / 0.21031 / 0.20402, grad 0.20942 / 0.20942 / 0.20402.

Lag sensitivity (Brier orig / patched / catalog; Δlogloss patched−orig):

| lag | alpine std | alpine grad | hikurangi std | hikurangi grad |
|---|---|---|---|---|
| 14 d | 0.09951 / 0.09896 / 0.08392; −0.00228 [−0.00443, −0.00019] | 0.09742 / 0.09791 / 0.08392; +0.00102 | 0.21991 / 0.21997 / 0.21411; +0.00017 | 0.21591 / 0.21594 / 0.21411; +0.00008 |
| 60 d | 0.08651 / 0.08629 / 0.07840; −0.00106 [−0.00234, +0.00027] | 0.08618 / 0.08627 / 0.07840; +0.00015 | 0.22119 / 0.22125 / 0.21239; +0.00015 | 0.21461 / 0.21458 / 0.21239; −0.00006 |

One cell of twelve (alpine std, 14-day lag) excludes zero, in favour of the patched arm
(−0.0023 logloss). At the pre-declared 30-day lag the same cell is +0.0001, and both
arms remain worse than the catalog baseline in every lag. With four primary cells and
twelve lag cells, a single marginal interval is not evidence of skill and is not read
as one.

### Hawke's Bay

Not scored: no frozen regional v2 label exists. The frame footprint
(173.87–177.63°E, −40.33 to −37.23°S, from the cached GeoTIFF geotransform) is mostly
inside the Hikurangi box, but that box is far larger than the frame, so a
Hikurangi-box score would be a test of the wider East Coast box, not of Hawke's Bay.
Reported descriptively only: 215 epochs, 3 changed, right-endpoint verification ok.

### Verdict

Repairing the InSAR pair gaps does not change the 30-day first/mainshock information
carried by the frame-average spatial pattern. The added Alpine epochs (2022–2024) and
the 61 revised epoch means produce a patched arm statistically indistinguishable from
the original at every primary cell, and neither beats catalog climatology. This is
consistent with the standing InSAR scalar/pattern nulls (`docs/insar-imagery.md`): the
gap repair fixed coverage, not skill. It does **not** refute the 2-D raster → vision
model angle (Stage C-1), which is untested.

## 2. Artifacts and reproduction

| artifact | path |
|---|---|
| protocol (sealed before scoring) | `data/eval/research/insar_gap_score_v1/protocol.json` |
| results | `data/eval/research/insar_gap_score_v1/results.json` |
| per-row predictions | `data/eval/research/insar_gap_score_v1/rows.csv` |
| score table | `data/eval/research/insar_gap_score_v1/scores.csv` |
| hashes | `data/eval/research/insar_gap_score_v1/hashes.json` |
| red / green / run logs | `tests_red.log`, `tests_green.log`, `execution.log` |
| script | `scripts/research/insar_gap_score.py` |
| tests | `tests/test_insar_gap_score.py` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_insar_gap_score.py -q   # 12 passed
.venv/Scripts/python.exe scripts/research/insar_gap_score.py
```

Recorded hashes: protocol `6b1fb121…f9991def`, results `ddd27ff8…816497a`,
rows `f2de33df…d5df54`, scores `9adf1de3…1b56c5`, script `89c83729…a583e3f`.
