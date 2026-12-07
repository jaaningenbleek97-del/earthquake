# Hikurangi-7 label adjudication — GeoNet vs ComCat, event by event (v1)

**Status: research-only catalogue audit. No predictor, feature, card, model, recipe,
ledger or schedule was read for writing or touched. The target is unchanged**
(ComCat primary, M5.0+, 7-day windows, label v2). This audit explains *why* the two
catalogues disagree about that target's outcomes near M5, and reports every
alternative label strictly as sensitivity.

- Audit version: `hikurangi7-label-v1`
- Protocol: `data/eval/research/hikurangi7_label_v1/protocol.json`
  (hash `0be721626c610c777af6ed1c919b18e848f4b3dd005458cd361e5d21a675c9cf`,
  frozen before the first score)
- Final run: `data/eval/research/hikurangi7_label_v1/runs/20261202T222654Z-d200862/`
- Branch / HEAD: `laptop-backup-2026-10-27` / `d200862`
- Tests: `tests/test_hikurangi7_label_adjudication.py`, 21 passed
  (`tests_red.log` = 4 failures before the group/attribution functions existed;
  `tests_green.log`)
- Network: 3 bounded single-event requests, 409,693 bytes total, URL + SHA-256 +
  timestamp retained (§9). No bulk download.

## TL;DR

1. **The modern labels differ by +0.9 percentage points** — ComCat 55/778 = **7.07 %**
   weekly positives, GeoNet 62/778 = **7.97 %**, and **33 of 778 windows (4.2 %) flip**.
   The difference is not a flood of missing earthquakes: 69 of the 120 ComCat M5+
   and 69 of the 103 GeoNet M5+ are the *same* event in both catalogues (70 after
   the one evidence fix in §9).
2. **Half the target is not a moment magnitude.** Of 120 ComCat in-box M5+,
   58 are `mb`, 55 `mww`, 6 `mwr`, 1 `ml` — a moment share of **50.8 %**. An
   Mw-only M5+ label yields **5.27 %** (41/778), not 7.07 %: it is a different
   target, not a repaired one.
3. **Near M5 the disagreement is arithmetic, not seismological.** 32 of 120 ComCat
   M5+ (26.7 %) sit at *exactly* 5.0; 120 of 487 matched near-M5 pairs (4.7–5.3)
   straddle the floor and 173 have |ΔM| > 0.3.
4. **A single magnitude offset does not reconcile the catalogues.** The type-median
   offsets (mb +0.20, mww −0.10, mwr −0.20, ml +0.40) remove 32 of the 120
   floor crossings but create 59 new ones: 147 crossings remain after rescaling.
5. **14 % of the ComCat M5+ disagreement is geometry at the box edge.** 17 of 120
   ComCat M5+ have their GeoNet twin outside 174.6–179.9 E. Twelve of those are in
   the 2016-09-01 East Cape and 2021-03-04 M7.3 sequences straddling the edge.
   GeoNet stores longitudes east of 180° as negative (`-179.888` = `180.112`); an
   unnormalised buffer silently drops 1,294 GeoNet rows and turns a real M6.7/M6.5
   pair into a phantom "ComCat-only" event.
6. **GeoNet carries duplicate origin solutions.** 2,068 GeoNet and 1,143 ComCat
   near-coincident components globally (3,107 / 1,197 rows removed at 60 s / 30 km), including
   consecutive-publicID pairs 7–60 s apart with different magnitudes (5.5/5.2,
   3.9/5.8). In the modern box this removes **0 ComCat and 1 GeoNet M5+**, and the
   label rates are identical with dedup off (7.07 % / 7.97 %).
7. **Prehistory does not bind here.** Recomputing explicit v2 with parents from
   1964 vs truncating at 2012-01-01 changes **0 of 56** ComCat and **0 of 62**
   GeoNet modern mainshocks, although 345 pre-2012 M5+ parents exist and the
   longest aftershock reach ends 2012-01-30.
8. **A union label adds nothing.** All GeoNet-only M5+ (5 automated, 4 after
   evidence) are aftershocks of ComCat mainshocks under v2, so the union rate is
   identical to the target.

## 1. What was adjudicated

| item | value |
|---|---|
| primary target | Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S`, M5.0+, 7 d, v2, ComCat, phase 0 |
| comparison | GeoNet FDSN, same box, deduplicated, v2 |
| modern era | 2012-01-01 → frontier (the GeoNet scope break declared in phase 0) |
| edge policy | association and candidate search in box **+ 1.0°**; label membership by the box alone |
| magnitude policy | **associate before any M5 filter**, so a 4.8-vs-5.1 disagreement appears as a pair, not as a phantom-only event |
| association | one-to-one greedy by (tier, cost); tiers A ≤60 s/50 km, B ≤180 s/100 km, C ≤900 s/200 km; ambiguous within 0.25 cost |
| dedup | same catalogue, ≤60 s and ≤30 km, magnitude-blind grouping, keep-max-magnitude |
| closure | window end + 24 h ≤ the catalogue frontier used |
| frontier | ComCat `2026-12-02T18:00:22.673759Z`; GeoNet last event `17:59:41Z` (mtime `18:09:02Z`) |

Association is deliberately insensitive to the distance gate: 872 pairs at 50 km,
872 at 100 km, 873 at 200 km. Median pair is 1 s and 14.2 km apart.

## 2. Pools and groups (2012-01-01 → frontier, box + 1.0°)

| pool | rows |
|---|---:|
| ComCat buffered | 894 (472 in box) |
| GeoNet buffered | 17,769 (9,274 in box) |
| one-to-one pairs | 872 (A 808, B 52, C 12) |
| pairs flagged ambiguous | 16 |
| physical groups | 17,791 |

Group states: 16,897 GeoNet-only (almost all below the ComCat 4.5 inclusion
floor), 363 buffer-only, 284 both-below-floor, 96 boundary, 69 concordant M5+,
34 ComCat≥5/GeoNet<5, 26 GeoNet≥5/ComCat<5, 22 ComCat-only.

## 3. M5+ decomposition

Automated counts, in-box M5+ per catalogue:

| | ComCat M5+ | GeoNet M5+ |
|---|---:|---:|
| in-box M5+ | **120** | **103** |
| concordant (both ≥5) | 69 | 69 |
| magnitude disagreement (other <5) | 34 | 26 |
| other catalogue places it outside the box | 17 | 3 |
| no counterpart within 200 km / 900 s | 0 | 5 |

After the one evidence-resolved case (§9): **70 concordant, 34/26 disagreements,
16/3 boundary, 0/4 absence**. The remaining 4 GeoNet absences are three genuine
ComCat misses (2019p557887, 2019p809993, 2020p406638, all M5.0, no ComCat event
within 300 km / 24 h) and one ambiguous case (2016p661438).

Direction of the disagreement is not symmetric: ComCat produces **34** M5+ that
GeoNet puts below 5, GeoNet produces **26** the other way. Both are concentrated
in `mb` (28 of 34 ComCat-side; 14 of 26 GeoNet-side), i.e. in exactly the
non-moment half of the label.

## 4. Why the catalogues disagree near M5

### 4.1 Magnitude-scale mixing (the dominant mechanism)

Median ComCat-minus-GeoNet offset on matched tier A/B pairs, by ComCat type:

| ComCat type | n | median ΔM | p05 | p95 |
|---|---:|---:|---:|---:|
| `mb` | 637 | **+0.20** | −0.30 | +0.80 |
| `mww` | 108 | **−0.10** | −0.50 | +0.40 |
| `mwr` | 76 | **−0.20** | −0.50 | +0.20 |
| `ml` | 38 | **+0.40** | 0.00 | +1.31 |
| `mwb` | 1 | −0.20 | — | — |

GeoNet reports one scale (`GNS`, field `magnitude_type = GNS` for all 163,357 rows),
ComCat reports eleven. A body-wave `mb` runs ~0.2 above GeoNet's local/regional
magnitude, a centroid `mww` ~0.1 below. Since the floor is 5.0 and the spread is
±0.5–0.8, the same earthquake lands on opposite sides of the line routinely.

**Rescaling is not a repair.** Applying the type-median offset to GeoNet:
120 crossings → **32 removed, 59 created, 147 remain**. The scale difference is a
distribution, not a constant, so a global offset relocates the disagreement
instead of resolving it. No rescaling enters the target.

### 4.2 Floor quantisation

32 of 120 ComCat M5+ (26.7 %) and 25 of 103 GeoNet M5+ (24.3 %) are exactly 5.0.
A 0.1-unit bulletin difference is enough to move a quarter of the positives.

### 4.3 Epicentre disagreement (same event, different place)

Four matched pairs have both magnitudes ≥5 and >50 km separation, all with
|Δt| ≤ 9 s — same earthquake, different epicentre: 53.7 km (2016-09-01 M7.0/7.1),
54.0 km (2021-03-04 M5.0/5.3), 60.8 km (2020 M5.8/6.0), **77.2 km**
(2021 M5.0/5.2). Offshore location error at the trench edge is tens of km, so
location is a weak identifier and origin time is the strong one.

### 4.4 Boundary and the antimeridian

17 ComCat M5+ and 3 GeoNet M5+ have their twin on the other side of the box edge.
These are label differences by construction, not catalogue failures — but they are
concentrated in two sequences (6 events on 2016-09-01, 6 on 2021-03-04…11).

The antimeridian is a trap. GeoNet stores `-179.888` where ComCat stores `179.66`.
A numeric `173.6 ≤ lon ≤ 180.9` buffer drops the GeoNet row and reports the event
as a ComCat-only M5+; the 2014-11-16 M6.7 (`usc000sxye` / `2014p864702`, M6.5) was
misclassified exactly this way before the longitude normalisation was added. The
final build normalises longitude into the box frame and keeps 84 extra ComCat and
1,294 extra GeoNet rows that a naive buffer discards.

### 4.5 Duplicates

GeoNet's FDSN event service returns more than one origin solution for some
earthquakes: consecutive publicIDs 7–60 s apart, 0–30 km apart, with different
magnitudes and depths (e.g. `2014p715167/8` 5.5/5.2 16 s apart; `2016p671993/5`
3.9/5.7 60 s apart; `2016p858115/6/7` 5.1/5.1/4.9 within 31 s). ComCat carries the
same phenomenon in its ISC-GEM era (`iscgem805428/9/30`, one 1960s M8.2 listed
three times). Dedup is therefore applied to both, magnitude-blind, before
association. Effect on the target: **0 ComCat M5+ and 1 GeoNet M5+ removed in the
modern box**, and rates are identical without dedup (7.07 % / 7.97 %).

### 4.6 Genuine absence

After the boundary fix, ComCat has **no** in-box modern M5+ that GeoNet lacks
entirely. GeoNet has three M5.0s that ComCat never reported within 300 km / 24 h
(2019-07-26, 2019-10-27, 2020-05-30). Both catalogues are therefore incomplete in
opposite directions; overlap is not completeness.

## 5. Label sensitivity (target unchanged)

Closed windows on the strict intersection: 778 of 779 (one window open at the
frontier).

| variant | positives | rate | 95 % Wilson | episodes |
|---|---:|---:|---|---:|
| **T — ComCat v2 (target)** | 55 | **7.07 %** | [5.47, 9.09] | 54 |
| T_trunc (parents from 2012) | 55 | 7.07 % | [5.47, 9.09] | 54 |
| G — GeoNet v2, dedup | 62 | **7.97 %** | [6.27, 10.09] | 60 |
| G_trunc | 62 | 7.97 % | [6.27, 10.09] | 60 |
| U — union, native magnitudes | 55 | 7.07 % | [5.47, 9.09] | 54 |
| T_mw — moment-magnitudes only | 41 | **5.27 %** | [3.91, 7.07] | 40 |

**Flips, T vs G: 33 windows** (13 ComCat-only, 20 GeoNet-only). Causes, from the
driving group's state:

| cause | flips |
|---|---:|
| GeoNet ≥5, ComCat <5 | 18 |
| ComCat ≥5, GeoNet <5 | 10 |
| GeoNet places it outside the box | 3 |
| GeoNet-only event (no ComCat counterpart) | 2 |

So **28 of 33 flips (85 %) are magnitude-scale disagreements at the 5.0 line**,
3 are geometry, 2 are true absence. The remaining 745 windows agree.

**T vs T_mw: 14 flips**, all ComCat-only: 7 where the event is `mb ≥5` and the
GeoNet twin <5, 7 where it is a concordant M5+ that is not a moment magnitude.
A quarter of the target's positives are `mb`/`ml` only.

Phase sensitivity (same windows, 7 stride phases): T 7.07–7.21 %, G 7.85–7.97 %.
The T–G gap (0.9 pt) is larger than the phase spread (0.14 pt), so it is not a
week-start artefact.

Union adds no positives because all GeoNet-only M5+ are aftershocks under v2
(5 automated, 4 after evidence) — none is promoted to a mainshock. This is a
statement about *this* label's declustering, not about GeoNet's information.

## 6. Issue-time and outcome maturity

- **Closure.** Every window requires `end + 24 h ≤ frontier`. 778 of 779 modern
  phase-0 windows are closed on both catalogues; 1 is dropped as unknown.
- **`available_at` is modelled, not archival.** ComCat M5+ median lag 48 h
  (83.3 % > 24 h); GeoNet M5+ median 24 h (0 % > 24 h). These are the ingestor's
  magnitude-dependent delay model, not observed publication times. A real
  issue-time card must carry its own `available_at` gate; this audit cannot
  certify that a card issued at T knew the event.
- **ComCat versions.** 31 modern in-box events have multiple versions (191 rows),
  0 of them finish `deleted`. Registered revisions are reviewed, not removed.
- **Retrospective by construction.** The adjudication uses final catalogues.
  M5–6 magnitudes are routinely revised, and none of the revision history for
  GeoNet is available locally.

## 7. What this does not establish

- **Not completeness.** Knowing which events both catalogues share says nothing
  about events neither recorded. The three GeoNet-only M5.0s and the absence of
  any ComCat-only M5+ are statements about *these two files*, not the earth.
- **Not a harmonised magnitude.** The offsets are descriptive medians on matched
  pairs; they do not convert `mb` to `Mw`, and no conversion is applied.
- **Not a repair of the target.** The target stays ComCat-primary. GeoNet-primary,
  union and Mw-only are labelled sensitivity, each with a different meaning:
  GeoNet-primary is a local-network target; Mw-only is a moment-magnitude target
  with 26 % fewer positives.
- **Not tuned on a feature.** No feature was computed, no predictor fitted, no
  strategy ranked. The only post-hoc adjustments are a serialization fix, an
  ambiguity annotation and the antimeridian normalisation, all before the final
  run and all visible in the run history (§10).
- **Small numbers.** 33 flips, 34/26 disagreements, 17 boundary events. The
  direction of each mechanism is clear; the per-mechanism counts carry Poisson-ish
  uncertainty of ±15–25 %.

## 8. Files

| item | path |
|---|---|
| script (pure functions + `--run`) | `scripts/research/hikurangi7_label_adjudication.py` |
| tests (21, hermetic) | `tests/test_hikurangi7_label_adjudication.py` |
| protocol (pre-registered) | `data/eval/research/hikurangi7_label_v1/protocol.json` |
| final run | `…/runs/20261202T222654Z-d200862/` |
| every group, both catalogues | `…/groups.csv` (17,791 rows) |
| every matched pair | `…/pairs.csv` (872 rows) |
| M5+ exclusion ledger | `…/exclusions.csv` (85 rows) |
| near-M5 pairs | `…/near_m5_pairs.csv` |
| window flips | `…/flips_T_vs_G.csv`, `…_U.csv`, `…_T_mw.csv` |
| per-window label matrix | `…/window_labels.csv` |
| evidence case file | `…/case_adjudications.json` |
| fetch receipts | `…/receipts/receipts.json`, `…/receipts/raw/` |
| hashes | `…/checksums.json`, `…/manifest.json` |
| executed log | `…/execution.log` |

## 9. Bounded public metadata (only what was needed)

| request | HTTP | bytes | SHA-256 (first 16) |
|---|---:|---:|---|
| ComCat `us10006jfz` GeoJSON | 200 | 43,448 | `b98539ee9537df8b` |
| GeoNet `2016p661723` QuakeML | 200 | 366,005 | `0158fc2d0829b0c4` |
| GeoNet `format=csv` probe (unsupported) | 400 | 240 | `8778317eb4cbd9b1` |

Total 409,693 bytes. The QuakeML contains exactly **one origin** for
`2016p661723` (6.05 `M`, 18.2 km, 179.662 E) while ComCat has `us10006jfz`
(5.5 `mb`, 10 km, 178.715 E) 7 s later — one earthquake, 86 km and 0.55 magnitude
units apart. The automated one-to-one rule had paired the ComCat event with a
small GeoNet event 50 km away and left the M6.0 unpaired, which is why the
evidence-adjusted table in §3 differs by one event in three cells. Nothing else
was fetched; the three genuine absences are statements from the local files.

## 10. Run history (append-only)

| run | status |
|---|---|
| `20261202T220737Z-d200862` | superseded — `summary.json` was invalid JSON (NaN serializer) before any number was quoted |
| `20261202T221259Z-d200862` | superseded — valid numbers, before suppressed-candidate annotation |
| `20261202T222001Z-d200862` | superseded — before antimeridian longitude normalisation |
| `20261202T222400Z-d200862` | superseded — first antimeridian fix wrapped events just west of the box (pool 681 instead of 894) |
| **`20261202T222654Z-d200862`** | **final** — 21 tests, 894/17,769 pool, 872 pairs |

The earlier runs are kept, not rewritten: the defect they expose (a numeric
longitude test around 180°) is part of the result.

## 11. Reproduce

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_label_adjudication.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_label_adjudication.py --emit-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_label_adjudication.py --run
```

`--emit-protocol` refuses to overwrite a different declaration; `--run` refuses a
mutated protocol and writes a new run directory under `runs/<UTC>-<sha>/`.
