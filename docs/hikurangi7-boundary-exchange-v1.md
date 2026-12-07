# Hikurangi-7 boundary exchange — reciprocal small-quake exchange vs ordinary swarms (v1)

**Status: research-only. Test 1 of 2. No model, card, recipe, ledger or schedule
was touched, nothing was committed or pushed, and no branch was switched.**
Test 2 was not started.

- Audit version: `hikurangi7-boundary-exchange-v1`
- Protocol: `data/eval/research/hikurangi7_boundary_exchange_v1/protocol.json`
  (SHA-256 `0ed8985d5ed4d8dd3230baa8eacca9646301852bcc560c5b85e3deddd4b7d350`,
  written before any association was computed; `--run` refuses a mutated protocol)
- Headline run: `data/eval/research/hikurangi7_boundary_exchange_v1/runs/20261203T091736Z-3377053/`
- Pre-registration disclosures: `…/protocol_amendments.json` (read this with the result)
- Tests: `tests/test_hikurangi7_boundary_exchange_v1.py`, **26 passed**
  (`tests_red.log` = module absent, 24 errors; `tests_green.log` = final suite)
- Branch / HEAD: `laptop-backup-2026-10-27` / `3377053`
- Network: **none**. Bytes downloaded: **0**. Only local parquet and JSON.

---

## 1. Verdict

**Association tested, and the answer is negative.** The measurement gate passed on
every predeclared criterion, so the locked retrospective was run instead of being
blocked. Reciprocal exchange across the fixed boundaries does **not** distinguish
v2 M5+ pre-mainshock windows from ordinary-swarm controls:

- Primary AUC **0.522**, year-block bootstrap 95 % CI **[0.443, 0.609]**,
  one-sided p = **0.334** (two-sided 0.668). n = 36 cases / 396 controls.
- The v1 (aftershock-inclusive) label gives AUC **0.500**: there is no
  aftershock-only gain hiding behind the v2 null.
- The observed value is beaten by **5 of 11** null variants, including an
  arbitrary **+30-day shift of the small-quake series (AUC 0.624)**. An
  alignment-free shift produces a stronger apparent "association" than the real
  pre-mainshock alignment.
- Secondary proper score: Brier **0.07341** vs climatology **0.07195**,
  **BSS −0.020** on 2017–2026 (n = 270). Worse than the base rate.

This is not a "no data" result and not a broken detector: an end-to-end injection
of 4 alternating events per case window raises the AUC to **0.627** (p = 0.006),
8 events to 0.729, 12 to 0.807. The pipeline can see a planted reciprocal
exchange at roughly the strength the physical hypothesis would need. It does not
see one in the real catalogue.

---

## 2. Question and fixed target

> Does reciprocal small-quake exchange across pre-fixed Hikurangi patch
> boundaries distinguish pre-mainshock activity from ordinary swarms?

The forecast target is unchanged: Hikurangi bbox `174.6–179.9 E`, `42.4–37.0 S`,
**M5.0+**, **next 7 days**, **LABEL_V2** first/mainshock, weekly cadence, ComCat
label catalogue. The predictor side is a *measurement*, not a fitted model.

| item | value |
|---|---|
| candidate issue windows | 883 |
| closed windows (occurrence) | **882** (1 dropped: end + 24 h > ComCat frontier) |
| v2 positives | **67** (7.60 %) |
| v1 positives | 76 (8.62 %) |
| windows with a defined exchange statistic | 666 (75.5 %) |
| eligible v2 positives | 50 |
| eligible and aftershock-free (case set) | **36** |
| eligible aftershock-free negatives (control pool) | **398** |
| eligible but aftershock-tainted negatives | 218 (excluded) |

The v2 count reproduces phase 0's 2010+ total exactly (41 in 2010–2019 + 26 in
2020–2026 = 67), so the label tape is the frozen one, not a re-derivation.

Availability, occurrence and closure are separate: membership is graded on each
event's `observed_at`; every predictor input satisfies `available_at ≤ T`; and
a window is graded only when the ComCat query frontier is at or beyond
`end + 24 h`. The last graded window runs 2026-11-20 → 2026-11-27 (+24 h =
2026-11-28), against a frontier of 2026-12-03 00:30 UTC; the next candidate
window is the one dropped.

---

## 3. Geometry — a declared proxy, not a mapped interface

No Slab2/interface grid exists in the checkout. The patches are therefore a
**map-view along-strike proxy**, and every statement below inherits that limit.

- Fixed azimuth **042°** (Hikurangi margin strike), origin at the box SW corner
  `(174.6, −42.4)`; events projected to along-strike `u` (km).
- **3 patches**, boundaries at the **terciles of `u` for GeoNet M4.0+ events in
  1990–2009**: `u = 429.5 km` and `u = 575.0 km`, from 5,214 training events.
- The boundary recipe uses only coordinates and an old, outcome-blind catalogue.
  It never uses a mainshock epicentre, a future event, or a post-issue revision.
- **Guard band ±10 km** around each boundary handles horizontal location error.
  It removes 9.3 % of the analysis events. A ±20 km boundary shift is one of the
  nulls.
- Depth is not used for assignment (all depths). In the design probe an ≤ 70 km
  arm cut eligible positives from 30 to 11 and eligible windows from 43 % to
  16 %, so it was not carried into the frozen test; depth mixing is a declared
  limitation, not a hidden control.

---

## 4. Statistic — one opportunity-normalised, two-direction exchange

For adjacent patches *i, j* in a measurement window, take the time-ordered
sequence of events assigned to the pair (other patches are skipped). A **flip**
is a pair of consecutive events of that pair, in different patches, no more than
**5 days** apart.

Under a random interleaving of the same `n_i, n_j` events the expected number of
`i→j` flips is exactly

```
E[n_ij] = n_i * n_j / (n_i + n_j)
```

The per-pair statistic is `r_p = sqrt(n_ij · n_ji) / E_p`: **0** for
one-directional migration, **1** for random interleaving, `> 1` for reciprocal
ping-pong above chance. The window value is the ratio of sums over eligible
pairs, so pairs with more opportunity carry more weight:

```
X = Σ_p sqrt(n_ij · n_ji) / Σ_p (n_i n_j / (n_i + n_j))
```

- Eligibility: at least one adjacent pair with **≥ 2 events in each patch**
  (two events are the minimum needed for a return flip).
- Window: **21 days ending at T − 2 d**, because the GeoNet archive answers at
  ≥ 2.0 days old (intake audit). Shorter windows were rejected at design time:
  a 14-day window kept only 55 % of windows eligible and a 7-day window left a
  median of ~5 events in the whole box, too few for a two-patch return.
- Causal short de-clutter: an event is dropped only if an **earlier**,
  at-least-as-large event sits within 15 km and 3 days (25.9 % loss).
- Polarity declared **positive** (higher exchange before mainshocks). The
  two-sided p and the inverted direction are always reported, because a
  one-sided test cannot distinguish "no effect" from "opposite effect".

**The statistic is not a raw count.** It is a ratio to a count-based expectation,
so busier windows do not mechanically score higher. The null still depends on
counts, which is why controls were meant to be count-matched — see §8 for why
that match turned out to be nearly vacuous.

---

## 5. Contamination rules

- **Aftershock taint.** A window is excluded if any in-box M5+ occurred in
  `[T − 30 d, T)`. This removes 14 of 50 eligible v2 positives (28 %) and 218
  eligible negatives. It is the rule that makes the v1-vs-v2 comparison
  interpretable: shifting the label forward one week lands *every* case in a
  tainted window, which is exactly the aftershock confound the rule is for.
- **Shared bursts.** Guard band + short de-clutter + a within-episode shuffle
  null (24 h / 50 km chains) address a single sequence straddling a boundary.
  The shuffle null is weak here because episodes rarely straddle a boundary
  (§9), and that weakness is reported rather than hidden.
- **No future mainshock epicentres.** Geometry uses small-quake coordinates from
  1990–2009 only. Controls are chosen from label membership and window counts,
  never from an epicentre.
- **Two independent networks.** The outcome is ComCat M5+; the measurement is
  GeoNet M3.4+. A detection change in one does not mechanically produce the
  other.

---

## 6. Gate results

| gate | criterion | result |
|---|---|---|
| G1 coverage | frontier closes every graded window; GeoNet tail ≤ 14 d | **PASS** — frontier `2026-12-03T00:30:15Z`, GeoNet last event `2026-12-02T17:59:41Z` (0.27 d) |
| G2 completeness | M floor ≥ MAXC + 0.2 in every patch and 4-year block | **PASS** — MAXC **3.2** in all three patches and all five blocks (2010–2013, 2014–2017, 2018–2021, 2022–2025, 2026); floor 3.4 |
| G3 location | guard band ≥ 1σ plus jitter/boundary nulls | **PASS** — 10 km ≥ 8 km; boundary ±20 km and epicentre-jitter nulls executed |
| G4 availability | ≥ 95 % of small events carry the declared 48 h lag | **PASS** — **98.0 %**; measurement ends at `T − 2 d` |
| G5 sample | ≥ 30 cases, ≥ 100 controls, ≥ 40 % eligible | **PASS** — **36 / 398 / 75.5 %** |
| G6 power | ≥ 0.80 at d = 0.50 with year clustering | **PASS** — **0.865** (MDE d = **0.451**) |

MAXC is estimated on the **unfloored** catalogue (M ≥ 3.0). Estimating it on the
analysis sample is floor-limited and returns the floor itself; that error blocked
the first run and is recorded as amendment A1.

---

## 7. Association result (locked retrospective)

Primary: AUC of `X` for 36 cases vs 396 aftershock-free controls (declared
count-similarity match; see §8 for why it barely binds), 2010-01-01 → ComCat
frontier, one-sided α = 0.05.

| statistic | value |
|---|---|
| AUC (matched controls) | **0.522** |
| year-block bootstrap 95 % CI | **[0.443, 0.609]** |
| one-sided / two-sided p | 0.334 / 0.668 |
| AUC (all 398 controls) | 0.523 |
| AUC, v1 label (aftershock-inclusive) | 0.500 |
| post-hoc nearest-3 control AUC | 0.492 |
| mean X, cases vs controls | 0.825 vs 0.787 |
| median X, cases vs controls | 0.861 vs 0.859 |
| share X > 0 | 94.4 % vs 88.1 % |
| mean small events per window | 17.1 vs 13.4 |

The cases are *busier* (17.1 vs 13.4 events), so the slight AUC excess is at
least partly an activity-level effect; once controls are matched tightly on
count (nearest 3), the AUC falls to 0.492. Neither arm is distinguishable from
chance.

**Chronological proper-score arm (secondary).** Train 2010–2016, test 2017–2026,
a train-only rank map from `X` to a probability (4 quantile bins, Laplace
smoothed):

| | value |
|---|---|
| Brier, model | 0.07341 |
| Brier, climatology | 0.07195 |
| BSS | **−0.020** |
| n train / test | 162 / 270 |

2010–2026 has been used repeatedly in this repository. This is a **locked
retrospective**, not a holdout; only 2027+ would be pristine.

---

## 8. Controls, matching and ordinary swarms

The primary control set was defined as eligible, aftershock-free negatives with
`|Δn| ≤ 2` and `|Δyear| ≤ 3` from each case. **That match covered 396 of 398
controls (99.5 %)**, i.e. it did not bite. The honest description is therefore
"all eligible aftershock-free controls, with a count-similarity constraint that
almost everything satisfies", not a tightly matched swarm design.

A post-hoc nearest-count arm (3 controls per case, lexicographic on |Δn| then
|Δyear|) is reported as descriptive only: AUC 0.492, n_ctrl = 87. It confirms
the null and does not rescue or replace the primary.

An ordinary-swarm *subset* with a stricter activity floor was not predeclared and
was not scored; doing so now would be a post-hoc subgroup. The count-matched and
nearest-count arms are the declared stand-ins.

---

## 9. Null battery

`X` was recomputed or relabelled under each null; AUC is always cases vs the same
matched controls.

| null | AUC | reading |
|---|---:|---|
| N1 label shift −26 w / +26 w | 0.498 / 0.501 | rate- and clustering-preserving; no alignment |
| N1 label shift −52 w / +52 w | 0.521 / 0.489 | no alignment |
| N1 label shift −1 w | 0.565 | the week *before* the mainshock scores higher |
| N1 label shift +1 w | undefined | every shifted case lands in an aftershock-tainted window |
| N2 boundary shift −20 / +20 km | 0.533 / 0.549 | moving both boundaries beats the real geometry |
| N3 epicentre jitter σ = 8 km (20 draws) | mean 0.519, p95 0.537 | jitter alone reproduces the observed AUC |
| N4 within-episode shuffle (20 draws) | 0.521 | weak null: episodes rarely straddle a boundary |
| N5 small-quake time shift +30 d / +90 d | **0.624 / 0.583** | an arbitrary time shift beats the real alignment |

Families beaten: **6 / 11**. The observed 0.522 does not exceed any sensible
null threshold: the sign of the predeclared effect is nominally present but is
smaller than what arbitrary shifts and boundary moves produce. The correct
reading is **no specific association**, not "a weak positive trend".

---

## 10. Power, missing windows and injection

- Design effect for the AUC contrast: **1.00**. Year-block bootstrap SE 0.0429,
  delete-one-year jackknife SE 0.0448, i.i.d. formula 0.0503. A mean-level
  year ICC of 0.11 exists but is common-mode between cases and controls and
  cancels in the contrast.
- Power at d = 0.25 / 0.50 / 0.75 / 1.00: **0.40 / 0.865 / 0.991 / 1.000**.
- MDE at 80 % power: **d = 0.451** (AUC ≈ 0.625).
- Missing-window sensitivity: dropping 20 % of windows gives **0.793** at
  d = 0.50 (MDE d = 0.505); dropping 40 % gives **0.691** (MDE d = 0.584).
- End-to-end injection of alternating events into case windows:

| injected events per case | AUC | one-sided p |
|---:|---:|---:|
| 0 | 0.522 | 0.334 |
| 4 | 0.627 | 0.0058 |
| 8 | 0.729 | 2.7 × 10⁻⁶ |
| 12 | 0.807 | 5.5 × 10⁻¹⁰ |

The injection is the key interpretation guard: the null is a property of the
catalogue, not of a statistic that cannot move.

---

## 11. Stop rules (as predeclared and as executed)

1. Any of G1–G4 fails → no association scoring. (Executed at run 085742: G2
   failed while MAXC was computed on the floored sample; no association was
   computed in that run.)
2. G5 fails → no association scoring.
3. G6 fails → no association scoring.
4. Null battery unavailable → no interpretation.
5. No parameter changed after an association is seen. (Violated in letter by
   A2–A4; see §12. None changes a gate verdict or the primary result.)
6. Any later change is labelled post hoc and re-tested on untouched data. (The
   nearest-3 arm is labelled post hoc; no untouched sample exists here.)
7. 2010–2026 is reused, not pristine.

---

## 12. Protocol deviations (full disclosure)

The protocol was frozen before any score. Six runs are retained; the first
blocked on a completeness implementation bug, and three amendments followed the
first gate-passing run. The final run only writes the full execution log. `protocol_amendments.json` records them in order:

| id | change | effect |
|---|---|---|
| A1 | MAXC on the unfloored catalogue, not the analysis sample | G2 FAIL → PASS (no association had been scored) |
| A2 | G5 counts analysable (untainted) positives: 50 → 36 | still PASS (≥ 30) |
| A3 | power: analytic AUC form with a design effect instead of the resampling simulation (which created artificial ties and gave 0.995) | still PASS (0.865) |
| A4 | post-hoc nearest-3 arm + end-to-end injection curve, both labelled | post-hoc, descriptive only |

A2–A4 were made after the 09:00:50 association was visible. None changes a gate
verdict, and the primary statistic, controls, era, geometry, floor, guard,
window, lag and α were untouched. The primary result is identical (AUC 0.522) in
all five gate-passing runs. A reviewer should treat A3 as the one substantive
implementation correction: the 0.995 figure was a tie artefact, and 0.865 is the
number to quote.

---

## 13. Limitations

- **Proxy geometry.** Along-strike patches are not a mapped interface. A real
  slab/interface model could partition the margin differently; the fixed
  azimuth and terciles are a declared, outcome-blind recipe, not physics.
- **36 cases.** The M5+ information budget is the binding constraint, as in
  phase 0. MDE d = 0.45 at full coverage; at 40 % missing coverage it is 0.58.
  A real precursor at d ≈ 0.2 is invisible here.
- **All depths.** The primary statistic mixes interface, upper-plate and slab
  events at the same along-strike position. An ≤ 70 km arm was not scored
  because it left too few eligible windows; that is a blocked arm, not a null.
- **Weak swarm matching.** The declared count match covered 99.5 % of controls;
  the nearest-3 arm is post hoc. "Ordinary-swarm control" is therefore closer to
  "aftershock-free negative window" than to a tightly matched swarm sample.
- **Modelled availability.** GeoNet's `available_at` is a uniform +48 h in this
  store (98.0 % of events), not an archived first-report history. The 2-day
  edge is enforced but is a model.
- **Catalogue heterogeneity.** GeoNet in-box detection changes by ~3–4× across
  2010–2026 (2012–2014 is especially thin). The statistic normalises per-window
  counts, and the de-clutter/guard rules are fixed, but a spatially structured
  detection change cannot be fully excluded without station metadata, which is
  not local.
- **Single region, one statistic, one polarity.** No sweep. That is deliberate,
  and it is why a null here is a statement about this measurement at this
  resolution, not about all possible exchange statistics.
- **Null N4 is weak.** Within-episode shuffles rarely move an event across a
  boundary, so it tests little. It is reported for completeness, not as
  evidence.
- **2010–2026 is reused.** Not a holdout.
- **Quiet catalogue tail.** The last in-box ComCat M5+ is 2026-10-15, 49 days
  before the frontier. Coverage is certified by the query frontier, not by the
  last event; a 49-day M5+ gap is unremarkable at ~4 events/year.

---

## 14. What would change the verdict

1. **A physical interface partition** (Slab2-style) instead of the along-strike
   proxy, with depth handled explicitly, and enough events to keep the sample.
2. **A longer, better-instrumented era** or a lower homogeneous magnitude floor
   from a station-complete catalogue, to raise the case count above ~100.
3. **A different exchange definition** (episode-level rather than event-level,
   or lagged cross-correlation) — a new pre-registered test on data this pass
   never touched, not a re-cut of this one.
4. **2027+ prospective data.** Everything here is retrospective.

None of these is a reason to re-score the present sample.

---

## 15. Files, hashes, reproduction

| item | path |
|---|---|
| script (pure functions + `--emit-protocol` / `--run` / `--verify`) | `scripts/research/hikurangi7_boundary_exchange_v1.py` |
| tests (26, hermetic) | `tests/test_hikurangi7_boundary_exchange_v1.py` |
| protocol | `data/eval/research/hikurangi7_boundary_exchange_v1/protocol.json` |
| protocol disclosures | `…/protocol_amendments.json` |
| headline run | `…/runs/20261203T091736Z-3377053/` |
| every window and its statistic | `…/runs/…/windows.csv` |
| all tables and verdict | `…/runs/…/summary.json` |
| compact summary | `…/runs/…/summary.md` |
| input hashes, git, python | `…/runs/…/manifest.json` |
| output checksums | `…/runs/…/checksums.json` (5 files; `verification.log` is written after sealing and is not in the checksum set) |
| invariant check | `…/runs/…/verification.log` (11/11 PASS) |
| executed log | `…/runs/…/execution.log` |
| test receipts | `…/tests_red.log`, `…/tests_green.log` |
| append-only run index | `…/index.jsonl` |

Inputs frozen in the protocol (SHA-256 recorded in `manifest.json`):

| input | rows | coverage |
|---|---:|---|
| `data/raw/usgs.comcat/20261203T003013Z-1e6fdaed.parquet` | 301,630 | 1964 → 2026-12-03 frontier `00:30:15Z` |
| `data/raw/geonet.fdsn/20261203T003018Z-65fe64e9.parquet` | 163,362 | 1964 → 2026-12-02 17:59Z |

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_boundary_exchange_v1.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_boundary_exchange_v1.py --emit-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_boundary_exchange_v1.py --run
.venv/Scripts/python.exe scripts/research/hikurangi7_boundary_exchange_v1.py --verify
```

`--emit-protocol` refuses to overwrite a different declaration; `--run` verifies
the protocol hash and every input hash, then writes a new append-only run
directory; `--verify` re-checks output checksums and the invariants.

---

## 16. What was actually run

1. `pytest tests/test_hikurangi7_boundary_exchange_v1.py` — RED (module absent,
   24 errors), then GREEN, 26 passed; both logs saved.
2. Six `--run` executions (085742 blocked on G2; 090050, 090547, 090907,
   091211, 091736 all gate-passing with identical primary numbers).
3. `--verify` on the headline run — 5/5 checksums and 11/11 invariants PASS.
4. No other script, model, card, ledger, schedule or branch was run or modified.
