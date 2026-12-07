# Hikurangi-7 intake — new precursor candidates and the data-reality gate (v1)

**Status: research-only audit. No outcome was scored, no model fitted, no card,
recipe, ledger or schedule touched.** Every HTTP byte fetched is retained with a
URL/hash/timestamp receipt. Branch `laptop-backup-2026-10-27`, HEAD
`d200862cbeb19cfff8952cc4e9d8076d33723e6c`, run 2026-12-02 21:29–21:39 UTC
(2026-12-03 10:29–10:39 NZ).

Scope: rank genuinely new, falsifiable mainshock-precursor experiments for the
**Hikurangi M5+ next-7-day** box, then gate the winner on whether the data
actually exists, is replayable as-of, and has enough sample to answer the
question. Slow-slip / GNSS / strain features were excluded by instruction.

---

## TL;DR

1. **The obvious channels are already closed.** Live registry: **102** ranked
   strategies (`src/eqpred/eval/strategy_rank.json`), **33** runnable idea
   builders (`IDEAS` in `src/eqpred/eval/idea_bench.py`), 4 AI-era families, and
   11 Carbon-era experiment dirs. Neither **coda attenuation** nor a **rolling
   shear-wave-splitting monitor** appears in any of them.
2. **Registered is not tested.** `sws_obs_tlag` and `sws_land_tlag` carry **one
   constant value** (0.16125 s / 0.17 s) after 2019-09-12; `swsdb_nz_n` and
   `swsdb_nz_dt` have 8 / 7 unique values. `pore_u1518_kpa`,
   `pore_u1519_kpa`, `pore_apg_hpa`, `pore_rbr_dbar`, all eight `infra_*`
   columns and `schumann_mode1` are **100 % null**. These are inert or empty
   connectors, not scored nulls.
3. **Rank 1 = Qc-D** (coda-Q attenuation time-lapse), **rank 2 = SWS-D**
   (shear-wave-splitting delay time-lapse). Both are waveform-derived, both are
   new observables for this lab, and both share one data gate.
4. **Data gate passes.** 7,524 M≥3.0 GeoNet events inside the box 2016–2026
   (13.2/week), 55 active 3-component 100 Hz broadband stations, and a real
   60-s three-channel MiniSEED window returned (18,432 B, 10.2 km from an M3.9).
5. **The clock is the surprise.** The GeoNet archive answers at **≥2.0 days**
   old and returns **204 at ≤1.75 days** (5 stations; boundary bracketed on
   PKGZ). The published page still says “7 days behind”. A 7-day card can
   therefore measure `[T−9 d, T−2 d]`, not `[T−7 d, T]`.
6. **Verdict: feasible, conditional — not blocked.** Qc-D's 7-day minimum
   detectable effect is ≈6–10 % of Qc⁻¹; SWS-D's is ≈25–30 % of a 0.2 s mean
   delay. SWS is a 30-day experiment, not a 7-day one. No candidate is blocked
   by missing data; two are blocked by *no live as-of series* (seafloor pressure,
   IODP pore pressure) and two by *no archive at all* (T-phase, MT).

---

## 1. What was read

| Artifact | Live content | Path |
|---|---|---|
| Strategy rank | **102** entries (historical “99” is stale), basis 2009→closed windows | `src/eqpred/eval/strategy_rank.json` |
| Idea registry | **33** runnable builders (historical “30” is stale) | `src/eqpred/eval/idea_bench.py` |
| Brainstorm round 1 | 5 models × 5 ideas, converged on waveforms / InSAR / twin / literature / evolution | `docs/ai-brainstorm-2026-11-27.md` |
| Brainstorm round 2 | 4 models × 5 ideas, proof-carrying cards / posterior inference / measurement audits | `docs/ai-brainstorm-round2-2026-11-27.md` |
| Carbon nulls | weakstack (AMR+polar+solar, 0/6), timing v2, grading v2, integrity v2, high audit, inventory (InSAR/dv-v blocked), solar v1, catalog v2 | `docs/carbon-*.md`, `docs/solar-carbon-v1.md` |
| Carbon-era dirs | 9 (+ migration audit, solar v1) | `data/eval/research/{carbon_*,migration_carbon_audit_*,solar_carbon_v1}` |
| Feature matrix | 22,983 rows × 3,294 cols, 1964-01-01→2026-12-03, sha256 `2719aac59b15af3a…` | `data/features/global_daily.parquet` |
| GeoNet snapshot | 163,357 rows, last observed 2026-12-02T17:59Z, sha256 `f01514591cbeb1e9…` | `data/raw/geonet.fdsn/20261202T180901Z-e4dfa060.parquet` |

The 30-day weak-driver stack, the Bz/solar family, polar-motion×IMF sectors,
deep-ocean heat content, the four AI-era methods, raw-waveform morphology,
lab-to-field transfer, GRACE, and InSAR scalars are all recorded nulls. Nothing
in this note re-scores them.

---

## 2. Overlap ledger — why the two survivors are new

| Proposed observable | In `strategy_rank`? | In `IDEAS`? | In Carbon nulls? | In a brainstorm? |
|---|---|---|---|---|
| Coda-Q attenuation `Qc⁻¹` | no | no (b-value at rank 40 is a different observable) | no | named once as an *ingredient*: round-1 Grok #2 “Coda-Shape Encoder” on **ambient-noise** coda shape, never executed |
| Per-event shear-wave splitting delay | no | no | no | round-1 Gemini names “polarization anisotropy” inside a foundation-model feature list, not an SWS forecast |
| Seafloor absolute pressure | slow-slip family only | no | inventory touched InSAR/dv-v, not pressure | no |
| IODP borehole pore pressure | slow-slip/strain family | no | no | no |
| T-phase / hydroacoustic | no | no | no | no |
| Night-time thermal IR | `nasa.tir` ingested | no | no | round-1 Grok #3 / Gemini #2 propose InSAR+VIIRS **images**; not the point series already in the matrix |
| ETVZ infrasound | no | no | no | no |
| MT / seismo-electric | no | no | no | no |

Two further registry facts matter for honesty:

* Round 1 already proposed a “coda shape” encoder and round 2 already proposed
  injection-recovery and catalog-measurement audits; the latter two now exist
  (`detection_power_v2`, `migration_carbon_audit`). Re-proposing them would be a
  re-tread; Qc-D is a **narrow physical estimator with a signed prediction**,
  not a representation-learning search.
* `sws.db` and `hobitss.deep` are *ingested*, but their feature columns are
  frozen campaign constants (below). An SWS **time series** has never existed in
  this checkout.

### 2.1 Registered-but-inert evidence (the core of “untested, not null”)

| Column(s) | Non-null days | Unique values | First date | Meaning |
|---|---:|---:|---|---|
| `sws_obs_tlag` | 2,640 | **1** (0.16125 s) | 2019-09-12 | HOBITSS campaign mean, frozen at publication |
| `sws_land_tlag` | 2,640 | **1** (0.17 s) | 2019-09-12 | same |
| `obs_hikurangi_n` | 2,919 | **1** (2,229) | 2018-12-07 | Yarce catalogue size, frozen |
| `swsdb_nz_n` | 22,983 | 8 | 1964-01-01 | cumulative Montpellier DB count |
| `swsdb_nz_dt` | 12,390 | 7 | 1993-01-01 | DB delay-time values |
| `pore_u1518_kpa`, `pore_u1519_kpa`, `pore_apg_hpa`, `pore_rbr_dbar` | **0** | — | — | connectors exist, no rows |
| `infra_is05_n` … `infra_is36_rms_pa`, `infra_etvz_band` | **0** | — | — | connectors exist, no rows |
| `schumann_mode1` | **0** | — | — | connector exists, no rows |

Consequence: a “SWS was already tried” or “pore pressure was already tried”
sentence would be false. They were **ingested as static overlays or not at all**.

---

## 3. Candidate scorecard

Fixed rubric (declared before the candidate list was scored): novelty ×1.0,
mechanism/proximity ×1.0, measurement exactness ×1.0, archive/as-of ×1.5,
7-day sample & power ×2.0, nuisance control ×1.0, inverse cost ×0.5. Maximum 42.5.
Artifact: `data/eval/research/hikurangi7_intake/candidate_scorecard.{json,csv}`.

| Rank | ID | Candidate | Total /42.5 | /100 | Verdict |
|---:|---|---|---:|---:|---|
| 1 | **Qc-D** | Coda-Q attenuation time-lapse, forearc stations | 33.5 | 83.8 | feasible; 7-day MDE ≈6–10 % of Qc⁻¹ |
| 2 | **SWS-D** | Shear-wave splitting delay time-lapse | 28.5 | 71.2 | measurable but 7-day MDE ≈25–30 %; make it 30-day |
| 3 | **SF-P** | Offshore absolute-pressure residual (`hikurangi.press`) | 22.0 | 55.0 | **blocked**: 2019–21 campaign only, no live as-of series |
| 4 | **PP-B** | IODP U1518/U1519 borehole pore pressure | 20.5 | 51.2 | **blocked**: 2018–19 deployment; excluded strain/pore class |
| 5 | **TP-H** | T-phase / hydroacoustic offshore detection | 20.0 | 50.0 | **blocked**: no NZ hydrophone archive |
| 6 | **TIR-N** | Night-time thermal-IR residual | 20.0 | 50.0 | not new: already ingested, weather-confounded |
| 7 | **IS-E** | ETVZ infrasound / microbarom | 18.0 | 45.0 | registered-empty; one station 250 km off-box |
| 8 | **MT-E** | MT / seismo-electric field | 16.0 | 40.0 | **blocked**: no continuous public array in the box |

Per-criterion scores and the exact overlap IDs are in `candidate_scorecard.json`.
The ordering is driven by the 2.0 weight on 7-day sample/power: SWS-D wins on
mechanism but loses 4 points on the power criterion (5 overall) because a ±80 %
per-measurement scatter cannot be averaged down by ~35 measurements into a 10 %
shift.

---

## 4. Rank 1 — Qc-D, coda-Q attenuation time-lapse

### 4.1 Falsifiable hypothesis

> **H1.** For Hikurangi forearc stations, the 7-day mean coda attenuation
> `Qc⁻¹` (4–20 Hz, 1.5–3× S-P lapse window) is elevated before a v2
> first/mainshock M5+ inside the box, relative to a trailing 365-day baseline,
> by more than the matched-null distribution.

Direction is declared **positive** (higher attenuation = more crack/fluid
damage). A negative result refutes the specific precursor claim; it does not
refute all coda information (the 1988 Sato review already separates precursory,
coseismic and null coda observations).

### 4.2 Measurement, label, clock

* Events: GeoNet `geonet.fdsn`, box lat −42.4…−37.0, lon 174.6…179.9, M≥3.0
  (the catalogue floor), 2016-01-01 onward.
* Per event-station pair: coda envelope in 4–20 Hz, `Qc` from a single-scattering
  or Sato lapse-time fit; one scalar per pair, timestamped at the event origin.
* Station daily value = median of accepted pairs; station anomaly = z against a
  **trailing** 365-day median/MAD (no future data).
* Issue state at `T` = mean z over `[T−9 d, T−2 d]` (archive edge; §5).
* Label = v2 causal first/mainshock hit in `[T, T+7 d]`, per the frozen tape.
* Baseline = the app's rolling usual rate on the identical mornings.

### 4.3 Contamination rules (declared, not tuned)

* **Aftershock coda.** Drop any pair whose coda window overlaps a prior M≥4.0
  within 150 km / 72 h, using the **as-of** catalogue (`available_at ≤ T−2`).
* **Double events.** Drop a pair if another event's S arrival falls inside the
  coda window (within 1.5× S-P).
* **Foreshock leakage.** The measurement window ends 2 days before issue, so a
  foreshock at `T−1`/`T` cannot enter it — conservative. A foreshock at `T−3`
  can; report a separate “last-2-days excluded/included” sensitivity arm rather
  than silently choosing.
* **As-of magnitudes.** GeoNet revises magnitudes. Select events on the
  snapshot `available_at ≤ T−2`, not on today's final bulletin; state the floor
  as M3.0 (real-time detection), and repeat with M3.5 as a robustness arm.
* **Response/metadata drift.** Use station-channel epochs from the FDSN station
  service; drop epochs whose instrument changed inside the baseline.

### 4.4 Null battery (must be beaten, not survived by accident)

1. 200 phase-randomised event-time surrogates.
2. Station-label swap (another station's Qc series at the same dates).
3. 30-day-lagged Qc (a real short-lived precursor must decay; a secular trend
   will not).
4. Distant control (southern South Island stations, same processing).
5. Aftershock-only label variant (must show no first/mainshock skill).
6. Prefix invariance: truncate at `T`, recompute, earlier outputs unchanged.

### 4.5 Decision rule (pre-registered)

Success requires **all** of: (a) ≥0.01 nats/day information gain vs the rolling
climatology (the lab's existing bar), (b) a window-cluster bootstrap 95 % CI
excluding zero on the held-out era, (c) the declared positive sign in both eras,
(d) at least 5 of 6 nulls beaten. Otherwise the honest answer is “no 7-day Qc
precursor”, and the card stays at climatology.

### 4.6 Power arithmetic

* 99 event-station pairs ≤100 km per week (geometric upper bound from 7,524
  events × 55 stations; 76 % of events have ≥3 stations within 100 km).
* Assume 30–50 % survive S/N, incidence and grade cuts → **30–50 usable
  measurements/week**.
* Per-measurement `Qc⁻¹` scatter ≈10–15 %. With N=35, SE ≈1.7–2.5 %; a 2σ shift
  is **3.4–5 %**; doubling for depth/magnitude matching gives **6–10 %**.
* Published precursory Qc changes are 20–50 % (Jin & Aki 1986: Qc ~3× lower in
  the 3 years before Tangshan). A 7-day 6–10 % floor can see the large end of
  that claim; it cannot see a 5 % effect. That is the declared limit.

---

## 5. Data-reality gate — executed probe

All receipts: `data/eval/research/hikurangi7_intake/receipts/*.json`; bodies:
`…/raw_metadata/`. No bulk catalogue, raster or waveform download. Total fetched
≈ 0.29 MB.

### 5.1 Endpoint checks (2026-12-02 21:30Z)

| Probe | HTTP | Bytes | SHA-256 (first 16) | What it proves |
|---|---:|---:|---|---|
| event `/version` | 200 | 3 | `77ac319bfe1979e2` | service live |
| station `/version` | 200 | 3 | `b05e244762b1e472` | service live |
| dataselect `/version` | 200 | 3 | `b05e244762b1e472` | service live |
| events last 90 d, M≥3.0, box | 200 | 15,989 | `267a1f672d082a7c` | 125 events → 9.72/wk |
| events last 7 d, M≥3.0, box | 200 | 1,934 | `a8229efef4ec7057` | 14 events in the horizon |
| stations HH?/BH?, box | 200 | 90,854 | `3229a646cb22cdad` | 528 channel rows, 91 stations, 83 3-C; 55 active 3-C |
| dataselect 60 s HHZ/HHN/HHE, PKGZ | 200 | 18,432 | `1e014ba76303fe97` | real 3-C waveform at 10.2 km from M3.9 |
| Montpellier SWS DB, Range 0–1 KB | 206 | 1,024 | `f57433165738b971` | DB live, `Last-Modified` 2026-10-05T04:25Z |

The 60-s window decodes to `NZ.PKGZ.10.HHZ/HHN/HHE` at 100 Hz, 2026-11-26
09:09:45–09:10:55Z — i.e. the archive is a genuine continuous waveform store,
not a triggered-event-only service.

### 5.2 Archive clock (5 stations × 5 ages, 30 s HHZ)

| Age | Archive service | NRT service |
|---:|---|---|
| 0.5 d | **204, 0 B** (all 5) | 200, 3.1–4.6 KB |
| 1.0 d | **204, 0 B** (all 5) | 200, 3.1–4.6 KB |
| 2.0 d | 200, 3.0–4.6 KB | 200, 3.1–4.6 KB |
| 4.0 d | 200, 3.6–4.6 KB | 200, 3.6–4.6 KB |
| 8.0 d | 200, 4.1–4.6 KB | 200, **1.0–2.0 KB** (tail truncated) |

Boundary bracketed on PKGZ: **204 at 1.25 / 1.50 / 1.75 d, 200 at 2.00 d**.
So the archive edge is ≈1.75–2.0 days, not the documented 7. The NRT service
covers the gap but is not the archival replay source and loses completeness after
~4 days (1.0–2.0 KB at 8 d versus 3.1–4.6 KB at ≤4 d).

**Design consequence.** A card issued at `T` measures `[T−9, T−2]` from the
archive. The last 2 days are a declared blind spot; NRT may be used only as a
separate sensitivity arm, never as the primary replay. The existing raw-waveform
protocol assumed a 7-day lag, which throws away 5 usable days and is **5 days
too conservative** relative to today's archive.

---

## 6. Verdict and blockers

**No feasibility blocker for Qc-D or SWS-D.** Both can be built from public
GeoNet waveforms, replayed from an archive, and scored on 568 non-overlapping
7-day windows with 41 v2 hits. Concrete conditions:

1. **Power.** Qc-D passes the 7-day suitability test; SWS-D does not. If SWS is
   run at 7 days, declare it a null-by-construction test. Run SWS at 30 days
   (N≈4×, MDE ≈13 %) or not at all.
2. **Clock.** Primary measurement must end at `T−2`; a 2-day blind spot is
   declared. A “last-week” framing on the archive is impossible.
3. **As-of catalogue.** Magnitude revisions must be filtered by `available_at`;
   otherwise event selection leaks future information.
4. **Aftershock/foreshock.** The v2 label removes aftershocks, but the
   *measurement* does not: without the coda-overlap rule, any M5+ aftershock
   sequence will dominate the Qc anomaly.
5. **Holdout.** 2019–2026 has been reused by earlier experiments; 2022–2024 has
   already been scored for waveform morphology. A 2027+ prospective era is the
   only pristine test. Say so in any card.
6. **Blocked, not null.** SF-P and PP-B have no live as-of series; TP-H and MT-E
   have no archive. These are data-access blockers, and none of them may be
   reported as a scientific null.

---

## 7. Files, hashes, reproduction

| Item | Path | Hash / note |
|---|---|---|
| This audit | `docs/hikurangi7-intake-v1.md` | — |
| Probe runner | `scripts/research/hikurangi7_intake_probe.py` | writes only the intake dir |
| Clock runner | `scripts/research/hikurangi7_clock_check.py` | 25 × 30 s HHZ + 25 NRT |
| Scorecard runner | `scripts/research/hikurangi7_scorecard.py` | deterministic weights |
| Probe summary | `data/eval/research/hikurangi7_intake/probe_summary.json` | 2026-12-02T21:35:28Z |
| Clock matrix | `…/probe_clock.json` | 50 rows |
| Clock boundary | `…/probe_clock_fine.json` | PKGZ, 1.25–3.0 d |
| Scorecard | `…/candidate_scorecard.json`, `.csv` | 8 candidates |
| Receipts | `…/receipts/*.json` | 61 files, per-URL status/bytes/sha256 |
| Raw metadata | `…/raw_metadata/` | 49 bodies, total 290,546 B |
| Manifest | `…/manifest.json` | 119 files incl. this doc and the three scripts, per-file sha256 |

```bash
.venv/Scripts/python.exe scripts/research/hikurangi7_intake_probe.py
.venv/Scripts/python.exe scripts/research/hikurangi7_clock_check.py
.venv/Scripts/python.exe scripts/research/hikurangi7_scorecard.py
```

No existing script was edited, no script is shared with the parallel power
worker, and nothing was written outside the three new scripts, this doc and the
`hikurangi7_intake/` tree. No card, model, ledger, recipe or schedule was read
for writing.

---

## 8. Limits

* One station family (broadband HH?) and one region; the archive edge was
  bracketed on PKGZ and confirmed at 2 d on five stations, not on every channel.
* The 30–50 % SWS/Qc acceptance rate is an assumption, not a measured yield; a
  pilot week must replace it before the power claim is final.
* Qc is sensitive to source depth, magnitude and site response. The matching
  rules reduce but do not eliminate that; a null could be a confound, and a
  positive could be a depth-shift artefact (the lab already ranks
  `idea_depth_shift`).
* The 7-day label has 41 positives over 568 windows; per-era splits are thinner
  than the pooled count suggests.
* “New” means new to this checkout, not new to seismology. Coda-Q and SWS both
  have decades of contested literature; the value here is a pre-registered,
  contamination-controlled test on a box with unusually good station coverage,
  not a novel physical theory.

---

## 9. External sources consulted (beyond the checkout)

* GeoNet FDSN access and the “archive 7 days behind / NRT 8 days” statement that
  the clock probe contradicts: <https://geonet.org.nz/data/access/FDSN>
* Jin & Aki (1986), coda-Q drop before Tangshan/Haicheng:
  <https://doi.org/10.1029/JB091iB01p00665>
* Sato (1988), critical review of coda-Q precursors (positive, coseismic and null):
  <https://doi.org/10.1007/BF00879007>
* Hauksson (1988), **no** coda-Q precursor before the 1983 Hawaii M6.6 — the
  clean null this design must be able to reproduce: <https://doi.org/10.1785/BSSA0780031279>
* Crampin et al. stress-forecast claim and the statistical challenge:
  Seher & Main (2004), <https://doi.org/10.1111/j.1365-246X.2004.02186.x>;
  ICEF report summary at
  <https://rischi.protezionecivile.it/static/b263aeefdd6803efac719b5a4131b912/ICEF_FinalReport_enpdf.pdf>
* Hikurangi forearc anisotropy baseline (45,349 measurements, 53 stations,
  2005–2018, mean delay rising toward the trench):
  Illsley-Kemp et al. (2019), <https://doi.org/10.1029/2019GC008529>
* MFAST v2.2 automatic splitting package and Savage et al. (2010):
  <https://mfast-package.geo.vuw.ac.nz/>, <https://doi.org/10.1029/2010JB007722>
* Montpellier shear-wave-splitting compilation (verified live, last modified
  2026-10-05): <https://splitting.gm.univ-montp2.fr/DB/public/splittingDB.txt>

Caution carried into the design: the SWS “stress-forecast” literature includes
claims of precursory changes at ~10,500 km from the source (Crampin's comment on
the ICEF report). A physically proximal Hikurangi test should treat any
signal that also appears at a distant control station as a global/processing
artefact, which is why null 4 in §4.4 is mandatory.
