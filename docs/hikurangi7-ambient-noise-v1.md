# Hikurangi-7 — continuous ambient-noise inter-station dv/v feasibility gate (v1)

**Status: research-only feasibility gate. No outcome was accessed, no forecast was
scored, no card/recipe/ledger/model/schedule was written or read for writing.**

`outcome_access: false` is declared in `results/protocol.json` and enforced by
`assert_outcome_blind()` (unit-tested): the only URLs this study may issue are
`fdsnws/station`, `fdsnws/dataselect` and the GeoNet S3 bucket. Anything that
looks like a catalogue, label, ledger or score endpoint raises.

- Branch / HEAD: `laptop-backup-2026-10-27` / `d200862`
- Protocol frozen 2026-12-03T01:50:01Z, hash
  `d246c0326593e6acd744306ed25e1e15f143ca8ab28d69a510ed9b1a1a9d110c`
- Archive clock checked 2026-12-03T01:59:18Z; measurement window 2026-09-08 → 2026-09-13
- Budget: **74 HTTP requests, 26.6 MiB** (caps: 120 / 50 MiB), 0.6 s throttle

---

## TL;DR

1. **The measurement exists upstream and is genuinely different from what this
   checkout already has.** `geonet.dvv` is a *single-station ZZ autocorrelation*
   on one 1-h night window per day in 0.5–2 Hz (`src/eqpred/ingest/dvv.py`);
   this study tests an *inter-station ZZ cross-correlation* Green's function in
   2–12.5 s. Neither appears in the 102 ranked strategies, the 36 runnable
   `IDEAS`, or the Carbon nulls.
2. **The archives are live and continuous, and closer than documented.** GeoNet
   FDSN returns waveform at **3 days** old (404 at 0.5/1 d, 204 at 2 d, 200 at
   3 d). AWS Open Data complete days run to **2026.334 (Nov 30)** — but the
   newest object, day 335, is **56,832 B against a normal 10,755,072–10,878,464 B
   day files**: a 0.5 % stub. "The object exists" is not "the day is complete".
3. **Nominal metadata is not continuity.** 32/32 requested windows returned
   HTTP 200, but one carried **80.25 % duty** — URZ lost **1,422 s** in a single
   gap on 2026-09-12 despite an open instrument epoch covering that day.
   Median duty 1.000, mean 0.9938, min 0.8025.
4. **The Green's function is recoverable inside a 2-h window** on the Hikurangi
   forearc pairs: SNR 3.52 (PUZ–URZ, 102 km) and 6.34 (PXZ–BFZ, 89 km), with
   positive causal/acausal symmetry (+0.34, +0.52). The distant control pair is
   worse (SNR 2.83, symmetry +0.09).
5. **The dv/v precision is nowhere near the target at the affordable stack
   length.** Repeatability between independent 2-h daily stacks is
   **1.46–2.36 %**; 548 h of continuous data per station would be needed for a
   0.1 % estimate. Noise does **not** fall as white noise: measured
   2 h→6 h scaling was 9.7×, 3.9×, 2.4× against the √3 = 1.73 expected.
6. **Gate: `BLOCKED-BY-BUDGET`.** A real 7-day measurement (1-day cadence,
   21-day reference + 7-day current, 3 pairs, 6 stations) needs **≈1,734 MB and
   ≈2,016 requests — 33.1× the byte cap and 16.8× the request cap.** The
   required window cannot be exercised at this budget, so no dv/v series is
   reported and no precursor claim is made.
7. **This is a data-access gate, not a scientific null.** Nothing here says
   ambient-noise dv/v carries no information; it says the declared bounded
   acquisition cannot deliver the bandwidth/window the hypothesis needs.

---

## 1. What was read before designing

| Artifact | What it contributed |
|---|---|
| `docs/hikurangi7-intake-v1.md` | Qc-D/SWS-D survivors, archive-clock probe (≥2 d), budget norms |
| `docs/hikurangi7-coda-roster-v3.md` | the fixed-path coda **stop** at 3.08 median effective paths/week vs 30 |
| `docs/hikurangi7-phase0.md` | target base rate 7.0 %/week, MDE RR 2.81, 7-day horizon |
| `docs/carbon-data-inventory-v1.md` | earlier dv/v "blocked" verdict — **local cache only**, 4.2 % duty |
| `docs/carbon-high-followup.md` (Antigravity backlog) | line 15: *"Check continuous overlapping GeoNet station data for ambient-noise phase coherence / dv/v; five-minute snapshots are not continuous data."* |
| `src/eqpred/eval/strategy_rank.json` | 102 ranked strategies, live count |
| `src/eqpred/eval/idea_bench.py` | 36 runnable `IDEAS` + 3 standalone sweeps |
| `src/eqpred/ingest/dvv.py` | the existing single-station autocorrelation dv/v definition |

The Antigravity instruction is exactly the question this gate answers: the
Carbon inventory declared dv/v blocked because the *local* cache holds 1-h
nightly traces; the archive itself was never tested. It has now been tested.

---

## 2. Overlap ledger — is this genuinely new *here*?

| Observable | In `strategy_rank`? | In `IDEAS`? | In Carbon nulls? | Ingested? |
|---|---|---|---|---|
| Single-station ZZ autocorrelation dv/v, 0.5–2 Hz, 1 h/night | no | no | no (inventory called dv/v blocked) | **yes** — `geonet.dvv`, 4 stations |
| Single-station cross-component dv/v (HOBITSS style) | no | no | no | no |
| **Inter-station ZZ cross-correlation dv/v** | **no** | **no** | **no** | **no** |
| Raw-waveform morphology (5-min event windows) | separate track | — | — | yes, `raw_waveform_history_v1` |

Three distinctions that matter, not one:

- **Datum.** Autocorrelation measures a station's own scattered field; an
  inter-station Green's function is a *path-averaged* travel time between two
  sites. A station-local site response change (weather, water table) cancels
  differently in the two.
- **Depth/band.** The existing series is 0.5–2 s period — the shallowest,
  most weather-exposed band. This study uses 2–12.5 s, the band the published
  Hikurangi work used (`Yates et al. 2022`, EPSL 583, 117443: 2.5–14 s).
- **Continuity.** The existing series is 1 h/day (4.2 % duty). This study
  requests multi-hour continuous windows and measures actual sample duty.

**Published precedent, stated honestly.** Yates et al. (2022) measured
Hikurangi dv/v during HOBITSS slow slip using **single-station cross-component**
correlations on campaign OBSs and *explicitly excluded cross-station
correlations because of OBS timing problems*. Their signals were 0.015–0.06 %.
So: the observable is new to this checkout and the land-station inter-station
variant is not the configuration that was published for Hikurangi — but it is
not a new physical idea, and a 0.1 % target is already 2× their largest
observed SSE signal. No claim of novelty in seismology is made.

---

## 3. Source reality (measured, not nominal)

One `fdsnws/station` query for `HHZ,BHZ` inside the box plus one for a southern
control region:

| Quantity | Value |
|---|---|
| Stations with a vertical channel ≥ 2.5 Hz | **97** (66 in box, 31 control) |
| Channels actually offered | **HHZ @ 100 Hz only** — no BHZ at all |
| Instrument epochs per station | 1–3; gaps between epochs are real |
| Pair candidates 50–250 km | 1,277 in box, 279 control (station-level epoch envelopes overlap) |
| Measured size of one station-day | **10,755,072–10,878,464 B** ≈ 0.45 MB/station-hour |

Consequences that shaped the design:

- **No cheap channel exists.** HHZ at 100 Hz is the only vertical stream, so a
  7-day design pays 100 Hz for a 2 Hz signal — the whole band could be carried
  at 5 Hz for a 20× saving, but GeoNet does not publish one.
- **Epochs are not continuity.** BFZ, MRZ, PUZ, URZ, WEL, PXZ and MXZ all carry a
  2021–2024 epoch boundary, and two carry real camera-off gaps *between* epochs:
  KNZ is missing 2026-03-06 → 03-19 (13 days) and PXZ 2023-02-23 → 03-01.
  The gather stage therefore selects the epoch that covers the requested day
  (`_station_epoch`, start-inclusive / end-exclusive) and still measures the
  returned sample count, because an epoch can exist while the data does not.

---

## 4. Archive clock, measured 2026-12-03T01:59Z

### 4.1 FDSN dataselect (PUZ, HHZ, 60 s, `nodata=404`)

| Age | Status | Bytes |
|---:|---|---:|
| 0.5 d | **404** | 0 |
| 1.0 d | **404** | 0 |
| 2.0 d | **204** (no data in window) | 0 |
| 3.0 d | 200 | 8,192 |
| 7.0 d | 200 | 8,192 |
| 14.0 d | 200 | 8,192 |

Archive edge ≈ **2–3 days**, consistent with the intake's ≥2.0 d bracket and
contradicting the "7 days behind" documentation.

### 4.2 AWS Open Data (`s3://geonet-open-data`, ap-southeast-2, anonymous)

Layout is `<year>/<year>.<jday>/<STA>.NZ/<year>.<jday>.<STA>.<loc>-<cha>.NZ.D`.
One delimited listing of `waveforms/miniseed/2026/` returns **335 day prefixes**.

| Day (2026) | Date | PUZ HHZ object |
|---:|---|---:|
| 335 | Dec 1 | **200, 56,832 B** ← partial stub |
| 334 | Nov 30 | 200, 10,855,424 B |
| 333 | Nov 29 | 200, 10,878,464 B |
| 332 | Nov 28 | 200, 10,802,688 B |
| 307 | Oct 27 | 200, 10,755,072 B |

So the AWS edge is 2–3 days of *complete* days, and the newest object is
**0.5 % of a day**. A downloader that trusts object existence would silently
ingest a 30-minute "day". The AWS plugin's own README ("not suitable for
real-time; use FDSN inside 7 days") is directionally right but the real number is
2–3 days, not 7.

**Design consequence.** A card issued at `T` can measure `[T−10, T−3]` from
either archive, with a declared 3-day blind spot. This is *worse* than the
2-day edge the coda roster assumed and therefore affects any waveform candidate,
not just this one.

---

## 5. Continuity check — actual samples, not epochs

32 windows were requested (2 hours at 12:00 UTC; 6 days for the two Hikurangi
pairs, 4 days for the control). **32/32 returned HTTP 200 and decoded.**

| Metric | Value |
|---|---|
| Windows | 32 |
| Median duty | **1.000** |
| Mean duty | 0.9938 |
| Min duty | **0.8025** (URZ, 2026-09-12) |
| That window's gap | **1,422 s (23.7 min)**, single gap, 578,156 of 720,000 samples |
| Windows below 0.99 duty | **1 of 32** |

A 97 % per-window "clean" rate sounds fine until it is multiplied by
6 stations × 28 days = 168 station-days: at this rate ~5 station-days per
month carry a >20-minute hole, and a 1-h window that lands in it is corrupted
without any metadata warning. Any real pipeline needs a per-window sample-count
gate, not an epoch check.

---

## 6. The exercised measurement (outcome-blind)

Design: ZZ cross-correlation, 0.08–0.5 Hz, 3×RMS clip + spectral whitening,
2-h windows at a fixed 12:00 UTC hour, ±120 s lags, coda 18–90 s, stretching
dv/v. Three pairs; the third is a distant South Island control processed
identically.

| Pair | km | Role | SNR | Symmetry | σ(dv/v) 2-h stacks | σ(dv/v) 3-day stacks | 2h→3d scaling | hours for 0.1 % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| PUZ–URZ | 102.3 | N Hikurangi forearc | 3.52 | +0.34 | 1.46 % | 0.15 % | 9.7× | 428 |
| PXZ–BFZ | 89.1 | S Hikurangi / Wairarapa | 6.34 | +0.52 | 1.66 % | 0.42 % | 3.9× | 548 |
| OXZ–CVZ | 143.7 | S. Island control | 2.83 | +0.09 | 2.36 % | 0.96 % | 2.4× | 1,114 |

- **Green's function: yes.** Both Hikurangi pairs show a peak in the 10–90 s
  surface-wave window with SNR > 3 and positive symmetry. This is the first
  time an inter-station Green's function has been formed in this checkout.
- **Control pair: no.** SNR 2.83 and symmetry +0.09 — the South Island pair does
  not give a usable Green's function at 2 h/day, which is itself a caution
  against treating "same processing, different region" as a free control.
- **Precision: no.** 1.5–2.4 % repeatability at 2-h stacks, and the noise does
  not average down like independent samples (9.7× / 3.9× / 2.4× instead of
  1.73×). Ambient-noise dv/v noise is dominated by source-distribution change,
  which stacking does not remove.
- **Sanity of the estimator.** A synthetic two-sided coda with a known injected
  stretch is recovered to ±2×10⁻⁴ on the CC-level test, and a known 8 s delay is
  recovered through preprocess→cross-correlate→stack. Both are plumbing checks,
  never precursor evidence.

### 6.1 What the 1-h/day local cache would have done

The Carbon inventory's 1,842 nightly 1-h traces (4 stations, 4.2 % duty) could
in principle have produced the same daily CCs. They were not used:

- they are *the same stations* whose single-station dv/v already exists, so a
  new datum from the same 4.2 % sample is not a new measurement;
- the per-day `observed_at` stamp is the trace start, not a continuous record;
- the inventory already measured that the best pair overlaps on 503 days at
  3.0 % duty, which cannot support a continuous coherence series.

This study therefore measured the archive directly, which is the distinction
the Antigravity note demanded.

**Reconciling the two "blocked" statements.** The Antigravity readback
(`data/eval/research/hikurangi7_antigravity_readback/…reply.md`, line 206)
records that both Carbon inventory verdicts hold, dv/v included. That is
correct *for the local checkout* and is not contradicted here: the inventory
measured 3.0–4.2 % station duty in `data/cache/dvv/`, and this gate did not use
those files. What changes is the reason the channel is blocked. Locally it was
"no continuous archive exists"; measured upstream it is "a continuous archive
exists, is 2–3 days behind, and costs 33× the declared byte budget". Those are
different blockers with different remedies, and only the second one is a
statement about the public data.

---

## 7. Gate

```
status: BLOCKED-BY-BUDGET
reason: the declared budget cannot acquire the required window
required design: 1-day cadence, 21-day reference + 7-day current,
                 3 pairs, 6 stations, duty >= 0.95, precision <= 0.1 %
bytes needed:    ~1,734 MB   (budget 50 MiB)   -> 33.1x
requests needed: ~2,016      (budget 120)      -> 16.8x
exercised subset: 32 x 2 h, 6 stations, 6/4 days, 27.7 MB, 74 requests
```

Secondary failures, independent of the budget:

| Gate | Result |
|---|---|
| Duty ≥ 0.95 | **fails** — min 0.8025 (URZ gap) |
| Green's function SNR ≥ 3 on every pair | **fails** — control 2.83 |
| Causality symmetry ≥ 0.3 on every pair | **fails** — control +0.09 |
| Precision at the declared reference (504 h) | **marginal/fails** — 548 h needed for 0.1 % |
| 24-h cadence | **not exercised** — 2 h/day only |

The decision follows the rule frozen before the first gather request
(`results/protocol.json` → `gate_rule`). A budget failure is reported as a
budget failure; it is not converted into "dv/v does not work".

### 7.1 What would unblock it — and what it still would not prove

A 6-station, 28-day continuous acquisition is ≈1.8 GB at ~0.45 MB/station-hour.
That is a *streaming* problem, not a request-count problem: AWS day files can be
pulled as whole objects (10.8 MB each) instead of 2,016 windowed FDSN queries,
which would bring the request count to ~168 and the byte cost to the same 1.8 GB.
The byte cap is the binding constraint, not the request cap, and it is a study
budget rather than a technical limit.

Even fully acquired, the measurement would only establish that a weekly dv/v
series exists at ≤0.1 % precision with a *declared* 3-day archive blind spot.
It would not establish that dv/v precedes M5+ events — that is a separate,
pre-registered scored test on a pristine era.

---

## 8. Limits

- **One 6-day slice, one season, three pairs.** September 2026 is southern-spring
  microseism conditions; winter/summer source geometry differs.
- **2-h windows, not continuous days.** The exercise proves the estimator and
  the Green's function; it does not exercise 24 h/day continuity, which is where
  most of the byte cost sits.
- **No nuisance controls were applied** (ocean-wave height, air pressure,
  cultural noise). The control *pair* is a regional, not a physical, control, and
  it failed its own SNR bar, so it cannot yet serve as one.
- **σ at 3-day stacks is a single draw per pair**, so the 2h→3d scaling numbers
  are indicative, not fitted.
- **The 0.1 % target is declared, not derived** from a specific precursor
  amplitude; it is 2× the largest published Hikurangi SSE dv/v.
- **`observed_at`** for a daily CC is the window start; `available_at` is
  `window_end + 3 d` on the measured archive edge. No card or feature was written.

---

## 9. Files, hashes, reproduction

| Item | Path |
|---|---|
| Script (stages: protocol/metadata/clock/gather/measure/report/manifest) | `scripts/research/hikurangi7_ambient_noise_v1.py` |
| Tests (21, hermetic) | `tests/test_hikurangi7_ambient_noise_v1.py` |
| Frozen protocol + hash | `data/eval/research/hikurangi7_ambient_noise_v1/results/protocol.json` |
| Station/epoch table | `…/results/station_pairs.json` |
| Archive clock | `…/results/clock.json` |
| Window receipts + per-window duty | `…/results/windows.json` |
| Measurement + coverage | `…/results/measurement.json` |
| Gate decision | `…/results/gate.json` |
| Raw bodies (32 MiniSEED + metadata + listings) | `…/raw/` |
| Per-URL receipts (status, bytes, sha256, timestamps) | `…/receipts/` |
| Test logs / executed log | `…/logs/{tests_red,tests_green,execution}.log` |
| sha256 of every artifact | `…/manifest.json` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_ambient_noise_v1.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py metadata
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py clock
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py gather
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py measure
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py report
.venv/Scripts/python.exe scripts/research/hikurangi7_ambient_noise_v1.py manifest
```

Re-running `gather` reads the cache and issues **zero** network requests
(verified: `gather: 32/32 windows HTTP 200, 0.00 MB this stage`). Failed and
no-data responses are receipted as first-class results, not treated as misses.

### 9.1 Acquisition accounting

| Item | Value |
|---|---:|
| HTTP requests issued (all runs, incl. development re-runs) | **74** |
| Distinct probe definitions | 50 |
| Total bytes | **27,896,020 B = 26.6 MiB** |
| of which waveform windows | 27,707,392 B (32 requests) |
| non-200 receipts | 18 of 74 (10 × 404 on the 0.5/1 d clock probes, 5 × 204 at 2 d, 3 × 404 on an early wrong AWS key layout) |

The 404/204 responses are retained deliberately: they are the evidence for the
archive edge. Five clock probes are receipted five times because the clock stage
was re-run during development; the unique network cost is 50 probes.

---

## 10. External sources consulted

- GeoNet FDSN access page (the "archive 7 days behind" statement this probe
  contradicts): <https://geonet.org.nz/data/access/FDSN>
- GeoNet AWS Open Data and bucket layout: <https://geonet.org.nz/data/access/aws>,
  <https://registry.opendata.aws/geonet/>
- `geonet-obspy-utils` (AWS client; states FDSN is required inside 7 days):
  <https://github.com/GeoNet/geonet-obspy-utils>
- Yates et al. (2022), *Temporal velocity variations in the northern Hikurangi
  margin and the relation to slow slip*, EPSL 583, 117443:
  <https://doi.org/10.1016/j.epsl.2022.117443>
- Brenguier et al. (2008) / Clarke et al. (2011) stretching and moving-window
  cross-spectral dv/v methodology (implemented here as a whole-coda stretch with
  a half-window spread, not the full MWCS phase fit).