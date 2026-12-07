# Hikurangi-7 coda repeatability (v2) — blinded measurement check

**Status: research-only measurement check. No outcome, label, model, card,
recipe, ledger, score or schedule was read or written. Nothing here is a
forecast or a precursor test.** Branch `laptop-backup-2026-10-27`, HEAD
`d200862cbeb19cfff8952cc4e9d8076d33723e6c`; declaration frozen
2026-12-02 22:55 UTC, fetch 23:01 UTC, analysis 23:04 UTC.

Question: **with the station held fixed and the source geometry near-constant,
is weekly coda attenuation limited by estimator noise or by residual path/site
scatter?** v1 (`docs/hikurangi7-coda-pilot-v1.md`) measured Qc but found
station/path scatter (~0.35) twice the single-measurement error; v2 tests
whether matching geometry removes that penalty and whether the result is
usable at 7-day cadence.

---

## TL;DR

1. **The fixed-path point estimate is close to the estimator floor.**
   Per-measurement log-Qc SD falls from **0.301** (pooled) to **0.192**
   within-station/near-source (16 pairs from 12 event clusters), against a **0.171** median
   estimator `rel_se`. Same-event cross-station pairs give **0.256**, i.e. a
   station/path term of ≈**0.17** that a fixed roster removes from
   week-to-week changes.
2. **The matched sample is too small to make that decisive.** The
   within-station/pooled SD ratio is **0.64**, approx. 95 % CI **[0.37, 1.10]** — it
   cannot exclude no reduction at 12 clusters. The larger distance-only matched set
   (n=45) gives 0.218, consistent with the same direction.
3. **Weekly movement is consistent with sampling noise, not path instability.**
   9 calendar weeks, 6 adequate (≥3 pairs, ≥2 events); between-week SD
   **0.071**, median within-week SE **0.0615**, ratio **1.16**. A fixed roster
   changes the weekly series by only 0.058 log units (top-5 roster vs all,
   r=0.93).
4. **Weekly cadence is precision-limited at the achieved N.** Median 7.5
   accepted pairs/week → 2σ MDE **≈13 % of Qc**. A 6-10 % weekly effect needs
   roughly **30 fixed-path pairs/week** (2σ ≈ 7.3 % at N=30).
5. **Geometry is now measured, not assumed.** 36/63 traces (57 %) yield a
   reliable P/S pick; picked/model S-P ratio **1.17** (median +1.16 s,
   IQR 0.71-1.64, r=0.77). The v1 prose "S-P 18.6 s vs 17.9 s at 60 km" is a
   mislabel: 18.6 s is the *S travel time*; the constant-velocity S-P at 60 km
   is **7.52 s**. v1's promised disjoint half-windows also overlapped at
   2.2-2.4×S-P; v2 uses genuinely disjoint 1.4-2.2 / 2.4-3.2 halves.
6. **Budget: 70/120 requests, 4.01 MiB of 50 MiB.** Every response is
   receipted with URL, status, bytes, sha256 and timestamps; all raw MiniSEED
   is on disk and replays byte-identically with **zero** network.

---

## 1. Blinding

| Item | Setting |
|---|---|
| Event band queried | **M3.0 ≤ M < 4.5** (`maxmagnitude=4.49`) |
| Queries above the band | **none** — no M5+ request issued |
| Boundary rows | one row displayed as **M4.5** came back despite the cap; dropped by `band_filter` before selection (count recorded) |
| Prediction / ledger / label / score files opened | **none** |
| Outcome join, hit count, AUROC, correlation with an outcome | **not computed anywhere** |
| Event window | **2026-05-01 → 2026-07-15**, disjoint from the v1 pilot 2026-09-01 → 2026-10-13 |

`blinding_guard` rejects any M5+ row or forbidden artifact path; `band_filter`
enforces the declared band on whatever the service returns. Both are unit
tested, and the results payload contains no outcome field.

---

## 1a. Existing raw data inspected before fetching

* `hikurangi7_coda_pilot_v1/raw` — 96 files / 53 event-station pairs, but all
  inside the v1 pilot window. Used only to calibrate geometry and QC on the
  pilot; never as v2 evidence.
* `raw_waveform_history_v1/raw` — 342 MB, 9,184 fixed 5-minute HHZ windows at
  BFZ and PUZ (2014-2024). A band-limited catalogue scan finds only **1 BFZ and
  2 PUZ** M3-4.5 events within 25-95 km whose origin falls in the usable
  11:00-11:03 UTC part of a night window across 11 years (the Monday daytime
  control adds no more than a couple). That tape cannot supply a
  weekly repeatability sample.
* `data/raw/geonet.fdsn` — 306 MB local catalogue, but it contains all
  magnitudes; using it would require reading M5+ rows. A fresh
  `maxmagnitude=4.49` request was issued instead, so blinding is enforced by
  the query rather than by post-hoc filtering.

The bounded new fetch was therefore necessary, not a convenience.

---

## 2. Frozen design (declared before any v2 waveform)

| Element | Declaration |
|---|---|
| Box | lat −42.4…−37.0, lon 174.6…179.9, depth 5-40 km |
| Event spacing / cap | ≥12 h, deterministic time order, 30 events |
| Stations | NZ `HH?`, hypocentral 25-95 km, ranked by \|d − 60 km\|, 3 per event |
| Band | **broad 4-20 Hz only** (frozen; v1's best r2) |
| Coda window | **1.4-3.2×S-P after S**, 0.5 s RMS bins; halves **1.4-2.2** and **2.4-3.2** (declared gap) |
| Estimator | `A = A0·t^-1·exp(−π f t / Qc)`; n fixed at 1; least squares on `ln A + ln t` |
| Geometry | picked S and S-P when the pick passes; else model S with the pilot S-P scale (1.176) |
| QC | `snr ≥3`, **`Qc_se/Qc ≤ 0.25`**, 10 ≤ Qc ≤ 1000, no gap/clip; **no r2 gate** |
| Clustering | 48 h + 50 km single linkage; delete-one-cluster jackknife |
| Stop rules | <20 accepted pairs, <8 near-source matched pairs, or <6 adequate weeks → quantified blocker |
| Budget | ≤120 requests, ≤50 MiB, 0.4 s throttle |

**Why these choices, on the pilot alone.** v1's predeclared `r2 ≥ 0.80` retained
only 6/53 real coda traces; the precision-first `Qc_se/Qc ≤ 0.25` retained
75.5 % (40/53) with a 0.199 median. The pilot picker scan (same 53 traces)
showed a permissive S threshold buys pick rate but *worsens* repeatability:

| P / S STA-LTA threshold | pick rate | matched per-measurement SD |
|---|---:|---:|
| **4.0 / 3.0 (frozen)** | 52.8 % | **0.206** |
| 4.0 / 2.5 | 75.5 % | 0.240 |
| 3.5 / 2.0 | 88.7 % | 0.344 |

The strict pick with a model-geometry fallback is therefore the frozen design;
forcing a pick on a trace that does not support one adds window-placement
scatter.

---

## 3. Execution and budget

| Stage | Requests | Bytes | Notes |
|---|---:|---:|---|
| Event catalogue (M3-<4.5, box, 5-40 km) | 1 | 4,869 | 36 in-band rows + 1 boundary |
| Station metadata (`HH?`, same box/window) | 1 | 31,262 | 177 channel rows |
| Waveforms (68 HTTP of 72 attempts) | 68 | 4,166,656 | 63 × 200, 5 × 204 |
| **Total** | **70 / 120** | **4,202,787 (4.01 MiB) / 50 MiB** | 0.4 s throttle |

72 attempts = 68 HTTP + 4 events with no `HH?` station in range. 65 responses
were 200 (63 waveforms + 2 metadata); 5 were 204 no-data. All 70 receipts carry
`url`, `status`, `bytes`, `sha256`, `requested_at`, `completed_at`, `saved_as`;
raw bodies live in `raw/`. Re-running `measure`/`analyze` reads the cache and
issues zero requests.

Sample realised: **36 in-band events → 29 selected (28 clusters) → 72 attempts →
63 traces → 51 accepted pairs** (81 % of HTTP-ok, 71 % of attempted), covering
**23 events in 22 clusters and 20 stations**. Design effect **2.32 pairs per
cluster**; all uncertainty is clustered at the event level.

---

## 4. Results

### 4.1 Yield and precision (broad band, primary window, Z)

| Quantity | Value |
|---|---:|
| Accepted / HTTP-ok | **51 / 63 = 81.0 %** |
| Accepted / attempted | 51 / 72 = 70.8 % |
| Median `Qc_se/Qc` | **17.1 %** |
| Failure reasons | `imprecise` 11, `non_decaying` 1 |
| Pooled mean log Qc, 95 % cluster CI | 5.998-6.147 |

### 4.2 The scatter decomposition

| Arm | n pairs | per-measurement SD of log Qc |
|---|---:|---:|
| Pooled (all accepted) | 51 | **0.301** (jackknife SE 0.038) |
| Within-station, near-source (\|Δd\|≤10 km, sources ≤50 km) | 16 (12 clusters) | **0.192** (0.048) |
| Within-station, distance-only (\|Δd\|≤10 km) | 45 (20 clusters) | 0.218 |
| Cross-station, same event (\|Δd\|≤10 km) | 17 | **0.256** |
| Estimator (median `rel_se`) | 51 | **0.171** |

Variance budget (log² units): total 0.0904; within-station near-source 0.0368;
cross-station same-event 0.0655; implied station/path term 0.0287 (SD ≈0.17);
estimator 0.0294; within-station excess over estimator 0.0075 (SD ≈0.086).

Two readings matter and they are not the same:

* **Level:** a fixed station + near-source geometry removes most of the pooled
  scatter, leaving a per-measurement value close to the estimator noise floor.
* **Change:** a fixed roster makes the station/path term a constant, so it
  cancels from week-to-week differences. What remains is estimator noise plus
  ~0.086 of residual source/within-station scatter.

A permutation test that shuffles station labels *within events* gives
**p = 0.48**: there is no stable per-station mean offset. The station term is
scatter, not a site bias — the same conclusion v1 reached.

### 4.3 Weekly reliability

| Week | pairs | events | clusters | stations | median Qc |
|---|---:|---:|---:|---:|---:|
| 2026-W18 | 1 | 1 | 1 | 1 | 677 |
| W19 | 2 | 1 | 1 | 2 | 348 |
| **W20** | 8 | 3 | 3 | 6 | 449 |
| **W21** | 4 | 2 | 2 | 4 | 454 |
| **W22** | 9 | 4 | 4 | 9 | 486 |
| W23 | 3 | 1 | 1 | 3 | 518 |
| **W25** | 11 | 5 | 5 | 8 | 460 |
| **W27** | 7 | 3 | 3 | 7 | 391 |
| **W28** | 6 | 3 | 3 | 6 | 414 |

6 of 9 weeks are adequate. Between-week SD 0.071; median within-week SE 0.0615;
ratio **1.16** — week-to-week movement is consistent with sampling noise. This
is a precision statement, not evidence that Qc carries no information.

**Design implication.** At the observed median 7.5 pairs/week the 2σ MDE is
**13.1 % of Qc**. Scaling the within-station SD gives: N=10 → 12.9 %, N=20 →
9.0 %, N=30 → **7.3 %**. The intake's 6-10 % target is reachable only with a
stable fixed roster at ~30 pairs/week; the 10-week window never exceeded 11
pairs in one week.

### 4.4 Geometry validation and sensitivity

| Quantity | Value |
|---|---:|
| Traces with a reliable P/S pick | **36 / 63 = 57 %** |
| Picked S-P / model S-P, median | **1.170** |
| Picked − model S-P, median (IQR) | **+1.16 s** (0.71-1.64) |
| Correlation of picked and model S-P | 0.77 |
| Pilot-frozen model S-P scale | 1.176 |
| Qc picked vs v1-model window, median rel. diff (n=45) | 1.1 % |
| Qc picked vs v1-model window, Spearman | 0.67 |

The constant-velocity model underestimates S-P by ~17 % at 25-95 km; the
observed/predicted ratio is stable enough to freeze as a scalar on the pilot.
Shifting the window from the v1 model geometry to the picked geometry changes
individual Qc by only ~1 % in the median, so the scatter conclusion is not an
artefact of window placement.

### 4.5 Selection and station dropout

* Per-station acceptance ranges **0.50-1.00**; the busiest station (TSZ, 9
  accepted across 7 weeks) is never the problem.
* Rejected pairs are **closer** than accepted ones (median 47.7 km vs 60.9 km)
  and slightly smaller (M3.25 vs M3.40): short-distance events have a short
  S-P and a short coda window, so the precision gate selects toward the 60 km
  target. This is a declared consequence of distance matching, not a hidden
  outcome selection.
* Weekly station count vs weekly median Qc: Spearman **−0.11** — no evidence
  that the reporting roster drives the weekly value.
* Predeclared fixed roster (≥8 weeks) is **empty** in a 9-week series. A post
  hoc top-5 roster (TSZ, PXZ, MRZ, MXZ, PUZ) reproduces the all-station weekly
  means with **r = 0.93**, mean absolute difference 0.058 log units.

---

## 5. Corrections made during the run (recorded, not hidden)

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | FDSN returned one row displayed as **M4.5** under `maxmagnitude=4.49` | would have entered a 3.0-4.5 sample | `band_filter` drops out-of-band rows; guard split into hard M5+ vs declared band; count recorded in `catalog.json` |
| 2 | v1 prose calls S-P "18.6 s vs 17.9 s at 60 km" | those are S travel times, not S-P; the model S-P at 60 km is 7.52 s | v2 computes S-P independently and measures it on the trace |
| 3 | v1's "disjoint half-windows" 1.4-2.4 / 2.2-3.2 overlap | 0.2×S-P shared band | v2 declares 1.4-2.2 / 2.4-3.2 with a real gap |
| 4 | Budget counter lost one catalogue request when the first run crashed before `save()` | under-counted 1 req / 4.9 kB | reconciled from receipts (max, never sum); final counter 70 |
| 5 | Predeclared 8-week fixed roster cannot exist in a 10-week window | empty predeclared comparison | post hoc top-5 roster reported and labelled |

The one protocol amendment is recorded in `results/protocol.json` with the
data-read-before-change statement: the correction happened after the catalogue
text was read and before any waveform or Qc existed.

---

## 6. Limits

* **Measurement only.** No outcome, label, score or forecast is joined; this
  cannot support "Qc tracks Hikurangi M5+" or "Qc is useless".
* **One 10-week slice, 23 events, 20 stations.** The near-source matched sample
  is 16 pairs from 12 event clusters; the ratio CI includes 1. This is a
  smallest-test, not a definitive variance decomposition.
* **Raw counts, no response deconvolution.** A tilted station response in
  4-20 Hz appears as path/site scatter, not instrument error.
* **Out-of-band contamination is unscreened.** No M≥4.5 event is queried, so a
  larger local event inside a coda window is not flagged.
* **`n=1` is an assumption.** A true `n≠1` biases the index; a stress-driven
  change in `n` would masquerade as a Qc change.
* **No latency claim.** All waveforms are ≥140 days behind the archive edge; a
  fetch-time magnitude snapshot is not a publication-latency measurement.

---

## 7. Files and reproduction

| Item | Path |
|---|---|
| Code | `scripts/research/hikurangi7_coda_repeat_v2.py` |
| Tests (25) | `tests/test_hikurangi7_coda_repeat_v2.py` |
| Protocol (frozen declaration, amendment, hashes) | `data/eval/research/hikurangi7_coda_repeat_v2/results/protocol.json` |
| Results | `…/results/results.json`, `pairs.csv`, `weekly.csv`, `matched_pairs.csv`, `geometry.csv`, `catalog.json`, `fetch.json`, `pilot_calibration.json`, `replay.json`, `synthetic.json` |
| Raw waveforms + metadata | `…/raw/` (65 files) |
| Receipts | `…/receipts/` (70 JSON) |
| Logs | `…/logs/{tests_red,tests_green,synth,pilot,protocol,catalog,fetch,measure,analyze,replay,manifest}.log` |
| Manifest (sha256 per file) | `…/manifest.json` |

```bash
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_repeat_v2.py all
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_coda_repeat_v2.py -q
```

`all` is network-free once `raw/` and `receipts/` exist: `replay` re-measures
the cached bytes and asserts a byte-identical table with the request counter
unchanged (verified: 748 rows identical, 70 → 70 requests).

No card, model, ledger, recipe, schedule or frozen artifact was read for
writing; no existing script or doc was edited.
