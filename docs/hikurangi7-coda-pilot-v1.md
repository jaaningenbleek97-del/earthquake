# Hikurangi-7 coda pilot — blinded measurement feasibility (v1)

**Status: research-only measurement pilot. No outcome, label, model, card,
recipe, ledger or schedule was touched. Nothing here is a forecast or a
precursor test.** Branch `laptop-backup-2026-10-27`, HEAD
`d200862cbeb19cfff8952cc4e9d8076d33723e6c`, run 2026-12-02 22:09–22:29 UTC
(2026-12-03 11:09–11:29 NZ).

Question: can coda-Q (`Qc⁻¹`, intake rank 1, "Qc-D") actually be *measured* on
this box at 7-day cadence? Not "does it predict" — that is a later, scored,
pre-registered stage.

---

## TL;DR

1. **Measurable, with two real constraints.** 53 of 60 requested event-station
   pairs returned waveforms and **83 %** pass a precision-first gate
   (`Qc_se/Qc ≤ 0.25`). Median per-measurement precision is **17.5 %**,
   better than the intake's assumed 10-15 % only in the best case.
2. **The predeclared fit gate is the binding cut, not the data.** The
   `r2 ≥ 0.80` gate declared before any waveform was read admits **11.3 %**
   (6/53). Real coda fluctuations cap r2 at a median of 0.688. The gate
   sensitivity is published in full; the looser cuts are labelled post hoc.
3. **Precision is not the limiting error — station/path heterogeneity is.**
   Two stations at the same event within 10 km of each other differ by a
   median log ratio of −0.007 (no systematic offset) but with **IQR 0.28**
   (sd 0.35). That is twice the single-measurement error, so a weekly
   station-pooled Qc is dominated by *which stations reported*.
4. **Consequence for the intake's power arithmetic.** With path scatter 0.35
   and N≈30 pairs, the 2σ 7-day MDE is **≈12-13 % of Qc⁻¹**, not the 6-10 %
   claimed. The intake's per-measurement scatter assumption was right; its
   missing term was path heterogeneity.
5. **Estimator correction, declared.** A free geometric exponent `n` is
   unidentifiable on a 1.5×S-P coda window (`ln t` and `t` are collinear):
   it flipped the decay sign on 26 of 53 real traces while still fitting at
   r2≈0.7. `n` is now fixed at 1 (single scattering). Consequence: Qc here is
   a **relative index**, and a true `n≠1` biases it (synthetic: +26 % at
   n=0.4). Any time-lapse use must keep the estimator frozen — as this lab
   already requires for every frozen recipe.
6. **Budget: 120/120 requests, 3.34 MiB of 50 MiB.** Every byte is receipted
   with URL, status, sha256 and timestamp; the raw MiniSEED is on disk and
   re-measured without re-downloading.

---

## 1. Blinding (what was deliberately not looked at)

| Item | Setting |
|---|---|
| Event magnitude band queried | **M3.0 ≤ M < 4.5** (`maxmagnitude=4.49`) |
| Queries above the band | **none** — no M≥4.5 or M5+ catalogue request was issued |
| Prediction / ledger / label files opened | **none** |
| Outcome join, hit counting, correlation, AUROC | **not computed anywhere in the code** |
| Time slice | 2026-09-01 → 2026-10-13 (fixed before fetch, ≥80 days behind the archive edge) |

The sampler therefore cannot see an outcome, and neither can the analyst. The
cost is declared: **coda contamination from out-of-band (M≥4.5) local events is
not screened in this pilot.** In a scored stage that screen is mandatory.

`blinding` and `outcome_access: false` are asserted in
`results/protocol.json` and re-asserted by two unit tests.

---

## 2. Predeclared design

Written into `PROTOCOL` before any waveform request; echoed verbatim into
`data/eval/research/hikurangi7_coda_pilot_v1/results/protocol.json`.

| Element | Declaration |
|---|---|
| Box | lat −42.4…−37.0, lon 174.6…179.9; depth 5-40 km |
| Band | M3.0 ≤ M < 4.5 (real-time detection floor), catalogue snapshot at fetch time |
| Event spacing | ≥12 h between selected events, deterministic time order, cap 30 |
| Stations | NZ `HH?`, hypocentral distance 25-95 km, ranked by |d − 60 km|, max 3 per event |
| Path matching | all pairs within a ±35 km shell of the 60 km target distance |
| Bands | low 4-8 Hz (5.66 Hz centre), high 8-16 Hz (11.3 Hz), broad 4-20 Hz (8.94 Hz) |
| Coda windows (after S) | early 1.4-2.4×S-P, late 2.2-3.2×S-P, primary 1.4-3.2×S-P, 0.5 s RMS bins |
| Estimator | `A(t) = A0·t^-1·exp(−π f t / Qc)`; `n` fixed at 1; least squares on `ln A + ln t` vs `t` |
| QC ladder | SNR ≥3, r2 ≥0.80, 10 ≤ Qc ≤1000, no gap >0.1 %, no ≥5-sample flat top |
| Budget | ≤120 requests, ≤50 MiB, 0.4 s throttle, raw bytes reused on re-run |

Travel time: constant-velocity crustal model (Vp 5.8, Vs 3.36 km/s). This
deliberately *over-estimates* S-P versus iasp91 (18.6 s vs 17.9 s at 60 km),
which widens the requested record — the traces therefore over-cover the fit
windows rather than truncate them.

---

## 3. Synthetic validation first (no network)

`scripts/research/hikurangi7_coda_pilot.py synth` →
`results/synthetic.json`, log `logs/synthetic.log`.

| Truth check | Result |
|---|---|
| Recovery, Qc = 40/60/80/120/200/400, 10 seeds each | unbiased: \|bias\| ≤ 1.6 % at 20 % log-noise, ≈0 % noise-free |
| Scatter vs injected noise | rel. sd ≈ 0.34 × noise_rel (0.05 → 0.7 %, 0.20 → 2-13 %) |
| Noise-only traces through the exact envelope+fit+QC pipeline | **0 accepted / 200** false-positive rate 0.0 |
| Short window (<10 bins) | rejected `too_few_bins` |
| Growing (non-decaying) envelope | rejected `non_decaying` |
| True `n=0.4`, estimator fixed at `n=1` | Qc biased **+26 %** (declared limitation of the index) |

The synthetic recovery is a plumbing/precision check. It is not evidence for
any physical precursor.

---

## 4. Execution and budget

| Stage | Requests | Bytes | Notes |
|---|---:|---:|---|
| Event catalogue (M3-<4.5, box, 5-40 km) | 1 | 4,071 | 31 events |
| Station metadata (`HH?`, same box) | 1 | 32,529 | 186 channel rows, 59 NZ stations |
| Waveform pass 1 (60 pairs) | 60 | 1,894,912 | 53 × 200, 7 × 204 |
| Waveform pass 2 — longer windows | 48 | 1,568,256 | per-station window after a truncation bug (§6) |
| Re-probes of no-data windows | 10 | 0 | cache hole (204s not cached); same or superseded URLs |
| **Total** | **120 / 120** | **3,499,768 (3.34 MiB) / 50 MiB** | 0.4 s throttle, no retries |

Receipts: 106 JSON files (`receipts/`), 104 waveform (94 × 200, 10 × 204) + 2
metadata, each with `url`, `status`, `bytes`, `sha256`, `requested_at`,
`completed_at`, `saved_as`. The 14 missing receipts relative to 120 requests are
re-probes that overwrote a receipt of the same or a superseded URL — the
per-URL record is preserved exactly once, not per attempt.
Raw bodies in `raw/`. A re-run of `measure`/`report` reads the cached bytes and
issues **zero** requests.

Sample realised: 31 in-band events → **22 selected** (12 h spacing) → 60 pairs
attempted → **53 with data**, 20 stations, hypocentral distances 32.8-91.2 km.

---

## 5. Results

### 5.1 Yield and failure reasons (Z, 4-20 Hz, primary window)

| Gate | Accepted / 53 | Yield of measured | Yield of attempted |
|---|---:|---:|---:|
| **Predeclared** (`r2 ≥ 0.80`, snr ≥3, healthy) | 6 | 11.3 % | 10.0 % |
| Precision-first (post hoc, `Qc_se/Qc ≤ 0.25`) | 44 | **83.0 %** | 73.3 % |

Failure reasons over the 53 measured pairs: `bad_fit_r2` 47, `low_snr` 4,
`qc_out_of_range` 3 (a pair can carry more than one). 13 non-HTTP failures:
7 × 204 at the dataselect service, 6 × station without an in-range pick.

Gate sensitivity — published so the reader can see the cost of the cut:

| r2 cut | 0.40 | 0.50 | 0.60 | 0.70 | **0.80** |
|---|---:|---:|---:|---:|---:|
| yield | 88.7 % | 86.8 % | 83.0 % | 41.5 % | **11.3 %** |

| `Qc_se/Qc` cut | 0.15 | 0.20 | **0.25** | 0.30 |
|---|---:|---:|---:|---:|
| yield | 22.6 % | 56.6 % | **83.0 %** | 86.8 % |

By band (median over 53): r2 0.586 / 0.681 / 0.688 and Qc 248 / 550 / 435 for
low / high / broad. Qc rising with frequency is the expected sign for a
frequency-dependent attenuation law, which is a weak plausibility check only.

### 5.2 Precision

| Arm | n | median `Qc_se/Qc` | pooled at N=30 |
|---|---:|---:|---:|
| Predeclared (r2 ≥0.80) | 6 | 12.3 % | 2.2 % |
| Precision-first | 44 | **17.5 %** | **3.2 %** |

Qc in the precision-first arm: median 385, IQR 250, range 152-725. At 8.9 Hz
this is consistent with a `Qc = Q0·f^α` law with Q0≈100, α≈0.8 (≈580) — a
sanity check, not a calibration.

### 5.3 Repeatability

| Test | n | Agreement |
|---|---:|---|
| Same trace, components Z vs N (4-20 Hz, primary) | 34 | Spearman **0.85**, median rel. diff **11 %** |
| Same trace, components Z vs E | 29 | Spearman **0.85**, median rel. diff 19 % |
| Disjoint half-windows (early vs late), gate 0.4 | 6 | Spearman 0.37, median rel. diff 29 % |
| Disjoint half-windows, gate 0.6 | 18 | Spearman **0.14**, median rel. diff 33 % |

Reading: the estimator is **component-repeatable** (same path, same time, three
independent sensors → 11 % agreement) but **not sub-window repeatable** — an
8 s half-window is too short to give a stable Qc at these magnitudes. The
primary ~18 s window is the practical minimum.

### 5.4 Station / path heterogeneity

| Test | n | Value |
|---|---:|---|
| Matched-path station control (same event, \|Δdistance\| ≤10 km) | 14 | median log ratio **−0.007**, IQR **0.277**, sd 0.348 |
| Across-station spread (stations with ≥2 measurements) | 11 | rel. IQR of station-median Qc **0.269** |

The median log ratio is ≈0, so there is no systematic station offset, but the
scatter between two paths of nearly identical length is 28-35 % — about twice
the single-measurement error of 17.5 %. Path/site response, not estimator
noise, sets the width of a station-pooled daily value.

### 5.5 MDE arithmetic (input to a later scored stage, not a result of one)

* Per-pair log scatter observed ≈0.35 (heterogeneity-dominated).
* N=30 pairs/week → SE ≈ 6.4 % → **2σ MDE ≈ 12.8 % of Qc⁻¹**.
* If the roster is fixed and station identity is treated as a random effect,
  the fixed part of that scatter averages out across weeks and the MDE falls
  back toward 17.5 %/√30 ≈ 3.2 % (2σ ≈ 6.4 %), i.e. the intake's original
  range, but only under a **fixed-station-roster** design.

This is the design implication: a 7-day Qc card must aggregate on a stable,
path-matched station roster. A pool that changes membership week to week will
sit at ~13 % MDE and cannot see a 6-10 % effect.

---

## 6. Corrections made during the pilot (recorded, not hidden)

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | FDSN text times parsed as naive datetimes → local (+12 h) shift | first catalog pass had every origin 12 h early | `parse_time` attaches UTC; regression test added |
| 2 | Record end computed from the first picked station for the whole event | far stations truncated (20 pairs short by 3-19 s) | per-station window; longer re-fetch under `_v2` receipts, originals kept |
| 3 | Free `ln t` + `t` fit is collinear on a 1.5× window | **26/53 fits flipped the decay sign at r2≈0.7** | `n` fixed at 1; bounded profile grid reported as a diagnostic |
| 4 | 204 responses not cached | re-runs re-spent requests; the final run reached the 120 cap | 204s cached as deterministic answers; data complete (0 pairs left short) |

After (1)-(4) the pipeline is stable: `measure` and `report` reproduce from
cached raw bytes with no network access.

---

## 7. Limits

* **One 6-week slice, 22 events, 20 stations.** No seasonality, no site-term
  estimation, no clustering by station is possible at this N.
* **No response deconvolution.** Qc is fitted on raw counts in a band where the
  NZ broadband response is nominally flat; a station with a tilted response in
  4-20 Hz contributes an unmodelled gain, which the matched-path test would see
  as heterogeneity, not as instrument error. Response metadata was downloaded
  but not applied.
* **Out-of-band contamination unscreened** by construction (§1). A large local
  event inside a coda window would inflate that pair; nothing in this pilot
  would flag it.
* **`n=1` is an assumption.** It is standard (Rautian-Sato single scattering)
  and necessary here, but a true `n≠1` biases the index (≈+26 % at n=0.4), and a
  stress-driven change in `n` would masquerade as a Qc change.
* **No latency claim.** All waveforms came from the archive service at ≥80 days
  of age. This run says nothing about the 2-day archive edge or about
  historical publication latency; the catalogue magnitudes are a **fetch-time
  snapshot** only. A single-session probe is not an SLA measurement.
* **Not a null and not a positive.** No outcome was scored, so this pilot
  cannot support either "Qc tracks Hikurangi M5+" or "Qc is useless". It only
  fixes the measurement floor the scored stage must clear.

---

## 8. Files and reproduction

| Item | Path |
|---|---|
| Code | `scripts/research/hikurangi7_coda_pilot.py` |
| Tests (33, red→green) | `tests/test_hikurangi7_coda_pilot.py` |
| Protocol (frozen declaration + hashes) | `data/eval/research/hikurangi7_coda_pilot_v1/results/protocol.json` |
| Results | `…/results/results.json`, `pairs.csv`, `failures.csv`, `catalog.json`, `fetch.json`, `synthetic.json` |
| Raw waveforms + metadata | `…/raw/` (104 files) |
| Receipts | `…/receipts/` (106 JSON) |
| Logs | `…/logs/{tests_red,tests_green,execution_final,synthetic,measure,report}.log` |
| Manifest (sha256 per file) | `…/manifest.json` |

```bash
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_pilot.py all
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_coda_pilot.py -q
```

`all` is network-free once `raw/` and `receipts/` exist; re-running it after the
budget is spent reuses the cache and issues no requests.

No card, model, ledger, recipe or schedule was read for writing. No existing
script was edited; the only edit outside the new files is one index entry in
`scripts/research/README.md`.
