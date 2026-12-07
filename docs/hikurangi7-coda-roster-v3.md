# Hikurangi-7 fixed-roster backfill feasibility (v3) — blinded yield gate

**Status: research-only feasibility gate. STOPPED at metadata.** No M5+ row,
outcome, label, ledger, prediction or score was read or joined. **No MiniSEED
was downloaded**; the bounded backfill stage refused to run because the gate
failed. Nothing here is a forecast, a precursor test, or evidence of prediction
power.

Branch `laptop-backup-2026-10-27`, HEAD
`d200862cbeb19cfff8952cc4e9d8076d33723e6c`. Protocol frozen
2026-12-03 00:34:21 UTC; metadata 00:34:27–00:34:29 UTC; cache-only replay
00:36:57 UTC; final `all` stop check 00:41 UTC.

Question: **with an explicitly frozen station/path roster, can a 7-day cadence
supply 30 effective accepted coda paths per week — the sample v2 showed is
needed for a 6-10 % weekly effect?** Answer: **no, by roughly an order of
magnitude**, and the stop survives relaxing the roster to every HH? station in
the box.

---

## TL;DR

1. **The gate is a hard stop.** In six whole ISO weeks (2026-01-05 →
   2026-02-16, W02-W07), the declared 12-station / 45-75 km roster produced
   **31 eligible paths from 32 in-band events**. The optimistic arm — every
   eligible path accepted, low dependence (event ICC 0.30, no station
   dependence) — gives a **median 3.08 effective accepted paths/week** (best
   week 5.79) against a target of **30**. The pessimistic arm gives **2.31**.
2. **The box was not unusually quiet.** It averaged **5.33 M3.0-<4.5
   events/week**, higher than v2's own 3.4/week window. The limiting factor is
   paths per event (0.97 declared), not a one-off catalog lull.
3. **Within-event dependence removes 18.5 %** of the naive path count at the
   optimistic ICC; adding the station-reuse term at the pessimistic ICC removes
   a further **21.0 %**. Both are already inside the gate numbers.
4. **The fixed-path design barely repeats.** Of 21 distinct declared
   (station, 10-km bucket) paths, **14 occur in only one week**, 6 in two weeks,
   and **1 in three**. A "fixed roster" is not just under-sampled here; the
   event geometry does not revisit the same paths often enough to anchor a
   week-to-week difference.
5. **The stop is roster-independent.** Allowing **all 55 NZ HH? stations** in
   the metadata (no roster restriction) raises the optimistic median to
   **4.90/week** at 45-75 km and **7.69/week** at 25-120 km; the best single
   week reaches 22.07, still below 30. No roster or distance-band choice inside
   this event sample reaches the gate.
6. **The stop survives a much busier box.** Scaling the observed path counts
   linearly, the declared roster needs **9.7×** the observed median week and the
   most generous station-only envelope needs **5.4×**. At the intake's long-run
   13.2 events/week (2.5× this window), the optimistic upper is 7.63 declared /
   13.81 relaxed. At 10× the observed rate the declared arm only just reaches
   30.8.
7. **Budget: 2 requests, 32,185 bytes (0.031 MiB) of 240 requests / 100 MiB.**
   Both responses are receipted with URL, status, bytes, sha256 and timestamps;
   a cached replay issues **zero** network and reproduces the same gate.
8. **Precision feasibility, not prediction power.** Even a pass would only say
   that a 6-10 % weekly Qc change is measurable; it would not say the change
   precedes M5+ events. A stop says the intended precision is unattainable with
   this design — not that Qc is uninformative.

---

## 1. Blinding

| Item | Setting |
|---|---|
| Target | Hikurangi M5+ first/mainshock, 7-day horizon — **declared, never accessed** |
| Event band queried | **M3.0 ≤ M < 4.5** (`maxmagnitude=4.49`) |
| Queries above band | **none** — no M5+ request issued |
| Boundary rows | 0 above-band rows returned in this window |
| Prediction / ledger / label / score files opened | **none** |
| Outcome join, hit count, AUROC, forecast score | **not computed anywhere** |
| Validation window | **2026-01-05 → 2026-02-16**, six whole ISO weeks |
| Disjoint from v1 | 2026-09-01 → 2026-10-13 |
| Disjoint from v2 | 2026-05-01 → 2026-07-15 |

`blinding_guard` rejects any M5+ row or forbidden artifact path; `band_filter`
enforces the declared band on returned rows. Both are unit tested. The results
payload contains no outcome field.

The validation window was chosen and written into the protocol **before** the
first v3 request. `protocol.json` is frozen by declaration hash
`058ec79c5a94b116…`; a later script change is recorded in
`results/protocol_amendment_rate_sensitivity.json` and changes no design field.

---

## 2. Frozen design (declared before any v3 data)

| Element | Declaration |
|---|---|
| Box | lat −42.4…−37.0, lon 174.6…179.9, depth 5-40 km |
| Roster | **12 explicit stations**: BFZ, MRZ, TSZ, PXZ, WEL, KNZ, MWZ, URZ, PUZ, MXZ, HAZ, TKGZ |
| Path | **(roster station, 10-km hypocentral distance bucket)** inside **45-75 km**; one path per event-station |
| Why 45-75 km | v2's accepted pairs centred near 61 km and the precision gate selected toward 60 km; a 30-km window keeps geometry near-constant |
| Path relaxed sensitivity | station only, 25-95 km (not the gate) |
| Station epochs | FDSN `HH?` channel epochs; a path is eligible only if an epoch covers the event origin (start-inclusive, end-exclusive) |
| QC | inherited unchanged from v1/v2 pilot: `snr ≥3`, `Qc_se/Qc ≤0.25`, `10 ≤ Qc ≤1000`; **no v3 waveform measured** |
| Acceptance, optimistic | **0.81** (v2 accepted / HTTP-ok) |
| Acceptance, pessimistic | **0.71** (v2 accepted / attempted) |
| Event ICC, optimistic | **0.30** (brackets v2's 0.438) |
| Event ICC, pessimistic | **0.60** |
| Station ICC, optimistic / pessimistic | **0.0 / 0.20** (v2 permutation found no stable station offset, p=0.48) |
| Effective sample | `Σ_e m_e / (1+(m_e−1)ρ_e)`, then station-reuse factor `Σ_s k_s/(1+(k_s−1)ρ_s)/N` |
| Gate | **stop** if optimistic median < 30; **pass** if pessimistic median ≥ 30; else **conditional** |
| Budget | ≤240 requests, ≤100 MiB, 0.5 s throttle, metadata-first, no retries |
| Backfill | only if pass/conditional; contiguous weeks; one request per eligible event-station |

**Why 30.** v2 measured 2σ MDE ≈13.1 % of Qc at 7.5 pairs/week and showed the
within-station SD implies N=30 → **7.3 %**, the only point inside the intake's
6-10 % target. Below ~30 effective paths/week the weekly series cannot separate
a 6-10 % effect from sampling noise.

---

## 3. Execution and budget

| Stage | Requests | Bytes | What it returned |
|---|---:|---:|---|
| Event catalogue (M3-<4.5, box, 5-40 km, 6 weeks) | 1 | 4,237 | 32 in-band events, 0 above-band |
| Station metadata (`HH?`, level=channel, same window) | 1 | 27,948 | 171 epoch rows (165 NZ + 6 IU), 55 NZ stations |
| **Total** | **2 / 240** | **32,185 (0.031 MiB) / 100 MiB** | 0.5 s throttle |
| Waveforms | **0** | **0** | refused by gate |
| Backfill stage | 0 | 0 | recorded `refused` |

Both receipts carry `url`, `status` (200), `bytes`, `sha256`,
`requested_at`, `completed_at`, `saved_as`; raw bodies live in `raw/`. Re-running
`metadata`/`replay` reads the cache and issues **zero** requests (verified:
2 → 2 requests, 32,185 → 32,185 bytes).

All 12 roster stations returned at least one `HH?` epoch covering the window;
none were dropped for metadata reasons.

---

## 4. Results — eligible and effective paths per week

### 4.1 Declared roster (45-75 km, 10-km bucket)

| Week | Events | Paths | Paths/event | Effective (upper) | Accepted upper | Accepted lower |
|---|---:|---:|---:|---:|---:|---:|
| 2026-W02 | 3 | 2 | 0.67 | 1.54 | 1.25 | 0.89 |
| W03 | 2 | 2 | 1.00 | 2.00 | 1.62 | 1.42 |
| W04 | 8 | 4 | 0.50 | 3.54 | 2.87 | 2.31 |
| W05 | 4 | 5 | 1.25 | 4.08 | 3.30 | 2.32 |
| W06 | 5 | 9 | 1.80 | 7.15 | **5.79** | 3.38 |
| W07 | 10 | 9 | 0.90 | 6.95 | 5.63 | 3.85 |
| **Median** | 5.33/wk | **4.5/wk** | **0.97** | — | **3.08** | **2.31** |

Totals: **32 events, 31 paths, 21 distinct path IDs, 12 stations, 0 QC
measurements** (no waveform fetched). The pessimistic arm uses 0.71 acceptance,
event ICC 0.60 and station ICC 0.20.

### 4.2 Bounds and the gap

| Arm | Paths | Path IDs | Paths/event | Median upper | Max upper | Median lower | Events/wk needed at 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Declared 12-station, 45-75 km** | 31 | 21 | 0.97 | **3.08** | 5.79 | 2.31 | **37.7** |
| Relaxed same 12 stations, 25-95 km | 61 | 40 | 1.91 | **5.58** | 7.39 | 3.21 | 27.1 |
| **All 55 HH? stations, 45-75 km** | 104 | 65 | 3.25 | **4.90** | 16.34 | 3.02 | 22.6 |
| All 55 HH? stations, 25-120 km | 294 | 176 | 9.19 | **7.69** | 22.07 | 3.60 | 18.5 |

"Events/wk needed at 30" uses the observed mean paths/event and v2's 0.438
event ICC. Even the absolute geometric envelope — every available station, a
95-km-wide distance range — has a best week of 22.07 and a median of 7.69.
**No roster/band choice in this event sample reaches 30 in the median week.**

### 4.3 Within-event and within-station dependence

| Term | Value | Effect |
|---|---:|---|
| Naive paths → effective (ICC 0.30) | ratio **0.815** | **−18.5 %** |
| Effective upper → effective lower (station ICC 0.20) | ratio **0.790** | **−21.0 %** additional |
| Combined, both pessimistic terms | **0.644** of naive | −35.6 % |

Multi-path events are the rule, not the exception: the all-station 25-120 km
arm has 294 paths from 32 events (9.2 paths/event), so dependence matters even
when raw path counts look large. The declared roster has 0.97 paths/event, so
the event term is small in absolute terms — the failure is the path count
itself, not deflation of a large count.

### 4.4 Path recurrence (the fixed-roster premise)

| Arm | Distinct paths | 1 week only | 2 weeks | 3 weeks | ≥2 weeks | ≥3 weeks |
|---|---:|---:|---:|---:|---:|---:|
| Declared 45-75 km | 21 | **14** | 6 | 1 | 7 | 1 |
| Relaxed 25-95 km | 40 | 28 | 9 | 3 | 12 | 3 |

Only **one** declared path recurs in three of six weeks. A fixed-path weekly
difference therefore has almost no path with a long enough record to separate a
weekly change from a one-off geometry change; this is a second, independent
reason the design cannot deliver a stable 7-day index at this event rate.

---

## 5. Gate decision

```
status: stop
primary arm median optimistic: 3.08 effective accepted paths/week
primary arm median pessimistic: 2.31
best single week (optimistic): 5.79
target: 30
reason: even the optimistic arm cannot reach the gate
backfill_started: false
bulk_download: false
```

The decision uses the pre-registered rule in §2. `conditional` would have
required an optimistic median ≥30 with a pessimistic median <30; the observed
3.08 is **9.7× short**, so there is no gray zone to resolve with a pilot
download.

### 5.1 Why the stop is robust

* **Event rate.** The window had 5.33 M3.0-<4.5 events/week, **above** v2's
  3.4/week. At the intake's long-run 13.2/week (2.5×), the optimistic upper is
  **7.63** declared / **13.81** relaxed. The declared roster needs **9.7×** the
  observed median week; the most generous station-only envelope needs **5.4×**.
* **Roster choice.** All 55 HH? stations still give a median 4.90 (45-75 km) or
  7.69 (25-120 km), with a best week of 22.07. The stop is not an artefact of
  the 12-station list.
* **Distance band.** Widening 45-75 → 25-120 km multiplies paths by ~9.5 but the
  effective accepted median only rises to 7.69, because the extra paths are
  concentrated in the same events and correlated.
* **Acceptance.** The optimistic arm already assumes **100 %** of eligible paths
  survive QC (0.81 of HTTP-ok is the only discount). A real yield can only be
  lower.

The only way to reach 30 in this design is to increase the number of **distinct
events** by roughly 7-10×, or to measure more than one path per event with a
much weaker dependence term. Neither is a station-roster change, so the v3
design is stopped rather than patched.

---

## 6. Precision feasibility vs prediction power

This stage answers one narrow question: **is the sample large enough to estimate
a weekly Qc change at the intended precision?** It does not answer, and cannot
answer, whether Qc precedes M5+ events.

* A **pass** would have justified spending the bounded MiniSEED budget to
  measure Qc and test the 6-10 % precision claim. It would still not be a
  forecast test.
* A **stop** means the intended 7-day precision is unattainable with this event
  rate and path geometry. It is **not** evidence that coda Qc carries no
  information, and it is **not** a null result about M5+ prediction.
* No outcome was joined, so no hit rate, AUROC, information gain or score is
  reported. Reporting one here would be fabricated.

---

## 7. Limits

* **One six-week slice, 32 events.** Event rate is seasonal and the box is
  heterogeneous; a different six weeks could be busier. §5.1 bounds that: even
  a 2.5× long-run rate and a 10× observed rate do not make the declared arm
  comfortable, and the all-station ceiling fails at the observed rate.
* **Roster chosen on geography, not optimised.** That is deliberate — tuning the
  roster on yield would be a selection effect. The all-station ceiling removes
  the concern that a better 12-station list exists.
* **No Qc measured.** Acceptance 0.81/0.71 and ICC 0.30-0.60 are inherited from
  v1/v2; a v3 waveform campaign could have a different acceptance. The
  optimistic arm is deliberately generous, so a lower real acceptance only
  strengthens the stop.
* **Fixed `n=1` estimator.** Inherited from v1/v2; not re-tested here.
* **Epoch coverage is metadata-level.** A station with an epoch may still have a
  data gap at a specific origin; that would lower yield further, not raise it.
* **No latency or archive-edge claim.** The window is ~10 months old; the gate
  is about sample size, not timeliness.

---

## 8. Corrections and amendments

| # | Item | Effect | Handling |
|---|---|---|---|
| 1 | First implementation run: 23/26 tests passed | 2 test-spec bugs (a longitude-based distance edge and a gate monotonicity case) and 1 over-strict assertion on the QC source text | Tests corrected before any v3 fetch; final suite 26/26. The red log is the pre-implementation collection failure; no result was produced under the failing tests. |
| 2 | Script changed after the protocol freeze to add rate sensitivity, path recurrence, the all-station ceiling and a cache-only replay | No design field changed; the stop was already determined | Recorded in `results/protocol_amendment_rate_sensitivity.json` with before/after hashes and `design_unchanged: true` |
| 3 | `all_station_ceiling` was initially computed with the roster hard-coded in `_summarize` | Would have understated the ceiling | Fixed before the reported run; the ceiling now uses the passed station tuple (55 stations), and the reported numbers are from the fixed code |

No card, model, ledger, recipe, schedule or frozen artifact was edited. All new
outputs are under the v3 directory.

---

## 9. Files and reproduction

| Item | Path |
|---|---|
| Code | `scripts/research/hikurangi7_coda_roster_v3.py` |
| Tests (26) | `tests/test_hikurangi7_coda_roster_v3.py` |
| Protocol (frozen declaration, hashes) | `data/eval/research/hikurangi7_coda_roster_v3/results/protocol.json` |
| Post-freeze amendment | `…/results/protocol_amendment_rate_sensitivity.json` |
| Gate decision | `…/results/gate.json` |
| Yield summary (declared, relaxed, ceilings) | `…/results/yield_summary.json` |
| Weekly table | `…/results/yield_weeks.csv` |
| Eligible path rows (31) | `…/results/paths.csv` |
| Station epochs used | `…/results/station_epochs.csv` |
| Catalogue snapshot | `…/results/catalog.json` |
| Cache-only replay check | `…/results/replay.json` |
| Backfill refusal | `…/results/backfill.json` |
| Raw metadata | `…/raw/events_m3_4p5_v3.txt`, `…/raw/stations_hh_epochs_v3.txt` |
| Receipts (2) | `…/receipts/*.json` |
| Logs | `…/logs/{tests_red,tests_green,tests_v2_v3,synth,protocol,metadata,all_stop,backfill,replay,manifest}.log` |
| Manifest (sha256 per file) | `…/manifest.json` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_coda_roster_v3.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_roster_v3.py metadata
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_roster_v3.py backfill   # refuses: gate is stop
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_roster_v3.py replay     # zero network
.venv/Scripts/python.exe scripts/research/hikurangi7_coda_roster_v3.py manifest
```

`metadata` exits **2** on a stop (deliberate: the caller must not continue to
backfill). `backfill` records `{"status": "refused"}` and issues no request.
`replay` re-runs the metadata stage from cache and asserts the same status and
the same request/byte counters.

No MiniSEED, no bulk download, no retry storm, no paid compute, no schedule or
card change, no existing output overwritten, no outcome read.
