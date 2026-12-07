# Hikurangi-7 — continuous ambient-noise inter-station dv/v (v2)

**Status: research measurement complete. Gate `FAIL-CRITERIA` on symmetry, precision
and the strict compression tolerance; acquisition is 168/168 verified. No outcome,
forecast, card, ledger or schedule was read or written. A dv/v number here is not a
precursor and not a validated warning.**

Local-only artifact. Nothing was committed, pushed or published; no branch or
schedule was changed. v1 (`docs/hikurangi7-ambient-noise-v1.md`,
`data/eval/research/hikurangi7_ambient_noise_v1/`) is preserved unchanged.

- Branch / HEAD: `laptop-backup-2026-10-27` (no checkout change)
- Protocol frozen `2026-12-03T02:22:32Z`, sha256
  `708280ffa6fd5177aa59b11ac4981a3929c8186f14d59c8e19095498cb11314d`
  (`results/protocol_v2.json`)
- Plan fixed `2026-12-03T02:34:38Z`, sha256
  `6c2fc2a0ee8e52321641e08ec0aadc259d632fcee5e879b5bf7de60053c348c9`
  (`results/plan.json`), 168 objects, written **before** any waveform byte
- Window: **2026-11-03 … 2026-11-30** (28 contiguous days).
  Reference 2026-11-03 … 2026-11-23 (21 d), current 2026-11-24 … 2026-11-30 (7 d),
  trailing and strictly disjoint.
- Budget consumed: **572 requests / 1.945 GB** against caps 2,100 / 2.5 GiB
  (27 % / 72 %); 0 retries; 25 GiB free-disk floor never approached (40 GB free
  after the run).
- Wall clock: 13 min 10 s end-to-end (acquire 7 m 39 s for 1.899 GB, verify 4 s,
  measure 5 m 19 s).

---

## TL;DR

1. **The full 28-day, 6-station, 3-pair acquisition runs and is complete.**
   168/168 official GeoNet day objects downloaded (1.899 GB), all re-read and
   re-hashed: **0 missing, 0 mismatched**, 1,941,900,800 bytes verified. Actual
   sample duty **0.99985** (worst station-day), 24 usable hours/day median.
2. **Green's functions are strong but asymmetric.** Median SNR **8.35 / 8.11 /
   7.96** for T1 (PUZ–URZ), T2 (PXZ–BFZ), C1 (OXZ–CVZ). Median causal/acausal
   symmetry is only **0.067 / 0.064 / 0.047**, far below the pre-existing 0.3
   gate — the two branches are not consistently mirror images at 2–12.5 s and
   89–144 km. Per-day symmetry ranges −0.31 … +0.47, so a few days do reach 0.3+
   and it is not a constant sign error.
3. **dv/v is consistent with zero over this window.** Stretching estimates:
   T1 **+0.043 %**, T2 **+0.266 %**, C1 **−0.046 %**; moving-block bootstrap 95 %
   CIs all include zero and all three overlap each other. The distant control
   pair behaves like the target pairs, so nothing here separates Hikurangi from
   South Island noise.
4. **Precision fails the 0.1 % target by 2–6×.** Dependence-adjusted standard
   error of the 7-day current mean: T1 **2.03e-3**, T2 **6.04e-3**,
   C1 **3.59e-3** (lag-1 autocorrelation −0.58, +0.39, −0.30; N_eff 7.0, 3.1,
   7.0). At the measured daily scatter the same design needs roughly **14–29
   days** for T1, **150–255 days** for T2 and **75–90 days** for C1 to reach
   0.1 %. The 7-day current window — not the reference length — is the
   bottleneck.
5. **Compression check fails only its fixed tolerance, not the data.** CC
   sampling 20 Hz → 10 Hz shifts dv/v by 4.2e-4 (T1), 1.9e-3 (T2), 3.4e-4 (C1);
   that is 0.10–0.32 of each pair's own SE, i.e. inside the measurement noise.
   The strict 5e-4 threshold was set before the run and keeps its verdict; the
   ratio to the measured SE is reported so the failure is not over-read.
6. **MWCS is not evidential at this band and does not corroborate anything.**
   It returns −2.77 % / +1.56 % / +1.64 % — internally inconsistent and ~14–65×
   larger than stretching. A 0.1 % change at the 54 s coda midpoint moves phase
   by only ~0.14 rad across the whole 0.42 Hz band, and a 32 s window holds
   <3 cycles at 0.08 Hz. The agreement test "passed" only because the stretching
   acceptance band (≤2.8 %) is wider than the disagreement; the report now marks
   the cross-check **non-constraining**.
7. **Gate: `FAIL-CRITERIA: symmetry, precision, compression`.** This is a
   measurement/design limitation on a complete, verified dataset — not a
   scientific null about ambient-noise dv/v, and not a data-access blocker like
   v1.

---

## 1. What v1 left open, and what v2 does

v1 (`results/gate.json`, preserved) exercised a 2 h/day subset under a
120-request / 50 MiB cap and reported
**`BLOCKED-BY-BUDGET: mechanism exercised, required window not reachable`**:
the declared design needed ≈1,734 MB and ≈2,016 requests (33.1× the byte cap,
16.8× the request cap). Its other gates were all false because the window was
not exercised (`duty_ok`, `snr_ok`, `symmetry_ok`, `precision_ok`,
`cadence_ok`). Jaan then authorised the ~1.7 GB download.

v2 keeps the v1 design verbatim where the task requires it — same 6 stations,
same 3 pairs, same 0.08–0.5 Hz band, same 18–90 s coda, same 120 s max lag,
same 0.95 duty / SNR 3 / symmetry 0.3 / 0.1 % precision criteria — and changes
only what the budget blocked:

| v1 | v2 |
|---|---|
| 6 days, 4 h/day fixed hour, 120 requests | 28 contiguous days, **full 24 h**, 168 day-object requests |
| one FDSN `dataselect` fragment per 2 h | **one official station-day MiniSEED object** from the GeoNet Open Data S3 bucket |
| 50 MiB / 120-request cap | 2.5 GiB / 2,100-request cap, 25 GiB free-disk floor |
| one 2 h CC per pair-day | 24 hourly CCs stacked per pair-day |
| `sigma_dvv` from 2 h vs 6 h stacks, √N extrapolation | measured daily dv/v series, N_eff and moving-block bootstrap |
| 6-day halves / even-odd days | trailing 21-day reference, 7-day current, leave-one-out daily series |

v1's original gate is echoed verbatim under `v1_gate` in `results/gate.json`
(status, duty/SNR/symmetry/precision/cadence booleans and its budget arithmetic).

## 2. Design frozen before the first download

`results/protocol_v2.json` records, before any waveform byte:

- **Window rule** (data availability only, no catalogue): the latest contiguous
  28-day block ending on the newest day `D ≤ today−3` for which all six stations
  have a day object ≥ 5,000,000 B.
- **Epoch rule**: each station-day is assigned the FDSN channel epoch whose
  `[start, end)` contains that day's UTC midnight; the plan records
  loc/cha/fs/start/end per object. Epoch stability across all 28 days is
  checked, not assumed.
- **Caps**: `max_requests 2100`, `max_bytes 2.5 GiB`, `min_free_disk 25 GiB`,
  `throttle 0.75 s`, `retries 0`, `request_unit = one official station-day
  object (no range splitting)`.
- **Gate rule**: PASS only if 168/168 verify, duty ≥ 0.95, 3 pairs, SNR ≥ 3,
  symmetry ≥ 0.3, dependence-adjusted 7-day SE ≤ 1e-3, estimators agree,
  compression passes, epoch stable. Otherwise report the exact blocker.

The plan stage then fixed the object list (`results/plan.json`) and the epoch
table (`results/epochs.json`) before acquisition. The archive-clock choice was
made by 32×6 HEAD probes (existence and `Content-Length` only); the resolved
block 2026-11-03 … 2026-11-30 had **0 incomplete days**.

## 3. Acquisition, receipts and readback

- **168/168 objects**, 4 already cached from the smoke run, **164 fetched this
  run**, 0 failed. Total 1,898,894,336 B this run; 1,944,829,711 B logged across
  all receipts (including the small metadata/listing probes).
- **572 requests** total against the 2,100 cap. Sequential, one at a time,
  0.75 s apart, **zero retries**. No request was truncated or retried.
- Every request has an append-only JSONL receipt in
  `receipts/run.jsonl` (`request_start` + `request_end` with id, URL, status,
  bytes, sha256, content-length, elapsed, error, timestamp), plus one atomic
  object receipt per file in `receipts/objects/` with ETag/Last-Modified,
  requested/completed timestamps and the local path.
- Bodies are written to `.part`, `fsync`ed, verified against `Content-Length`
  and the listed size, then atomically renamed. A failed body is kept as
  `.failed` (never deleted) — none occurred.
- `results/verify.json` re-read **every byte** of all 168 files and re-hashed
  them: `ok: true, n_ok: 168, n_missing: 0, n_mismatch: 0,
  bytes_verified: 1,941,900,800`.
- Free disk after the run: **40 GB** (floor 25 GiB). Raw data stays under the
  checkout at `data/eval/research/hikurangi7_ambient_noise_v2/raw/`.

## 4. Measurement

Per station-day, the full 24 h is split into 24 one-hour blocks. Hours with
< 90 % sample coverage are dropped; the rest are detrended, band-passed
0.08–0.5 Hz at 100 Hz, decimated to 20 Hz, 3×RMS-clipped, spectrally whitened,
and cross-correlated (±120 s). The 24 hourly CCs are stacked into one daily CC.
No day had fewer than 24 usable hours.

| Pair | Stations | km | Duty min | SNR med | Symmetry med | dv/v stretch | MWCS (not evidential) |
|---|---|---|---|---|---|---|---|
| T1 | PUZ–URZ | 102.3 | 1.0000 | 8.35 | +0.067 | **+0.043 %** | −2.77 % |
| T2 | PXZ–BFZ | 89.1 | 1.0000 | 8.11 | +0.064 | **+0.266 %** | +1.56 % |
| C1 | OXZ–CVZ | 143.7 | 0.9999 | 7.96 | +0.047 | **−0.046 %** | +1.64 % |

**Precision under dependence** (daily dv/v series, 7 current days):

| Pair | daily sd | lag-1 | N_eff | SE (naive) | SE (adjusted) | 95 % block-bootstrap CI | days for 0.1 % |
|---|---|---|---|---|---|---|---|
| T1 | 3.78e-3 | −0.58 | 7.0 | 1.43e-3 | **2.03e-3** | −0.405 % … +0.319 % | 14–29 |
| T2 | 9.75e-3 | +0.39 | 3.05 | 3.69e-3 | **6.04e-3** | −1.222 % … +0.363 % | 150–255 |
| C1 | 8.68e-3 | −0.30 | 7.0 | 3.28e-3 | **3.59e-3** | −1.000 % … +0.326 % | 75–90 |

(Negative lag-1 clamps N_eff at N; the "days" range is the estimate from the
7-day SE and from the full 28-day series SE.)

**Other process checks**

- **Trailing disjoint reference** — 21 reference days immediately precede the 7
  current days; no overlap; per-day reference values use leave-one-out stacking
  so no day is compared with itself. `reference_trailing_disjoint: true`.
- **8-hour sub-window stability** — dv/v from 00–08, 08–16, 16–24 UTC:
  T1 +0.144 / −0.207 / +0.097 %, spread **0.351 %**;
  T2 +0.315 / −0.500 / −0.409 %, spread **0.815 %**;
  C1 −0.455 / +0.518 / +1.837 %, spread **2.29 %**. The control pair is the
  least stable, consistent with it being noise.
- **CC compression** — 20 Hz → 10 Hz CC sampling: Δ 4.2e-4 / 1.9e-3 / 3.4e-4,
  i.e. 0.21 / 0.32 / 0.10 × the pair's own SE. The strict 5e-4 gate fails T2;
  the effect is inside measurement noise, not lost data.
- **Control** — C1 dv/v −0.046 %; daily-series correlation with T1 **0.29**,
  with T2 **0.26**. The control does not distinguish the target pairs, so no
  regional tectonic interpretation is licensed.
- **Epoch** — all six stations map to one (loc, cha, fs) tuple across all 28
  days; `stable: true`, no changes.
- **Estimators** — MWCS reported but **non-constraining** (see §5).

## 5. Why MWCS is reported and not believed

Moving-window cross-spectral dv/v estimates the phase slope of `current` against
`reference` in lag windows. At 0.08–0.5 Hz a 0.1 % velocity change at the 54 s
coda midpoint produces a phase change of only
`2π × 0.42 × 1e-3 × 54 ≈ 0.14 rad` across the entire band, and a 32 s window
contains fewer than three cycles at the 0.08 Hz edge. The estimate is
ill-conditioned: it returns −2.8 %, +1.6 %, +1.6 % on the three pairs, including
the distant control, with no coherent sign.

The frozen rule "stretching and MWCS agree within tolerance" therefore passes
only because the tolerance is `max(3 × (stretch_err + mwcs_err), 5e-4)`, which
for T1 is ~2.8 %. A check whose acceptance band is 28× the target cannot
corroborate a 0.1 % result. `results/gate.json → estimator_agreement` marks it
`constraining: false`; this was added **after** the first full run and can only
downgrade a spurious pass, never rescue one. Stretching is the validated
estimator carried over from v1 (synthetic recovery tested at ±2e-4); MWCS
remains a diagnostic only.

## 6. Interpretation and limits

- The 0.1 % target comes from Yates et al. 2022 EPSL (0.015–0.06 % Hikurangi
  SSE dv/v). With 21 + 7 full days at 2–12.5 s, this station geometry does not
  reach it: T1 needs ~2× more days, T2 ~20× (under the measured dependence).
- The gate fails **symmetry** because the Green's function is one-sided at this
  band/distance, not because of a clock or unit error: duty is 1.0000, SNR is
  8, and per-day symmetry varies in sign across days.
- All three pairs, including the South Island control, give dv/v consistent
  with zero and overlapping CIs. Nothing here is evidence for or against a
  Hikurangi precursor; the window contains no known SSE and no outcome was
  consulted.
- This measures **inter-station ambient-noise dv/v**. It is not a first-
  mainshock prediction, not an aftershock-skill relabel, and not comparable to
  the ranked information-gain scoreboard.

## 7. Reproduce / resume

The whole run is idempotent and resumable. From `C:/Users/User/earthquake`:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  scripts\research\run_hikurangi7_ambient_noise_v2.ps1
```

- Refuses a second copy while `data/eval/research/hikurangi7_ambient_noise_v2/.run.lock`
  holds a live PID (exit 2); takes over a stale lock whose PID is gone.
- Stages: `protocol → plan → acquire → verify → measure → report → manifest`.
  Protocol and plan are frozen; acquire skips objects whose receipt and on-disk
  size already verify; measure reuses hash-keyed CC caches. A re-run with the
  data present makes **zero network requests**.
- Individual stages:
  `.venv\Scripts\python.exe scripts\research\hikurangi7_ambient_noise_v2.py <stage>`
  (`status` prints a JSON summary without network).
- Measured cost on this host: **13 min**, **+1.94 GB** raw, peak free-disk draw
  ~2 GB. A cold rerun would make ~200 probe/metadata requests plus 168 day
  objects (≈572 total) at 0.75 s spacing and ~2–4 MB/s.
- `results/acquire_full_status.json` is updated every five objects during
  acquisition; `logs/run_*.log` and `logs/run_*.utf8.log` hold the stage log.

## 8. Files

- `scripts/research/hikurangi7_ambient_noise_v2.py` — pipeline (8 stages)
- `scripts/research/run_hikurangi7_ambient_noise_v2.ps1` — durable launcher (lock,
  resume, UTF-8 log)
- `tests/test_hikurangi7_ambient_noise_v2.py` — 24 hermetic tests (TDD
  red→green; see `logs/tests_red.log`, `logs/tests_green.log`)
- `data/eval/research/hikurangi7_ambient_noise_v2/`
  - `raw/` — 168 official day objects (1.94 GB) + 6 station metadata snapshots
  - `receipts/run.jsonl` + `receipts/objects/*.json` — every request, append-only
  - `results/protocol_v2.json`, `plan.json` (+ `plan.pre_replan.json`),
    `epochs.json`, `smoke.json`, `verify.json`, `measurement.json`, `gate.json`
  - `results/cc_cache/` — 84 daily CC stacks, hash-keyed
  - `logs/` — TDD logs, run log (UTF-16 original + UTF-8 copy)
  - `manifest.json` — sha256 of every artifact (443 files)
