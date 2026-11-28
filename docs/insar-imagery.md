# InSAR Imagery (idea #6) — spec + Stage A/B result

Status: **Stage A done (pipeline fixed, full CEDA archive pulled). Stage B done —
frame-average LOS is null on the complete data.** The atmosphere-suppressed inversion
is the one remaining real test.

## 1. Correction to the record (important)

Earlier in this session idea #6 was mis-assessed as "already ingested and null". That
was **wrong**. Verification: `comet.insar` raw = **0 rows**; `global_daily.parquet` has
**0** `insar` columns; **0** hits for `insar` in any scored output. The live ingest
(`src/eqpred/ingest/insar.py`) only accepts a lightweight LiCSBAS `ts.txt`, but these
frames ship **only GeoTIFFs**, so every frame was silently skipped. InSAR was therefore
**never tested** — the "deformation is null" record (`research.md:103`) is about
GNSS/strain/slow-slip, not InSAR LOS.

## 2. Why it is a genuinely different test

InSAR LOS is dense, pixel-level spatial radar displacement (Sentinel-1, COMET LiCSAR),
not the sparse GNSS point-station time-series that are null. The "as-images" angle
(vision model over full 2D interferograms) has never been attempted here.

## 3. Stage A — fix the data pipeline (done)

The blockers, found and fixed in `scripts/research/insar_stage_a.py`:

- **Source:** CEDA Archive `data.ceda.ac.uk/neodc/comet/data/licsar_products/` — **Open
  Access, no account needed**. (The JASMIN `gws-access` public store 403s ~75% of files
  as nearline/tape-archived, so it is NOT usable for full history.)
- **Files:** `{track}/{frame}/{d1}_{d2}/{d1}_{d2}.geo.unw.tif` (unwrapped phase, radians,
  SNAPHU) and `.geo.cc.tif` (coherence, uint8 0-255). Note: no `interferograms/` subdir
  on CEDA (unlike JASMIN).
- **Read:** `tifffile` (installed) via `io.BytesIO`.
- **Feature:** coherence-masked (`cc ≥ 0.25`) frame-average of unwrapped phase per
  consecutive epoch pair, converted radians → LOS mm (`× λ/4π`, λ=55.46 mm), integrated
  to a cumulative series.

## 4. Stage A result (validated) — full history pulled

`data/eval/research/insar_los_{slug}.csv` (4 frames):

| frame | epochs | span |
|---|---|---|
| hikurangi | 130 | 2016-10 → 2025-01 |
| alpine | 121 | 2014-11 → 2024-03 |
| hawkes | 107 | 2015-01 → 2024-10 |
| bop | 51 | 2024-04 → 2026-08 |

409 epochs total (2.1× the 191 harvestable from JASMIN). bop genuinely starts 2024 (a
recently added LiCSAR frame). A ~6-month gap (Feb–Aug 2023) in one frame is a real
Sentinel-1/LiCSAR processing gap, not a download failure.

## 5. Stage B result (refutation on the complete series)

`scripts/research/insar_stage_b.py` — the battery's four tests (AUROC / detrend /
sign-stability / surrogate / aftershock) on a 2014+ split, forward-filled to the daily
tape. **All four refuted:**

| frame | n | train AUROC | holdout AUROC | refuted by |
|---|---|---|---|---|
| hikurangi | 130 | 0.4892 | 0.6728 | sign_flip, aftershock_only |
| bop | 51 | 0.5378 | 0.4862 | surrogate |
| hawkes | 107 | 0.5359 | 0.6059 | surrogate |
| alpine | 121 | 0.2969 | 0.5312 | surrogate, inverted |

The earlier hikurangi 0.5969 (on 60 sparse epochs) was an artefact of the thin data —
on the full 130-epoch series it falls to **0.4892** (no skill). Two interpretable
signals survive:

- **hikurangi `aftershock_only`**: the LOS tracks v1 (any shock, incl. aftershocks) but
  not v2 (first/mainshocks) — i.e. post-seismic afterslip, not a precursor. Consistent
  with the deformation field responding *after* events.
- **alpine 0.2969 `inverted`**: the cumulative frame-average is a drifting random-walk
  (±140 mm drift over 4 yr), so a spurious anti-correlation is expected, not signal.

## 6. Honest caveats on this null

- **Feature is weak on purpose** (cheapest-correct-proxy-first): frame-average of single
  interferograms is **atmosphere-dominated** (±10–25 mm tropospheric noise per pair), so
  the tectonic signal is buried. The cumulative chain also drifts (random-walk).
- This refutes the **frame-average chain proxy**, not InSAR in general.

## 7. Next (ranked)

1. **Small-baseline (LiCSBAS/NSBAS) inversion** over the full pair network — now possible
   because the full archive is pulled. It suppresses the atmosphere and the random-walk
   drift, so it is the *real* test of whether InSAR LOS carries mainshock skill. CPU-only.
2. **Stage C** (only if 1 shows signal): full 2D interferogram rasters → vision model
   (GPU).
