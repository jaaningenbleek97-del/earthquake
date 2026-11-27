# InSAR Imagery (idea #6) — spec + Stage A result

Status: **Stage A done (data pipeline fixed).** Stages B/C pending.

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

- **Path:** files live under `LiCSAR_products.public/` (not `LiCSAR_products/`), which
  serves Apache index pages.
- **Files:** `interferograms/{d1}_{d2}/{d1}_{d2}.geo.unw.tif` (unwrapped phase) and
  `.geo.cc.tif` (coherence, uint8 0-255).
- **Read:** `tifffile` (installed) via `io.BytesIO`.
- **Feature:** coherence-masked (`cc ≥ 0.25`) frame-average of unwrapped phase per
  consecutive epoch pair, converted radians → LOS mm (`× λ/4π`, λ=55.46 mm), integrated
  to a cumulative series.

## 4. Stage A result (validated)

`data/eval/research/insar_los_hikurangi.csv` — Hikurangi frame `175D_12845_111312`,
7 consecutive epochs 2025-02-21 → 2025-05-16: per-pair increments **−17.2 to +9.7 mm**,
cumulative **+6.6 → −6.6 mm**. Real data, mm-scale, plausible for Hikurangi slow-slip +
atmosphere. This is the first non-empty InSAR series in the project.

## 5. Caveats (honest)

- **Frame-average**, not the full 2D raster (Stage C is the "as-images" part).
- **Atmosphere-dominated**: single 12-day interferograms carry large tropospheric noise
  (a ±17 mm jump is mostly atmosphere). A LiCSBAS-style small-baseline inversion would
  suppress this; the frame-average chain is a coarse first cut.
- **Short**: 7 epochs here; the full record is ~2015+ (Sentinel-1).
- **Units**: assumes `.unw.tif` is radians (×λ/4π). Irrelevant to the AUROC test (rank),
  but flagged for any physical-amplitude comparison.

## 6. Next

- **Stage A-full:** download all epochs for all four frames (hikurangi/alpine/bop/hawkes)
  — a GB-scale transfer, bounded by `--max-epochs`.
- **Stage B:** LOS time-series → `refute_edge` on a **2015+ split** (the standing
  develop era ≤2008 has no InSAR, so this is a new, shorter split — documented, weaker).
- **Stage C:** full 2D interferogram rasters → vision model (GPU).
