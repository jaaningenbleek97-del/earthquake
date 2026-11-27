# InSAR Imagery (idea #6) — spec + Stage A/B result

Status: **Stage A done (pipeline fixed, real data flows). Stage B done (frame-average LOS
null).** A stronger test needs CEDA archive access + small-baseline inversion.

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

## 4. Stage A result (validated) + data-access finding

`data/eval/research/insar_los_{slug}.csv` (4 frames). Real mm-scale LOS displacement,
first non-empty InSAR series in the project.

**Data-access blocker (important):** the public JASMIN store returns **HTTP 403** on
~75% of the interferograms. Diagnosis: files are listed (index pages show them) but
`gws-access.jasmin.ac.uk` serves only ~recent data from disk; older pairs are on
nearline/tape and 403. A throttled retry recovered 1/10 (not rate-limiting). The full
11-year history therefore needs **CEDA archive** access (`data.ceda.ac.uk`, free account
+ LiCSAR licence), not this public store.

What was harvestable: hikurangi 60 epochs (2014–18 + 2025), hawkes 59 (2016–20 +
2024–25), bop 51 (2024–26), alpine 21 (2024–25). Recent 2024–26 is well covered; the
middle (2019–23) is mostly archived.

## 5. Stage B result (refutation on the accessible series)

`scripts/research/insar_stage_b.py` — the battery's four tests (AUROC / detrend /
sign-stability / surrogate / aftershock) on a 2014+ split, forward-filled to the daily
tape. **All four refuted:**

| frame | n | train AUROC | holdout AUROC | refuted by |
|---|---|---|---|---|
| hikurangi | 60 | 0.5969 | 0.5328 | surrogate |
| bop | 51 | 0.5378 | 0.4862 | surrogate |
| hawkes | 59 | 0.4437 | 0.526 | sign_flip, surrogate, inverted |
| alpine | 21 | — (too few events) | 0.5 | null |

The hikurangi 0.5969 **looks** interesting but is an autocorrelation artefact: the
cumulative LOS is a slow random-walk, so phase-surrogates that break the temporal
structure reproduce the same AUROC (hence `surrogate`). No predictive precursor.

## 6. Honest caveats on this null

- **Feature is weak on purpose** (cheapest-correct-proxy-first): frame-average of single
  interferograms is **atmosphere-dominated** (±10–25 mm tropospheric noise per pair), so
  the tectonic signal is buried. A LiCSBAS-style small-baseline inversion (redundant
  network least-squares) would suppress atmosphere — that is the *real* test, and it
  needs the full pair network.
- **Sparse**: 75% of pairs archived, so the series is ~1 epoch / 2 months.
- This refutes the **frame-average chain proxy**, not InSAR in general.

## 7. Next (ranked)

1. **CEDA archive access** (Jaan registers a free account + accepts LiCSAR licence) →
   full 11-year, ~256-epoch series per frame.
2. **Small-baseline inversion** over the full pair network (replaces the consecutive-pair
   chain; suppresses atmosphere) → re-run Stage B.
3. **Stage C** (only if 1–2 show signal): full 2D rasters → vision model (GPU).
