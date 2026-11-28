# InSAR Imagery (idea #6) — spec + Stage A/B result

Status: **DONE. Both the frame-average chain AND the small-baseline inversion are null
on the complete CEDA archive.** The genuinely-novel remaining test is Stage C (2D
raster → vision model, GPU). Idea #6 is a null at every CPU proxy tested.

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
  on CEDA (unlike JASMIN). Track is **zero-padded** (`08` not `8`).
- **Read:** `tifffile` + **`imagecodecs`** (mandatory — older files use TIFF FLOATINGPOINT
  predictor compression) via `io.BytesIO`.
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

## 5. Reference-offset confound (important data-quality finding)

Comparing a 2016 vs 2024 interferogram from the same frame: the 2016 file carries a
**−33 rad median offset** while 2024 sits at 0. The pre-2020 LiCSAR products were **not
reference-corrected** (unwrapping-reference ambiguity), so each old interferogram has a
random per-file offset that the least-squares inversion cannot separate from real
displacement. Consequence, by frame:

- **hikurangi** — clean throughout (inverted std ~5 mm). The old pairs happened to be
  reference-centred here.
- **alpine** — clean increments, but the inverted series peaks +136 mm (Kaikoura 2016
  post-seismic, see §7).
- **hawkes** — old data confounded (inverted std ~71 mm). Unreliable.
- **bop** — degenerate throughout (inverted std ~256 mm); its frame geometry is a single
  sub-swath strip (burst pattern `060000`), so it is **discarded**, not a signal test.

## 6. Stage B chain (frame-average) — null on complete data

`scripts/research/insar_stage_b.py --source chain` — the battery's four tests (AUROC /
detrend / sign-stability / surrogate / aftershock) on a 2014+ split, forward-filled to the
daily tape. **All four refuted:**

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
  The inversion (§7) resolves this to the Kaikoura post-seismic relaxation.

## 7. Stage B inversion (small-baseline) — null too

`scripts/research/insar_invert.py` — least-squares inversion over the **full redundant
pair network** (637 / 1,492 / 803 / 505 pairs), which suppresses atmosphere and the
random-walk drift of the naive chain. Validated on synthetic data first. `--source
inverted` refutation:

| frame | n | train AUROC | holdout AUROC | refuted by |
|---|---|---|---|---|
| hikurangi | 174 | 0.5181 | 0.4154 | null |
| bop | 144 | 0.5146 | 0.5902 | null |
| hawkes | 219 | 0.4785 | 0.3971 | sign_flip, surrogate, inverted |
| alpine | 210 | 0.3101 | 0.4553 | sign_flip, surrogate, inverted |

- **hikurangi (clean)** 0.5181 = no skill — the cleanest, most physically meaningful
  frame is null.
- **alpine 0.3101 `inverted`** = **Kaikoura 2016 post-seismic**: LOS peaks *after* the
  M7.8 (up to +136 mm), so high displacement marks a mainshock already past, not one to
  come — post-seismic, not precursor.
- **hawkes 0.4785 `inverted`** = the reference-offset confound (§5), not signal.
- **bop 0.5146** = degenerate geometry, discarded (§5).

## 8. Honest caveats on this null

- **Feature is weak on purpose** (cheapest-correct-proxy-first): frame-average of single
  interferograms is **atmosphere-dominated** (±10–25 mm tropospheric noise per pair), so
  the tectonic signal is buried. The cumulative chain also drifts (random-walk).
- The inversion cancels atmosphere and drift but still refutes. This refutes the
  **scalar LOS summary** of InSAR, not InSAR in general.

## 9. Next (ranked)

1. **Stage C** — full 2D interferogram rasters → vision model (GPU). The only remaining
   genuinely-novel InSAR test: the spatial *pattern* (off-fault strain localisation,
   locking zones) is exactly what the scalar frame-average throws away. Requires Colab /
   Antigravity (manual handoff), not this CPU box.
2. Anything denser (DAS fibre strain, see session note on the 2026-11 Haast Alpine Fault
   study) would need a years-long fault-hosted archive before it can even be tested here.
