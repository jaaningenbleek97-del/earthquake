# Carbon data inventory v1 — LiCSAR pairs and station-pair dv/v

**Experiment:** `carbon.inventory.v1` (research-only feasibility; **no scoring**).
Answers the two higher-cost ideas in
[`docs/carbon-high-followup.md`](carbon-high-followup.md) §Science:
coherence-masked fault-zone InSAR, and inter-station ambient-noise dv/v.

**Verdict: both are `blocked` on a missing prerequisite, not on a null result.**
No raster pixels were decoded, nothing was downloaded, and no live path was
written.

## 1. Bounds actually exercised

| action | count |
|---|---|
| directory entries / filenames read | 3,405 files + 4 frame dirs |
| download manifest lines parsed | 3,401 |
| GeoTIFF **tags** read (no pixel decode) | 4 (one per frame) |
| HTTP **HEAD** requests to CEDA (no body) | 25 total (availability spot checks + 12-file size sample) |
| raster pixels decoded | 0 |
| files written outside `data/eval/research/carbon_inventory_v1/` | 0 |

## 2. LiCSAR: exact `.geo.cc` + `.geo.unw` matching

Local cache: `data/eval/research/insar_raw/` — 103.26 GiB, four frames.

| frame | region | pairs | **matched unw+cc** | unw only | epochs | span | median revisit | longest epoch gap | 12-day cycles covered |
|---|---|---|---|---|---|---|---|---|---|
| `175/175D_12845_111312` | hikurangi | 637 | **0** | 637 | 177 | 2016-09-12 → 2025-01-16 | 12 d | 612 d | 177/254 ≈ 0.70 |
| `52/052A_13183_181613` | alpine | 1,459 | **0** | 1,459 | 210 | 2014-10-09 → 2024-03-02 | 12 d | 366 d | 210/286 ≈ 0.73 |
| `81/081A_12881_141414` | hawkes | 803 | **0** | 803 | 219 | 2014-11-04 → 2024-10-30 | 12 d | 156 d | 219/304 ≈ 0.72 |
| `08/008A_12731_060000` | bop | 505 | **0** | 505 | 144 | 2014-10-06 → 2024-03-11 | 12 d | 1,110 d | 144/287 ≈ 0.50 |
| **total** | | **3,404** | **0** | **3,404** | | | | | |

The blocker is exact: **3,404 `.geo.unw.tif` files and zero `.geo.cc.tif` files.**
The download manifest has 3,401 records, all `unw`, all with SHA-256
(`c21f55de330ed97880f9dcf5d470c809bd08e3f869c4009d6e6d57fd1a1999f4`). The
existing pipeline never fetched coherence, so every coherence-masked product in
the earlier InSAR work was computed from pixels that are not on disk.

**Coherence exists upstream.** A bounded sample of 12 HEAD requests to
`data.ceda.ac.uk/neodc/comet/data/licsar_products/...` returned, within 30 s,
HTTP 200 + `image/tiff` for both `.geo.cc` and `.geo.unw` on the sampled valid
pairs (6/12 HEADs completed; the rest timed out on HEAD, and no 404 was seen for a
pair that exists locally). Median `.geo.cc` size 4.48 MB (mean 4.83 MB,
n=7 measured) → **order 15 GiB** to pair all 3,404 cached unw files. Sample saved
in `data/eval/research/carbon_inventory_v1/cc_head_sample.json`.

### Geometry

Footprint read from `ModelPixelScaleTag` / `ModelTiepointTag` only (WGS-84,
0.001° ≈ 100 m pixels):

| frame | grid | lon | lat | Hikurangi bbox cover | Kermadec bbox cover |
|---|---|---|---|---|---|
| 175 (hikurangi) | 2918×3346 | 175.654 → 179.000 | −39.950 → −37.032 | **0.341** | **0.000** |
| 081 (hawkes) | 3098×3769 | 173.866 → 177.635 | −40.330 → −37.232 | 0.328 | 0.000 |
| 052 (alpine) | 8378×8874 | 170.833 → 175.270 | −44.245 → −40.056 | 0.055 | 0.000 |
| 08 (bop) | 1228×1325 | 175.596 → 176.921 | −37.915 → −36.687 | 0.042 | 0.000 |

"Bbox cover" is an area proxy, not a fault-trace intersection. **No cached frame
overlaps the Kermadec box at all**, and no single frame covers the full Hikurangi
box (the best, `175`, covers 34 % of its area and stops at −39.95 against a
−42.4 southern edge). A Kermadec score — or a full-box Hikurangi score — needs a
frame that is not in this checkout. The project frame table
(`scripts/research/insar_stage_a.py: FRAMES`) also has no Kermadec entry.

### What remains before InSAR can be scored

1. Download the matching `.geo.cc` for the pairs to be used (≈15 GiB, not done).
2. Discover/confirm a frame covering Kermadec (not present locally; would need the
   LiCSAR frame database, not attempted).
3. Only then decode rasters and compute a coherence-masked, detrended product.

**No result is reported for InSAR** — the coherence prerequisite is absent.

## 3. Station pairs for ambient-noise dv/v

Local assets:

| asset | content | duty cycle |
|---|---|---|
| `data/cache/dvv/` | 1,842 one-hour nightly `.npy` traces, 4 single stations | **1 h/day = 4.2 %** |
| `data/raw/geonet.dvv/` | 697 daily rows, 2025-01-01 → 2026-11-29, columns `dvv_hikurangi`, `dvv_alpine`, `dvv_nz` | derived scalar |
| `data/eval/research/raw_waveform_history_v1/` | 9,073 accepted 5-minute HHZ windows, BFZ & PUZ, 2014–2024 | **5 min/day = 0.35 %** |

Station coverage in the dv/v cache:

| station | days | span | day coverage | duty |
|---|---|---|---|---|
| BFZ | 697 | 2025-01-01 → 2026-11-29 | 99.9 % | 4.16 % |
| PUZ | 503 | 2025-01-01 → 2026-11-29 | 72.1 % | 3.00 % |
| WVZ | 333 | 2026-01-01 → 2026-11-29 | 100 % | 4.17 % |
| JCZ | 309 | 2026-01-01 → 2026-11-29 | 92.8 % | 3.87 % |

All six station pairs, with simultaneous-day overlap (1 h per common day):

| pair | common days | span | pair duty |
|---|---|---|---|
| BFZ–PUZ | 503 | 2025-01-01 → 2026-11-29 | 3.00 % |
| BFZ–WVZ | 333 | 2026-01-01 → 2026-11-29 | 4.17 % |
| PUZ–WVZ | 333 | 2026-01-01 → 2026-11-29 | 4.17 % |
| BFZ–JCZ | 309 | 2026-01-01 → 2026-11-29 | 3.87 % |
| PUZ–JCZ | 309 | 2026-01-01 → 2026-11-29 | 3.87 % |
| JCZ–WVZ | 309 | 2026-01-01 → 2026-11-29 | 3.87 % |

**Prerequisite not met.** Inter-station ambient-noise dv/v needs long,
simultaneous, *continuous* records at both stations so cross-correlations can be
stacked (typically days-to-months of continuous data per estimate). Locally:

* every cached trace is a single fixed 1-hour (or 5-minute) nightly window — there
  is **no continuous day-long waveform archive** (`docs/raw-waveform-history-v1.md`
  explicitly excludes bulk continuous records);
* the best pair, BFZ–PUZ, has 503 overlapping days at **3.0 % duty**;
* `geonet.dvv` is **single-station autocorrelation** dv/v, median-aggregated per
  box (`src/eqpred/ingest/dvv.py`); it is not an inter-station measurement;
* **no Kermadec station** is cached, and only two stations per region exist
  (BFZ/PUZ Hikurangi, WVZ/JCZ Alpine), so no Kermadec pair is possible at all;
* the 2014–2024 archive is 2 stations × 5 min/day = 0.35 % duty, which cannot
  support a continuous coherence series.

**No result is reported for dv/v.** A feasibility number (station duty, pair
overlap, absence of continuous records) is the deliverable, not a dv/v series.

### What would unblock it

Continuous (or many-hours-per-day) HHZ/Z recordings for at least two stations per
region, over the evaluation window, with instrument epochs. GeoNet FDSN can serve
this, but it is a bulk download of order 10²–10³ station-days per pair and needs
its own bounded protocol (band, window length, reference stacking, coda masks)
before any score. That is deliberately outside this inventory.

## 4. Files

| item | path |
|---|---|
| script | `scripts/research/carbon_inventory.py` |
| tests (8) | `tests/test_carbon_inventory.py` |
| machine-readable inventory | `data/eval/research/carbon_inventory_v1/inventory.json` |
| per-pair table (3,404 rows) | `data/eval/research/carbon_inventory_v1/insar_pairs.csv` |
| station-pair table | `data/eval/research/carbon_inventory_v1/station_overlap.csv` |
| coherence HEAD sample | `data/eval/research/carbon_inventory_v1/cc_head_sample.json` |
| summary table | `data/eval/research/carbon_inventory_v1/summary.md` |

```bash
.venv/Scripts/python.exe -m pytest tests/test_carbon_inventory.py -q
.venv/Scripts/python.exe scripts/research/carbon_inventory.py
```

## 5. Limitations

* Sizes come from HTTP `HEAD`, not downloaded bodies; a full availability audit
  would need one request per pair and is not attempted.
* Footprints are bbox area proxies from GeoTIFF tags; they say nothing about
  usable pixels, layover, or coherence quality.
* Epoch counts reconstruct acquisitions from pair filenames; an epoch that
  participates in no downloaded pair is invisible.
* The 1,110-day gap in the `bop` frame and the 612-day gap in `175` are real
  Sampling gaps in the cached pairs, not necessarily processing gaps.
