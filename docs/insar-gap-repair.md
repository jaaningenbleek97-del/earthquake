# InSAR gap repair — protocol and record

Follow-up to idea #6 Stage C-0. Research only; no frozen InSAR cache, model, card,
ledger or schedule is modified. Alpine/other background work unchanged.

## What "gaps" are

`insar_pat_{slug}.csv` caches per-pair spatial features (std_mm, grad_mm). A row with
NaN means that pair never produced a usable feature. Counts when the repair started:

- hikurangi 637 pairs, 3 missing
- alpine 1492 pairs, 449 missing
- hawkes 803 pairs, 3 missing
- bop 505 pairs, 0 missing

## Evidence gathered before changing anything

- Previously failed Alpine pairs are NOT absent from CEDA. Range probes return HTTP 206
  with full size (e.g. 20240219_20240302 = 297,436,122 bytes), so the old failures were
  local/network, not missing archive products.
- Newer Alpine GeoTIFFs are large (~50–300 MB, 8378×8874 float32, uncompressed strips).
  The old `spatial_features` built several full-image float64 copies plus a concatenated
  gradient array — a plausible MemoryError source on ~300 MB inputs.
- Lossless gzip of a real Alpine GeoTIFF gave a 1.05× size ratio (i.e. no saving), so the
  repair does NOT re-encode raw files. Raw TIFFs remain exactly as downloaded.
- `data.ceda.ac.uk` redirects to `dap.ceda.ac.uk`; Range requests are honoured there.

## Approach

1. `scripts/research/insar_gap_fill.py` fetches only pairs whose cached features are NaN,
   sequentially (one worker) to bound memory.
2. Each download goes through the existing audited `fetch_tif_cached` (atomic `.tmp`
   promotion, `_manifest.jsonl` with url/local/bytes/sha256/time).
3. New features are appended to `insar_pat_{slug}_gappatch.csv`. The original
   `insar_pat_{slug}.csv` is never rewritten.
4. A merged per-epoch series is written to
   `insar_los_pattern_{slug}_{feature}_gappatched.csv`; the original series stays intact.
5. Failures are appended to `gap_repair_failures.jsonl` with type and message instead of
   being silently dropped.
6. A hard free-space floor (default 25 GiB) is checked before every pair and aborts the
   run rather than filling the laptop disk. `--limit` allows bounded batches.

## Reproduction

```
.venv/Scripts/python.exe scripts/research/insar_gap_fill.py --slug hawkes
.venv/Scripts/python.exe scripts/research/insar_gap_fill.py --slug alpine --limit 50
.venv/Scripts/python.exe -m pytest tests/test_insar_gap_fill.py tests/test_insar_gap_repair.py -q
```

## Limits

- Filling a pair only adds that interferogram to the per-epoch average; it does not by
  itself establish spatial-pattern skill. Re-run `insar_stage_b.py --feature ...`
  against the `_gappatched` series for that.
- A repaired network still uses frame-average spatial statistics, not a full 2-D
  displacement model, and remains vulnerable to atmosphere and unwrapping errors.
- Pairs with no usable unwrapped phase cannot be repaired from that raster; they stay recorded.

## Cache-only follow-up

Run `.venv/Scripts/python.exe scripts/research/insar_gap_fill.py --slug alpine --cache-only`
(or `--slug hikurangi`) when the archive cannot be reached. The local Alpine TIFF
`20221226_20230224` matched its existing download-manifest hash and yielded finite
features. Alpine now has 415/449 recovered; 33 remaining pairs lack a cached TIFF
and one cached TIFF has insufficient usable phase. Both outstanding Hikurangi TIFFs
are present but all pixels are non-finite. The CEDA, DAP and JASMIN range probes
failed before returning HTTP status; that does not establish upstream file absence.

Epoch means now use surviving finite pair values without imputing missing pairs;
only an epoch with no valid pair remains NaN. Among the patched files, each Alpine
feature went from 182 to 207 valid epochs out of 208, and each Hikurangi feature
from 172 to 173 out of 173. Prior epoch outputs, test/run logs and the range probe
receipts are kept in `data/eval/research/gap_repair_v1/`. Frozen inputs were not
changed.
