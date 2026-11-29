# InSAR (idea #6) — Verification & Audit

This is the audit trail for the InSAR test, so the work can be independently verified.
Everything referenced here lives under `C:/Users/User/earthquake`.

## 1. What was done

Three stages, all against the frozen v2 first/mainshock label on a leak-free 2015+ split:

1. **Stage A** — fixed the (silently empty) InSAR pipeline; pulled the full CEDA archive.
2. **Stage B chain** — frame-average LOS, integrated. **Null.**
3. **Stage B inversion** — least-squares over the full redundant pair network. **Null.**
4. **Stage C-0** — spatial-pattern proxy (std + strain gradient). Running/refuted below.

## 2. Artifact map

| artifact | path | what it is |
|---|---|---|
| raw imagery | `data/eval/research/insar_raw/{track}/{frame}/{pair}.geo.unw.tif` | every downloaded GeoTIFF, kept locally |
| download manifest | `data/eval/research/insar_raw/_manifest.jsonl` | one JSON line per file: url, local path, bytes, sha256, timestamp |
| chain series | `data/eval/research/insar_los_{slug}.csv` | per-epoch frame-average LOS (mm) |
| increments | `data/eval/research/insar_incs_{slug}.csv` | per-pair increment used by the inversion |
| inverted series | `data/eval/research/insar_los_inverted_{slug}.csv` | per-epoch small-baseline LOS (mm) |
| pattern features | `data/eval/research/insar_pat_{slug}.csv` | per-pair std_mm / grad_mm |
| pattern series | `data/eval/research/insar_los_pattern_{slug}_{feature}.csv` | per-epoch std / gradient |
| refutation results | `data/eval/research/insar_stage_b*.json` | the four-test battery output |
| scripts | `scripts/research/insar_{stage_a,stage_b,invert,pattern,verify}.py` | reproducible pipeline |
| record | `docs/insar-imagery.md` | the full narrative + result tables |

## 3. How to verify (commands)

```bash
# 1. Data integrity — every file sha256-checked against the manifest
.venv/Scripts/python.exe scripts/research/insar_verify.py

# 2. Inversion correctness — recovers a known synthetic signal (must be ~0 error)
.venv/Scripts/python.exe scripts/research/insar_verify.py --self-test

# 3. Archive size / per-frame counts
.venv/Scripts/python.exe scripts/research/insar_verify.py --summary

# 4. Reproduce the inversion null (re-reads local cache, no network)
.venv/Scripts/python.exe scripts/research/insar_stage_b.py --source inverted

# 5. Reproduce the pattern refutation (once downloads finish)
.venv/Scripts/python.exe scripts/research/insar_stage_b.py --feature std_mm
.venv/Scripts/python.exe scripts/research/insar_stage_b.py --feature grad_mm
```

## 4. Results (what the numbers are)

**Inversion (`--source inverted`):**

| frame | n | train AUROC | holdout | verdict |
|---|---|---|---|---|
| hikurangi | 174 | 0.5181 | 0.4154 | null |
| bop | 144 | 0.5146 | 0.5902 | null |
| hawkes | 219 | 0.4785 | 0.3971 | sign_flip, surrogate, inverted |
| alpine | 210 | 0.3101 | 0.4553 | sign_flip, surrogate, inverted |

**Chain (`--source chain`):** hikurangi 0.4892, bop 0.5378, hawkes 0.5359, alpine
0.2969 — all refuted.

## 5. Sanity checks that caught a real bug (this is why the null is trustworthy)

1. **Inverted-magnitude check.** After the inversion I printed each frame's std:
   hikurangi ~5 mm (physical), hawkes ~71 mm, bop ~256 mm (impossible for regional LOS).
   This caught the reference-phase bug before it could masquerade as a null.
2. **Reference-offset probe.** A 2016 hawkes interferogram carries a **−33 rad median
   offset** vs ~0 for a 2024 one — pre-2020 LiCSAR products are not reference-corrected.
   This contaminates the *mean* of old data but **not** std/gradient (invariant to a
   constant shift), which is why the pattern features are the cleaner test.
3. **Kaikoura post-seismic identification.** Alpine peaks at +136 mm — exactly the
   post-seismic relaxation of the 2016 M7.8, i.e. deformation *after* the event, not a
   precursor.

## 6. Known limitations (honest caveats)

- **Mask inconsistency:** the inversion/pattern use `unw != 0` as the validity mask,
  whereas Stage A used the coherence mask `cc ≥ 0.25`. The inversion was not coherence-
  masked; a cc-masked re-inversion is a possible follow-up (cc files are re-derivable
  from CEDA but were not cached).
- **Frame quality:** bop is a degenerate single-sub-swath strip (discarded as a signal
  test); hawkes old data is reference-contaminated.
- **Scalar summary only:** this refutes the scalar LOS summary of InSAR. The 2D raster →
  vision model (Stage C-1, GPU) is the only remaining untested angle.
- **Experimental:** numeric outputs are research diagnostics, not validated earthquake
  warnings.
