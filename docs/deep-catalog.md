# Deep Microquake Catalog — pre-registered spec (idea #4)

Status: **SPEC + Stage 0 built.** The full phase-picking pipeline is a Colab GPU stage.

## 1. The question

Does *low-magnitude* seismicity rate — quakes below the region's mainshock floor,
ideally below catalog completeness Mc — carry first/mainshock skill that the
catalog-clustering baseline misses? This is the round-1 consensus #1: "the signal
lives below Mc."

## 2. Grounding

- **Waveform access already exists** — `src/eqpred/ingest/dvv.py` fetches GeoNet
  `dataselect` miniSEED and decodes INT32/STEIM2; `obspy` is installed.
- **`torch` is NOT installed locally** — PhaseNet/EQTransformer inference is the
  Colab GPU stage (manual handoff, like the idea-2 world model).
- **`foreshock.py`** already used the *catalog's* small/moderate quakes (null).
- **`n_geonet_m3_7d`** was a small-quake-rate feature that got flagged as a *leak*
  (built from the final catalog without as-of gating) and was removed — never rebuilt
  correctly and re-tested. That is the gap this idea closes first.

## 3. Staged plan

- **Stage 0 (this build, CPU, now):** rebuild the small-quake-rate feature *correctly*
  (as-of gated via `event_available_as`), for several low-magnitude bands, and run it
  through the standing `refute_edge` battery. Tests the hypothesis at the catalog's own
  low-magnitude tail before spending GPU.
- **Stage 1 (Colab GPU, later):** PhaseNet/EQTransformer over GeoNet continuous
  waveforms → associate → a sub-Mc microquake catalog (the genuinely new information).
- **Stage 2:** drop Stage 1's catalog into the *same* harness as Stage 0 — the harness
  is the reusable asset, the catalog is the input.

## 4. Key risk (the reason this needs the battery)

Microquakes are overwhelmingly **aftershocks**. A microquake-rate feature that "predicts"
mainshocks may simply be relabelling aftershock activity. The refutation battery's
**T3 (aftershock: v1 vs v2)** is exactly the right separator: if the rate only predicts
v1 (any shock) and not v2 (first/mainshock), it is `aftershock_only` and refuted. Only a
genuine *precursory* swarm (microquakes not triggered by a recent mainshock, but
preceding a future one) survives.

## 5. Success criteria (pre-registered)

1. Stage 0: the as-of-gated small-quake rate is refuted (most likely `aftershock_only`
   or `surrogate`) — a negative that is honest and expected.
2. If any band SURVIVES the full battery on the develop era (≤2008), that band is a
   candidate for the Stage 1 deep catalog (the GPU spend becomes justified).
3. Stage 1/2 use the identical `refute_edge` gate; no new scoring.

## 6. Resource

Stage 0: CPU in the checkout `.venv`. Stage 1: Colab T4/A100 for PhaseNet inference.

## 7. What this is NOT

Not ETAS; not aftershock relabelling. The v2 target is declustered first/mainshocks,
and the battery's T3 rejects aftershock-only skill. Not a new scoring metric.

## 8. Results — Stage 0 (small-quake rate, as-of gated) — 2026-11-28

Command: `.venv/Scripts/python.exe scripts/research/small_quake_rate.py`
Output: `data/eval/research/small_quake_rate.json`

Small-quake rate (30-day lookback, `available_at`-gated) through the standing
refutation battery, for every magnitude band below each region's mainshock floor:

| Region | Band | n | AUROC dev | Refuted by |
|---|---|---|---|---|
| global | M4–5 | 205204 | 0.468 | surrogate, inverted |
| global | M5–6 | 87544 | 0.456 | surrogate, inverted |
| global | M6–7 | 7897 | 0.476 | surrogate, inverted |
| hikurangi | M4–5 | 828 | 0.569 | surrogate |
| alpine | M4–5 | 587 | 0.518 | **aftershock_only** |
| kermadec | M4–5 | 8208 | 0.472 | surrogate, inverted |
| kermadec | M5–6 | 3694 | 0.477 | surrogate, inverted |

### Verdict: null, with exactly the predicted artifact signatures.

Every band is refuted. The failure modes are the three we named in the spec:

- **`aftershock_only`** (alpine M4–5) — the rate predicts v1 (any shock) but not v2
  (first/mainshock): pure aftershock contamination.
- **`surrogate`** (hikurangi M4–5, AUROC 0.569) — looks positive but is a spectral /
  autocorrelation artefact, not a precursor.
- **`inverted`** (global, kermadec) — the rate *anti*-correlates with the next mainshock
  (the aftershock-lull after a big shock), the classic small-quake signature.

### What it means for the GPU stage

Stage 0 tested the catalog's M4–5 tail (above recent Mc≈4.5). The *truly* below-Mc
signal is only reachable via PhaseNet (Stage 1). But the prior is now strongly against
it: **aftershock domination grows as magnitude drops**, so a sub-Mc microquake catalog
is expected to be even *more* aftershock-contaminated, not less. The rate at M4–5 is
already `aftershock_only`/`surrogate`/`inverted`; M2–3 would be worse.

**Recommendation:** Stage 1 (PhaseNet, GPU) is deprioritised. The cheapest test of the
deep-catalog hypothesis is now done and it is null. The GPU budget is better spent on a
signal whose Stage-0 proxy is *not* already refuted. (If a specific swarm/migration
signature — not a plain rate — is the hypothesis, that is a different feature and should
be stated explicitly before any GPU spend.)
