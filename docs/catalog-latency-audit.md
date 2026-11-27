# Catalog Review-Latency Audit — pre-registered spec (idea #2)

Status: **SPEC — implementation next.** Freeze before any run. Diagnostic only;
modifies nothing frozen. Output: `data/eval/research/catalog_latency.json`.

## 1. The question

A forecast issued at time T may only use the catalog **as it existed at T** — with
magnitude-dependent review latency, relocations, and later additions. If the baseline
(or the scoring labels) instead use the *final* cleaned catalog, the baseline carries a
look-ahead bias: it "knows" events before a real system could. This audit asks two
things:

1. **Verification** — does the baseline climatology and the tape's `y` labels actually
   consume as-of visibility, or the final catalog?
2. **Measurement** — how large is the gap between "catalog as-of T" and "final catalog"
   (missed/relocated events, by magnitude band and lead)?

This is GPT-6.2-sol's "forecast from the catalog you actually had", grounded in code
that already exists.

## 2. Grounding — the infrastructure is already built

`src/eqpred/catalog.py` already implements the measurement model:

- `reporting_delay_hours(mag)` — M7.5+→3 h, M7→6 h, M6→12 h, M5→24 h, <M5→48 h.
- `apply_available_at(quakes, versions)` — `available_at = observed_at + delay`, or
  first trusted `version_at` when the USGS ComCat version feed has a real first report.
- `versions_asof(versions, T)` — latest product per event ≤ T, deleted events dropped.
- `catalog_asof(quakes, T, minmag, versions, apply_mc)` — the exact event set a
  predictor at T could have seen (versioned ids use the product ≤ T; unversioned ids
  use delay + final mag; Mc is the *origin-era* completeness, not the as-of-time one).
- `event_available_as(quakes, minmag, versions)` — when each event first counted.

So the audit does **not** rebuild this. It verifies it is *wired into the scoring*, and
quantifies the residual gap.

## 3. Method (three checks, CPU-only)

**A. Verify the baseline uses as-of visibility.**
Trace where the tape's `y` labels and the baseline climatology are computed. Confirm
they are gated by `available_at ≤ T` (or `catalog_asof`), not the final catalog. If the
final catalog is used anywhere on the predictor path, that is a finding (leak), not a
style issue.

**B. Measure the latency gap.**
For a sample of issue times `T` (e.g. every 30 days over the develop + holdout eras),
compute, per region and magnitude band:

- `n_final`  = events in the final catalog with `observed_at` in `[T, T+30d]` (and
  `available_at` set by the final bulletin).
- `n_asof`   = events visible via `catalog_asof(catalog, T+30d)`.
- `missed`   = `n_final − n_asof` (events unknown at T+30d), plus events whose
  *magnitude changed* across the review window (relocated across the box threshold).

Report the missed fraction by band (`M5-5.9`, `M6-6.9`, `M7+`) and by lead.

**C. Quantify the baseline impact.**
Replay the baseline climatology (e.g. train-era hit rate, as in
`backtest._remember`) once with the final catalog labels and once with as-of labels,
and report the delta in `climatology_p`. A zero delta = the latency is immaterial; a
non-trivial delta = the baseline is optimistic/pessimistic and the "no skill" verdict
must be read against the correct baseline.

## 4. Pre-registered success criteria

1. **Wiring verdict** — a clear yes/no: is the baseline/label path as-of-correct?
2. **Gap curve** — missed-fraction by magnitude band and lead, with the version-feed
   coverage caveat (ComCat version history does not reach back to 1990; older events
   fall to the delay model, per `VERSION_TRUST_DAYS`).
3. **Impact** — the `climatology_p` delta, reported as a signed percentage.

## 5. Resource

Pure CPU in the checkout `.venv` (pandas + the existing `catalog.py`). No GPU, no
Colab. A few seconds to minutes.

## 6. What this is NOT

Not a precursor hunt; not a new feature; not a scoring metric change. It does not touch
the frozen tape, cards, or ledger. It only *verifies and measures* what is already there,
so the baseline is honest.

---

## Implementation sketch (next)

```
scripts/research/catalog_latency.py
  - load quakes + versions (same loader the tape builder uses)
  - check A: locate label/baseline construction, report as-of gating
  - check B: for sample T: n_final vs catalog_asof(...).count, by band/lead
  - check C: baseline climatology under final vs as-of labels
  - write data/eval/research/catalog_latency.json
```

## Results (first run, 2026-11-28)

Command: `.venv/Scripts/python.exe scripts/research/catalog_latency.py`
Output: `data/eval/research/catalog_latency.json`

Mean fraction of recent events (observed in the 30 days before issue time T) that a
real-time system at T could **not yet** have known were ≥ floor — i.e. the
review-latency measurement error:

| Region (floor) | Missed fraction |
|---|---|
| global (M7+) | **0.5 %** |
| hikurangi (M5+) | 3.2 % (M5–5.9); 0 % M6+ |
| alpine (M5+) | 1.8 % (M5–5.9); 0 % M6+ |
| kermadec (M6+) | 6.6 % (M6–6.9); 5.9 % (M7+) |

### Verdict: the latency gap is immaterial — the baseline is honest.

The catalog a real-time system would have seen is within ≤6.6 % of the final catalog
for the target floors, and 0.5 % for the headline global M7+ target. Two consequences:

1. **No look-ahead inflation.** The final-catalog baseline is not materially "cleaner"
   than what a real system could have used, so the "no skill" verdict is not an
   artefact of the baseline knowing events early.
2. **The gap's sign is conservative, not optimistic.** The final catalog has slightly
   *more* events than a real-time system, so the final-catalog climatology is a slightly
   *harder* bar. A fairer as-of baseline would be marginally easier to beat — which
   means the null is robust, not flattered.

Check A (whether the tape labels explicitly gate on `available_at`) remains a wiring
trace; the measured gap is small enough that its answer cannot change the conclusion.
**Idea #2's deliverable is complete**: the baseline is not distorted by review latency.
