# Detection-Power Oracle — pre-registered spec (idea: injection-recovery)

> **Correction (2026-12-02):** the v1 alignment (run-ends of 30-day labels, L=7/W=7
> support straddling the event) is superseded by
> `docs/detection-power-oracle-v2.md`, which injects at actual v2 mainshock
> timestamps. The spec and results below are preserved as the pre-correction record.

Status: **SPEC — not yet implemented.** Freeze before any run. The 2009+ holdout is
report-only and is NOT used to choose anything here.

---

## 1. The question

Every driver we have tested came back null, and the refutation battery attributed
those nulls to autocorrelation, sign-flips and aftershock contamination. But that
verdict is only meaningful if the battery **could have detected a real precursor**.
If the battery has no power — i.e. it refutes *everything*, including a planted
signal — then "refuted" is not evidence against a precursor, it is evidence the
harness is blind.

This oracle measures that power directly: inject a **known, synthetic precursor**
into the archive at known amplitude/lead/duration, run the exact refutation battery,
and find the **minimum amplitude at which the battery recovers it**. That is the
harness's detection floor. It is a meta-diagnostic, not a precursor hunt.

**The decisive reading** (both directions are useful):

- If the floor is *below* the physically-plausible precursor amplitude → the null is
  real: a genuine precursor of plausible strength would have been caught, and none
  was.
- If the floor is *above* plausible amplitude → the null is uninformative: the
  archive/scoring could never have seen such a precursor, and we should either get
  better measurements or stop claiming the drivers are exonerated.

---

## 2. The injection model

A synthetic precursor `s(t; A, L, W)` = sum of Gaussian bumps, one per mainshock:

- For every day `t_m` with `y_v2 == 1` (a first/mainshock), add a Gaussian bump of
  **amplitude `A`**, **full-width `W` days** (FWHM), **centred at `t_m - L`** days.
- Overlapping bumps (adjacent quakes) sum; that is realistic and acceptable.
- `A` is expressed in units of the **carrier's own standard deviation σ**, so the
  floor is directly comparable across carriers and later mappable to physical units.

Primary shape: **Gaussian** (fixed). Alternatives (Hann window, boxcar) are a
follow-up sensitivity check, not part of this run.

## 3. The carrier

Two carriers, deliberately contrasting:

- **Phase A — synthetic ceiling:** white Gaussian noise, σ-normalised. Measures the
  battery's *pure* sensitivity to a known signal, with no real-data structure to
  confuse it.
- **Phase B — realistic:** a real, already-null driver re-normalised to σ=1 (primary
  carrier `tidal_strain`; secondary `kp`, `imf_bz_nt`). Measures sensitivity in the
  presence of real autocorrelation and structure. Any recovery here is attributable
  to the injection, since the carriers are independently null.

## 4. The detector (verbatim, no changes)

`refute_edge(x, days, y_v2, y_v1)` from `scripts/research/causal_refute.py` — the
standing four-test battery:

- **T1 detrend** — solar-cycle + secular trend removal.
- **T2 sign-stability** — develop-era halves must agree in sign.
- **T3 aftershock** — v1→v2 tightening must not erase the effect.
- **T4 surrogate** — must beat phase-randomised surrogates (p ≤ 0.05).

A verdict of `SURVIVED` = "the detector recovered the injected signal." A verdict of
`refuted` = "the detector missed it."

## 5. The target

v2 (first/mainshock, declustered) labels, horizon **30 days**, all four regions:

- `global` M7+, `hikurangi` M5+, `alpine` M5+, `kermadec` M6+.

Labels loaded via `load_tape(None, name=TAPE_FOR_LABEL[v])` exactly as
`causal_refute.main()` does. Develop era `<= 2008`, later era `>= 2009` reported
separately (one-shot, never used for selection).

## 6. The null control (mandatory)

For every sweep cell, run a **matched random-time injection**: the same number of
bumps, same A/W, but centred on uniformly random days instead of `t_m - L`. This
must come back `refuted` at **all** amplitudes. If a random-time injection survives,
the battery false-positives and the oracle result is void — stop and fix the battery
first. This is the honesty valve.

## 7. Sweep grid + budget (CPU-only, no GPU)

| Axis | Values |
|---|---|
| Amplitude A (×σ) | 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0 |
| Lead L (days) | 3, 7, 14, 30 |
| Duration W (days) | 3, 7 |

- Cells: `7 × 4 × 2 = 56` per region × 4 regions = 224 refute_edge runs.
- × 2 carriers (Phase A/B) × 2 (aligned + random null) = ~900 runs.
- Each run = one AUROC + 200 phase-surrogate FFTs on ~8k points → seconds each.
- **Total: a few minutes on CPU** in the checkout `.venv`. No GPU, no Colab.

## 8. Metric + detection floor

For each (L, W) and each carrier, sweep A from low to high and record the **lowest A
where `verdict == SURVIVED`**. That is the detection floor `A*(L, W)`. Expected
behaviour to validate: `A*` **increases** with L (a bump further from the quake is
harder to find) and is **lower in Phase A than Phase B** (real structure costs
power). Both must hold for the result to be trusted.

## 9. Pre-registered success / failure criteria

1. **POWER:** at sufficiently high A, the aligned injection SURVIVES on the develop
   era (AUROC > 0.52, sign-stable, passes surrogate). If NO cell survives even at
   5σ → the battery is blind; publish that and fix the battery before any further
   refutation is believed.
2. **NO FALSE POSITIVES:** the random-time null is `refuted` at every A.
3. **MONOTONIC:** `A*` rises with L and Phase B ≥ Phase A.
4. **CONFIRMATION:** a surviving cell's AUROC on the 2009+ holdout is reported but
   does not influence the floor.

## 10. Interpretation (separate, after the curve exists)

Map `A*(L=14, W=7)` from Phase B into physical units for the primary carrier
(e.g. tidal strain σ in nanostrain), then compare against the literature's plausible
precursor amplitude. That comparison — not the curve itself — is the "is the null
real?" answer.

## 11. What this is NOT

Not a forecast. Not a precursor feature (it builds no real GNSS/strain feature — it
injects synthetic signals for diagnostic purposes only). Not a new scoring metric.
It changes nothing frozen; output goes to `data/eval/research/detection_power.json`.

---

## Implementation sketch (next step, after you approve this spec)

```
scripts/research/detection_power.py
  - load v2 (and v1) tape, build y_v2/y_v1 per region (copy causal_refute.main)
  - build_injection(days, y, A, L, W, aligned: bool, rng) -> s(t)
  - carrier A: rng.standard_normal(len(days))  [seeded]
  - carrier B: standardized real driver column
  - for each cell: x = carrier + injection; refute_edge(...); record verdict+AUROC
  - write data/eval/research/detection_power.json + a small curve summary
  - CPU smoke test on a reduced grid, then the full grid
```
