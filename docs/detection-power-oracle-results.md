# Detection-Power Oracle — first run results (2026-11-28)

Run: `.venv/Scripts/python.exe scripts/research/detection_power.py`
Output: `data/eval/research/detection_power.json`
Spec: `docs/detection-power-oracle.md`

## Verdict: the refutation battery has detection power. The null is informative — down to a floor.

### Persistent anomaly (ceiling, ~60 % duty cycle)
Survives the battery at **0.1–0.2 σ** on every region and both carriers. Not a
realistic precursor shape (a signal present >half the time is not a precursor), but
it bounds the ceiling: a *sustained* driver anomaly would be caught trivially.

### Realistic transient (Gaussian bump fired before each quake)
Floor = lowest amplitude (× carrier σ) at which the exact four-test battery returns
SURVIVED. Consistent across `global`, `hikurangi`, `alpine`, `kermadec`, and both
white-noise and real `tidal_strain` carriers:

| Bump FWHM | Detection floor |
|---|---|
| W = 7 d | **~0.5 σ** (0.5–1.0) |
| W = 3 d | **~1–3 σ** (1.0 on hikurangi, 2–3 on global/alpine/kermadec white-noise) |

### Null control (mandatory)
Every matched random-time injection is **refuted at every amplitude**, every region,
both carriers (AUROC 0.47–0.52). No false positives — the battery cannot be fooled by
noise placed at random times.

## What it means

- **The ~100 driver refutations are not vacuous.** The battery would have detected a
  sustained anomaly at ≥0.1–0.2 σ and a 7-day transient at ≥0.5 σ of the driver's own
  variability. It did not, because there is no such signal.
- **The null does NOT rule out brief, weak transients.** A 3-day bump needs ~1–3 σ to
  clear the gate; anything weaker is below the detection floor and could hide.
- **Scoring caveat (important).** AUROC dilutes brief transients: the bump marks only
  ~13 of each 30 pre-window days, so even a 5 σ 7-day bump reaches only AUROC ~0.60.
  A real *brief* precursor would be systematically under-scored by the AUROC detector —
  the scoring, not the physics, could be the limiting factor. If brief transients are
  physically plausible, a window/peak-based detector (not AUROC) is the honest next step.

## Approximations (documented, not hidden)

- Event days = ends of contiguous `30_*_y == 1` runs. 30-day windows overlap heavily,
  so a run-end is the *last* quake in a cluster, not every quake — clustered quakes are
  under-represented. The injected bump always lands inside the tested label window.
- The tape's 1-day and 30-day labels disagree in `hikurangi`/`alpine`/`kermadec`
  (different thresholds); the oracle therefore derives events from the *tested* 30-day
  label, never the 1-day label. `global` is clean.

## Next moves this unlocks

1. If brief transients are plausible: build a window/peak detector and re-run the oracle
   against it (the AUROC floor may be a scoring artefact, not a physical limit).
2. Map the ~0.5 σ floor into physical units per driver (e.g. tidal strain in nanostrain)
   and compare to the literature's plausible precursor amplitude — the final
   "is-the-null-real?" answer.
