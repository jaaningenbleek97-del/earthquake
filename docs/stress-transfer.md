# Static Stress Transfer — pre-registered spec (idea #5)

Status: **SPEC + Stage 0 built.** Full Okada/FNO is a later stage.

## 1. The question

Does *static Coulomb stress transfer* — the cumulative ΔCFS on a receiver fault from
past earthquakes — carry first/mainshock skill that the catalog-clustering baseline
misses? This is Claude Opus 5.5's "neural-operator stress transfer."

## 2. Grounding — what exists vs what is new

- **Tidal Coulomb already exists** (`src/eqpred/features/coulomb.py`): `resolved_coulomb`
  projects the *lunisolar tide* onto locked receiver planes (hikurangi/alpine/kermadec).
- **Crust-physics features exist** (`src/eqpred/features/crust_physics.py`): Coulomb
  LURR (tidal), Benioff-strain AMR, natural-time κ1, deep-slab coupling — all tested.
- **Fault model exists** (`src/eqpred/faults.py`): FAULTS (strike/dip/rake/μ) + SEGMENTS
  (along-strike boxes) + GRAPH_EDGES.
- **What is NEW:** the *earthquake-to-fault* static stress (elastic dislocation), which
  none of the above computes. The FNO in Claude's idea is only a *speed* surrogate for
  the dislocation Green's functions — not the core.

## 3. Key physics constraint (why the feature must be a *recent increment*)

Static ΔCFS is a **random walk** — every earthquake adds a permanent stress increment, so
the *cumulative* level is dominated by a secular trend (exactly what the battery's T1
detrend kills). The physical loading signal is therefore the **recent increment** (stress
added/removed in the last ~90 days), not the level.

## 4. Staged plan

- **Stage 0 (this build, CPU):** a deterministic **recent stress-loading proxy** —
  `Σ M₀/r³` over events within 2000 km of each NZ receiver, `available_at`-gated, over a
  90-day window. This is the dominant static-stress decay term (1/r³), and it is pure
  mechanics (distance + magnitude) — it cannot autocorrelate its way to a false positive.
  It is a *proxy*, not full ΔCFS: no angular/sign dependence yet.
- **Stage 1 (CPU, later):** full point-source double-couple Coulomb (Δτ + μΔσₙ) with
  angular/sign dependence, source mechanisms from the catalog where available.
- **Stage 2 (GPU, later):** Okada finite-fault + FNO surrogate for Monte Carlo over slip
  geometry — Claude's original, justified only if Stage 0/1 show signal.

## 5. Success criteria (pre-registered)

1. Stage 0 proxy is deterministic (no fitted params) — a *positive* result cannot be an
   autocorrelation/sign-flip artefact by construction.
2. The proxy is run through the identical `refute_edge` battery (T1–T4), incl. the
   aftershock (T3) gate.
3. Only a SURVIVING band justifies Stage 1 (full Coulomb) and Stage 2 (FNO/GPU).

## 6. Resource

Stage 0: CPU in the checkout `.venv`. Stage 2: Colab A100 for the FNO.

## 7. What this is NOT

Not ETAS, not a rate feature, not tidal LURR (already tried). A deterministic
stress-loading diagnostic. Modifies nothing frozen; output to
`data/eval/research/stress_transfer.json`.

## 8. Results — Stage 0 (recent stress-loading proxy) — 2026-11-28

Command: `.venv/Scripts/python.exe scripts/research/stress_transfer.py`
Output: `data/eval/research/stress_transfer.json`

Recent 1/r³ moment density (90-day window, `available_at`-gated, receiver = region
centroid, events ≤2000 km) through the refutation battery:

| Region | n near | AUROC dev | Refuted by |
|---|---|---|---|
| hikurangi | 22361 | 0.511 | sign_flip, aftershock_only |
| alpine | 11990 | 0.464 | sign_flip, surrogate, inverted |
| kermadec | 45926 | 0.467 | surrogate, inverted |

### Verdict: null, aftershock-dominated.

The deterministic 1/r³ stress-loading proxy is refuted everywhere. The failure modes
are the same aftershock signature as the plain rate (idea #4): **`aftershock_only`**
(hikurangi), **`inverted`** (alpine/kermadec — the aftershock-lull anti-correlation),
plus `sign_flip` (the loading signal flips sign between develop-era halves).

### What it means

The physics is clean (deterministic, no fitting) — but the *signal* is not there.
Recent nearby moment is dominated by aftershocks of the last mainshock, which
anti-correlate with the *next* one. The 1/r³ weighting does not rescue the plain rate
that idea #4 already refuted.

The full Coulomb (Stage 1, with angular/sign dependence) would add the "stress shadow"
sign, but the contamination is aftershock-driven (a fundamental property of seismicity,
not a weighting artefact), so it is unlikely to flip the verdict. **Stage 1/2 are
deprioritised** for the same reason as the deep catalog: the Stage-0 proxy is null, and
the residual (angular/sign) is a weak, aftershock-correlated refinement.

Across ideas #4 and #5, the pattern is now consistent: **recent-seismicity loading, at
the rate level and at the stress-proxy level, is aftershock-dominated and null.**
