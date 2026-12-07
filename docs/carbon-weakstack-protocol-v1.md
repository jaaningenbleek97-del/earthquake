# Carbon weak-driver stack — frozen protocol v1

**Experiment:** `carbon.weakstack.v1` — research-only, no live cards, no ledger writes.
**Status:** protocol frozen before any 2019+ outcome was read for this experiment.
The runner embeds a copy of this protocol as `PROTOCOL` and records
`protocol_sha256` in `data/eval/research/carbon_weakstack_v1/results.json`.

Source lead: `docs/carbon-high-followup.md` §Science, and the Carbon High review
(`data/eval/research/carbon_high_followup/priorities_2_3.png`, Priority 2 item 3):

> Evaluate stacked weak physical modulators (`amr_curvature` + `eop_pm*` +
> `solar_phase`) via out-of-fold log-odds stacking … test a heavily L2-shrunk
> residual log-odds stack (`C <= 0.05`) on top of `logit(rolling_climate_v2)`
> across Hikurangi and Kermadec using purged walk-forward blocks.

Registry check before intake (`src/eqpred/eval/strategy_rank.json`, n=102):
`idea_amr_curvature` rank 7, mean later IG **+0.0003**; `idea_polar_wobble`
rank 24, **−0.0003**; `solar_phase` rank 77, **−0.0074**. All three are
already-known weak-to-null single drivers. This experiment asks whether their
*combination* beats the v2 rolling climate; it is not a new driver search.

## 1. Fixed targets and labels

| item | value |
|---|---|
| regions | `hikurangi`, `kermadec` only |
| magnitude floor | Hikurangi **5.0**, Kermadec **6.0** (issued targets) |
| label | `LABEL_V2` causal declustered first/mainshock (`fresh_hits`, space 200 km, time 10 d) |
| horizons | **30 d (primary)**, 7 d, 3 d (secondary) |
| catalogue | local `usgs.comcat` latest parquet; a morning is *closed* only if `day + horizon <= catalog_end` |

A hit is "at least one fresh v2 event ≥ floor in the box within `(t, t+h]`".

## 2. Fixed baseline

`rolling_climate_series(y, days, years=5.0, horizon=h, min_periods=40)` — the
same point-in-time 5-year rolling v2 hit rate, shifted back by `h`, that
`mainshock_v2` uses. **Plain climate** = that series, clipped to [1e-5, 1−1e-5].

## 3. Fixed drivers (exactly three scalar series, no alternatives)

| id | definition | historical artefact | hypothesis sign |
|---|---|---|---|
| `amr` | `crust_amr_convex_1095d_{region}`: (last-quarter Benioff increment − first-quarter) / total, over four equal segments of a 1095-day window; NaN unless the lookback has ≥ 20 events ≥ region floor | `signals_amr_for_box` in `src/eqpred/features/crust_physics.py` — the v2 per-box feature. Same convexity formula as `idea_amr_curvature`, but that registry idea used widths 365/1095/1825 with no event-count gate | + (accelerating moment release → higher hazard) |
| `polar` | `polar wobble excitation, 90 days`: √((Δ²pmx)²+(Δ²pmy)²) on IERS EOP `pmx/pmy`, shifted 6 days for publication, 2337-day (6.4 y) rolling mean removed | `signals_polar_wobble` in `src/eqpred/eval/idea_bench.py` (same function as `idea_polar_wobble`) | fitted on the training block (no established physical sign) |
| `solar` | `solar_cycle_phase` in `global_daily.parquet`: 365-day smoothed sunspot number ranked inside a backward 4000-day min/max | `_cycle_phase` in `src/eqpred/features/build.py`. **Not** the registry's `solar_phase` strategy, which is a deterministic `floor((year % 11)/2.75)` calendar bin (`new_strategies.apply_solar_phase`) | fitted on the training block (no established physical sign) |

**Amendment 1 (before any result was reported; scored series unchanged).** The
two parentheticals above were corrected to name the exact builders. The scores
below use `crust_amr_convex_1095d_{region}`, `signals_polar_wobble`, and
`solar_cycle_phase` exactly as the table's middle column now states.

No lags are searched. No alternative width/column is substituted after seeing a
score. Lag/lifetime variants exist in the feature store and are **not** used.

## 4. Fixed stack construction (heavy regularisation)

1. Fit-block mean/sd per driver; `z = clip((x − μ)/σ, −3.5, 3.5)`; missing → `0.0`
   (same sit-out convention as v2; no missingness indicator).
2. Orientation `s_d = sign(corr(z_d, y − climate))` on the fit block, weighted by
   `climate(1−climate)`, `t = r·sqrt((n−2)/(1−r²))`. For `polar` and `solar`,
   `s_d = 0` (sit out) when `|t| < 1.0`. `amr` keeps its **predeclared `+`**
   unless the data give `t ≤ −1.0`; then `s_d = −1` and the flip is reported
   (`amr_sign_flip: true`). No sign is ever taken from the evaluation period.
3. `S = mean_d(s_d · z_d)` — **equal weights**, no per-driver coefficient.
4. If all three orientations are zero, `S ≡ 0` and the stack collapses to the
   calibrated climate (reported as `collapsed`).

## 5. Fixed estimator

Ridge-penalised logistic regression, α = `C⁻¹` with **C = 0.05**:

```
logit p = z_c + a + (b − 1)·(z_c − m_c) + s·S
objective = Σ logloss(p, y) + 0.5·C⁻¹·(a² + (b − 1)² + s²)
```

where `z_c = logit(climate)`, `m_c` = fit-block mean of `z_c`. Solved by IRLS
(Newton), 25 iterations, ridge-regularised Hessian. Three nested fits on the
same rows and the same penalty:

* **M0 plain climate** — `p = climate` (no fit).
* **M1 shared calibration/intercept** — `s ≡ 0`, fit `a`, `b` (2 parameters).
* **M2 stack** — fit `a`, `b`, `s` (3 parameters).

Because M1 uses the identical penalty and rows, any M2 gain over M1 is the
stack's contribution, not recalibration.

## 6. Fixed evaluation

**Primary (P): purged walk-forward.** Evaluation years 2019…2026. For a year
starting at `T0`, the fit block is every closed morning with `t + h ≤ T0`
(so no training label window can touch the evaluation year). Standardisation,
orientation, calibration and `s` are re-fit inside each fold. The fold is
scored on closed mornings in `[T0, T0+1y)`.

**Secondary (S): single split** `train ≤ 2018-12-31`, `holdout ≥ 2019-01-01`,
`purge = h` (`purged_train_hold`), for direct comparability with `mainshock_v2`.
The 2019+ period has been used by earlier experiments: **it is not pristine**,
and no choice here is made from it.

**Strict non-overlap.** Inside each evaluation block, keep one morning every `h`
days (`week_mask(..., stride=h, fallback=False)`); the first kept morning is the
block's first closed day. Overlapping daily scores are reported only as a
labelled descriptive aside.

## 7. Fixed statistics and decision rule

* `IG` = mean log score of the model minus the climate's, on the non-overlap set.
* `BSS` = 1 − Brier(model)/Brier(climate).
* 95% CI: moving-block bootstrap of the per-window log-score difference
  (block = `h`, 2000 draws, fixed seed 7) **and** a window-cluster bootstrap
  (resample non-overlap windows with replacement, 2000 draws).
* Hit-rate CI: Wilson 95%.
* Multiplicity: Holm over the 2 regions × 3 horizons family, on
  `p(stack IG > 0)` from the block bootstrap.
* Placebo: enumerate **all 8 sign orientations** of the three drivers on the same
  fold and report every M2 holdout IG. The declared orientation must beat the
  median placebo; the max/min are reported so selection room is visible.

**Diagnostics added at analysis time, not part of the decision:** every
`horizon`-th morning is non-overlapping, but the *starting* day of the stride is
arbitrary. For each horizon all `h` possible stride phases are scored and the
min / median / max are reported (`phase_sensitivity_*`). A second diagnostic is a
constant fitted rate on the same rows (`constant_rate`), to separate "the rolling
climate is miscalibrated" from "the stack adds information". Both were added
after the first complete run, before any number was reported, and neither enters
`decide`; the decision rule and its inputs are unchanged. A positive point
estimate whose phase family straddles zero is not evidence of skill.

**Declared outcome is `supported` only if all of:** non-overlap IG > 0 with
Holm p < 0.05, BSS > 0, and declared-orientation IG > median of the 8 placebos.
Otherwise `not_supported`. A negative IG is reported as a negative result, not
"no evidence".

## 8. Explicit non-goals

No live trajectory, cards, ledger, recipes, batch or schedule is touched. No
model JSON is written under `data/models/`. No other region is scored. No
driver is added, dropped, lagged or re-tuned after seeing 2019+.
