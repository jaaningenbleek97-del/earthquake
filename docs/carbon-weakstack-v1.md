# Carbon weak-driver stack v1 — results

**Experiment:** `carbon.weakstack.v1` (research-only).
**Verdict: `not_supported` — 0 of 6 predeclared tests pass.**
No live card, batch, ledger, recipe, model JSON or schedule was read for writing
or changed.

Protocol (frozen before scoring, SHA-256 recorded in the output):
[`docs/carbon-weakstack-protocol-v1.md`](carbon-weakstack-protocol-v1.md)
→ `9939abb99e7201d60e63f8b2b6332b82215570f0816a9c9e47c354a6a02b120a`.

## 1. What was tested

A predeclared, heavily L2-shrunk residual log-odds stack of three already-known
weak modulators on top of the v2 five-year rolling climate:

| driver | exact series | registry prior (`strategy_rank.json`, n=102) |
|---|---|---|
| AMR curvature | `crust_amr_convex_1095d_{region}` (Benioff-strain convexity, 1095 d, ≥20-event gate) | `idea_amr_curvature` rank 7, mean later IG **+0.0003** |
| polar motion | `polar wobble excitation, 90 days` (IERS EOP `pmx/pmy`, 6-day lag, 6.4 y mean removed) | `idea_polar_wobble` rank 24, **−0.0003** |
| solar phase | `solar_cycle_phase` (365 d-smoothed sunspot rank in a backward 4000 d window) | `solar_phase` rank 77, **−0.0074** |

### 1b. Definition check — are these the registry's series?

The lead names `amr_curvature + eop_pm* + solar_phase`. Before reading any score,
each input was traced to its builder:

| driver | registry (`strategy_rank.json`) | series used here | difference |
|---|---|---|---|
| AMR | `idea_bench.signals_amr_curvature`: widths 365/1095/**1825** d, no event-count gate, computed on the idea-bench place catalogue | `crust_physics.signals_amr_for_box`: widths 365/**1095** d, **≥20 events** in the lookback, region floor | same convexity formula; 1825 d width absent; gate added. This is the v2 first-class feature, **not** the exact series whose +0.0003 is in the registry |
| polar | `idea_bench.signals_polar_wobble` | the same function, same 90-day excitation | none |
| solar | `new_strategies.apply_solar_phase`: `floor((year % 11)/2.75)` — a **deterministic calendar bin**, fitted per bin on the fit years | `solar_cycle_phase`: 365 d-smoothed sunspot rank in a backward 4000 d window | **different input**: the registry strategy is an explicit clock; this stack uses a data-derived phase |

Consequences: (a) the AMR number quoted from the registry is not exactly the
column tested, so "+0.0003" is context, not a prior on this exact series;
(b) the registry's `solar_phase` is a clock by construction, so a "solar" gain
must be assumed to be a period effect until shown otherwise — which is what §3
finds. Vintage caveat: the AMR and polar series are recomputed from the current
2026-12-02 snapshots, not replayed from a 2018 tape, so old values can differ
slightly from what the registry scored.

Stack = equal-weight mean of the three fit-block z-scores, each oriented **on the
fit block only**. Estimator (`C = 0.05`):

```
logit p = z_c + a + (b − 1)(z_c − m_c) + s·S      penalty 0.5·C⁻¹(a² + (b−1)² + s²)
```

Three nested comparators on identical rows and penalty: **plain climate** (M0),
**shared calibration/intercept** (M1, `s ≡ 0`), **stack** (M2). Labels are
`LABEL_V2` first/mainshock hits, Hikurangi M5+ and Kermadec M6+.

Evaluation is a **purged walk-forward** over 2019–2026 (each year fitted only on
mornings whose label window closed before 1 January), scored on **one morning
every `h` days** with no fallback to overlapping days. The 2019+ period has been
reused by earlier experiments; **it is not a pristine holdout**.

## 2. Headline result

Purged walk-forward, strict non-overlap. IG = mean log-score gain vs the same
rolling climate (nats/day); CI = window-cluster bootstrap (2,000 draws); Holm over
the 6 tests.

| region | h | windows | hits | IG vs climate | 95% CI | Holm p | BSS | decision |
|---|---|---|---|---|---|---|---|---|
| hikurangi | 30 | 102 | 35 | +0.0034 | [−0.0092, +0.0165] | 0.814 | +0.0062 | not_supported |
| hikurangi | 7 | 418 | 34 | +0.0005 | [−0.0024, +0.0034] | 0.814 | +0.0006 | not_supported |
| hikurangi | 3 | 965 | 33 | +0.0002 | [−0.0010, +0.0014] | 0.814 | +0.0001 | not_supported |
| kermadec | 30 | 102 | 20 | +0.0209 | [−0.0058, +0.0406] | 0.282 | +0.0417 | not_supported |
| kermadec | 7 | 418 | 19 | +0.0035 | [−0.0004, +0.0076] | 0.217 | +0.0075 | not_supported |
| kermadec | 3 | 965 | 19 | +0.0016 | [−0.0001, +0.0033] | 0.177 | +0.0035 | not_supported |

For scale: a perfect 30-day classifier would gain roughly 0.5 nats/day over a
0.2 base rate. The largest gain here is 0.021 nats/day (≈4% of that), with a CI
that includes zero.

The single 2019+ split (v2-comparable) agrees: Hikurangi 96 windows,
**+0.0035** vs climate but **−0.0057** vs calibration; Kermadec 96 windows,
**+0.0133** vs climate, **+0.0070** vs calibration.

## 3. Where any apparent gain comes from

Decomposed exactly on the same non-overlap windows
(`IG(stack, climate) = IG(calibrated, climate) + IG(stack, calibrated)`):

| region | h | calibrated − climate | constant − climate | calibrated − constant | **stack − calibrated** | stack − climate |
|---|---|---|---|---|---|---|
| hikurangi | 30 | +0.0042 | −0.0026 | +0.0068 | **−0.0008** | +0.0034 |
| hikurangi | 7 | +0.0017 | +0.0011 | +0.0006 | **−0.0012** | +0.0005 |
| hikurangi | 3 | +0.0008 | +0.0007 | +0.0000 | **−0.0006** | +0.0002 |
| kermadec | 30 | +0.0057 | +0.0057 | +0.0000 | **+0.0152** | +0.0209 |
| kermadec | 7 | +0.0003 | +0.0003 | +0.0000 | **+0.0032** | +0.0035 |
| kermadec | 3 | +0.0002 | +0.0002 | +0.0000 | **+0.0014** | +0.0016 |

Two facts matter more than the headline:

1. **Recalibration adds essentially nothing over a constant rate.** `calibrated −
   constant` is 0.0000 outside Hikurangi 30 d (+0.0068). The v2 five-year rolling
   climate has almost no next-30-day information here beyond the base rate. In the
   calibration-only model the fitted climate slope is `b ≈ 0.28` for Hikurangi 30 d
   and `b ≈ 0.00` for Kermadec 30 d — Kermadec collapses to a constant. In the
   stack model the climate slope goes to `b ≈ −0.66` for Kermadec, i.e. the
   climate term is *inverted* while the stack carries the signal.
2. **The stack is negative at every Hikurangi horizon** once recalibration is
   removed, and its whole stride-phase family is negative (share of positive
   phases 0–3%). At Kermadec it is positive, and everything sits in the solar term.

### The Kermadec positive is a one-cycle clock

30-day driver ablation (post hoc, same folds and penalty):

| drivers | Hikurangi IG vs climate | Hikurangi IG vs calibrated | Kermadec IG vs climate | Kermadec IG vs calibrated |
|---|---|---|---|---|
| amr | +0.0031 | −0.0011 | +0.0017 | −0.0040 |
| polar | +0.0094 | +0.0052 | +0.0055 | −0.0002 |
| solar | +0.0039 | −0.0003 | **+0.0200** | **+0.0143** |
| amr+polar | +0.0078 | +0.0037 | −0.0003 | −0.0060 |
| amr+solar | +0.0022 | −0.0020 | +0.0249 | +0.0192 |
| polar+solar | +0.0032 | −0.0009 | +0.0198 | +0.0141 |

The Kermadec gain is the **solar-phase term alone**; `amr+polar` without solar is
−0.0003. Over the evaluation window `solar_cycle_phase` correlates **0.82** with
ordinal day — it is a single solar cycle (2019–20 minimum → 2024 maximum →
2026 decline), so a signed loading on it is indistinguishable from a calendar
period effect. Kermadec M6+ 30-day daily hit rate was **0.248 in 2019–2022** and
**0.129 in 2023–2026**, with **0.000 through 2024**. The stack is fitting that
period contrast, not a repeatable solar mechanism. This is exactly the class of
secular clock that `mainshock_v2` already quarantines
(`solar_days_since_max`, `f107_trend`).

## 4. The predeclared AMR sign is wrong here

`amr` was predeclared `+` (accelerating moment release → higher hazard). In
**8 of 8 folds in both regions and all three horizons** the fit-block correlation
is negative (`t` from −1.2 to −13.6), so the runner flipped it to `−1`
(`data_flip`). Taken literally, the historical AMR-acceleration hypothesis is *anti*-correlated with
the v2 first/mainshock label in this catalogue. Any future AMR work must state
the sign it uses and where it was fitted; a `+` stack would not have been the
test the lead describes.

The polar sign is **not stable between neighbouring regions**: −1 for Hikurangi
in 8/8 folds at every horizon (at 30 d, `t ≈ −14`), but `|t| < 1` (sit out) in
most Kermadec folds. A
single "fixed" physical stack with opposite regional signs is not a physical
mechanism; it is two independent fits.

## 5. Robustness checks

* **Stride phase (all `h` offsets).** Hikurangi: stack − calibrated is negative
  for 29/30 phases at 30 d (median −0.0068, max +0.0003), all negative at 7 d and
  3 d. Kermadec: positive for 30/30 phases at 30 d (min +0.0061, median +0.0124,
  max +0.0155). The sign of the result is not a lucky start day.
* **Sign placebos (all 8 orientations).** Hikurangi declared orientation
  (IG +0.0034) is *below* the median placebo (+0.0042) — fails. Kermadec declared
  (+0.0209) beats the median (+0.0103), which is why it is the only test that
  reaches the placebo gate (it still fails significance).
* **Daily block bootstrap** (block = `h`, 2,000 draws) on overlapping days gives
  one-sided p: Hikurangi 0.27 / 0.35 / 0.36; Kermadec 0.070 / 0.043 / 0.029. After
  Holm, 0.81 / 0.82 / 0.81 / 0.28 / 0.22 / 0.18.

The two inference units disagree for Kermadec 30 d: the window-cluster CI vs
calibration excludes zero ([+0.0012, +0.0307]) while the daily block p is 0.070
(Holm 0.28). With 20 hits in 102 windows, that is a small-sample disagreement,
not significance.

## 6. Verdict

**The fixed weak-driver stack does not beat the v2 climate in any predeclared
test.** The honest summary:

* A stack of three individually-null drivers behaves like noise, and its one
  positive region (Kermadec) is carried by a single near-clock driver over one
  solar cycle.
* Recalibration, not the drivers, is what moves the log score at all, and even
  that is ≈0 vs a constant.
* The AMR "curvature → acceleration → hazard" direction does not hold in this
  label/catalogue; it flips in every fold.

What would change the answer: a **new, non-reused period** (2027+) scored once
with these exact frozen definitions, or a Kermadec result that survives dropping
`solar` and adding a second independent solar cycle. Neither exists in this
checkout.

## 7. Files, provenance and reproduction

| item | path |
|---|---|
| protocol (frozen) | `docs/carbon-weakstack-protocol-v1.md` |
| runner | `scripts/research/carbon_weakstack.py` |
| tests (19) | `tests/test_carbon_weakstack.py` |
| full results | `data/eval/research/carbon_weakstack_v1/results.json` |
| per-window scores | `data/eval/research/carbon_weakstack_v1/windows.csv` |
| table | `data/eval/research/carbon_weakstack_v1/summary.md` |
| run log | `data/eval/research/carbon_weakstack_v1/run.log` |

Provenance recorded in `results.json`:

| input | value |
|---|---|
| git | `laptop-backup-2026-10-27` @ `d200862cbeb19cfff8952cc4e9d8076d33723e6c` |
| features | `data/features/global_daily.parquet` `84a4f297…ab301a`, 22,982 rows, 1964-01-01 → 2026-12-02 |
| catalogue | `data/raw/usgs.comcat/20261202T003019Z-3d98f232.parquet` `8019a278…cd0783b`, 301,602 rows, last observed 2026-12-01T15:59Z |
| EOP | `data/raw/iers.eop/20261201T180127Z-1798cca1.parquet` `4779461f…2fe89cc` |
| SILSO | `data/raw/sidc.silso/20261201T180021Z-1651f7d4.parquet` `9e642f7a…374754` |
| runner | `scripts/research/carbon_weakstack.py` `0a67c90d…54d7b18` |
| environment | Python 3.14.9, numpy 2.5.2, pandas 3.0.5 |

```bash
.venv/Scripts/python.exe -m pytest tests/test_carbon_weakstack.py -q
.venv/Scripts/python.exe scripts/research/carbon_weakstack.py
```

The runner re-hashes every input above on each run; if a parquet or the protocol
doc changes, the recorded hashes change with it.

## 8. Limitations

* 2019–2026 is a reused, non-pristine period; no claim of a clean holdout.
* Hikurangi and Kermadec sample the same subduction system; the 6 tests are not
  independent, so Holm is optimistic.
* The orientation `t` statistics use raw row counts and are not adjusted for
  autocorrelation; they are used only to decide whether a driver sits out.
* `amr` is built from the raw catalogue, so it partly tracks aftershock/Benioff
  transients even though the label is declustered.
* The 8 sign placebos are ±1 only; the declared stack allows a driver to sit out
  (sign 0), which is not in that grid.
