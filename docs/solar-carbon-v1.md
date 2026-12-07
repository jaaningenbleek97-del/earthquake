# Solar Carbon v1 — direction-aware low-flux / southward-Bz retest

**Status: negative / narrow. No predeclared solar hypothesis is supported at the 30-day
first/mainshock horizon after multiplicity control.** This is an isolated research
artifact: no issued probability, card, model, ledger or frozen recipe was read for
writing or changed.

- Script: `scripts/research/solar_carbon.py`
- Tests: `tests/test_solar_carbon.py` (19 passed)
- Outputs: `data/eval/research/solar_carbon_v1/`
- Answer key: `data/eval/strategy_tape_2008_v2` (`label_version = 2`, causal
  first/mainshock decluster), 30-day primary and 7-day declared secondary.
- Run (checkout interpreter): `.venv/Scripts/python.exe scripts/research/solar_carbon.py --root . --out data/eval/research/solar_carbon_v1`

## Why this rerun exists

`scripts/research/causal_refute.py` scores every driver as
`roc_auc_score(y, x)` and then, at lines 135–137, labels any `AUROC < 0.5` as
`refuted: inverted`. For a signed physical driver that is a sign-convention artifact,
not a hypothesis test:

- southward Bz is **negative** Bz, but the raw column is higher northward;
- low solar flux is **low** F10.7, but the raw column is higher at solar maximum.

The retest encodes the hypothesis direction in the score before scoring:

```
southward_bz_7d = -(7-day trailing mean of IMF Bz)   higher = more southward
low_flux_27d    = -(27-day trailing mean of F10.7)   higher = lower flux
```

Both hypotheses therefore predict a positive coefficient and `AUROC > 0.5`. A
non-positive coefficient or `AUROC < 0.5` is a **directional refutation**, never a
survivor and never silently "inverted". On these 16 trials the raw-sign AUROC is on the
opposite side of 0.5 for every row (`raw_signed_auroc = 1 - predeclared_auroc`). The old
rule's 0.02 dead-band would call 4/16 rows `inverted` and another 4 `null`, purely from
how the column was signed, while the predeclared direction is positive in exactly those
8 rows. That is the distinction between a directional hypothesis and a sign bug.

This is also **not** a repeat of the 2026-11-09 Bz sweeps: those scanned 68 threshold /
streak / lag variants and reported correlation only. This run fixes one smooth 7-day Bz
level and one 27-day flux level a priori, has 16 trials in total, and adds a matched
seasonal baseline, paired proper scores, calibration and a same-season shift placebo.

## Predeclared protocol (written before any score)

Full machine-readable version: `data/eval/research/solar_carbon_v1/protocol.json`
(`predeclared_at` precedes `completed_at` in `results.json`).

| Item | Declaration |
| --- | --- |
| Fit era | 1990-01-01 .. 2008-12-31, one-horizon purge at the boundary |
| Holdout | 2009-01-01 .. 2026-11-28, scored once; no fit, selection or recalibration |
| Sampling | strict non-overlap, consecutive issue days ≥ one horizon apart; windows crossing a boundary dropped |
| Availability | OMNI row usable at `observed_at + 3 days`; at most one extra stale day; missing stays missing (no 7-day forward-fill bridge) |
| Primary horizon | 30 days; 7 days is a declared secondary short-horizon check, not pooled |
| Baseline | train-fitted calendar harmonics (intercept + annual + semiannual) in a logistic offset |
| Matched controls | constant train rate; slow level (365-day flux mean / 27-day Bz mean); driver shifted 365 days (same season, no event alignment) |
| Scores | paired Brier, log loss, Brier skill, calibration intercept/slope, moving-block bootstrap CI and one-sided block permutation p (90-calendar-day blocks) |
| Multiplicity | Holm–Bonferroni within each horizon family (8 primary tests; 8 secondary tests) |
| Decision | `supported` only when train coefficient > 0, holdout AUROC > 0.5, and Holm p ≤ 0.05 with positive Brier gain |

## Results

Primary family (30-day, 8 trials):

| Driver | Region | n | pos | driver AUC | Brier skill | perm p | Holm p | train coef | verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| low flux | global | 218 | 134 | 0.508 | +0.03% | 0.529 | 1.000 | −0.023 | directional fail |
| southward Bz | global | 218 | 134 | 0.513 | +0.14% | 0.368 | 1.000 | +0.096 | no evidence |
| low flux | hikurangi | 218 | 64 | 0.481 | −0.74% | 0.508 | 1.000 | −0.205 | directional fail |
| southward Bz | hikurangi | 218 | 64 | 0.536 | −3.95% | 0.755 | 1.000 | −0.508 | directional fail |
| low flux | alpine | 218 | 23 | 0.481 | −0.21% | 0.558 | 1.000 | −0.189 | directional fail |
| southward Bz | alpine | 218 | 23 | 0.439 | +0.43% | 0.182 | 1.000 | −0.105 | directional fail |
| low flux | kermadec | 218 | 48 | 0.563 | +0.61% | **0.037** | 0.296 | +0.199 | no evidence |
| southward Bz | kermadec | 218 | 48 | 0.505 | +0.19% | 0.568 | 1.000 | +0.117 | no evidence |

- **0/8 primary trials supported after Holm.**
- 1/8 was positive before multiplicity (`kermadec` low flux), and it does not survive:
  Holm p = 0.296, paired-gain bootstrap 95% CI **includes zero**
  `[−0.0020, +0.0043]`, and its same-season 365-day-shifted placebo also scores
  positive (Brier skill +0.15%, permutation p = 0.045). Treat it as the best of eight
  looks, not a signal.
- **Southward Bz has no 30-day support in any region.** The largest point estimate is
  Kermadec AUC 0.505 with a +0.19% Brier gain (p = 0.568). Hikurangi is a directional
  contradiction: train coefficient −0.51 with holdout AUC 0.536 and a **−3.95%** Brier
  skill; that is instability, not evidence of inverse skill.
- Secondary 7-day family: also 0/8 after Holm. Kermadec low flux is positive raw
  (+0.15%, p = 0.017), Holm p = 0.136, gain CI includes zero, and the placebo is
  p = 0.059. Nothing is promoted.

### Controls and calibration

- **Slow level absorbs the fast driver.** The 27-day flux score correlates 0.93 with
  the 365-day flux level; the 7-day Bz score correlates 0.41 with the 27-day Bz level.
  Adding the fast driver over the slow-level baseline gives Brier skill between
  −0.039 and +0.002 across all 16 trials — no consistent increment. In Kermadec the
  slow level itself carries the weak positive point estimate (+0.45% 30-day flux,
  +2.98% 30-day Bz, nominal p = 0.030/0.019); the predeclared 7-day fast Bz adds
  +0.03% over it (p = 0.448) and the 27-day fast flux adds +0.11% (p = 0.041, not
  Holm-corrected). So even the Kermadec cluster is a slow-level association, not
  support for the predeclared fast-driver hypotheses.
- **The seasonal baseline is not hiding a signal.** Calendar harmonics score −2.4% to
  +0.28% relative to the constant train rate, i.e. they add nothing here. Against the
  constant rate the candidate is better only in the four Kermadec arms (+0.13% to
  +0.55%); every other arm is worse (−0.04% to −6.46%).
- **Calibration slopes are not near 1** (range −0.42 to 1.58; 12/16 below 0.5), i.e.
  these candidate probabilities are not reliably calibrated even when a point estimate
  is positive. Log loss follows Brier; no arm improves both.
- **Shift placebo:** the 365-day-shifted driver is null-to-negative in 15/16 rows; the
  one exception is the same Kermadec flux row already discounted above.
- **Bootstrap CIs for the paired Brier gain include zero in all 16 trials.**

## Honest claim

At daily cadence, with a 3-day OMNI availability lag and a smooth 27-day flux / 7-day
Bz level, neither predeclared hypothesis adds durable first/mainshock skill over a
seasonal baseline at 30 days. The southward-Bz result is a clean negative, not a sign
bug and not evidence of an inverse effect. The only positive cluster (Kermadec) is
small, multiplicity-failing, placebo-positive and CI-inclusive-of-zero. This does not
prove that no solar–earthquake effect exists; it bounds what these two smooth levels add
at this resolution.

## Limitations

- Primary n = 218 non-overlapping issue days; Alpine M5 has only 23 positive windows.
  Low power is reported explicitly (`insufficient_power` when n < 80 or positives < 10).
- The 30-day global M7+ label is positive on ~62% of windows; Brier differences are
  necessarily small and a high base rate limits discrimination.
- One fixed smoothing per hypothesis. No lag, threshold, streak or window scan — by
  design, to keep this a controlled repair rather than a wide sweep.
- OMNI daily data with a fixed 3-day archive latency. A missing Bz reading is not
  bridged; the Bz driver covers 87% of fit issue days and 99.7–100% of holdout issue
  days (flux is 100% in both eras).
- Region-level daily association cannot rule out localized, hourly or event-specific
  effects.
- 2009+ is the frozen tape's own exam era and has been reported in earlier research
  diagnostics; it is untouched by *this* protocol (no fit/selection), but it is not a
  globally pristine holdout.

## Artifacts

```
data/eval/research/solar_carbon_v1/
  protocol.json              predeclared protocol + input SHA-256 hashes
  results.json               summary + all 16 trial records
  trials.csv                 flat trial table (statuses are strings, not NA)
  driver_panel.csv           availability-respecting daily driver panel
  environment.json           interpreter/package versions, branch, HEAD
  execution.log              exact printed result table
  verification.log           hash/row/CI/status checks run after the final write
  tests_red.log              16 failed before implementation (ModuleNotFoundError)
  tests_green.log            19 passed
  run_failure_1.log          first attempted run, broadcast bug, no score written
  run1_pre_status_label/     first complete run, preserved before status-string rename
  run2_pre_helper_fix/       second complete run, preserved before helper/field cleanup
  README.md                  short artifact index
```

Input hashes in `protocol.json`: OMNI `data/raw/nasa.omni/20261201T180011Z-e5288a5c.parquet`
`a801115a…`, tape `5129986d…`, tape meta `1052af8d…`, script at final run `b8e7ea50…`.

No commit was made; the working branch is `laptop-backup-2026-10-27`.
