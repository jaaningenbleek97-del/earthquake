# Panet endpoint and reference-series timing review

## Result: endpoint value is causal; the reference label hides 2-5 months of later input

The executed known-case check (`scripts/research/gravity_panet_endpoint.py`)
rebuilds the February 2011 azimuth-2 directional residual at 1200 and 1400 km
from both processing centres, calibrating Gaussian 1%/5% tails on residual
months July 2003-February 2010 and applying them to the last month of each
field. It reproduces the committed maps byte for byte. No forecast was issued
and no future outcome was scored.

## Measured timing

Fields span 2003-01 through 2011-02 (98 calendar months, 96 observed; 2003-06
and 2011-01 absent). The reference mask selects 80 residual months,
2003-07 through 2010-02.

| series | first finite residual | last reference span | issue span at 2011-02 |
|---|---|---|---|
| 6-month | 2003-04 (span 2003-01..2003-06) | 2009-11..2010-04 | 2010-09..2011-02 |
| 12-month | 2003-07 (span 2003-01..2003-12) | 2009-08..2010-07 | 2010-03..2011-02 |

## Findings

1. **The reference end is a label, not an input cutoff.** A centred residual at
   2010-02 consumes input through 2010-04 (6-month) and 2010-07 (12-month).
   Truncating the series at 2010-04 changes the reference-end 12-month residual
   by up to 7.1e-3 mE (GRGS) and 6.2e-3 mE (CSR); truncating at 2010-07 changes
   nothing. A 12-month tail fit described as "through February 2010" would
   therefore either use five later months or silently differ from the executed
   numbers.
2. **The reference start also leans backward.** The first reference month
   (2003-07) is built from January 2003 onward in both widths. That is not
   leakage relative to 2011, but the baseline label overstates independence.
3. **The endpoint statistic is causal at issue time but not reproducible
   later.** At T the residual uses a trailing span ending at T (pinned by
   tests). Recomputed later as an interior, centred month it shifts by up to
   8.5e-3 mE (6-month) and 1.2e-2 mE (12-month) in GRGS, comparable to roughly a
   third of the 1% bound. Each issue must snapshot its value, bounds, span
   months and product vintages; history must never be recomputed from a
   lengthened series.
4. **The runner has no issue month.** `main()` always uses `[-1]`. Appending a
   month silently moves the "endpoint", which is acceptable for a reproduction
   but wrong for a dated shadow forecast.
5. **The summary is not independently re-derivable.** It records reference
   month counts (80/80) but not the month list, the tail-rule hash or product
   vintages; bounds appear only per cell in the CSV.
6. **Nominal tails are not calibrated exceedance rates.** Per-cell Gaussian
   fits on 80 autocorrelated months, with spatially correlated fields, do not
   make 1%/5% into event probabilities. A placebo/null distribution is required.

## Auditable prospective design

- Predeclare an input cutoff `T0` (last product month), not a residual month.
- Calibrate only on residual months whose centred span **closes at or before**
  `T0`; publish that month list alongside the fit.
- Freeze mu, sigma, thresholds, widths, reference list and input SHA-256 in one
  manifest; the first issue `T` must not precede `T0`.
- Log each issue: date, T, span months, product vintages, bounds hash, region
  box, magnitude floor, window and probability. Never backfill.

Under this rule the full reference supports a 12-month tail only once input
reaches July 2010 and a 6-month tail only once input reaches April 2010.
A February 2010 freeze must use an earlier last reference month for both.

## Known-case control vs prospective skill

February 2011 Tohoku is the discovery case: region, scales, the Az2 route and
the sign were all selected with it in view, and "largest residual among 79
months" is post hoc. It is a positive control for the data path and arithmetic,
not evidence of skill; report it with placebo regions and shifted epochs run
through the identical endpoint rule.

Prospective skill requires alarms pre-registered before outcomes, scored only
on post-issue events against the catalog baseline (Brier/log score, hit-rate
intervals), with known cases excluded from the scored set.

## Artifacts

`data/eval/research/gravity_panet_endpoint_v1/timing_audit.json` records spans,
truncation deltas, freeze drift, input hashes and a byte-identical rerun;
`tests_green.log` shows 4 passed via the exact launcher
(`.venv/Scripts/python.exe -m pytest tests/test_gravity_panet_endpoint.py`).
No card, model or issued ledger entry was changed.
