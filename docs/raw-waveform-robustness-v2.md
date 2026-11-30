# Waveform robustness audit v2 (post-hoc, not a new holdout)

Prior numerical outputs remain frozen in raw_waveform_scores_{interim*,final1}.
This audit does not tune the representation or model penalty. It corrects evaluation
comparability and checks controls originally specified but not implemented in the
first runner. No new downloads, live models, cards, schedules or ledgers are changed.

## Issues identified by reading the executed runner

- The final waveform model scored 1,056 days, but its calendar control scored
  1,066 and was fitted on a different set of training days. Subtracting their
  baseline-relative skill numbers is not an exact paired incremental skill estimate.
- The coda flag used issue day minus 7 days plus 00:05, rather than the actual
  waveform window selected by merge_asof. At UTC-midnight issue boundaries, a
  night window ending at 11:05 with a seven-day assumed delay is first usable
  eight calendar days later. The old sensitivity also allowed imputed missing
  waveform rows. Its coda result is not a completed timing-correct check.
- Daily 30-day outcomes overlap; 1,056 days are not 1,056 independent tests.
- Earlier prose called 2022–2024 untouched and inferred that every possible
  waveform representation carries no signal. Neither claim is warranted: those
  years have been explored repeatedly, and only eight summary features were tested.
- Generic baseline underprediction does not mathematically force a candidate's
  Brier skill negative. Report the actual comparator scores, not that explanation.

## Fixed audit choices (written before v2 score execution)

Keep the eight waveform transforms, seven-day assumed availability, 24h expiry,
2014–2018 training and purged era masks, L2 logistic penalty and v1/v2 labels.
Compare catalog usual rate, intercept-only, calendar-only, and calendar-plus-waveform
on identical training and exam rows. Report the waveform model directly against
its control, not a subtraction of differently normalized baseline-relative skills.

A second fixed variant adds existing local ERA5 surface pressure and soil moisture
as coarse weather covariates to both models, on complete weather/waveform rows.
ERA5 00:00 on the observed waveform date is joined by observation date; its recorded
available_at must be <= issue time. Coverage starts in 2016, so this variant's
training period is shorter and is reported separately. This large NZ/Kermadec-area
mean is NOT station-local wind, rain, ocean-wave or comprehensive weather control.
No new ERA5 data are requested; original normalized table and request provenance
limitations are disclosed. Actual historical publication times remain assumed.

Coda diagnostic: exclude windows with an M5+ catalog event within 250 km of either
station during the 24h ending at the ACTUAL selected window end, requiring the
catalog row's available_at <= issue time. Use channel coordinates from saved
StationXML, validating that coordinates do not vary across its epochs. This
uses the final local catalog with assumed publication dates, not verified as-of
records. The mask is a sensitivity subset, never a predictor; matched control
and waveform model are refitted on the same unflagged training rows.

Report both daily scores and a fixed 31-day grid anchored on 2014-01-01.
For uncertainty, circular moving-block bootstrap with 90 calendar-day blocks,
1,000 replicates, seed 0, on paired per-day Brier/log-score differences. Preserve
missing days in that calendar grid. Non-overlap does not guarantee independence.
No threshold tuning, feature search, confidence-based promotion, or public warnings.
All resulting observations are exploratory robustness evidence, including negatives.

## Executed results and corrections

Output: `data/eval/research/raw_waveform_robustness_v2/`.
Unique collection: 9,184 planned windows, 9,108 accepted including the separate
35-window retry; 76 unresolved windows. Original attempts and errors remain intact.
The timing/distance/publication-corrected coda mask flags 108 days across 2014–2024,
not the previous broad mask's 6,157 days across the full tape.

Primary v2 paired comparisons, same training and exam rows in each case:

- Calendar-controlled, 2019–2021: n=1,033; waveform vs control Brier skill
  **+0.83%**. Blocked 95% CI for absolute Brier improvement: [-0.00131, +0.00663].
- Calendar-controlled, 2022–2024: n=1,056; **−0.77%**. CI [-0.00817, +0.00260].
  Fixed 31-day grid: +3.88%, but only **34** non-overlapping windows.
- Calendar + coarse ERA5 controls, 2019–2021: +0.85%; 2022–2024: **−1.05%**.
  Later Brier-improvement CI [-0.00687, +0.00078]; log-gain CI [-0.04149, -0.00376].
  This variant uses 1,051 training days (weather coverage begins in 2016), versus
  1,770 in the calendar-only variant; do not directly equate their training samples.
- Correct coda exclusion, calendar-controlled: +0.73% in 2019–2021,
  **−0.96%** in 2022–2024. No repeated positive daily mainshock gain.
- v1 sensitivity remains mixed/negative; all exact comparisons and uncertainties
  are retained in scores.json rather than selecting only the best sparse-grid result.

Conclusion: **no robust incremental mainshock improvement demonstrated** for this
representation/model. The positive sparse-grid scores are retained, not suppressed;
34 windows and a post-hoc audit cannot establish reliable skill. The confidence
intervals do not establish absence of information, either.

Correction to earlier conclusions: the quoted 0.044 difference subtracted two
baseline-normalized skills on different training/test rows; it was not a paired
estimate of the waveform contribution. The exact paired later-era effect is −0.77%
relative to the refitted calendar control, with broad uncertainty. Earlier coda
results and the term "untouched era" must not be used as validation. Prior output
files remain preserved as historical artifacts, not silently repaired.

Verification:
- **566 full-repository tests passed in 279.12 s**; full log retained at
  `raw_waveform_stage0/full_suite_robustness_v2.log`.
- Independent saved-CSV arithmetic replay: **16/16 paired tables** reproduced.
- **16 fitted model files** checked for finite parameters; **10 source hashes** verified.
- Every input snapshot, selected-window timestamp, actual coda mask, feature
  table, fitted coefficient/preprocessing array and per-day prediction is saved locally.
  Verification script and report: `verify_saved_outputs.py`, `independent_verification.json`.

Reproduction (choose a fresh output directory):

```
.venv/Scripts/python.exe scripts/research/raw_waveform_audit.py --out data/eval/research/raw_waveform_robustness_v2_reproduction
.venv/Scripts/python.exe data/eval/research/raw_waveform_robustness_v2/verify_saved_outputs.py
```

No live forecast model, issued card, prospective ledger or daily schedule was changed.
