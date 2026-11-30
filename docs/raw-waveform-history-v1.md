# Waveform history intake v1 — frozen collection protocol

Scope: research-only archive backfill. No live models/cards/ledger/schedules changed.
The 56-window technical pilot is preserved separately. No prediction scores have
been computed for this representation. Previously explored years are NOT untouched
holdouts, regardless of this protocol being frozen before this new data collection.

## Fixed collection, before reading outcomes

- Interval: 2014-01-01 through 2024-12-31 inclusive.
- Channels: NZ.BFZ.10.HHZ and NZ.PUZ.10.HHZ; no station substitutions chosen by scores.
- Night: 11:00–11:05 UTC every day, fixed sampling time (NZ local night).
- Daytime control: 00:00–00:05 UTC on Mondays only, fixed before outcome checks.
- Collect station response XML for the entire interval, validate epoch per window.
- Batch disjoint five-minute windows per station/calendar month with FDSN POST;
  save exact request text, raw miniSEED response, URLs, checksums, timestamps and errors.
- Maximum two network workers; initially one. No bulk continuous day-long records.
- Reuse the pilot's pre-fixed bands and QA unchanged. Pilot and history have
  separate output directories. Never overwrite earlier raw data or checkpoints.
- Failed windows remain explicit missing observations, not quiet/negative labels.
- Metadata and waveform records retrieved now are not verified historical as-of data.
  Provisional availability = window end + 7 days, flagged as assumed throughout.
- Retain all raw data, metadata, requests, code snapshots, test logs and outputs locally.

## Evaluation gate after collection (not implemented or run yet)

Target Hikurangi M5+, 30-day; primary fresh.v2 first/mainshock labels, v1 as an
artifact diagnostic. Confirm magnitude from tape metadata; never silently use the
1-day tape's lower magnitude threshold. Use same-day issue time only when the
archived window's assumed available_at is <= issue time. No use of coda following
an earthquake as if it preceded that earthquake.

Before scoring, freeze a separate executable evaluation protocol with:
- 2014–2018 training; 2019–2021 development check; 2022–2024 final historical check.
  Purge training rows whose 30-day outcomes cross a split. No claim any era is pristine.
- Fixed low-dimensional spectral shape/distribution features, training-only scaling;
  comparisons to the catalog usual rate plus station/season/environment nuisance controls.
- Explicit earthquake-coda sensitivity masks derived only from events known by issue time;
  the masks must not create a hidden seismicity-rate predictor.
- Weather controls (not present in the pilot), stable instrument epochs and actual
  response provenance examined before any feature is called earthquake-specific.
- Primary proper scores: Brier and log score, with blocked/non-overlapping uncertainty,
  effective event counts and v1/v2 separation. AUROC is diagnostic, not calibration.
- Prefix-invariance test and planted-signal recovery before reading real score tables;
  autocorrelation-preserving and season-aware nulls. No repeated hyperparameter sweeps.
- A negative or inconclusive result is recorded, not repaired by relabelling aftershocks.

The collection is authorized to proceed now; completing collection alone does not
complete this scientific test or establish forecast skill.

## Executed intake and reproduction

Collector: `scripts/research/raw_waveform_history.py` (reuses the unchanged pilot's
calibration/QA). Output: `data/eval/research/raw_waveform_history_v1/`.
There are 264 station/month batches and 9,184 preselected windows. `plan.json`
is frozen before downloading; `source/` contains the exact collector and feature
code used. `results.jsonl` is append-only, includes every failed window, and is
checkpointed after each station/month. `collector.lock` prevents a duplicate run.
On resume, previously processed windows are not rewritten or silently retried.

The first two batches (January 2014, both stations) executed successfully:
70/70 windows accepted. The subsequent full collection was launched in the
background. `summary.json` is only written at process completion or a clean
limited-batch stop, so use results.jsonl/execution.log for live progress.
A remote connection reset affected BFZ June 2014 (35 windows). A separate
preserved retry in `raw_waveform_history_retry1/` recovered 35/35 successfully;
those recovered records must be explicitly merged with provenance when evaluating,
not counted twice or used to conceal the original failure.

Tests: 13 targeted tests passed, then **556 full-repository tests passed in
376.81 seconds**. Logs retained under `raw_waveform_stage0/` including
`full_suite_history_v1.log` and red/green development logs.

```
.venv/Scripts/python.exe scripts/research/raw_waveform_history.py --out data/eval/research/raw_waveform_history_v1
```

Do not invoke that command while collector.lock's owner is alive. Three consecutive
batch-level failures stop collection for inspection rather than hammering the server.
The first-month transfer used 2,901,781 bytes including metadata/manifests/requests;
that is an observed pilot size, not a guarantee for the whole history.

Read-only ownership check before collection: Windows eqpred daily/weekly/score
scheduled tasks were Ready (not running). The default Hermes cron file did not
contain the historical daily/weekly IDs; no project daily/weekly cron owner was
found there. No scheduler state was changed; preserve enabled Windows daily cards.

## Interim scoring run (collection ~81% complete) — no incremental skill

Harness: `scripts/research/raw_waveform_score.py` (as-of join, purged era masks,
train-only offset logistic, paired Brier/log scores) and
`scripts/research/raw_waveform_run.py`. Executed output:
`data/eval/research/raw_waveform_scores_interim3/` (interim1/2 preserved: they
contain a coda-mask unit bug and median-imputed historical rows, so do not use them).

Harness self-test (`raw_waveform_scorer_selftest_v1/self_test.json`, status passed):
planted synthetic signal Brier skill 0.547; pure-random feature −0.0002; a weather
proxy added beside weather −0.0002 (i.e. the harness does not manufacture skill).
Positive plumbing control on the real tape (label deliberately fed as a feature)
recovered Brier skill 1.000 — the join/fit/score path works on real data.

Real-data result, Hikurangi M5+ 30-day, night windows only, features
`log rms`, `log low/mid band ratio`, `log high/mid band ratio`, `excess kurtosis`
per station, plus fixed calendar nuisance terms (annual/semiannual harmonics, weekday):

- v2 development era (2019–2021), 1,066 issue days:
  waveform model Brier skill **−0.2566**, log gain −0.2815;
  calendar-nuisance-only control **−0.2577**; intercept-only recalibration **−0.0179**.
- v1 development era: waveform **−0.3547** vs nuisance **−0.3445**.
- Per-station models were equally negative (BFZ −0.2655, PUZ −0.2609, v2 dev).
- Coda-contaminated subset excluded (M≥5 within 24 h before the feature window):
  still negative (v2 dev −0.3652 on n=217).
- Historical 2022–2024 guard rail: only 311 usable rows so far; **not usable** and
  reported for completeness only.

Reading: the waveform features add essentially nothing over calendar nuisance
(+0.001 Brier skill, i.e. noise) and both are markedly worse than a plain
intercept recalibration. That is a negative interim result for this representation.

Caveat that applies to every model here, including the frozen baseline: in the
2019–2021 development era the observed 30-day rate was 35.6% while the tape's
usual-rate baseline averaged 27.3% (train era: 25.8% observed vs 28.3% predicted).
The era is a regime shift, so baseline-relative Brier is negative for almost any
model and the informative comparison is model-versus-control, not model-versus-baseline.
This is a property of the frozen answer key and era, not evidence for or against
waveform information.

Not established: that waveform morphology carries no mainshock information in any
representation. Tested here: short-window spectral-shape/distribution summaries from
two stations at one fixed UTC hour, linear offset logistic, 2014–2018 fit.
Status: interim negative; see the completed-collection rerun below.

## Later methodological correction — robustness audit v2

The historical scores below are preserved, but their incremental-skill/coda
interpretation is superseded by `docs/raw-waveform-robustness-v2.md` and
`data/eval/research/raw_waveform_robustness_v2/`. The old waveform/control models
used different training and exam rows; the old coda diagnostic did not follow the
actual selected observation timestamps. The phrase "untouched era" is incorrect:
these historical years were explored repeatedly. Baseline miscalibration also does
not force every candidate's skill negative. Use the paired audit's scoped finding:
no robust incremental improvement demonstrated, not absence of all waveform signal.

## Completed-collection rerun (identical protocol, no re-tuning)

Collection finished: 9,184/9,184 windows attempted, **9,073 accepted**, 111 explicit
errors, 346,918,319 raw bytes retained. Rerun output:
`data/eval/research/raw_waveform_scores_final1/`; the 2022–2024 guard rail now has
99% feature coverage (n=1,056).

- v2 development (2019–2021): waveform −0.2566 vs nuisance −0.2577, intercept −0.0179.
- v2 historical check (2022–2024): waveform **−0.3765**, nuisance **−0.3325**,
  intercept-only **+0.0081**; per-station BFZ −0.3653, PUZ −0.3668.
- v1: development −0.3547 vs nuisance −0.3445; historical −0.3763 vs −0.3244.
- Coda-masked historical subset: −0.4373 (v2, n=246).

Verdict: **negative for this representation.** With the full record, the waveform
model is not merely indistinguishable from the calendar-nuisance control in the
untouched era — it is 0.044 Brier skill *worse*, i.e. the eight waveform columns add
variance without signal. Nothing here supports a precursor claim.

Tape calibration note (applies to the frozen answer key, not to waveforms): the
usual-rate baseline averages 31.2% in 2022–2024 against an observed 27.8%, and 27.3%
against 35.6% in 2019–2021 — a regime shift that makes baseline-relative Brier
negative for most candidate models in both eras.

```
.venv/Scripts/python.exe scripts/research/raw_waveform_score.py --self-test --out data/eval/research/raw_waveform_scorer_selftest_v1
.venv/Scripts/python.exe scripts/research/raw_waveform_run.py --out data/eval/research/raw_waveform_scores_interim3
.venv/Scripts/python.exe -m pytest tests/test_raw_waveform_score.py tests/test_raw_waveform_panel.py tests/test_raw_waveform_history.py -q
```
