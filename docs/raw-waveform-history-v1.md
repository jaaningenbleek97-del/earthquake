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
