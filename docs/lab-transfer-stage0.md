# Lab-to-lab acoustic transfer — Stage 0 v1

Experimental research only. No Earth/mainshock forecast claim. No live card/model,
prospective ledger or schedule changes. Leave Alpine InSAR background work untouched.

## Sources and distinctness

Wang, K., Johnson, C. W., Bennett, K. C., & Johnson, P. A. (2022), Predicting Future
Laboratory Fault Friction Through Deep Learning Transformer Models, GRL,
DOI 10.1029/2022GL098233. Accepted manuscript preserved locally from OSTI 1897432.
Data: https://doi.org/10.5281/zenodo.7101628 (CC-BY-3.0-US).
Author code: https://github.com/cjohnson-LANL/labquake_future_prediction (BSD-3-Clause).
Code inspected for data layout and label provenance; do not execute or vendor its
TensorFlow training pipeline. Independently implement the cheap test.

Project registry: lab-intervention transfer appears as a proposed round-2 idea in
`docs/ai-brainstorm-round2-2026-11-27.md`; no implemented lab-transfer scoring was
found in the project docs. This is not another NZ dv/v or daily-summary threshold.

Two runs of a double-direct-shear apparatus with granular glass-bead gouge, NOT two
natural tectonic faults or a held-out rock/material class. Paper describes p4677
normal stress as 2.5 MPa while distributed filenames say 2MPa; retain identifiers
exactly and do not silently resolve that discrepancy. Test p4581 uses a 3 MPa step
of a load-step experiment. This tests cross-run/loading transfer, not broad
cross-material generalization.

Seven files total 1,651,209,080 bytes. Small files already inspected:
- p4677 shear: 600,000 mechanical samples, 1kHz, time starts 2000s.
- p4581 shear: 200,000 samples, 1kHz, time starts 2325s.
- Supplied rupture indices: 31 train, 15 validation, 17 test.
- p4677 validation indices are LOCAL to the last 40%; add 360,000 samples to align.
  Author get_mu_slip_loc_data already includes its input/output window offset;
  do NOT add another 256 samples. Verify annotated indices against friction drops.

The distributed AE is processed waveform data: original ~4MHz channels averaged,
resampled and downsampled; expected 512 AE samples per mechanical millisecond.
It is not a full original multichannel acquisition and does not contain every
apparatus variable. Available mechanical covariates are friction mu and time;
no separate displacement/load history is assumed present.

Author-code audit: utils_data_windows.py write_tfrecord_test_data fits scalers on
100% of the test signal (lines 303–310); the slip-position notebook fits test
scalers on its first half. Do not interpret those procedures as causal deployment.
Our test will not fit preprocessing or thresholds using p4581 future samples.
This cheap test differs from the published transformer/friction forecast and is
not a reproduction or a general refutation of that paper.

## Fixed v1 experiment (before AE feature scoring)

Train p4677 first 60% (0:360000). Validation last 40% (360000:600000).
Final cross-run test p4581 (0:200000). Never randomly split overlapping windows.
Only complete inter-failure cycles lying within a split are scored; exclude the
first/last censored fragments and the cycle straddling the p4677 split.
Require 256ms past waveform history entirely after the previous annotated failure.
Query every 64ms on the recording's fixed sample grid. Require next-failure lead
>=8ms. Features use AE rows [i-256:i], not row i's upcoming 1ms waveform segment.
Friction measured at i and past slope are allowed as laboratory mechanical controls.

Target = seconds to next annotated failure, not instantaneous friction or a
next-30-day Earth probability. All labels are evaluation truth; only previous
failures may enter elapsed-time features.

Acoustic features (fixed, no search): log mean absolute amplitude, log RMS,
central excess kurtosis clipped [-10,100], log recent/early quarter-window energy
ratio, and peak/RMS. Compute chunkwise moments without loading 1.2GB at once.
No test-run normalization. These summaries are a cheap Stage 0 proxy, not a new
foundation model or a proof that all latent waveform information was tested.

Comparators, identical windows/cycles:
1. Frozen source median cycle period minus elapsed time, clipped at zero.
2. Online renewal: median of up to five already completed local cycles minus
   elapsed time (source-training median fallback before any local interval exists).
3. Mechanical/loading control: elapsed time, current mu, past 256ms mu slope,
   mu change since previous annotated failure, and past-cycle period estimate.
4. AE-only model (five AE summaries).
5. Mechanical+AE model, paired against the mechanical-only control.

For learned arms use RandomForestRegressor(n_estimators=100, max_depth=4,
min_samples_leaf=25, max_features=1.0, random_state=0, n_jobs=1). No parameter sweep,
no validation-guided changes before reporting the fixed cross-run test.
Model training and any fitted statistics use source training cycles only.

Primary score = mean of per-cycle mean absolute TTF errors (seconds). Report
per-cycle errors, every prediction, counts and elapsed/mean-period controls.
Bootstrap paired cycle-level error improvements (10,000 resamples, seed 0);
windows are not independent experiments. Require improvements over both renewal
and loading controls, consistent validation and cross-run signs, before considering
an Earth-transfer follow-up. A small/no improvement kills this cheap representation,
not the entire modality. Record inconclusive results when cycle counts limit power.

## Local durability and execution

Root: data/eval/research/lab_transfer_stage0/.
Raw release files remain under raw/, exact metadata zenodo_7101628.json,
source paper/code/license under sources/. downloads.jsonl retains URL, local path,
SHA-256, bytes and timestamps. Large downloads resume to .part files and must
match both Zenodo expected bytes and MD5 before promotion. Partial/failing bytes
and curl logs are retained. Reusable code: scripts/research/lab_transfer.py.
No GPU or paid-provider work is required for Stage 0.

## Executed result — negative for the cheap acoustic representation

All seven release files were downloaded and verified (1,651,209,080 bytes total).
Acoustic fetching needed bounded HTTP ranges; direct transfers and 16 MB ranges
were repeatedly cut by the server, and 1 MB ranges with resume succeeded. Every
failed range response, partial file and curl log is retained under
`raw/p4581_seismic_data_3mpa_stepup.hdf5.ranges/`.

Prepared frames (complete cycles only, no cross-split leakage):
- train 5,261 windows / 30 cycles; validation 3,504 / 14; cross-run test 2,826 / 16.
- Acoustic/mechanical clocks differ by at most 0.00012 s (float32 quantization).
- p4677 AE 600,000×512×1; p4581 AE 200,000×512×1, matching the 512-sample/ms contract.

Target: seconds to the next annotated failure (mean per-cycle absolute error):

- Validation: loading 3.403 s, acoustic-only 3.493 s, joint 3.454 s,
  renewal-fixed 3.957 s, renewal-online 3.430 s.
- Cross-run test (p4581): loading **2.483 s**, acoustic-only **4.170 s**,
  joint **3.055 s**, renewal-fixed 2.052 s, renewal-online **1.976 s**.

Paired cycle-level differences (joint minus control, 10,000 bootstrap resamples):
- joint vs loading, validation: −0.051 s, 95% CI [−0.151, +0.049] — no gain.
- joint vs loading, cross-run test: **−0.572 s**, 95% CI [−1.228, +0.178] — no gain.
- joint vs renewal-online, cross-run test: −1.079 s, CI [−1.628, −0.431] — worse.

Interpretation: these five fixed acoustic summaries add nothing beyond the
mechanical/loading state, and the learned arms lose to a simple online
inter-cycle-period baseline. That last point is a strong negative: a model with
more inputs did worse than subtracting elapsed time from the median of the past
five local cycle periods.

Limits of the claim:
- Kurtosis saturated at the +100 clip for most windows (heavy-tailed AE), so one of
  five features was nearly constant — a weak representation, not a strong test.
- Only 16 test cycles and 30 training cycles; the intervals are wide.
- Mean-per-cycle MAE weights every cycle equally but ignores within-cycle
  weighting choices; a different aggregation could shift magnitudes, not the sign.
- This is a lab granular-fault analogue with annotated slips, not natural
  earthquake prediction, and it is not the published transformer reproduction.
- The author code fits scalers on test data; we did not, so our numbers are not
  directly comparable to that paper's reported performance.

Named consequence: do not escalate this lab-AE summary path to a deep model or to
an Earth transfer test on the strength of this representation. A future retry would
need a genuinely different representation (raw latency/waveform statistics or
unsupervised learned embeddings), pre-registered against these baselines.

Artifacts: `data/eval/research/lab_transfer_v2/` (prepared frames, fitted models,
per-cycle errors, per-window predictions, results.json), `lab_transfer_v1/`
identical earlier run, `lab_transfer_stage0/` raw release and download manifests.
Reproduce:

```
.venv/Scripts/python.exe scripts/research/lab_transfer.py --out data/eval/research/lab_transfer_v3
.venv/Scripts/python.exe -m pytest tests/test_lab_transfer.py -q
```
