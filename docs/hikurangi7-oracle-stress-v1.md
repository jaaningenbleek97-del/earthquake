# Hikurangi M5+ / 7-day synthetic-detection stress test v1

**Status:** research-only meta-diagnostic. Conditional detector sensitivity, **not** forecast
validation and **not** evidence for a physical precursor. Changes no frozen artifact.

- Script: `scripts/research/hikurangi7_oracle_stress_v1.py`
- Tests: `tests/test_hikurangi7_oracle_stress_v1.py` (19 hermetic tests; red/green receipts in the data dir)
- Protocol: `data/eval/research/hikurangi7_oracle_stress_v1/protocol.json` / `protocol.md`
- Results: `results.json`, `summary.md`, `metrics.csv`, `nonoverlap_grid.csv`
- Run: ~52 s (well under the 3-minute check budget); no network; no scheduled job touched.

## Why this test exists

The v2 detection-power oracle (`detection_power_v2.py`) established an internal software-power
conditional: a noiseless, positive, fixed-lead (`L = 14 d`), fixed-width (`FWHM = 7 d`) Gaussian bump
injected before every kept mainshock is recovered by the standing `refute_edge` battery. The review
(`local_earthquake_tests_review_reply.md` §3.2) identified four idealizations that make even the
converse upper-bound claim unsafe:

1. non-causal thinning of overlapping events (41.3% of Global develop mainshocks dropped);
2. 100% prevalence and a fixed 14-day lead;
3. blindness to negative polarity (`auroc < 0.5` is labelled `"inverted"` and refuted);
4. rank AUROC reported without calibration, proper scores, or rare-event base rates.

This v1 stress test isolates those dimensions for a **fixed target**, not a candidate score:
**Hikurangi M5.0+, 7-day label `7_hikurangi_y`, 1964–2026 v2 tape**. It asks how a simple causal
7-day detector degrades under realistic timing, polarity, and incomplete coverage, and whether
overlap handling changes the answer.

## Design in one paragraph

Anchors are the actual `observed_at` times of the v2 declustered Hikurangi M5+ mainshocks, floored
to the UTC day and split into develop (≤2008) and later (2009+). Before any score, the script writes
and hashes the anchor CSV, a per-event assignment CSV (lead, width, sign, present/missing), and the
control-anchor CSV; the run reads those files and never re-draws. Every kernel is strictly pre-event
(no mass on or after the event day) and never wraps. The detector is a causal z-score of the trailing
7-day mean: at issue day `t` it uses carrier days `[t−7, t−1]` only, so the score is available at the
start of the day and is strictly prefix-invariant. Headline overlap handling is causal superposition;
a fixed ±5σ cap is reported; the v2 greedy-drop rule is reported only as a reference. Proper scores
use a sign-constrained, base-rate-anchored calibration fit on ≤1986 and evaluated on 1987–2008
(plus 2009+ report-only).

## Headline results

Develop-era AUC (signed detector unless stated), 143 develop event days, 7-day base rate 5.91%:

| condition | 1σ | 2σ | 4σ |
|---|---|---|---|
| ideal (lead 6 d, FWHM 3 d, 100% coverage, +) | 0.737 | **0.899** | 0.978 |
| timing jitter (lead 3–9 d, FWHM 2–4 d) | 0.699 | 0.834 | 0.915 |
| 40% events missing | 0.633 | 0.738 | 0.789 |
| jitter + 40% missing | 0.608 | 0.692 | 0.746 |
| negative polarity (signed detector) | 0.218 | 0.088 | 0.021 |
| negative polarity (two-sided detector) | 0.657 | 0.840 | 0.957 |
| mixed sign 70/30 (signed) | 0.574 | 0.646 | 0.683 |
| mixed sign 70/30 (two-sided) | 0.620 | 0.819 | 0.951 |
| long lead 10–20 d | 0.509 | 0.536 | 0.558 |

Sensitivity curves at 2σ:

- **Coverage** (1.0 → 0.2): 0.899 → 0.802 → 0.723 → 0.603 → 0.569.
- **Lead jitter σ** (0 → 1 → 2 → 4 d): 0.899 → 0.882 → 0.840 → 0.755.
- **Positive-sign fraction** (1.0 → 0.7 → 0.5 → 0.0): signed 0.899 → 0.620 → 0.435 → 0.088;
  two-sided 0.813 → 0.840 → 0.842 → 0.840.

### What the numbers say

- **Prevalence and timing matter more than the ideal-case AUC suggests.** At 2σ the ideal detector
  reaches 0.899, but 40% missing coverage drops it to 0.738 and jitter+missing to 0.692. At 1σ the
  ideal AUC is 0.737, yet the Brier skill at the headline calibration slope is only 0.004.
- **One-sided detection is not polarity-robust.** The signed detector collapses under a negative
  precursor (0.088 at 2σ, 0.021 at 4σ), exactly the `refute_edge` failure mode. A two-sided detector
  recovers it (0.840/0.957), but not free: at 2σ two-sided is 0.840 vs 0.899 ideal, and its proper
  skill is lower because `|z|` loses sign information.
- **A 7-day target cannot use a 14-day lead.** Long-lead precursors (10–20 d) sit mostly outside the
  decision window: 0.558 at 4σ, close to the null. The residual is consistent with the 10–13 d part of
  the range that still enters the 7-day trailing window; the ≥14 d part contributes little.
- **Greedy non-overlap thinning is not neutral.** At the ideal shape the v2 rule drops 10.5% of
  develop events and lowers AUC from 0.899 to 0.868 at 2σ (gap 0.0304); at FWHM 10 d it drops 23.1%.
  The non-overlap grid is identical across lead rows because a common lead shift cancels in pairwise
  overlap; the drop rate is driven by width and event spacing. The ±5σ cap is not binding here and
  matches superposition.
- **Rank recovery is not proper-score skill.** Ideal 2σ: AUC 0.899, Brier skill 0.024 at slope 0.5
  (range 0.006–0.162 across slopes 0.25–2.0). Ideal 1σ: AUC 0.737, Brier skill 0.004 (range −0.003
  to 0.045). Ideal 0.25σ: AUC 0.540 but Brier skill −0.010. Calibration-slope sensitivity is larger
  than the AUC suggests, and the early-era base rate (4.59%) is below the holdout base rate (7.29%),
  which makes the proper-score benchmark conservative rather than generous.
- **Negative controls are null.** Clean carrier, season-matched random anchors, +365 d placebo, and
  a strictly post-event injection all sit at AUC 0.45–0.47 with circular-shift p 0.95–0.995; the
  future-only (2009+) injection leaves the develop AUC exactly equal to clean (delta 0.0). The
  prefix witness is exact: max |z_prefix − z_full| = 0.0 and post-event injected mass = 0.0.

## Relation to v2 and the review

This test does **not** rerun or modify `detection_power_v2.py`. It independently re-implements the
event-time injection on the same v2 anchors and target tape label, then stresses the dimensions the
review flagged:

- v2 injects one positive bump at a fixed `L = 14 d` before every kept event. For a **7-day** target,
  this places most of the signal outside the decision window; our long-lead row quantifies that
  mismatch (0.558 at 4σ).
- v2's `refute_edge` treats `auroc < 0.5` as `"inverted"` and refutes it. Our signed/two-sided split
  shows that a negative precursor has 0.021 signed AUC at 4σ but 0.957 two-sided AUC: the signal is
  detectable, but not by a one-sided positive-only battery.
- v2 evaluates on a pairwise-disjoint subset after dropping 41.3% of Global events. For Hikurangi at
  the 7-day shape the drop is 10.5% and the AUC cost is 0.030 at 2σ; the direction is the same
  (thinning changes the estimand), even though the magnitude is smaller.
- v2 reports AUROC on the develop era and later-era AUROC report-only, but no proper scores. Our
  proper-score columns show why an AUC of 0.737–0.899 can coexist with Brier skill near zero and
  strong calibration-slope sensitivity.

## Limitations

- Synthetic white-noise carrier, one fixed seed; no real geophysical observable is used. An AR(1)
  robustness check was deliberately left out of this small run.
- One region, one magnitude floor (M5.0), one horizon (7 d), 143 develop events. AUC CIs reflect
  sampling noise in the label set, not model uncertainty.
- The detector is a deliberately simple causal trailing-mean z-score, not a fitted model; this is a
  stress test of detection mechanics, not a candidate architecture.
- Calibration is sign-constrained and base-rate-anchored on ≤1986; it is not a deployment
  calibration. The holdout base rate is higher than the calibration base rate, so Brier skill is
  conservative.
- The control-null rule uses a circular-shift p-value because a single carrier realization can sit
  at AUC 0.468 by chance. This is a control-power choice, not a signal threshold.

## Revision / control receipt

The first scored run (rev1) had a defective random control: it sampled "random" anchors from the pool
of actual develop event days by month, so the control was signal-aligned. P8 caught it. Rev1 is kept
as `protocol_rev1_bad_control.json`, `protocol_rev1_bad_control.md`, `control_anchors_rev1_bad_control.csv`,
`results_prerevision_controlfix.json`, `summary_rev1_bad_control.md`, and `metrics_rev1_bad_control.csv`;
none of its scores is used. Rev2 samples non-event calendar days, adds the circular-shift null, and
re-drew the per-event assignments because the corrected sampler consumed a different RNG stream. No
threshold, amplitude, anchor, or assignment was chosen using rev1 scores; every rev2 cell is reported.
The amendment is recorded in `protocol.json` and `protocol.md`.

## Reproduce

```bash
cd C:/Users/User/earthquake
.venv/Scripts/python.exe -m pytest tests/test_hikurangi7_oracle_stress_v1.py -q
.venv/Scripts/python.exe scripts/research/hikurangi7_oracle_stress_v1.py --emit-protocol --force-protocol
.venv/Scripts/python.exe scripts/research/hikurangi7_oracle_stress_v1.py --run
```

A re-emit would re-draw the assignments (same seed, but RNG stream order matters) and therefore
change the cell values; the frozen CSVs in `data/eval/research/hikurangi7_oracle_stress_v1/` are the
authoritative artifacts for the results reported here.

## Reading

Use this as a **bound on conditional detection mechanics**: it tells you how quickly a simple causal
detector loses rank and proper-score skill as coverage, timing, and polarity depart from the oracle
ideal. It does not tell you that any real precursor exists, that any real observable carries it, or
that a forecast would beat climatology. No card, model, strategy, or claim is upgraded by these
numbers.
