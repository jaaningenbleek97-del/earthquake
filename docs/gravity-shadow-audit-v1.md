# GRACE shadow audit v1 — why the December 2026 issue fired 88 of 89 sites

Research audit of the frozen GRACE Follow-On shadow issue
`data/eval/research/gravity_shadow_v1/issues/2026-12.json`. It scores no earthquake
outcome, writes no issue and changes no live card, model, ledger or schedule. The
issue remains frozen and still matures at `2027-03-01T14:56:03Z`.

## Provenance checked before diagnosing

| item | stored | checked against | result |
|---|---|---|---|
| issue file | `e8a4c2cf…70aebf` | file bytes | match |
| scorer `scorer_sha256` | `af84d0f4…2047b8a` | `scripts/research/gravity_shadow.py` worktree bytes | match |
| protocol `locked_protocol_sha256` | `0d294f00…82ba086` | `git show HEAD:docs/gravity-shadow-v1.md` | match (the worktree doc has an uncommitted wording edit, so the worktree hash does **not** match — the lock is the HEAD blob) |
| frozen calibration | `899185f9…01e466c` | `gravity_ocean_control_v1/replay_v3/maps.npz` | match |
| baseline catalog | `c00546bf…2751e98` | `gravity_broad_v1/panel/catalog.parquet` | match |

The issue carries 48 inputs (12 months × 4 streams), all with successful 200 receipts
and matching digests, and a full 12-month prefix. **Missingness is not the cause**:
0 prefix months are absent and 0 score cells are NaN.

The audit reconstructs the issued map from the archived tensor fields and reproduces
all **103/103** stored station scores to 1e-9 before interpreting anything.

## Finding — the alarm map is an input-scale and nuisance-extrapolation artifact

### 1. The historical field archive is not differenced

Every archived **GSM** coefficient file after the first month contains the **absolute**
monthly gravity field (degree 0 = 1.0, C20 = −4.842e-4), not the difference from the
2018-06 origin. The GAD ocean files stay near 3e-10 either way because their static term
is zero. The origin file is all zeros for all four streams. The cause is an aliasing bug
in `gravity_broad_fields.native_plan`: `origin` is a view of the first product's
coefficient array, and the in-place `coeff[:, 2:] = coeff[:, 2:] - origin` zeroes that
same buffer on the first iteration, so the origin becomes zeros and every later GSM
month is written undifferenced.

| scale | 2018-06 | later archive months (2021-12; 2025-10…12) | newly synthesized 2026 months |
|---|---|---|---|
| spatial mean (mE) | 0 | +29.53 | ~0 (−8.8e-5 … +9.3e-5) |
| spatial sd (mE) | 0 | 227.42 | 0.102 … 0.115 |
| month-to-month sd (mE) | — | 0.025–0.028 | 0.025–0.037 |
| step across 2025-12 → 2026-01 | — | mean −29.53, sd 227.43, max cell 1 255.9 | — |

The real time-varying signal is **0.025–0.12 mE**. The archive carries a 227 mE static
offset on top of it, and the 2018-06 month is a degenerate zero field. The prefix
boundary itself steps by −29.53 mE in the spatial mean and 227.43 mE in sd.

### 2. The nuisance fit extrapolates the corrupted scale

The scorer refits `nuisance_design` (intercept + linear trend + three annual/semi-annual
harmonics) on 40 archive months that include the zero month and the static offset.

| fit | residual sd at the 2025 months (mE) |
|---|---|
| intercept only | 5.68 |
| intercept + trend | 52.6 – 54.4 |
| full design (issued) | 32.9 – 51.3 |

The spurious linear trend is 7.97 mE/yr (1σ map; mean 1.04) and its extrapolation from
the fit centroid to 2026-09 contributes **50.6 mE (1σ)**, mean +6.57 mE. The seasonal
columns absorb another 6–10 mE. So even before the 2026 mismatch, the trend extrapolation
alone is ~5× the frozen ±9.7 mE alarm threshold.

### 3. The 12-month window straddles two incompatible baselines

The 2026 products were synthesized with a **correct** origin subtraction, so their
amplitude is 0.10–0.12 mE with zero mean — roughly 2 000× smaller than the archive's
static offset. The issued 12-month prefix therefore mixes three undifferenced 2025
months with nine correctly differenced 2026 months.

| term | sd at 2026-09 (mE) | cells beyond frozen bounds |
|---|---|---|
| six-month endpoint r6 | 16.73 | 2 486 / 2 520 |
| twelve-month endpoint r12 | 68.95 | 2 518 / 2 520 |
| four-way `agree(combine(...))` | — | **2 486 / 2 520 (98.65 %)** |

The four streams are not independent confirmations: at the endpoint their maps have
pairwise correlation **1.000000** and identical sign at 99.96 % of cells, so the
four-way gate behaves as a single stream. The frozen bound widths are 19.33 mE (6m) and
22.14 mE (12m), i.e. ±9.66 and ±11.07 mE — far inside the artifact amplitude. Result:
**88 of 89 covered stations alarm** (88 of the 103 frozen sites).

### 4. Counterfactual: re-reference every month to the same origin

The audit re-synthesizes the 2018-06 origin for all four streams from the archived
products with the archived engine (no downloads; ~2 s per stream), subtracts it from
every historical month, refits the same 40-month nuisance design and recomputes the
same 6/12-month 95 % bounds.

| quantity | issued | coherent reconstruction |
|---|---|---|
| 6m bound width | 19.33 mE | 0.035 mE |
| 12m bound width | 22.14 mE | 0.038 mE |
| r6 / r12 sd | 16.73 / 68.95 mE | 0.031 / 0.033 mE |
| four-way cells | 2 486 / 2 520 | 474 / 2 520 (honest bounds), **0** with the locked bounds |
| station alarms (covered sites) | 88 of 89 | 21 of 89 (honest bounds), **0** with the locked bounds |

So the issued 88/89 is not a property of the gravity field. Even the most alarm-prone
coherent reconstruction gives 21 covered station alarms, and the locked thresholds
give zero.
The counterfactual is a diagnostic, not a reissue, and is not a substitute outcome.

### 5. Secondary checks that are real but not the cause

- **Centered calibration vs endpoint scale.** The frozen convention calibrates on
  centered 6/12-month spans; endpoint residuals are trailing spans. Recomputing both on
  the same residuals gives centered widths 19.33/22.14 mE and trailing widths
  28.88/26.15 mE. Endpoint-style calibration is *wider*, so this convention would reduce
  alarms, not create them. It is a 1.2–1.5× effect against a ~2 000× scale mismatch.
- **Missingness and padding.** The 12-month prefix is complete (0 absent, 0 NaN). The
  40-month calibration series has 3 absent calendar months (2018-08, 2018-09, 2019-02);
  9 of 38 six-month and 9 of 32 twelve-month calibration spans contain a gap and rely on
  the `count >= width−1` tolerance. This weakens the calibration but does not saturate it.
- **Equal-alert budget is degenerate.** 88 alerts over 89 covered sites is 98.9 % of the
  universe. Ranking the catalog prior and taking the same 88 leaves one covered site
  out; the boundary tie is 34 stations with prior count 0 competing for 33 slots. The
  later equal-budget comparison can differ from the catalog prior at essentially one
  station, so it has almost no discriminating resolution even when matured.

## Consequence and handling

- Do **not** read 88/89 as a saturated forecast, a real anomaly, or evidence for the
  detector. It is a pipeline artifact of the recorded issue.
- Keep the issue frozen. It may still be matured and scored later with
  `gravity_shadow_score.py` for the record, but the result must be labelled
  non-informative and must not be pooled into skill estimates.
- Any future issue needs a **single field baseline**: either all months differenced to
  the same origin before the nuisance fit, or all months absolute. Add a pre-issue
  regression guard on the 12-month prefix: per-stream spatial mean and sd must be
  continuous across adjacent months (the archive shows a 29.5 mE mean / 227 mE sd step,
  the coherent series ~0.1 mE), and the degenerate 2018-06 zero month must be excluded
  from any fit.
- Report the effective number of independent streams. With correlation 1.0 across the
  four maps, “all four agree” is one measurement.
- The frozen protocol is not redesigned here. A repaired baseline is a new version with
  its own pre-registration; it must not overwrite this issue or its protocol hash.

## Offline later scoring utility

`scripts/research/gravity_shadow_score.py` implements the locked later comparison:

- **Maturity gate.** Refuses unless `now >= window_ends`; writes nothing on refusal.
  Running it against the real issue on 2026-12-02 prints
  `REFUSED: outcome window has not ended (ends 2027-03-01T14:56:03.751456+00:00)`,
  exits 3 and creates no output.
- **Catalog provenance.** Requires the catalog file’s SHA-256 to match a manifest entry,
  the entry’s coverage window to include the whole issue window, and no observation
  timestamp after the receipt’s `finished_at`. Explicit boolean `v2_main`, depth and
  magnitude columns are mandatory; an unlabelled raw event feed is not a substitute.
  No download path exists in the tool.
- **Frozen assignment.** Each v2 mainshock (M7.5+, depth ≤ 70 km, strictly after
  `issued_at` through `window_ends`) is assigned to the nearest of the 103 frozen
  stations within 500 km **before** the mask. If that station is masked, the event is a
  coverage gap and is not reassigned; beyond 500 km it is `no_station`.
- **Distinct events, not station-events.** Hits are distinct event ids; duplicate ids
  count once. False alerts are covered alarm stations with no assigned qualifying event.
  Coverage gaps and unassigned events are reported separately.
- **Equal budget and ties.** The catalog-prior baseline ranks covered sites by
  `catalog_rank_rate` descending with a station-id tie-break and alerts the same number
  as the gravity alarm set. The report states the boundary rate, tie-group size, slots,
  and the expected boundary hits under uniform random tie-breaking, so a deterministic
  choice is never mistaken for skill.
- **Immutable output.** `score.json` is written once (`FileExistsError` on overwrite).

## Reproduce

```
.venv/Scripts/python.exe scripts/research/gravity_shadow_audit.py
.venv/Scripts/python.exe -m pytest tests/test_gravity_shadow_audit.py tests/test_gravity_shadow_score.py
.venv/Scripts/python.exe scripts/research/gravity_shadow_score.py \
  --issue data/eval/research/gravity_shadow_v1/issues/2026-12.json --now 2026-12-02T00:00:00+00:00
# -> REFUSED, exit 3, no output directory created
# after 2027-03-01 (matured), add:
#   --catalog <later-vintage-catalog> --manifest <provenance.json> --out <new-dir>
```

## Independent methods review (synthetic, packet only)

Antigravity's Neon Orchestrator reviewed a synthetic analogue, not the checkout
(conversation `8fc7986f-9186-4536-aa3f-073b2d26f291`). It distinguished truly
shift-invariant calculations on an internally consistent later segment from the
nuisance fit that included the anomalous zero month. The latter must be refit on
coherent fields. It recommended independently calculating `Ct - C0` for one
archived and one recent month and comparing both to their saved coefficients,
then checking continuous scores at nonsaturated alert budgets. The supplementary
readback (`verify_native_origin.py`, `native_origin_verification.log`) did that
coefficient check on checksum-verified CSR GSM bytes: the December 2025 stored
error is the origin to within 1.62e-27 (max absolute), while the January 2026
stored coefficients match `Ct - C0` exactly. The packet and receipt are saved in
`data/eval/research/gravity_shadow_audit_v1/methods_review/`.

Artifacts: `data/eval/research/gravity_shadow_audit_v1/audit.json` (all numbers above,
including the counterfactual input manifest and engine hash), `counterfactual/` (the four
origin coefficient files, field outputs and verification receipts), `tests_red.log`,
`tests_green.log`, `execution.log`, `score_gate.log`.
