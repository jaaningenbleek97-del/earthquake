# GRACE directional-gradient replication v1 — execution record

## Scope

User authorized an actual numerical test after the intake. Start with retrospective replication of the Panet et al. 2022 Tohoku case (DOI 10.1029/2022JB024542); do not call it prospective prediction or an untouched holdout. First establish the published detector and independent-solution agreement, not a new neural model. Exact gravity coefficients and original publication vintages are still being located. No Earth-data result exists at this checkpoint.

Important correction/clarification to the intake: GRACE itself is already present in the program. Live inspection found `csr.grace` **109 raw rows**, observed 2016-01-01 through 2026-06-01, and **37 GRACE-derived feature columns** in the daily feature matrix. The existing connector reduces mascons to equivalent-water-height regional means with an assumed 60-day availability delay. This experiment concerns different products and directional, multiscale gradients; it must not be described as the first GRACE ingestion or a repeat of those regional means. Existing data/models/cards were not changed.

## Original scientific implementation obtained

Figshare article https://api.figshare.com/v2/articles/20255679
Title: Calculation of gravity gradients at different spatial scales in rotated spherical frames.
License: CC BY 4.0; retain attribution to Isabelle Panet and the cited Metris/Balmino routines as supplied in source.
Archive: https://ndownloader.figshare.com/files/36204678
Local: `data/eval/research/gravity_replication_v1/raw/Multiscale_GravityGradients.tar`
Size **125440 bytes**, checked against Figshare metadata; MD5 **7f38489b1ca03d1c6df9c48cbff04cea** verified.
Original extracted files preserved in `authors_code/`.

The authors' original Fortran implementation avoids approximating their gradient calculation with a generic regional average. The code provides the multipole filter, scale conversion, harmonic derivatives and rotated spherical frames. It does not by itself provide all temporal/statistical analysis of the 2022 paper or the required gravity input history.

## Local compiler/build

There was no Fortran compiler on PATH. Downloaded a portable compiler into this experiment only; no global installation or PATH change:
- w64devkit v2.11.0, 68801240-byte official GitHub release asset.
- Expected/published and actual SHA-256: `54c2bb9962e8a30c8270e34c5efc3d5fee579f53087fa7d435b95fbba2af7b2b`.
- Release JSON, installer/archive, curl log and extraction log retained locally.
- `compile_command.json` records source order/flags, including `-O2 -fallow-argument-mismatch`.
- **Compilation succeeded, exit 0, no compiler diagnostics.**

Original code remains untouched. `engine_src/` is a separate working build copy; its only source change so far bounds the output grid to latitude 30–50 N, longitude 130–155 E, retaining 0.5-degree sampling. This is a regional engineering build, not the paper's complete global significance/control analysis. The executable is `engine_src/AnalyseReplication.exe`.

## Executed synthetic engineering check

`smoke_zero/` contains complete input coefficients and stdin, executable stdout/stderr, all output fields and verification JSON.
- Degree-0 geoid coefficient 1 metre; all degree-1 and degree-2 coefficients zero.
- Multipole order 3, scales 1200 and 1400 km, rotation step 5 degrees from 0 to 90.
- The wavelet eliminates degree 0; every physical output must therefore be finite zero.
- **Executed exit 0**, 38 output grids, each 2091 rows and 12 columns.
- All physical columns are finite and exactly zero; verification passed.

This validates executable plumbing and the zero-field behavior only. It is not an earthquake experiment, planted-precursor recovery, validation of every derivative, or evidence for/against the gravity hypothesis. Nonzero analytic/linearity tests and real coefficient ingestion are still required. Do not fabricate coefficients or replace missing months with zero.

## Product/analysis requirements retained

The positive paper uses GRGS03 (degree 80) and CSR06 (degree 96), DDK6 on CSR, azimuth sets 20–55 and 60–85 degrees, independent atmosphere/ocean-dealiasing variants, seasonal terms fitted January 2003–December 2009, and a series ending February 2011. CSR is assessed using the degraded Az2 route; do not silently apply the GRGS optimal combination to it. Follow source sections 2–5 before claiming a faithful full replication.

A post-2011 reprocessed field remains retrospective even if its observations precede the mainshock. Exact release/subversion, missing months, low-degree replacements, dealiasing model and first-availability evidence must be recorded for each input. A regional reproduction cannot establish global uniqueness; an independent-processing comparison cannot establish a calibrated forecast. Further numerical results must be appended, not overwrite prior runs.

## First real-data reconstruction completed

The zero-field checkpoint above is superseded in execution scope, not rewritten.
Both processing-centre reconstructions have now run on real gravity coefficients:

- GRGS RL03-v3: 96 months from January 2003 through February 2011, degree/order 80.
- CSR RL06: the same 96 nominal months, degree/order 96, DDK6-filtered by ICGEM.
- Both have 83 training months through December 2009; June 2003 and January 2011 are absent.
- GRGS February covers February 1–28; CSR covers February 8–28. These are not identical observation windows.
- Original Fortran mathematics; a separate build uses a 49-point regional grid (34–46 N, 138–150 E, 2-degree spacing), scales 1200 and 1400 km, rotations 0–90 degrees in 5-degree steps.
- All 38 output grids per month/source were reconstructed and checked. The regional reconstruction is not the paper's global uniqueness/significance analysis.

Data access was exercised, not just discovered. The public GRGS monthly archive
contains 153 files; the CSR DDK6 bulk archive contains 163. An initial four-thread
CSR individual-file collector obtained 18 of the requested 96 files and was then
rate-limited (HTTP 429); all responses/errors were retained. After a quiet period,
one bulk download succeeded (20,965,264 bytes), and all 96 needed months parsed
successfully. Use the bulk route instead of repeating the individual-file sweep.

### Processing and exact numerical results

Before the linear spatial transform, subtract each centre's 2003–2009 coefficient
mean (83 months), preserving the mean and all original coefficients. CSR's radius
and GM are converted to the original code's reference constants. Each centre's
offset, linear trend, annual, semiannual and 161-day components are fitted on
2003–2009 only. Different source permanent-tide conventions have static per-centre
means removed; additional paper-specific low-degree replacements have not been
reproduced. Az1 is an equal average of rotations 20–55 degrees; Az2 averages 60–85.
For the endpoint diagnostic, subtract a trailing 12-calendar-month residual mean
with at least 10 observed months. Missing January is not interpolated or zero-filled.
This is an endpoint approximation, not the full published temporal/global detector.

At the **published reference point 142 E, 44 N**, February 2011 fast residuals in
**milli-Eotvos (mE)** are:

- 1200 km, Az2 (the relevant CSR degraded route): **GRGS +0.0433646585**, **CSR +0.0433878672**.
- 1400 km, Az2: **GRGS +0.0380904719**, **CSR +0.0349336225**.
- 1200 km, Az1: GRGS +0.0533228433, CSR +0.0458209628 (CSR Az1 is diagnostic only, not the paper's prescribed CSR route).
- 1400 km, Az1: GRGS +0.0488136806, CSR +0.0336867461 (same diagnostic limitation).

The February endpoint is the largest positive AND absolute 1200-km Az2 residual
among the 79 observed months July 2004–February 2011 in both solutions at this
fixed point. This is **descriptive**, not a p-value, untouched holdout, global
uniqueness result or measured warning skill. The point and case come from an
already-published retrospective study. Across all 96 months, 1200-km Az2 residual
correlation is 0.573713; over the 13 later months (2010–February 2011, January
missing) it is 0.848830. The later correlation is not a prediction score.

**Interpretation:** the positive lobe at this reference point is reproduced by
both independently processed solutions under this limited recipe. Do not claim
that the entire precursor fails to reproduce, or that the new negative paper
means the positive lobe cannot exist. Conversely, two processing centres use the
same satellites and share environmental signals: agreement does not establish a
tectonic cause, a full dipolar precursor, or forecast value. Water/ocean controls,
the negative lobe, global/placebo regions and other earthquake/non-earthquake
periods remain necessary. Neither release existed in 2011, so this cannot be
counted as a forecast that could have been issued then.

### Verification and audit trail

- Real-field tensor traces are below 1e-18 E at the January 2003 pilot; rotation preserves squared Frobenius norm to better than 5e-22. These check harmonic/rotation plumbing, not geophysical attribution.
- Negating real January-2003 anomaly coefficients reverses all signed physical outputs in all 38 grids exactly (maximum inversion error 0); original inputs and this negative-input run are retained.
- Tests cover both coefficient formats, missing/duplicate/nonfinite rejection, exact-byte cache/provenance, the real 11-column rotated versus 12-column unrotated layout, and train-only nuisance fitting with a planted post-training change and future-mutation check.
- The original pilot assertion expected 12 columns at every rotation and failed. Source inspection established that only the zero-rotation output includes the extra gradient-norm column; the reader and offline regression test now cover both layouts. No scientific output was invented or discarded to satisfy that assertion.
- Source-discovery downloads and transcript were copied from transient scratch into `discovery_archive/` under the checkout. This is an audit archive, not imported active conversation history.

Main artifacts: `grgs_inputs.npz`, `csr_inputs.npz`, both `*_run_plan.json`, both
`*_execution_result.json`, `runs/{grgs,csr}/`, and `analysis_v1/` (source fields,
fitted nuisance coefficients, per-point comparison CSV, full results and rarity
JSON, chart). Reproduction commands are preserved in the experiment's
`*_command.json` files. The standalone format/cache/nuisance helpers are
`scripts/research/gravity_replication.py`; offline tests are
`tests/test_gravity_replication.py`. The current corrected chart is
`analysis_v1/reference_point_comparison_v2.png`; the earlier unmarked version is
retained. No daily card, frozen model, issued record or schedule was changed.

Final verification for this version:
- **Full checkout suite: 582 passed in 431.11 seconds**; complete log retained as `tests_full.log`.
- Independent replay reloads the original Fortran text grids, recomputes Az2 averages and fits nuisance terms using a pseudoinverse rather than the saved model helper. All four headline endpoint values agree within **2.1e-17 mE**; `analysis_v1/independent_replay.json` records the comparisons.
- Both GRGS and CSR reconstruction processes exited 0, each with 96 verified monthly outputs.
