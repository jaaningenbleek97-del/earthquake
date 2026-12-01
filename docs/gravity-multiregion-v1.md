# GRACE multi-region challenge v1 — fixed extraction protocol

## Scope and status

User authorized testing the existing global coefficient data across earthquake and quiet periods, with NZ transfer separate. This is **retrospective exploratory research**, not an untouched holdout, not an operational warning and not a complete replication of Panet's directional/global detector. Prior Tohoku/Maule cases are excluded from the independent challenge. The target history is known; fixing the following recipe before regional computation is not a claim of outcome-blind preregistration.

No live pipelines, frozen recipes/models, issued cards, ledgers or schedules may change. Reuse original archives and the locally retained original author Fortran and portable compiler from `gravity_replication_v1`; preserve that experiment unchanged. All new inputs, plans, source copies, binaries, field outputs, tests and scoring records go under `data/eval/research/gravity_multiregion_v1/`.

## Fixed geometry, not event-centred extraction

Nine equally spaced geographic points (3 latitude by 3 longitude) in each bounding box:
- Japan: 30–46 N, 130–150 E.
- Kurils: 46–56 N, 146–162 E.
- Sumatra/nearby Indian Ocean: 10 S–8 N, 90–110 E.
- Chile: 45–15 S, 80–65 W.
- Solomons/Santa Cruz: 15–3 S, 150–170 E.
- Tonga/Samoa: 30–12 S, 178–168 W.
- NZ transfer: 48–33 S, 165–180 E.

Event membership will use half-open bounds to avoid boundary double counting.
These boxes are not exhaustive global coverage, and their choice is geographic,
not inferred from where a gravity anomaly is largest. Never move grid points to
an earthquake epicentre after inspecting results.

## Fixed field extraction

Read all local GRGS RL03-v3 d/o80 fields January2003–May2016 and CSR RL06 d/o96 DDK6 fields January2003–June2017. Preserve actual start and exclusive end dates from filenames, not nominal month alone. The CSR-only extension is retained to make an explicitly secondary NZ test including the late2016 period possible; the primary dual-centre comparison stops at the common GRGS coverage.

Normalize GM/radius to the author reference, subtract each source's fixed 2003–2009 coefficient mean, and retain raw coefficients, mean, metadata and input hashes. Compile separate author-code copies for each fixed box; only six grid configuration constants may change. Extract scales 1200 and1400km, azimuths 0 and90 degrees. Primary scoring will use **1200km only**; retaining1400km is not permission to select it after outcomes.

Use the three horizontal tensor components T(theta,theta), T(phi,phi), T(theta,phi) from the unrotated output. This makes possible a rotationally invariant anomaly-energy proxy: Frobenius magnitude after temporal nuisance removal, not a handpicked directional lobe. It deliberately sacrifices Panet's full dipolar/directional specificity. A null for this proxy must not be reported as disproving all gravity precursors or the exact published detector.

## Proposed scoring, subject to read-only methods review before execution

- Nuisance terms fit only January2003–December2009: offset, linear trend, annual, semiannual and161-day terms, using actual observation midpoints.
- At each monthly endpoint subtract a trailing12-calendar-month residual mean, requiring at least10 observed months. Missing months remain missing. No interpolation, no full-array percentile ranking.
- Normalize each grid point by a **scalar**, train-only horizontal-Frobenius noise RMS, not different component variances (which would break rotational invariance). Regional score is RMS across fixed points. Primary alert requires both centres exceed their own training90th-percentile regional score. No outcome-selected sign, threshold, point, scale or box.
- Fixed monthly issue grid; hypothetical availability = actual observation-window end +60days in the primary scenario, with <=45days since hypothetical availability. Zero-lag is a separate optimistic diagnostic, never a real-time availability claim. Require matching nominal months in both centres. Neither reprocessed product actually existed in2011; all results remain counterfactual retrospective.
- Primary targets shallow <=70km project-v2 first/mainshocks M8+, next90days. Project causal v2 applies larger-earlier-event windows globally; all possible larger parents must be considered, including outside a region and at other depths. Raw/v1/v2 must not be conflated.
- Live catalog inspection found only **3 independent shallow v2 M8+ cases** in2010–July2016 after excluding the known Maule and Tohoku cases: Santa Cruz2013, Iquique2014, Illapel2015. This makes the primary challenge very underpowered. A fixed M7.5 secondary track may be scored without retuning the detector; NZ M7 transfer remains separate and small-sample. Do not pick whichever magnitude/lag wins as the headline.
- Exclude entire scored issue rows whose outcome window includes a reproduction case in that region; never relabel those windows as quiet. Exact source event IDs: `official20100227063411530_30` and `official20110311054624120_30`.
- Candidate probability comparison: simple regional30-year catalog-rate baseline, intercept-only calibration control, and that same baseline plus one nonnegative alert coefficient. Fit only purged training issue rows whose90-day labels close before2010; freeze hyperparameters before scoring. New earthquake timing must never enter a gravity feature.
- Report identical-row proper Brier/log scores, hits, misses, quiet false-alerts, time under alert, and distinct event counts. Preserve paired raw and declustered targets. Block uncertainty over calendar time with all regions kept together; overlapping90-day labels and both processing centres are not independent observations. A non-overlapping90-day/quarterly diagnostic is desirable.

The methods reviewer may correct faults before scoring. Any correction will be
recorded explicitly. No numerical forecast outcome has been inspected for this
multi-region recipe at this extraction checkpoint.

## Executed test and result — no demonstrated skill

The fixed recipe above was executed end to end; two faults were found and corrected
before any score was interpreted, and every superseded artifact is preserved.

Coverage executed: 149 GRGS products (2003-01 to 2016-05) and 156 CSR products
(2003-01 to 2017-06) across eight fixed boxes, giving **2,370 field reconstructions**
(9 grid points each, 1200/1400 km, 0/90 degree rotations). Extraction verified
tensor trace below 1e-10 E and engine/input SHA-256 per product.

### Faults found and fixed (all preserved)

1. Fortran list-directed read treated `/` in a relative path as a list separator and
   tried to open `..`. The failed stdin and log are kept at
   `runs/grgs/japan/2003001-2003031/unquoted_path_attempt/`; input paths are now quoted
   and length/character checked. The real engine is the only meaningful test here.
2. CSR contains products whose observation midpoints share a calendar month
   (October1-31 vs October16-November15 2011; April1-30 vs April12-May11 2015).
   Preparation stopped rather than silently dropping one; `preparation_attempt1/`
   keeps the 149 inputs prepared before the fix. Products are now identified by their
   native `window_id`, and monthly sampling takes the product whose window closes
   inside the calendar month, so overlapping extra days are not treated as an
   independent observation.
3. The Tonga/Samoa box as first specified crossed the dateline; the Fortran grid
   reported longitude 0.5 for 180.5E. Rather than reinterpret the label, the box was
   **split into `tonga` (173-180E) and `samoa` (178-168W)**, both fixed. Engines and
   outputs for the superseded box are retained in `engines_v1_shallow_tonga/`,
   `runs/` and `runs_v2/`.
4. The first two scoring scripts merged the two centres on a boolean `train` key and
   applied post-event censoring globally across regions. That mislabelled pre-2010
   rows as exam rows and removed unrelated regions' months. `scoring_v0_superseded_*`
   and `scoring_v2.json` preserve those runs; the corrected version is `scoring_v3.json`.

### Primary result (M8+, the pre-registered statistic)

- 447 scored region-months, 6 positive windows, **3 distinct events**
  (Santa Cruz 2013, Iquique 2014, Illapel 2015).
- AUROC **0.410**; region-stratified permutation p **0.831** (null mean 0.517).
  The detector ranks earthquake months *below* quiet months.
- Per centre: GRGS 0.467, CSR 0.330.
- Alert rate 13.4%: **1 of 6** positive windows alerted, **59** false-alert months.
- Per-event: Iquique alerted on one issue (91.7th percentile) and missed on another
  (61.3); Illapel scored at the 8.3rd and 12.5th percentiles; Santa Cruz at 37.6 and 34.9.
  No consistent pre-event elevation.

### Secondary result (M7.5+, declared secondary)

- Same 447 months, 17 positive windows, 7 events. AUROC **0.630**, p **0.053**,
  per centre GRGS 0.580 / CSR 0.563, alert rate 13.4%, 4 hits, 13 missed windows,
  56 false alerts. Borderline, declared secondary in advance, and not corrected for
  the two labels examined. It is not evidence of skill.

### What this does and does not establish

- **Establishes:** a fixed, rotation-invariant, multi-region version of this energy
  proxy, using two processing centres and deterministic issue dates, does not
  discriminate M8+ mainshocks from quiet months in this archive. The published
  positive lobe reproduced at one known point does not generalise into a detector.
- **Does not establish:** that gravity precursors are absent, that Panet's directional
  detector fails, or anything about hydrology. No basin-water, placebo-region or
  ETAS/catalog-rate comparator was implemented, so the near-null result cannot be
  attributed to a cause. Those controls remain unbuilt; that is a limitation of this
  result, not a reason to dismiss it.
- The trailing-12-month mean suppresses signal for up to a year after any regional
  M7.5+, and post-event months are censored from scoring; pre-event windows are
  retained. Training nuisance and thresholds exclude +/-180 days around region-local
  training M7.5+ (a +/-365-day variant leaves only 26-83 training months per region).
- **NZ transfer is untested.** Inside the covered window the NZ box contains no
  eligible M7.5+ mainshock after 2010-01 and before 2016-06; the only NZ rows in the
  case table are 2009 Dusky Sound issues, excluded from scoring by the 2010 start.
  Kaikoura 2016-11 falls outside the dual-centre GRGS coverage.
- Every number here is counterfactual retrospective: both releases postdate the events
  (GRGS v3 assembled 2016; CSR RL06 2018), so nothing was available in real time.

Artifacts: `field_extraction_v3.json` (2,370 records), `scoring_v3.json`,
`scoring_v3_issues.csv`, `v2_mains.parquet`, `catalog_snapshot.parquet`, per-region
engines and build hashes, `methods_review/`, and the preserved superseded runs.
Scoring code: `scripts/research/gravity_multiregion_score.py` and
`scripts/research/gravity_scoring.py`; tests `tests/test_gravity_multiregion.py` and
`tests/test_gravity_scoring.py`. No card, model, ledger or schedule was touched.

## Native-window correction before extraction/scoring

Initial preparation stopped rather than silently dropping CSR products whose
observation midpoints share a calendar month: October1–31 versus October16–
November15,2011, and April1–30 versus April12–May11,2015. These are distinct real
product windows, not duplicate downloads. The partial attempt (149 GRGS inputs
and its coefficient array) is preserved byte-for-byte in `preparation_attempt1/`.

The input plan now preserves every original product/member ID and a unique
`window_id` made from its exact start/end day-of-year tokens. The `month` field is
only a descriptive midpoint-calendar label; it is not assumed unique. No dates or
product identifiers are rewritten to manufacture a regular calendar. Final
monthly sampling/as-of pairing must use actual observation windows and will be
settled in the methods review before scores are computed. Source arrays retain
their window IDs and actual exclusive end times. The training coefficient mean
requires observation windows to close by January1,2010, not just a pre2010 label.
