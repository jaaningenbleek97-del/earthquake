# Worldwide GRACE challenge v1 — control results and forecast protocol under review

**Later quality finding:** The native-field builder used by this experiment has an
origin-aliasing defect (see `docs/gravity-shadow-audit-v1.md`). Keep the historical
scores and receipts as executed, but do not treat the native-field detector scores
as clean positive or negative evidence until replayed on a consistently referenced
archive. The independent product timestamp audit does not depend on field values.

## Scope and state

Authorized: positive controls, a broader mainshock trial, and matched forecast
comparisons. Research only. Do not alter models, issued cards, frozen recipes,
prospective ledger, or schedules. Earlier v1 multiregion artifacts are unchanged.
The earthquake history is not unknown; report any score as retrospective. Release
06.3 revisions must not be replayed as if available on the observation date.

## Executed control pilot

`data/eval/research/gravity_broad_v1/controls/` includes post-event contrasts and
all implanted-pattern trials. At the existing Japan and Chile grids, the RMS change
between three purely pre- and three purely post-event products exceeded the same-
season pre-2010 references for both Tohoku and Maule in both processing centres.
Tohoku GRGS/CSR: 0.07564/0.07680 mE; Maule: 0.03971/0.04792 mE. These are known
cases; the comparison does not separate earthquake effects from water or ocean
mass, or provide any predictive evidence.

Fixed cross-grid templates were planted on 83 real quiet centre/region/month
backgrounds. At +0.043 mE the matched signed test triggered in 97.6%; unplanted
quiet-month trigger rate was already 27.7% at the fixed training p90. The simple
unstandardized energy arm triggered in 86.7% even without planting. This measures
ideal-template recovery *after* reconstruction on paired backgrounds, not the
satellite's minimum detectable physical precursor and not a fair matched-false-
alarm comparison. Do not substitute the injection table for an earthquake score.

## Worldwide inputs and geometry already exercised

- Raw PB2002 boundary, public USGS M6+ GeoJSON, original GRACE fields and public
  AIUB GRACE-FO RL02 archives; retain bytes, curl headers and SHA-256 receipts.
- Fixed 103 subduction stations from Bird PB2002 (spacing at most 800 km along a
  source segment; 450 km flank offsets; polarity per Bird 2003 §8,
  DOI `10.1029/2001GC000252`). Five stations in the NZ transfer box. Site list
  generated using geometry only. Assign an event to one closest station up to
  500 km, label as near-subduction rather than assuming focal mechanism. Use
  a global v2 declustering parent set rather than clipping parents to sites.
- On the independent USGS download: 33 M7.5+ candidates (12 M8+) for the original
  GRACE span used here and 17 (4 M8+) for the Follow-On span; these are post-depth,
  post-declustering candidates, not matched/scored events. NZ is 2/0 respectively.
- Verified 394 global tensor reconstructions (degrees 0–80, 5° grid, 1200 and
  1400 km). AIUB archive includes 89 months; record its nominal-window assumption
  separately. Target primary Follow-On pairing is native CSR/GFZ RL06.3 GSM, not
  AIUB alone. 392 native `.gz` products plus the full CPC soil-moisture dataset
  downloaded with HTTP 200 from ISDC/NOAA. GAD is a model of ocean bottom pressure,
  not an independent satellite. CPC soil moisture is a partial hydrology nuisance,
  not all terrestrial water storage. Initial CPC subset request gave 502; the
  full-file alternative succeeded. Historical models have different filtering
  from native Follow-On; do not ignore the mission/product shift.

## Locked intent before inspecting pre-event model scores

- Primary: shallow (<=70 km) M7.5+ v2 first/mainshock near fixed trenches, issued
  monthly, next 90 days. Report M8+ and 30 days separately, plus an untouched-by-fit
  NZ transfer slice (inconclusive if no positives). Tohoku/Maule cannot count as
  generalization hits. Keep the post-event panel distinct. Report out-of-coverage
  events and dates, not just positive issue rows; do not fill missing fields.
- Candidates: the 1200-km tensor's signed normal-projected upper-minus-lower
  plate contrast versus unsigned energy of both flanks. The contrast is an
  explicit Panet-inspired geometry-based generalization, not the exact paper's
  regional azimuth/combinations. Add an orientation placebo and GAD/CPC controls.
- Pair the same targets, rows, coverage and catalog inputs for catalog-only and
  catalog-plus-feature arms. Use event-within-window probability scores (log
  loss and Brier), distinct event coverage and alert burden at equal budget. If
  equal realized false-alarm count is computed from labels, label it a retrospective
  ROC diagnostic, not a deployable threshold. Report region/time blocks, and
  quantify the event count before claiming precision or calibrated skill.
- No future-dependent detrending or revisions presented as operational. Use
  native observation windows and an explicit assumed latency where actual first
  publication of a vintage is absent. Censor windows that straddle major events
  when interpreting a precursor; do not call excluded dates quiet.
- Use a chronological development/evaluation split with a full outcome-horizon
  purge, and evaluate distinct Follow-On-era transfer separately. Use quiet remote
  sites or time/placebo blocks to assess specificity, and short-memory plus seasonal
  nuisance controls. Physics detection and forecast increments are separate gates.

The catalog-only comparison and worldwide pre-earthquake scoring were not completed
at the preceding checkpoint. The native Follow-On synthesis and a sanitized method
review have since finished; exact logs remain under `gravity_broad_v1/`.

## Completed worldwide forecast comparison — no reliable predictive lift

`forecast_v2/forecast_results.json` and matched per-issue parquet predictions are
from **750 verified monthly reconstructions** (394 original/AIUB plus 356 native
CSR/GFZ GSM and GAD; counts include ocean controls, not 750 independent months).
A total of 103 geometry-only stations were fixed, 98 for the non-NZ fit/test and 5
held out for NZ. The comparison used only common, finite issue rows. Fit was 2008
through one outcome horizon before January 2013, original-era evaluation 2013–May
2016, and frozen-weight Follow-On evaluation 2022 onward. Source-wise seasonal
fits used only early years; incoming foreground windows were matched at the 15th
of each month, observation end + assumed 60 days, expiring after a further 45 days.
A site within 750 km of a prior known shallow M7.5+ was excluded for 180 days in
primary scoring; matched 90-day latency and no-mask diagnostics are retained.
The early `forecast_v1/` attempt hit a runtime timeout; its partial artifacts were
preserved. Vectorized labels and verified known-at-issue post-mask behavior in v2.

Primary M7.5+ / 90-day comparison:

- Original GRACE: **3,028** matched station-months, **6** distinct test mainshocks,
  **11** distinct training mainshocks. Catalog-only log loss **0.0314592**, signed
  **0.0317477** (0.92% worse); Brier worsened. At 150 false-alert windows both
  caught **2 of 6** distinct events. Energy and parallel orientation also worsened
  log loss, despite the energy arm's higher AUROC.
- Follow-On: **4,418** matched station-months, **8** distinct test mainshocks.
  Catalog-only log loss **0.0286438**, signed **0.0284965** (0.51% better), but
  Brier slightly worse and both caught **1 of 8** at 219 false-alert windows. The
  small log-loss gain was not reliably better than year-shifted alignment on
  matched subsets and reversed at 90-day assumed latency. The year-block interval
  for the gain crosses zero; with few years it is not a strong inferential test.
  Unsigned energy and along-trench orientation added no primary log-loss skill.
- Separate matched ocean + soil-moisture sensitivity (4,234 rows, 8 events):
  log loss **0.0296631 catalog**, **0.0294935 raw signed**, **0.0297160** after an
  outcome-free CPC/GAD nuisance adjustment. At the same 210 false-alert windows
  all caught one event. This does not establish water/ocean as the cause; it shows
  the slight raw gain did not survive this nuisance adjustment. This is not a
  fully independent passive-margin or total-water-storage control.
- Frozen model centre substitution on identical rows: both original-era centres
  worsened log loss; on Follow-On CSR and GFZ individually reproduced the small
  log-loss gain and worse Brier/unchanged event hits. They share satellite data
  and their anomaly scores correlated at 0.992 on this panel. These are different
  processing solutions, not independent observations.
- The **30-day** M7.5+ signed changes were negligible, and event hits were the same.
  **M8+** had only one eligible train event under the matching/censoring rules,
  below the train support gate; no fitted-model result claimed (2 original-era,
  1 Follow-On test case in the scored-coverage accounting). **NZ transfer**: one
  distinct M7.5+ case, Dusky Sound `usp000gz8j`, neither model alerted at 32 false
  alert windows; no precision to infer NZ skill. The quoted fixed false-alarm
  counts are an outcome-conditioned rank diagnostic, not a deployment threshold.

## Verification and what the experiment establishes

- `verification_v2/verification.json` independently replays Brier, log loss and
  AUROC with sklearn and checks distinct alerts directly from saved predictions.
- `coefficient_injections_v2/verification.json`: three fixed Japan/Chile/NZ
  templates, 4 months and 2 processing centres, both signs. All **48/48** injected
  signs recovered through the original Fortran, max projection error **2.4e-12 mE**.
  The templates were scaled to a specified projection before adding to backgrounds;
  that checks the coefficient-to-score path, not real-event sensitivity. The failed
  initial mirrored-longitude synthetic case is preserved; conversion from scipy's
  phase convention was corrected, and a geographic peak check added.
- Antigravity packet and verified result are staged under `methods_review/`. The
  review's major concerns are logged: unknown product vintages, overlapping windows,
  few independent shocks, postseismic leakage, and coastal nuisance. Year-shift,
  orthogonal direction, native two-centre replay, source attribution sensitivity,
  coefficient injection and longer latency were tested. Matched passive-margin
  controls and the paper's complete exact filter and global scan were not run.
- This experiment is **negative for robust predictive lift for the tested field
  scores**. It is not evidence that gravity cannot measure earthquakes or that
  every possible preseismic gravity signature is absent. No prospective replay is
  available from these reprocessed vintages; no live forecast, schedule, model,
  card or ledger was touched.
