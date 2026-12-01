# Worldwide GRACE challenge v1 — control results and forecast protocol under review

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

The catalog-only comparison and worldwide pre-earthquake scoring are not completed
at this checkpoint. Native Follow-On synthesis and a sanitized method review were
started separately; exact execution logs remain under `gravity_broad_v1/`.
