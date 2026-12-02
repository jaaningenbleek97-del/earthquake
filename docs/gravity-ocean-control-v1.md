# Follow-On directional gravity — ocean sensitivity and event controls

**Later quality finding:** This run reads the native-field archive affected by the
origin-aliasing defect documented in `docs/gravity-shadow-audit-v1.md`. The reported
detector counts are historical outputs, not a clean test until replayed. The archived
product timestamps still rule out the two logged candidates as issue-time hits.

Fixed before examining scores for this run. Research only, no forecasts issued.
Use the archived 1200-km degree-80 CSR/GFZ GSM tensors and matched GAD tensors.
Match all four streams by exact native filename window ID; use the latest closed
product in each nominal month and retain missing calendar months. Form rotated
Tpp as in the author's Fortran and average the 60–85 degree Az2 family. Use
GSM and GSM+GAD (a model-based ocean restoration, not independent observations).
Fit per-cell offset, trend, annual, semiannual and 161-day nuisance on input
windows closed by 2022-01-01. Fix per-cell two-sided 5% Gaussian bounds (both
centres use this as an exploratory degraded-analysis setting) for centred 6-
and 12-month spans wholly within the calibration cutoff. For each test endpoint
use that endpoint's prefix, following the existing `gravity_panet_endpoint.py`
missing-month policy. This uses the paper-text approximation, not every quirk
of the archived temporal Fortran. It also uses fixed Az2 on a coarse worldwide
5-degree grid; it does not adapt the frame to each trench.

Compare same-sign two-centre nonzero maps with and without GAD. Four-way pixel
intersection is an explicit robust screen, not the paper's cluster classifier.
Events: all 2022–2025 shallow v2 M7.5+ mainshocks within 500 km of the fixed Bird
stations in the saved catalog. Nearest grid cell to the fixed station (not an
outcome-selected epicentre-centered maximum). Per event, the latest fully pre-
quake product ending 1–90 days before origin and the earliest fully post-quake
product ending within 90 days. Match other years at the same calendar month at
the same station, excluding products within 180 days of local events. Compare
absolute four-way agreement score to these placebos; report individual events,
coverage, and counts, not naive p-values or calibrated probabilities. This is
an observation-time retrospective diagnostic, not an operational lead-time test.
No environmental attribution from robustness alone; no ocean result for 2011.

## Executed result — no issue-time predictive hit

`replay_v3/summary.json` reports 88 matched products, 40 fit months and 48 test
maps. The rotation is checked on 49 actual Tohoku grid cells against the
released Fortran's saved 60–85° rotation outputs. Saved failed trials caught a
pandas buffer issue and a rotation-sign mismatch; both are preserved.
The native GAD correction by itself left nearly all standard agreement cells
intact: 12,548 ocean-removed, 12,562 ocean-restored, 12,534 agreeing in all four
maps. These are overlapping grid-cell/month counts, not independent detections.
The correction's small effect here does not rule out unmodelled water/ocean mass.

- Pre-event: 2/8 nonzero and exceeding their same-site/month placebos, versus
  2/24 nonzero unique quiet station-months. Only 2–3 quiet years per comparison;
  neither rates nor rankings constitute a forecast performance result.
- Post-event: 1/7 with usable fully post-event windows, versus 4/21 nonzero
  unique quiet station-months. This screen is not a reliable general detector
  for events of this size; it does not undo detection of the known much larger
  Tohoku/Maule changes in the separate dedicated analysis.
- Both pre-event-looking anomalies fail the release-date gate for these exact
  bytes. For Kamchatka M8.8, the slower centre's GSM file was created 23.5 days
  after the quake; for the October Drake Passage M7.6 it was 51.9 days after.
  The latter is the exact same station and monthly product used as the only
  post-event hit, following an M7.5 roughly 16 km away in August. This is
  compatible with post-event contamination, not an independent precursor.
  Even production time is optimistic; the CMR revisions came later.

The correct interpretation is **no actionable hit from this exploratory screen**,
not “GRACE measures nothing” or “all gravity precursors are impossible.” No
further threshold/geometry tuning on these same eight events is justified. A
future test would still need a fixed pre-outcome rule and dated product capture.
All data, maps, tests and per-event timestamps are saved in
`data/eval/research/gravity_ocean_control_v1/`; no operational change.
