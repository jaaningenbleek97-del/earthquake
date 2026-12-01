# Satellite gravity — Stage 0 intake, 2026-12-01

## Status

**Intake completed; forecast experiment not run.** No GRACE measurement history has been scored, and no gravity modality has been declared null. Leave all live forecasts, cards, frozen models and schedules unchanged. Alpine InSAR repair continues independently.

The tried-idea registries were inspected before intake: 102 ranked strategies in `src/eqpred/eval/strategy_rank.json`; the runnable `IDEAS` tuple and standalone sweeps in `src/eqpred/eval/idea_bench.py`; and `docs/research.md`. No GRACE/gravity entry was found in those inspected registries. This direction comes from the satellite-gravity proposal in round-2 brainstorming; it is not another solar-driver combination or GNSS feature.

## Primary-source findings

1. **Positive claim:** Panet et al. (2022), *Detecting Preseismic Signals in GRACE Gravity Solutions: Application to the 2011 Tohoku Mw 9.0 Earthquake*, DOI `10.1029/2022JB024542`. Full author-hosted PDF downloaded and its PDF signature checked. Their analysis uses monthly GRGS03 and CSR06 spherical harmonics, directional gravity gradients, multiple spatial scales, and ocean-removed versus ocean-restored solutions. A generic JPL equivalent-water-height mascon mean would NOT reproduce this detector. The paper truncates the gravity time series in February 2011 and fits annual, semiannual and 161-day terms over January 2003–December 2009. Its running-average procedure includes endpoint extrapolation; an implementation must be replayed separately at each issue date. Do not accuse it of using post-mainshock observations merely because it uses a running average.

2. **Counter-evidence:** Weerasinghe et al. (2026), *Reevaluating Large-Scale Deformation Precursors of Great Subduction Earthquakes: Insights From Satellite Gravity and GNSS Data*, DOI `10.1029/2026GL123947`. Crossref independently confirms publication on 2026-11-01 and provides the authors' abstract. That abstract reports no support for the proposed Tohoku/Maule precursor in alternative gravity solutions or independent GNSS and attributes the anomalies to solution-specific errors or other non-tectonic signals. An initial extraction returned article text, but subsequent article extraction/direct download returned HTTP 403. The locally retained raw publisher response is a BLOCK PAGE, not the article. The saved Crossref abstract is sufficient to establish the authors' reported conclusion, not to claim that we have independently replicated it.

3. **JPL product trap:** The retrieved JPL mascon guide states that the 0.5-degree output grid represents native approximately 3-degree mascons, not independent 0.5-degree measurements. It also explicitly says previous months are re-estimated with each new release and the complete history is updated in one netCDF file. It documents temporal constraints linking months. A current file therefore cannot simply be dated by its observation month and treated as the historical real-time input. It is not established here that all temporal dependence necessarily uses future observations; the documented history revisions alone make observation-date-only replay unjustified. Direct curl access to this guide returned HTTP 404 while the retrieval service returned guide text; preserve that discrepancy.

4. **Archive/version trap:** The retrieved official CNES RL03 archive page describes RL03-v3, which fixes polar problems in RL03-v1 and a C21/S21 problem in RL03-v2. It lists January 2011 as a missing monthly solution, alongside missing 10-day intervals. Do not silently substitute this revised series for an older paper's exact version. Monthly/10-day solutions, product releases, missing months, ocean dealiasing products and low-degree corrections must be identified explicitly.

Sources:
- https://www.ipgp.fr/~narteau/papers/P71.pdf
- https://doi.org/10.1029/2026GL123947
- https://api.crossref.org/works/10.1029/2026GL123947
- https://grace.jpl.nasa.gov/data/get-data/jpl_global_mascons/
- https://grace.obs-mip.fr/variable-models-grace-lageos/previous-releases/grace-solutions-release-03/
- https://www2.csr.utexas.edu/grace/RL06.html

## Decision and next experimental gate

**Do not train a gravity neural model on today's JPL mascon history and label the output leak-free historical prediction.** This is an input-validity/availability gate, not a negative forecast score.

The original spherical-harmonic route remains untested locally. Before a numerical test:
- Obtain the exact positive-study product version and at least one independently processed solution, with raw coefficients and matched atmosphere/ocean products retained locally. Never mix CNES RL03 and GFZ RL03 simply because their release numbers resemble one another.
- Establish product publication/first-availability dates for each input vintage. Date range in a filename describes observations, not necessarily publication. A later reprocessing of pre-2011 observations is retrospective evidence, not a forecast that was possible in 2011.
- First reproduce the published directional-gradient recipe on its declared scales. Treat Tohoku/Maule as replication cases, not untouched holdouts; magnitude M9/M8.8 examples cannot establish sensitivity for NZ M5 targets.
- Recompute seasonal fits/filter endpoints using only the issue-time prefix; verify invariance when future observations are appended, and preserve every issue-time feature instead of overwriting the historical series.
- Compare identical target/control areas, independent processing centres, hydrology/ocean controls and planted synthetic gradients. Missing months stay missing. No magnitude/region/window selection after inspecting outcomes.
- Only after these gates, pre-register a first/mainshock test against the catalog baseline with proper probability scores. Any repeatedly explored era remains exploratory.

No GNSS/strain/slow-slip feature is being built. The new paper's GNSS result is independent published evidence only.

## Execution follow-up / existing-source clarification

The subsequent live audit found that the app already has `csr.grace`: 109 raw mascon-mean rows (observed 2016-01-01 through 2026-06-01) and 37 GRACE-derived feature columns. The new experiment is the published **directional spherical-harmonic gradient recipe**, not the first use of gravity measurements in this app. The earlier absence of a named GRACE ranked strategy did not establish absence of GRACE features. Build and actual test records continue in `docs/gravity-replication-v1.md`.

## Local artifacts and limitations

`data/eval/research/gravity_stage0_v1/` retains the original positive-study PDF, HTTP headers and curl diagnostics, publisher block page, Crossref JSON metadata/abstract, retrieval-service text and errors, search discovery results, archive documentation and a SHA-256 intake manifest. Text extraction of the positive PDF is truncated; the entire raw PDF is retained. Some data-access pages are blocked or intermittently unavailable. No Earth gravity coefficients, fitted prediction model, numerical earthquake score or prospective card have been produced in this intake.
