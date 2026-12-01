# Research citations and public APIs

Sources for connectors and for the skeptic stack. This lab still issues predictions from unconventional drivers; the papers below are inputs, not a permission slip.

Prefer these URLs when implementing connectors.

## Definitions

- USGS — What is the difference between earthquake early warning, forecasts, probabilities, and prediction?  
  https://www.usgs.gov/faqs/what-difference-between-earthquake-early-warning-earthquake-forecasts-earthquake-probabilities
- USGS — Do solar flares or magnetic storms cause earthquakes?  
  https://www.usgs.gov/faqs/do-solar-flares-or-magnetic-storms-space-weather-cause-earthquakes
- Jordan et al. (2011). Operational Earthquake Forecasting: State of Knowledge and Guidelines for Utilization. *Annals of Geophysics*.  
  https://doi.org/10.4401/ag-5350

## Operational forecast models

- Mizrahi et al. (2024). Developing, testing, and communicating earthquake forecasts: current practices and future directions. *Reviews of Geophysics*, 62, e2023RG000823.  
  https://doi.org/10.1029/2023RG000823
- Ogata, Y. (1988/1998). Epidemic-type aftershock sequence (ETAS) models.
- Reasenberg, P. A., & Jones, L. M. (1989). Earthquake hazard after a mainshock in California. *Science*.
- Gerstenberger, M. C., et al. (2005). Real-time forecasts of tomorrow's earthquakes in California (STEP).
- Rhoades, D. A., & Evison, F. F. (2004). EEPAS: every earthquake a precursor according to scale.
- Jackson, D. D., & Kagan, Y. Y. (1999). Proximity to past earthquakes (PPE) smoothed seismicity.
- Field, E. H., et al. UCERF3-ETAS and later improvements. *The Seismic Record* / BSSA.
- Field, E. H., et al. (2025). A scientific vision and roadmap for earthquake rupture forecast developments, a USGS perspective. *BSSA*, 115(6).  
  https://doi.org/10.1785/0120240217  
  https://pubs.usgs.gov/publication/70273218
- USGS Operational Aftershock Forecasting software.  
  https://www.usgs.gov/software/operational-aftershock-forecasting
- Christophersen, A., et al. (2017). Progress and challenges in operational earthquake forecasting in New Zealand. NZSEE.  
  https://db.nzsee.org.nz/2017/O3C.4_Christophersen.pdf
- Rastin, S. J., et al. (2020). Catalogue lead time and EEPAS on New Zealand data. *Entropy*.  
  https://doi.org/10.3390/e22111264
- EEPAS open-source revisit (2025 preprint).  
  https://arxiv.org/html/2512.13064

## Evaluation software

- Savran, W. H., et al. pyCSEP: a Python toolkit for earthquake forecast developers.  
  https://github.com/SCECCode/pycsep  
  https://docs.cseptesting.org/  
  https://doi.org/10.1785/0220220033
- Mizrahi, L., et al. ETAS parameter inversion and catalog simulation (Swiss Seismological Service / ETH).  
  https://github.com/lmizrahi/etas

## AI / nowcast papers

- Kianifar, M. A., & Hamann, H. (2024). Time series foundation models and deep learning architectures for earthquake temporal and spatial nowcasting.  
  https://arxiv.org/abs/2408.11990
- Neural earthquake forecasting with minimal information: limits, interpretability, and Markov structure (2026 / arXiv:2509.14661).  
  https://arxiv.org/html/2509.14661v1
- SeismoQuakeGNN (2025). Hybrid GNN + Transformer. *Frontiers in Artificial Intelligence*.  
  https://www.frontiersin.org/articles/10.3389/frai.2025.1690476
- Scalable intermediate-term earthquake forecasting with multimodal fusion neural networks. *Scientific Reports* (2025).  
  https://www.nature.com/articles/s41598-025-93877-7
- Xie, Y., et al. (2024). Deep learning in earthquake engineering: a comprehensive review.  
  https://arxiv.org/abs/2405.09021

## Solar-terrestrial: communicators

- Davidson, B., U-Yen, K., & Holloman, C. (2015). Relationship between M8+ earthquake occurrences and the solar polar magnetic fields. *New Concepts in Global Tectonics Journal*, 3(3), 311–323.  
  http://suspicious0bservers.org/wp-content/uploads/2016/04/Paper-1.pdf
- Space Weather News data repository (SPF + M8+ through 2018, Python 2.7).  
  https://spaceweathernews.com/data-repository/
- Science Feedback review of Suspicious0bservers climate claims (not seismology, documents the broader channel).  
  https://science.feedback.org/review/the-sun-isnt-responsible-for-current-climate-change-contrary-claims-suspicious0bservers-ben-davidson/
- Stefan Burns — professional background (geology / Geometrics / Science Channel).  
  https://jason.org/stefan-burns/
- Cataldi, G., Cataldi, D., & Straser, V. EGU abstracts on solar-wind proton density and M6+ seismicity, e.g.  
  https://meetingorganizer.copernicus.org/EGU2019/EGU2019-3067.pdf

## Solar-terrestrial: peer-reviewed tests

- Love, J. J., & Thomas, J. N. (2013). Insignificant solar-terrestrial triggering of earthquakes. *Geophysical Research Letters*, 40, 1165–1170.  
  https://earthweb.ess.washington.edu/jnt/Thomas_Love_GRL_2013.pdf
- Marchitelli, V., Harabaglia, P., Troise, C., & De Natale, G. (2020). On the correlation between solar activity and large earthquakes worldwide. *Scientific Reports*, 10, 11495.  
  https://doi.org/10.1038/s41598-020-67860-3
- Khazaei, B., et al. (2022). Is the apparent correlation between solar-geomagnetic activity and powerful earthquakes a casual artifact? *Atmosphere*, 13, 1131.  
  https://doi.org/10.3390/atmos13071131
- Cochran, E. S., Vidale, J. E., & Tanaka, S. (2004). Earth tides can trigger shallow thrust fault earthquakes. *Science*.  
  https://www.science.org/doi/10.1126/science.1103961
- TEC enhancement before seismic events argued as artifact. *JGR Space Physics* (2020).  
  https://doi.org/10.1029/2020JA028733
- Freund / peroxy-defect review: earthquake precursors in the light of peroxy defects theory. *EPJ Special Topics* (2021).  
  https://doi.org/10.1140/epjst/e2020-000243-x
- Novikov et al. Space weather and earthquakes: possible triggering by strong solar flares. *Annals of Geophysics*.  
  https://doi.org/10.4401/ag-7975

## Tried drivers — historical exploratory runs

**Audit correction (2026-11-19 NZ time):** The two entries below preserve earlier run summaries, not validated conclusions. All four Bz/alignment research reports use **30-day outcome windows**, even where the previous conversation described a week or a five-day outcome. A delay of five days in `alignment_delay.py` means a 30-day window starting five days later; it does not isolate earthquakes in the first five days. The all-four alignment was too rare in the sampled discovery rows to answer the question. Missing input readings are currently converted into “off” flags in several scripts, and the scripts use the first version of the aftershock filter, not the stricter second version. They do not establish improved forecast accuracy against the usual-rate baseline. The earlier statement “1 day in 2,867 (0.14%)” is internally inconsistent and must not be used. “No test passed these rules” is **not** proof that an effect cannot exist. The storm script's negative Dst step is a storm-intensification proxy, not a measured sudden commencement. Its future-looking diagnostic shifts also wrap the final rows incorrectly. Keep these attempts on the tried list, but require corrected, versioned research code and data-quality checks before drawing stronger conclusions. Original JSON/CSV outputs and issued records are unchanged.


- **Southward IMF (Bz) family — swept 2026-11-09, negative.** Built 68 derived variants from the OMNI IMF columns (strength: min/mean/peak Bz, southward integral −ΣBz; duration: days-below / fraction / longest-streak at thresholds −2/−4/−5/−8/−10 nT; onset delay; dawn/dusk By coupling; strong-condition gating Bz × Kp / wind / Dst) and scored 1,904 trials against first-shock (fresh) hits on the standard discover→confirm→replay split. One family (Bz<−8 nT duration/count/streak, Alpine M5) "confirmed" on early/late train (ρ≈+0.15→+0.12), but 0/1904 replayed: the 2019+ replay ρ is negative (−0.03), and Bz<−8 nT occurs on only 1 day in 2,867 modern days (0.14%), so the confirmation is an overfit to a handful of deep-storm days. All other strength/duration/gating variants were null-to-negative everywhere. Artifacts: `data/eval/research/bz_south_sweep.{json,csv}` and `scripts/research/bz_south_sweep.py`. Bz-south as a standalone forward predictor shows no durable skill and should not be re-scored as a new idea.

- **Southward-Bz storm-state onset — swept 2026-11-09, negative.** Second pass testing the physically-motivated version: southward Bz as the *switch* whose energy deposit shows up as the geomagnetic response, not as a raw level. 24 variants, 672 trials scored on the same split: rate-of-change (dBz/dt, southward-swing size), storm-state gating (Bz south × Dst drop / Dst≤−50), sudden commencement (Dst day-over-day drop ≥30 nT), substorm onset (AE jump / AE≥400), coupling-function gating (Newell/epsilon × southward), and a lead-lag chain (Bz south at t → Dst drop at t+1..2, marked retrospective-only/never-issuable). **Nothing discovered after FDR correction (q<0.10): 0/672.** Raw top-|ρ| ≈0.11–0.14 with p≈0.001–0.005 does not survive the multiple-comparison gate over 672 tests, and sign is roughly balanced (299+/373−) — pure noise. The largest confirm-era ρ (0.15–0.21 on `bz_south_kp_7d`, `newell_x_south_7d`, `dst_storm_flag` at 14/27-day lags) all have train ρ ≈0 or opposite sign, so they never passed discover, and their replay ρ is near-zero or negative. Artifacts: `data/eval/research/bz_south_storm_sweep.{json,csv}` and `scripts/research/bz_south_storm_sweep.py`. Southward-Bz onset as a storm-state trigger shows no durable first-shock skill.

- **Polar-motion stability × IMF sector transitions — swept 2026-11-24, negative.** Motivated by Stephanie Buchanan's DRIFT/IERS coupling-stability × NASA OMNI sector-transition analysis (her rotation-only RR=1.10, p≈0.03), re-built from first principles as *causal, prefix-invariant* diagnostics (trailing windows, backward differences, cross-product phase rate, no future leakage; verified max prefix diff 0.00). 12 drivers × 4 regions × 5 lags (0–5 d) = 240 trials against first-shock (fresh) hits on the discover→confirm→replay split, 30-day horizon, v2 labels. Drivers: polar-motion phase-rate z, radius z, displacement speed, low-stability flag (|phase-rate z| trailing top decile); IMF toward/away sector transitions with 1-day and 2-day minimum separation; post-transition windows (3 d / 5 d); and the stability×transition interactions. **0/240 discovered, 0 confirmed, 0 replayed** (min raw train p=0.0034, but BH q over 240 tests needs p≈1e-4). The single best in-sample correlation (`stab_low_x_trans`, Kermadec M6, lag 3, ρ=+0.116, p=0.0034) flips sign on confirm (ρ=−0.12). A separate daily 2×2 fidelity check of the low-stability state inside vs outside a 5-day post-transition window gave RR=0.99 (p≈0.60) — the daily causal proxy does **not** reproduce Buchanan's hourly association. No sparse-tail artifact (transition flags fire 12–17% of days per era; low-stability ~10%). Artifacts: `data/eval/research/polar_sector_sweep.{json,csv}` and `scripts/research/polar_sector_sweep.py`. Not added to the runnable `IDEAS` tuple because there is no implemented idea-bench signal builder for it (a metadata-only name would silently score empty signals); recorded here as a tried driver.

- **Deep-ocean heat content — Tier-1 probe 2026-11-24, negative / no-go for Tier 2.** Downloaded NOAA/NCEI gridded ocean heat content (Levitus/WOA) for the two deepest *readily available* layers: 0–700 m (1955–2025, 71 yrs) and 0–2000 m (2005–2025, 21 yrs). **Finding 1 (data reality):** the abyssal 4–6 kdbar layer Buchanan/Johnson target has **no** gridded monthly/annual product — ~200 Deep Argo floats since 2016 plus sparse ship CTD, so a real test needs a Tier-2 gridding build, not a slice. **Finding 2 (trend aliasing):** a coarse yearly forward check shows the naive "OHC level predicts quakes" correlations are pure secular-trend artifacts — e.g. Hikurangi ρ=+0.40 (p=0.001) and Alpine ρ=+0.26 flip to **negative** on linear detrending (Hikurangi −0.26, Alpine −0.28, Global −0.38), and the 0–2000 m Alpine sign is already opposite (−0.58). The physically meaningful detrended quantity (year-over-year heat *uptake*) is null everywhere. **Conclusion:** no evidence deep-ocean heat content carries forward first-shock skill at the available upper-ocean layers; do not build the abyssal gridding connector (Tier 2) without a much stronger prior. Artifacts: `data/eval/research/deep_ocean_probe.json`, `scripts/research/deep_ocean_probe.py`, `data/eval/research/ohc_raw/` (gitignored).

- **Crust-physics precursors (slow slip / tremor / GNSS strain / borehole strain) — 2026-11-25, already-ingested and null, confirmed by the literature.** Local audit: all four signal classes are *already* in the app — `sse_*` catalogs + `tremor_*`/`lfe_*`/NIED (`slowslip`, 72 cols), GeoNet/NGL GNSS positions + MIDAS and NZ/Japan/Chile/Hikurangi/Alpine dilatation-shear-extension, EarthScope borehole strain (`strain_ee_*`, `strain_pulse`), Hikurangi pore pressure (`pore_*`), plus b-value/M8/AMR/RTL/nowcasting/depth-shift/spatial-migration. Ranked results in `strategy_rank.json` are null-to-negative: `stable_slowslip` ("held in three eras") rank 5 gain **+0.0004**, `slowslip_high` rank 59 gain **−0.0038**, `idea_m8_tip` rank 20 gain −0.0002, `idea_rake_regime` rank 40 gain −0.0011. Independent literature synthesis (Dascher-Cousineau & Bürgmann 2024 *Sci. Adv.*; Johnston et al. 2006 *BSSA*; Voss et al. 2018 *Sci. Adv.*; Bradley & Hubbard 2023/24; USGS 2025) reaches the same conclusion: SSEs modulate *small-event* rates (~1.24×) but do not precede M6+ mainshocks (6/923 SSEs co-post vs 3/923 pre, timing indistinguishable from chance); Parkfield 2004 borehole strain is a clean null; the Bletery–Nocquet 2-hour GNSS "precursor" does not survive common-mode noise correction; Cascadia ETS has no demonstrated link to megathrust hazard. **Do not build new slow-slip/GNSS/strain precursor features** — they are already ingested, already ranked, and the field's best evidence agrees they carry no validated first/mainshock skill.

- **Version 2 corrected research reruns (2026-11-27 NZ time) — all v1 outputs preserved alongside `*_v2.{json,csv}`.** Addressed the 2026-11-19 audit items in `scripts/research/`: missing readings now remain `NaN` rather than defaulting to `0.0` ("off"); negative daily Dst steps are labelled storm intensification (`dst_intensification_*`) rather than sudden commencement; retrospective diagnostic forward shifts slice cleanly without `np.roll` tail wrapping; all sweeps use causal decluster `LABEL_V2` (`fresh.v2`); outcome windows (`5d`, `7d`, `30d`) are explicitly separated from driver delays (`0–5d`); and unimplemented Bz metadata stubs were moved out of runnable `IDEAS` into `STANDALONE_RESEARCH_SWEEPS`. Results (correlation/rate screens only, not calibrated forecast skill): `bz_south_sweep_v2` (`3,808` trials across 7d/30d) found 6 train+confirm hits and **0/3,808 replayed**; `bz_south_storm_sweep_v2` (`1,344` trials across 7d/30d) found **0 discovered, 0 confirmed, 0 replayed**; `alignment_conjunction_v2` (`12` Spearman trials across 5d/7d/30d, `<5` firing rows flagged `insufficient_sample=True`) found **0 discovered, 0 confirmed**; `alignment_delay_v2` (`360` trials across 5d/7d/30d × 0–5d delays) found **0 discovered, 0 confirmed, 0 replayed**; and `polar_sector_sweep_v2` (`240` trials under `LABEL_V2`) found 1 train+confirm hit (`pm_omega_z` Kermadec M6 lag 2) and **0/240 replayed** (`replay_rho = -0.047`).

- **AI-era methods sweep (ideas 1–4) — 2026-11-27, negative across four independent framings.** Four "only-doable-with-modern-AI" approaches were built and tested against the frozen answer keys (fresh.v1/v2, 30-day, vs the usual-rate baseline); none produced validated first/mainshock skill. (1) **Signal factory** — an agent-generated trio of new idea-bench builders (`slab_coupling` deep-intraslab Benioff transfer, `tele_trigger` teleseismic surface-wave conditioning, `mjo_loading` MJO atmospheric loading; committed `58e9585`): all adopted, **0 passed**, info gains ≤ +0.009 vs the 0.01 bar. (2) **World model** — self-supervised next-day predictor of the wave-1 geophysical state (SVD×multi-scale-EMA joint latent, ~198k params): next-day interpolation is real but modest (norm RMSE 0.544 vs ridge 0.555 vs persistence 0.644); neither its prediction *surprise* nor its *latent state* predicts mainshocks (surprise AUROC ≈0.5, global M7+ inverted under a proper alert; latent scored **0/32 passed** via the idea-bench, max gain +0.0047). (3) **Superforecaster** — a frontier LLM (Claude) given 12 strictly-causal point-in-time briefings scored **+0.4% Brier skill** vs climatology (0.1928 vs 0.1936) = noise; it independently concluded the drivers "have weak or no established link to mainshocks" and stayed at climatology. (4) **Causal-DAG refutation engine** — 104 candidate driver→mainshock edges (13 drivers × 4 regions × v1/v2) through a 4-test battery (detrend, sign-stability, aftershock-only, phase-surrogate): **0 robust positive survivors** (the lone "survivor" `imf_b_nt → global M7+` dev AUROC 0.528 falls to 0.503 on 2009+). Refutation-reason census names the failure mode behind every edge (some carry two): **53 null, 28 surrogate (autocorrelation artifact — incl. the strongest positive edges sunspot/spf/f107→NZ at 0.55–0.56), 15 sign-flip, 14 inverted, 3 aftershock-only, 1 detrend.** Conclusion: the recurring "promising" edges are autocorrelation noise, era-overfitting, and aftershock skill — not precursors. Reusable tools kept: `causal_refute.py` (the 4-test gate for any future driver) and `superforecaster.py` (the point-in-time Brier-scoring harness). Artifacts: `data/eval/research/{idea_bench,wave1_daily.manifest,world_model_results,adaptive_surprise_results,world_latent_bench,causal_refutation,superforecaster_briefings}.json`; scripts in `scripts/research/{causal_refute,superforecaster,world_model_wave1,world_model_train,export_world_model_colab,adaptive_surprise,world_latent_bench}.py` (committed `a984508`).



- **Raw waveform morphology intake — 2026-11-30, technical feasibility passed; nuisance-control finding, NOT a prediction result.** A frozen 56-window BFZ/PUZ panel (Jan/Jul 2018, day/night) returned 56/56 calibrated, QA-accepted windows; 58/58 raw/response-file SHA-256 checks passed. Median 0.2–0.5 Hz share was 0.9369 of 0.2–8 Hz power. PUZ daytime/nighttime ratios of median 2–8 Hz *fractions* were 15.06 in summer and 101.20 in winter: a concrete nuisance warning, not evidence of a precursor or proof of a particular noise source. Full history collection uses a pre-fixed 2014–2024 plan of 9,184 windows in 264 station-month batches; prediction evaluation remains unrun. A BFZ June 2014 connection-reset failure was retained in the original checkpoint and recovered separately (35/35 accepted) in `data/eval/research/raw_waveform_history_retry1/`. Full code suite after adding the collector: 556 passed. Artifacts: `data/eval/research/raw_waveform_panel_v1/`, `raw_waveform_history_v1/`, `raw_waveform_stage0/`; protocols `docs/raw-waveform-stage0.md`, `docs/raw-waveform-history-v1.md`. Existing `geonet.dvv` already consumes raw waveforms, so the new claim concerns representations beyond its dv/v scalar, not first-ever waveform access. Do not treat pipeline feasibility or nuisance sensitivity as validated mainshock skill or a refutation of all waveform information.

- **Raw waveform morphology, interim scored test — 2026-11-30, negative (interim).** Fixed representation (per-station log RMS, log low/mid and high/mid band ratios, excess kurtosis at one fixed 11:00 UTC night window, 7-day assumed archive delay), fit 2014–2018, scored on the frozen Hikurangi M5+ 30-day v1/v2 keys. Development era (2019–2021, 1,066 issue days): Brier skill −0.2566 (v2) and −0.3547 (v1) versus calendar-nuisance control −0.2577 / −0.3445 and intercept-only recalibration −0.0179 / +0.0044 — i.e. **no increment over nuisance, and pure variance relative to a constant**. Coda-masked subset also negative; the 2022–2024 era is incomplete (311 usable rows). Harness validated: synthetic planted signal 0.547 Brier skill, random/nuisance-proxy controls ≈0, and a deliberate label-leak positive control 1.000 on the real tape. Caveat: in 2019–2021 the observed rate (35.6%) far exceeded the tape's usual-rate baseline (27.3%), so baseline-relative Brier is negative for almost every model in that era; the informative comparison is model-versus-control. Artifacts: `data/eval/research/raw_waveform_scores_interim3/`, `raw_waveform_scorer_selftest_v1/`; harness `scripts/research/raw_waveform_score.py`, runner `scripts/research/raw_waveform_run.py`; full protocol and limitations in `docs/raw-waveform-history-v1.md`. Scope: this short-window spectral/distribution summary only, not every waveform representation. **Completed-collection rerun (identical protocol):** the 2022–2024 untouched era, 99% coverage, n=1,056, gave waveform Brier skill −0.3765 versus calendar-nuisance −0.3325 and intercept-only +0.0081 (v1: −0.3763 vs −0.3244); dev era unchanged. The eight waveform columns therefore add variance, not signal.

- **Raw waveform matched robustness audit — 2026-11-30, no robust gain demonstrated (post-hoc).** Corrects the preceding runner's unmatched training/exam rows, actual-window coda timing, and overlapping-outcome uncertainty without rewriting prior artifacts. On identical fit/test rows, v2 waveform-versus-calendar Brier skill is +0.83% in 2019–2021 (n=1,033) and −0.77% in 2022–2024 (n=1,056); the later 90-day-blocked 95% CI for absolute Brier improvement is [-0.00817,+0.00260]. Coarse observation-day ERA5 pressure/soil-moisture controls give +0.85% / −1.05%; the matched coda-excluded result is +0.73% / −0.96%. The fixed 31-day grid is positive (+3.88% vs calendar in 2022–2024) but has only 34 windows; retain it as exploratory, not validated skill. Coda mask now checks M5+ within 250 km and 24 h of the ACTUAL observed window, with catalog availability <= issue time. All prior broad "no waveform information" and "untouched era" claims are withdrawn; source availability remains assumed and weather controls are coarse. Local artifacts: `data/eval/research/raw_waveform_robustness_v2/` (input snapshots/hashes, fitted weights, forecasts, 16 independently replayed comparisons); protocol `docs/raw-waveform-robustness-v2.md`, reusable audit `scripts/research/raw_waveform_audit.py`. Full suite 566 passed. No model/card/ledger promotion.

- **Lab-to-field acoustic transfer, Stage 0 — 2026-11-30, negative (lab proxy).** Wang et al. 2022 GRL granular-fault release (Zenodo 7101628, CC-BY-3.0-US; code BSD-3). Fixed cheap test: predict seconds to the next annotated lab failure from five acoustic-energy summaries plus mechanical loading state; train on p4677 first 60%, validate on its last 40%, then a single cross-run test on p4581. No test-time normalization and no shuffled cycle splits (the author code fits scalers on the test record). Cross-run MAE: loading control **2.483 s**, acoustic-only 4.170 s, joint 3.055 s, renewal-fixed 2.052 s, renewal-online **1.976 s**; joint-vs-loading −0.572 s, 95% CI [−1.228, +0.178] (validation −0.051 s, CI [−0.151, +0.049]), and joint is significantly worse than the trivial renewal baseline (−1.079 s, CI [−1.628, −0.431]). So these acoustic summaries add nothing, and a model with more inputs lost to subtracting elapsed time from the median of the past five cycles. Limits: kurtosis saturated at the clip for most windows, 16 test cycles, 30 training cycles; lab granular analogue, not natural-earthquake prediction and not the published transformer reproduction. Consequence: do not escalate this summary path to a deep model or an Earth transfer test; a retry needs a different representation. Artifacts `data/eval/research/lab_transfer_v2/`, `lab_transfer_stage0/` (all 1,651,209,080 release bytes retained with manifests); protocol `docs/lab-transfer-stage0.md`; code `scripts/research/lab_transfer.py`.

- **Satellite gravity / GRACE intake — 2026-12-01, forecast test not run (availability gate).** New modality from the round-2 brainstorm, distinct from the scored solar/GNSS and catalog-derived drivers. The author-hosted Panet et al. 2022 paper (10.1029/2022JB024542) was downloaded locally; it uses directional gradients from spherical-harmonic solutions, not a generic mascon regional mean. Weerasinghe et al. 2026 (10.1029/2026GL123947, published November 1) report that the proposed Tohoku/Maule precursors are not supported in alternative gravity solutions or independent GNSS; Crossref metadata/abstract saved, later publisher requests blocked. JPL's retrieved guide documents revision of all historical months with each new mascon release and native ~3-degree resolution despite 0.5-degree output sampling. Thus today's mascon history with observation-month timestamps is not an established issue-time-safe replay. CNES RL03-v3 differs from earlier revisions and lists January 2011 missing. **No numerical gravity forecast, mainshock score, or modality-wide null is claimed.** Exact product versions, independent solution, publication vintages and prefix-safe filtering are prerequisites for the original coefficient-route replication, which remains untested. Artifacts `data/eval/research/gravity_stage0_v1/` include raw PDF, source responses/errors, metadata and SHA-256 manifest; intake protocol `docs/gravity-stage0-intake.md`. No live integration.

- **GRACE directional-gradient regional reconstruction — 2026-12-01, positive case reproduction; prediction untested.** Executed the original Panet gravity-gradient Fortran mathematics on 96 real GRGS RL03-v3 months and 96 CSR RL06/DDK6 months (2003–February 2011; 83 training months through 2009), over 49 regional grid points at 1200/1400-km scales. At the paper's reference point 142E44N, February 2011 Az2 fast residual is +0.0433647 mE (GRGS) / +0.0433879 mE (CSR) at 1200 km, and +0.0380905 / +0.0349336 mE at 1400 km. The 1200-km February value is the largest positive/absolute residual among 79 observed months July 2004–February 2011 at this fixed, published point in both solutions; this is descriptive, not a multiple-testing-corrected p-value or untouched holdout. Do not retire the positive lobe as unreproducible. Shared satellite data/environmental signals, missing January, unequal February windows, approximate endpoint smoothing, unverified paper subversion/low-degree corrections, absent ocean-restored/global-placebo/full-dipole tests and later reprocessing mean **no tectonic attribution or forecast skill is established**. Existing mascon GRACE ingestion was already present (109 rows / 37 derived columns); this is a distinct gradient recipe, not first ingestion. Original archives, Fortran source/compiler/build, baseline coefficients, fields, errors, tests and replay commands retained locally in `data/eval/research/gravity_replication_v1/`; protocol/results `docs/gravity-replication-v1.md`; reusable helpers `scripts/research/gravity_replication.py`. No cards/models/schedules changed.

## Public APIs for Wave 1 connectors

| Source | Base URL | Use |
| --- | --- | --- |
| USGS ComCat (FDSN event) | https://earthquake.usgs.gov/fdsnws/event/1/ | Global earthquake catalog |
| GeoNet FDSN | https://service.geonet.org.nz/fdsnws/event/1/ | New Zealand overlay |
| NOAA SWPC data service | https://services.swpc.noaa.gov/json/ | F10.7, GOES X-ray, Kp, solar wind. Docs: https://www.swpc.noaa.gov/content/data-access |
| NOAA NCEI space-weather archive | https://www.ncei.noaa.gov/ | Historical SWPC products |
| NASA OMNIWeb | https://omniweb.gsfc.nasa.gov/ | ACE/DSCOVR IMF, plasma, proton density; also Kp, Dst, F10.7 |
| Wilcox Solar Observatory | http://wso.stanford.edu/ | Solar polar magnetic field 10-day averages |
| SILSO sunspot number | https://www.sidc.be/silso/datafiles | Solar cycle phase |
| Kyoto WDC geomagnetic indices | https://wdc.kugi.kyoto-u.ac.jp/ | Dst, AE, SYM-H (also via OMNI) |
| GFZ Potsdam Kp | https://kp.gfz.de/ | Official Kp / ap |

Wave 2 / 3 pointers:

- NOAA GloTEC / US-TEC: https://www.ncei.noaa.gov/products/space-weather/ionospheric-program/total-electron-content
- Nevada Geodetic Laboratory GNSS: http://geodesy.unr.edu/
- INTERMAGNET: https://intermagnet.org/
- NCEI Daily Particle Data (GOES proton fluence, through 2020 Q1): https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/annual_reports/daily_solar_indices_summaries/daily_particle_data/
- SWPC GOES proton JSON (short live tail): https://services.swpc.noaa.gov/json/goes/primary/
- Perez-Silva et al. (2025) Hikurangi SSE catalog: https://doi.org/10.5281/zenodo.14848128
- Slow Earthquake Database (no redistribution of their CSV): https://eqdb.sakura.ne.jp/

## How to cite this briefing

The canvas and these docs summarize published work. They are not a new statistical result. Any later experiment in this repo should cite the original papers above and state the holdout cut date.