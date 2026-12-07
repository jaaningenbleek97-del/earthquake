# scripts/research — research probes and standing tools

Run everything with the checkout interpreter: `.venv/Scripts/python.exe`.

## Standing tools (permanent — reuse for future candidates)
- `gravity_native_reference_replay.py` — rebuilds native GRACE fields with the fixed immutable reference and replays the historical detector comparison into a new tree. It does not rewrite the old scores or the December issue. See `docs/gravity-shadow-audit-v1.md`.
- `gravity_shadow_audit.py` and `gravity_shadow_score.py` — outcome-blind replay of the frozen December issue and offline, maturity-gated catalog comparison; historical v1 results are not skill evidence. See `docs/gravity-shadow-audit-v1.md`.
- `insar_spatial_c0.py` — deterministic peak-location probe on cached unwrapped interferograms. It does not score frame averages or train an image model. See `docs/insar-spatial-c0.md`.
- `insar_gap_score.py` — matched retrospective comparison of original and gap-patched InSAR spatial aggregates against the frozen mainshock label tape and catalog baseline; see `docs/insar-gap-score.md`.
- `migration_carbon_audit.py` + `migration_carbon_audit_run.py` — read-only GeoNet input-lineage/era audit, latest-seed cluster trap reproduction and matched 3/7-day v2 replay. The selectors and scoring primitives are reusable; the 2026-12-03 result is a one-off audit. See `docs/migration-carbon-audit-2026-12-03.md`.
- `gravity_shadow.py` — standalone monthly GRACE Follow-On research enrollment, using the frozen protocol and receipt-checked data. Never rerun an issued month; no live-card integration. See `docs/gravity-shadow-v1.md`.
- `superdarn_archive_audit.py` — read-only FITACF ingestion and provenance audit; the final NZ-only run and separate cleanup receipts are described in `docs/superdarn-archive-audit.md`.
- `gravity_ocean_control.py` and `gravity_ocean_vintage_audit.py` — matched native GSM/GAD directional maps, same-site/year controls and byte-specific publication timing for apparent precursors; see `docs/gravity-ocean-control-v1.md`.
- `gravity_panet_authors_replay.py` — checked wrapper for Panet's released temporal Fortran and a regional cluster-overlap diagnostic, historical case only; see `docs/gravity-exact-v1.md`.
- `gravity_panet_endpoint.py` — regional known-case replay of the dual-window directional anomaly gate; no forecast score. See `docs/gravity-exact-v1.md`.
- `gravity_exact_gate.py` — timestamp and exact-byte CMR checksum audit for retrospective GRACE-FO replay; not a forecast scorer. Protocol: `docs/gravity-exact-v1.md`.
- `gravity_broad_{inputs,fields,panel,controls,score,verify,inject}.py` — reusable GRACE research bundle: attributed raw-byte receipts, worldwide Fortran tensor reconstruction, tectonic-geometry-only station panel, signed injection controls, matched catalog-vs-gravity scoring and independent replay. Scope and audit paths: `docs/gravity-broad-v1.md`. The detection controls are not prediction scores.
- `gravity_replication.py` — reusable research-only GRGS/ICGEM coefficient validation, raw-byte/provenance cache, original-Fortran output reader and train-only seasonal nuisance fit. Real 96-month × two-centre regional reconstruction is documented in `docs/gravity-replication-v1.md`; executable command records, original scientific sources, compiler and outputs remain under `data/eval/research/gravity_replication_v1/`. No live forecast integration.
- `insar_gap_fill.py` — bounded, disk-guarded InSAR gap repair: re-fetches only pairs whose cached spatial features are NaN, appends to a separate `_gappatch` cache, and derives `_gappatched` per-epoch series without rewriting frozen caches. Protocol: `docs/insar-gap-repair.md`.
- `raw_waveform_audit.py` — reusable matched-control robustness audit: identical fit/test rows, timing/distance/publication-aware coda mask, observation-day ERA5 controls, fixed 31-day grid and 90-day blocked score uncertainty; retains input snapshots, fitted weights and per-day predictions. Post-hoc protocol: `docs/raw-waveform-robustness-v2.md`; supersedes the original runner's unmatched incremental/coda interpretation, not its frozen artifacts.
- `raw_waveform_panel.py` — reusable research-only GeoNet waveform QA bundle: fixed 56-window panel, response calibration, spectral/distribution features, raw cache and checksums. Protocol/results: `docs/raw-waveform-stage0.md`.
- `raw_waveform_history.py` — reusable resumable history collector: frozen 2014–2024 monthly FDSN requests, daily night windows plus Monday daytime controls; raw bytes, exact requests, metadata and per-window failures retained locally. Collection protocol: `docs/raw-waveform-history-v1.md`. No forecast scorer or live integration.
- `raw_waveform_score.py` — reusable experimental scoring harness: availability-respecting as-of join (24 h expiry), purged era masks (2014–2018 / 2019–2021 / 2022–2024), train-only offset logistic on a fixed baseline, paired Brier/log scores, and a synthetic self-test with planted-signal, random and nuisance-proxy controls. `--self-test` only by design.
- `raw_waveform_run.py` — one-off probe runner that joins the frozen waveform collection to the frozen v1/v2 30-day Hikurangi answer keys, with calendar-nuisance, intercept-only and coda-mask controls. Interim result recorded in `docs/raw-waveform-history-v1.md`; not wired live.
- `causal_refute.py` — idea 4, the causal-DAG refutation engine. Feeds any
  candidate driver→mainshock edge through a 4-test battery (detrend, sign-stability,
  aftershock-only, phase-surrogate). Output: `data/eval/research/causal_refutation.json`.
  This is the gate to run any future driver through before promoting it.
- `detection_power_v2.py` — standing detection-power oracle for that battery, aligned
  to **actual v2 mainshock timestamps** (not ends of 30-day label runs): fixed
  L=14/W=7 strictly pre-event Gaussian injection, no-wrap day mapping, strict
  non-overlap, clean/random-time/+365 d shifted/v1-aftershock controls, protocol and
  input hashes frozen before any score. Protocol/results:
  `docs/detection-power-oracle-v2.md`; artifacts under
  `data/eval/research/detection_power_v2/`. Supersedes the v1 alignment, not the v1
  driver refutations.
- `superforecaster.py` — idea 3, the point-in-time superforecaster harness.
  Generates leak-safe briefings (only data available at issue date T) and
  Brier-scores forecasts vs the climatology baseline. Output:
  `data/eval/research/superforecaster_briefings.json`. Use to score any forecaster
  (human or model) against the dumb baseline.
- `carbon_high_audit_v1.py` — read-only reproduction of the Carbon High
  scoring/provenance backlog: label/alias parity, prune and atomic writes (temp
  fixtures only), `insar_verify` JSONL leniency, overlap fallback, Davidson
  lag/cutoff, catalog grid/b-value/mutation and SPF prefix invariance. Writes
  `data/eval/research/carbon_high_audit_v1/matrix.json`; tests in
  `tests/test_carbon_high_audit_v1.py`. Protocol and verdicts:
  `docs/carbon-high-audit-v1.md`. Never touches a live ledger, batch or schedule.

- `carbon_grading_v2.py` — offline, versioned grading with explicit v1/v2 and tolerance results, canonical regions and maturity checks; see `docs/carbon-grading-v2.md`.
- `carbon_timing_v2.py` — strict non-overlap diagnostic and Davidson recipe replay into a separate research export; see `docs/carbon-timing-v2.md`.
- `carbon_integrity_v2.py` / `carbon_catalog_v2.py` — research-only strict manifest validation, no-clobber publication, grid ID and catalog magnitude-floor comparisons; see `docs/carbon-integrity-v2.md`.
- `carbon_inventory.py` — reusable feasibility inventory for paired InSAR coherence and inter-station seismic records; see `docs/carbon-data-inventory-v1.md`.

## Idea 2 (world model) — Colab GPU bundle
Kept for the optional deep-model run (GRU/transformer on a T4); not wired live.
- `world_model_wave1.py` — wave-1 column selector + persistence/ridge baselines
  (writes `data/features/wave1_daily.parquet` + manifest).
- `world_model_train.py` — self-contained next-frame predictor
  (`--backend joint_state|gru|transformer`), Colab-ready.
- `export_world_model_colab.py` — packages the parquet + trainer + notebook into
  the `world_model_colab/` upload folder.

## One-off probes (historical record — results already recorded as negatives)
- `adaptive_surprise.py` — adaptive/detrended world-model surprise vs mainshocks
  (null).
- `world_latent_bench.py` — world-model latent state scored via the idea-bench
  harness (0/32 passed).

## Hikurangi-7 coda pilot (blinded measurement feasibility)
- `hikurangi7_coda_pilot.py` — standing tool: bounded-budget coda-Q measurement
  harness (catalogue → waveforms → Qc fits → yield/precision/heterogeneity
  report). No outcome, label or forecast path exists in the code; raw bytes and
  per-URL receipts are kept and reused. Protocol and results:
  `docs/hikurangi7-coda-pilot-v1.md`, outputs in
  `data/eval/research/hikurangi7_coda_pilot_v1/`.
- `hikurangi7_coda_repeat_v2.py` — standing tool: blinded fixed-path coda-Q
  repeatability check on a disjoint small-event window. Freezes band/window/QC
  on the v1 pilot, measures S-P from the waveform, decomposes pooled vs
  within-station/near-source scatter with clustered uncertainty, and reports
  weekly reliability and station drop-out. Measurement only. Protocol/results:
  `docs/hikurangi7-coda-repeat-v2.md`, outputs in
  `data/eval/research/hikurangi7_coda_repeat_v2/`.

- `hikurangi7_ambient_noise_v2.py` — standing tool: continuous inter-station
  ambient-noise dv/v pipeline (protocol → plan → acquire → verify → measure →
  report → manifest). One official GeoNet station-day object per request, hard
  request/byte/disk caps, append-only per-request receipts, resumable cache,
  full-day duty, hourly CC stacks, stretching + MWCS, trailing 21/7 reference,
  dependence-adjusted precision. Outcome-blind by URL guard. Protocol/results:
  `docs/hikurangi7-ambient-noise-v2.md`, outputs in
  `data/eval/research/hikurangi7_ambient_noise_v2/`. Launcher:
  `run_hikurangi7_ambient_noise_v2.ps1`.

- `hikurangi7_transfer_feasibility_v1.py` — one-off audit: local-catalog
  feasibility of a Japan/Chile/NZ leave-one-region transfer study for the fixed
  Hikurangi M5+/7d target. Read-only counts, mechanism/thrust and magnitude-basis
  comparability, issue-time availability, registry novelty, GO/NO-GO gate. No
  model fit, no score, no network. Protocol/results:
  `docs/hikurangi7-transfer-feasibility-v1.md`,
  `data/eval/research/hikurangi7_transfer_feasibility_v1/`.

## Additional Carbon, Solar, Oracle & Hikurangi-7 audit/NO-GO records
- `solar_carbon_v1.py` — narrow/negative southward-Bz & low-flux 30d retest (`docs/solar-carbon-v1.md`).
- `carbon_weakstack.py` — frozen weak-driver stack (`docs/carbon-weakstack-protocol-v1.md`, `docs/carbon-weakstack-v1.md`; `0/6` passed).
- `detection_power.py` — v1 detection-power oracle spec/results (`docs/detection-power-oracle.md`, `docs/detection-power-oracle-results.md`; superseded in alignment by `detection-power-oracle-v2.md`).
- `docs/carbon-high-followup.md` — Carbon High follow-up backlog behind `docs/carbon-high-audit-v1.md`.
- Hikurangi-7 audit & feasibility gates (all NO-GO / deferred on the 7d M5+ target; do not re-tread): `hikurangi7_phase0.py` (`docs/hikurangi7-phase0.md`), `hikurangi7_intake_v1.py` (`docs/hikurangi7-intake-v1.md`), `hikurangi7_label_v1.py` (`docs/hikurangi7-label-v1.md`), `hikurangi7_oracle_stress_v1.py` (`docs/hikurangi7-oracle-stress-v1.md`), `docs/hikurangi7-antigravity-triage-v1.md`, `docs/hikurangi7-ambient-noise-v1.md`, `hikurangi7_coda_roster_v3.py` (`docs/hikurangi7-coda-roster-v3.md`), `hikurangi7_boundary_exchange_v1.py` (`docs/hikurangi7-boundary-exchange-v1.md`), `hikurangi7_repeater_stress_divergence_v1.py` (`docs/hikurangi7-repeater-stress-divergence-v1.md`), `hikurangi7_stress_shadow_reactivation_v1.py` (`docs/hikurangi7-stress-shadow-reactivation-v1.md`).

All scripts are standalone research; none are wired into the daily-cards or
weekly-refresh pipeline. Generated outputs live in `data/eval/research/` (gitignored).
