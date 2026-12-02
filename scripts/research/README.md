# scripts/research — research probes and standing tools

Run everything with the checkout interpreter: `.venv/Scripts/python.exe`.

## Standing tools (permanent — reuse for future candidates)
- `gravity_native_reference_replay.py` — rebuilds native GRACE fields with the fixed immutable reference and replays the historical detector comparison into a new tree. It does not rewrite the old scores or the December issue. See `docs/gravity-shadow-audit-v1.md`.
- `gravity_shadow_audit.py` and `gravity_shadow_score.py` — outcome-blind replay of the frozen December issue and offline, maturity-gated catalog comparison; historical v1 results are not skill evidence. See `docs/gravity-shadow-audit-v1.md`.
- `insar_spatial_c0.py` — deterministic peak-location probe on cached unwrapped interferograms. It does not score frame averages or train an image model. See `docs/insar-spatial-c0.md`.
- `insar_gap_score.py` — matched retrospective comparison of original and gap-patched InSAR spatial aggregates against the frozen mainshock label tape and catalog baseline; see `docs/insar-gap-score.md`.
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
- `superforecaster.py` — idea 3, the point-in-time superforecaster harness.
  Generates leak-safe briefings (only data available at issue date T) and
  Brier-scores forecasts vs the climatology baseline. Output:
  `data/eval/research/superforecaster_briefings.json`. Use to score any forecaster
  (human or model) against the dumb baseline.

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

All scripts are standalone research; none are wired into the daily-cards or
weekly-refresh pipeline. Generated outputs live in `data/eval/research/` (gitignored).
