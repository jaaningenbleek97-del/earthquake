"""Idea 2 (world model) — wave-1 column selector, missingness filter, baselines.

Refreshed 2026-11-27. The world model pretrains a next-day predictor of the
*joint* wave-1 geophysical state, then treats a spike in prediction error
("surprise") as a regime-change signal. This module is the local, CPU-only
foundation:

  1. Select the wave-1 column subset of data/features/global_daily.parquet
     programmatically (reusing eval.hunt.driver_family, no hand-typed column list).
  2. Leak-safe missingness filter: drop columns with >25% missing on the TRAIN
     split only (never statistics from later data).
  3. Persistence + per-feature ridge next-day baselines on a strict chronological
     split, so the later transformer/GRU (Colab GPU) has a floor to beat.
  4. Write the subset + a small manifest for the Colab export step.

Usage (from the checkout, with the project interpreter):
  .venv/Scripts/python.exe scripts/research/world_model_wave1.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from eqpred.eval.hunt import driver_family
from eqpred.paths import feature_dir

# --- wave membership ---------------------------------------------------------
# Canonical source registry lives in eqpred.ingest.run.{WAVE1..4}_SOURCES.
# driver_family() maps a feature column -> a stable family string. Families below
# are assigned to wave 1 (solar/space-weather + catalog + ephemeris) vs the rest.
WAVE1_FAMILIES = {
    "solar",           # OMNI / SWPC / SILSO / LISIRD / DONKI / HPO / IMF
    "spf",             # Wilcox solar polar fields
    "geometry",        # computed.geometry (lunar/tidal/planetary/calendar)
    "climate",         # NOAA PSL + BOM MJO (climate_, mjo_, olr_, pdo_, amo_, polar_)
    "cosmic",          # Oulu neutron / GLE
    "earth",           # IERS EOP (eop_, lod_, earth_, pole_)
    "dust",            # CNEOS fireball (dust_, fireball_, meteor_)
    "catalog",         # USGS ComCat counts/energy/days-since
    "fresh_catalog",   # first-shock (declustered) catalog features
    "migration",       # epicentral migration
    "graph",           # network-graph catalog metrics
    "coulomb",         # computed tidal Coulomb stress
    "cusp",            # computed cusp/storms
}

# Families whose columns come from waves 2-4 (excluded from the wave-1 model).
WAVE2PLUS_FAMILIES = {
    "wave2",       # the legacy catch-all: gnss/tec/era5/intermagnet/tide/insar/...
    "mass",        # GRACE
    "volcano",     # SO2 / GVP
    "slowslip",    # SSE / tremor / LFE / NIED / Hikurangi repeater
    "interface",   # n_iface_
    "slab",        # n_slab_
    "mechanism",   # CMT / moment-tensor
    "mantle",      # sws_ / swsdb_
    "rupture",     # rupture_
    "offshore",    # obs_
    "pressure",    # pore_
    "schumann",    # schumann_
    "infrasound",  # infra_
    "radio",       # sdarn_
    "combo",       # x_ cross-product interactions (may mix waves)
    "analog",      # analog_ catalog-analog
    "other",       # unclassified
}

# Families that MIX wave-1 and later-wave columns; handled at the column level
# so we do not silently drop wave-1 calendar columns or admit wave-4 columns.
FOIL_FAMILY = "foil"      # cal_* (wave-1) vs wiki_/vlf_/tir_ (waves 3/4)
QUIET_FAMILY = "quiet"    # aardvark_ (wave 4) / qres_/laic_ (research)

FOIL_KEEP_PREFIXES = ("cal_",)   # calendar features are computed.geometry (wave 1)
QUIET_KEEP_PREFIXES = ()         # none of quiet is wave-1
EXCLUDE_PREFIXES = ("n_geonet_", "n_fdsn_")  # Wave 2/3 regional FDSN counts that fall into catalog family
MISSING_EXEMPT_FAMILIES = {"spf"}  # Signature Wilcox SPF starts ~1976 (~70% coverage in 1964-2008)

# --- splits (strictly chronological, no shuffle) -----------------------------
TRAIN_END = pd.Timestamp("2008-12-31", tz="UTC")
VAL_END = pd.Timestamp("2016-12-31", tz="UTC")
# test = everything after VAL_END

MISSING_FRAC = 0.25
WINDOW = 30  # days of history fed to the ridge baseline


def _is_wave1(name: str, family: str) -> bool:
    if name.startswith(EXCLUDE_PREFIXES):
        return False
    if family in WAVE1_FAMILIES:
        return True
    if family in WAVE2PLUS_FAMILIES:
        return False
    if family == FOIL_FAMILY:
        return name.startswith(FOIL_KEEP_PREFIXES)
    if family == QUIET_FAMILY:
        return name.startswith(QUIET_KEEP_PREFIXES)
    return False  # unknown family -> exclude conservatively


def main() -> None:
    frame = pd.read_parquet(feature_dir() / "global_daily.parquet")
    days = pd.to_datetime(frame["issue_time"], utc=True)

    # 1. classify + select ----------------------------------------------------
    families: dict[str, int] = {}
    wave1_cols: list[str] = []
    wave2_cols: list[str] = []
    for col in frame.columns:
        if col == "issue_time":
            continue
        fam = driver_family(col)
        families[fam] = families.get(fam, 0) + 1
        if _is_wave1(col, fam):
            wave1_cols.append(col)
        else:
            wave2_cols.append(col)

    # 2. leak-safe missingness filter (train split only) ----------------------
    train_mask = days <= TRAIN_END
    kept: list[str] = []
    dropped_missing: list[tuple[str, float]] = []
    dropped_constant: list[str] = []
    excluded_wave2plus: list[str] = [c for c in wave2_cols if c.startswith(EXCLUDE_PREFIXES)]
    fam_stats: dict[str, dict[str, object]] = {}
    for col in wave1_cols:
        fam = driver_family(col)
        entry = fam_stats.setdefault(
            fam,
            {
                "n_wave1": 0,
                "n_kept": 0,
                "n_dropped_missing": 0,
                "n_dropped_constant": 0,
                "exempt_from_missing_filter": fam in MISSING_EXEMPT_FAMILIES,
                "_cov": [],
            },
        )
        entry["n_wave1"] = int(entry["n_wave1"]) + 1
        series = pd.to_numeric(frame[col], errors="coerce")
        train = series[train_mask]
        n = len(train)
        miss = float(train.isna().mean())
        entry["_cov"].append(1.0 - miss)
        if n == 0 or (miss > MISSING_FRAC and fam not in MISSING_EXEMPT_FAMILIES):
            dropped_missing.append((col, round(miss, 3)))
            entry["n_dropped_missing"] = int(entry["n_dropped_missing"]) + 1
            continue
        # near-constant features carry no next-day signal
        finite = train.dropna()
        if finite.nunique() <= 1:
            dropped_constant.append(col)
            entry["n_dropped_constant"] = int(entry["n_dropped_constant"]) + 1
            continue
        kept.append(col)
        entry["n_kept"] = int(entry["n_kept"]) + 1

    family_train_coverage: dict[str, dict[str, object]] = {}
    for fam, entry in sorted(fam_stats.items(), key=lambda kv: -int(kv[1]["n_wave1"])):
        covs = entry.pop("_cov")
        family_train_coverage[fam] = {
            **entry,
            "mean_train_coverage": round(float(np.mean(covs)), 4) if covs else 0.0,
            "min_train_coverage": round(float(np.min(covs)), 4) if covs else 0.0,
            "max_train_coverage": round(float(np.max(covs)), 4) if covs else 0.0,
        }

    # 3. build the subset + manifest -----------------------------------------
    subset = frame[["issue_time", *kept]].copy()
    out_path = feature_dir() / "wave1_daily.parquet"
    subset.to_parquet(out_path, index=False)

    # 4. baselines (persistence vs ridge), compared PER FEATURE --------------
    X = subset.set_index("issue_time").apply(pd.to_numeric, errors="coerce")
    X = X.asfreq("D")  # ensure a continuous daily axis
    Xv = X.to_numpy(dtype=float)
    row_days = X.index
    train_rows = np.asarray(row_days <= TRAIN_END)
    test_rows = np.asarray(row_days > VAL_END)
    n_feat = Xv.shape[1]

    def rmse_skipnan(a: np.ndarray, b: np.ndarray) -> float:
        d = a - b
        d = d[np.isfinite(d)]
        return float(np.sqrt(np.mean(d * d))) if d.size else float("nan")

    persist_errs: list[float] = []
    ridge_errs: list[float] = []
    norm_persist: list[float] = []
    norm_ridge: list[float] = []
    for j in range(n_feat):
        col = Xv[:, j]
        train_vals = col[train_rows]
        train_vals = train_vals[np.isfinite(train_vals)]
        scale = float(np.nanstd(train_vals)) if train_vals.size else float("nan")
        scale = scale if (np.isfinite(scale) and scale > 0) else float("nan")

        # persistence: yhat[t] = x[t]
        pme = np.isfinite(col[:-1]) & np.isfinite(col[1:])
        pers = rmse_skipnan(col[1:][pme & test_rows[1:]], col[:-1][pme & test_rows[1:]])
        persist_errs.append(pers)

        # ridge: per-feature AR(WINDOW) on train rows, predict test rows
        rows = [np.roll(col, lag) for lag in range(1, WINDOW + 1)]
        lagmat = np.vstack(rows).T
        lagmat[:WINDOW] = np.nan
        tr = train_rows & np.isfinite(col) & np.isfinite(lagmat).all(axis=1)
        te = test_rows & np.isfinite(col) & np.isfinite(lagmat).all(axis=1)
        if tr.sum() < 200 or te.sum() < 10:
            ridge_errs.append(float("nan"))
        else:
            mdl = Ridge(alpha=1.0)
            mdl.fit(lagmat[tr], col[tr])
            ridge_errs.append(rmse_skipnan(mdl.predict(lagmat[te]), col[te]))

        if np.isfinite(scale):
            norm_persist.append(pers / scale if np.isfinite(pers) else float("nan"))
            norm_ridge.append(ridge_errs[-1] / scale if np.isfinite(ridge_errs[-1]) else float("nan"))

    persist_arr = np.asarray(persist_errs, dtype=float)
    ridge_arr = np.asarray(ridge_errs, dtype=float)
    both = np.isfinite(persist_arr) & np.isfinite(ridge_arr)
    ridge_win = int(np.sum(ridge_arr[both] < persist_arr[both]))
    ridge_total = int(both.sum())
    persist_mean = float(np.nanmean(persist_arr[both])) if ridge_total else float("nan")
    ridge_mean = float(np.nanmean(ridge_arr[both])) if ridge_total else float("nan")
    n_persist = float(np.nanmean(norm_persist)) if norm_persist else float("nan")
    n_ridge = float(np.nanmean(norm_ridge)) if norm_ridge else float("nan")

    manifest = {
        "source": "global_daily.parquet",
        "n_rows": int(len(subset)),
        "n_columns_total": int(frame.shape[1]),
        "n_wave1_before_filter": len(wave1_cols),
        "n_kept": len(kept),
        "n_dropped_missing": len(dropped_missing),
        "n_dropped_constant": len(dropped_constant),
        "excluded_prefixes": list(EXCLUDE_PREFIXES),
        "excluded_prefix_columns": excluded_wave2plus,
        "missing_exempt_families": sorted(MISSING_EXEMPT_FAMILIES),
        "family_census": families,
        "family_train_coverage": family_train_coverage,
        "missing_frac_threshold": MISSING_FRAC,
        "split": {"train_end": str(TRAIN_END), "val_end": str(VAL_END)},
        "baselines": {
            "persistence_mean_rmse_test": round(persist_mean, 6),
            "ridge_mean_rmse_test": round(ridge_mean, 6),
            "persistence_mean_rmse_normalized": round(n_persist, 6),
            "ridge_mean_rmse_normalized": round(n_ridge, 6),
            "ridge_beats_persistence_features": f"{ridge_win}/{ridge_total}",
        },
    }
    (feature_dir() / "wave1_daily.manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # --- report --------------------------------------------------------------
    print("=== wave-1 selector ===")
    print(f"total cols: {frame.shape[1]}  | wave-1 before filter: {len(wave1_cols)}  "
          f"| kept: {len(kept)}  | dropped missing: {len(dropped_missing)}  "
          f"| dropped constant: {len(dropped_constant)}")
    print(f"excluded wave2+ columns ({len(excluded_wave2plus)}): {excluded_wave2plus}")
    print(f"subset written: {out_path}")
    print("\n=== per-family train-era (1964-2008) coverage ===")
    for fam, info in family_train_coverage.items():
        tag = " [EXEMPT]" if info["exempt_from_missing_filter"] else ""
        print(
            f"  {fam:16s} kept {int(info['n_kept']):3d}/{int(info['n_wave1']):3d}  "
            f"cov mean={float(info['mean_train_coverage']):.1%} "
            f"[{float(info['min_train_coverage']):.1%}..{float(info['max_train_coverage']):.1%}]{tag}"
        )
    print("\n=== family census (col -> family) ===")
    for fam, n in sorted(families.items(), key=lambda kv: -kv[1]):
        mark = "W1" if fam in WAVE1_FAMILIES else ("W2+" if fam in WAVE2PLUS_FAMILIES else "  ")
        print(f"  {mark} {fam:16s} {n}")
    print("\n=== dropped (missing > threshold) sample ===")
    for col, miss in sorted(dropped_missing, key=lambda kv: -kv[1])[:20]:
        print(f"  {col:32s} {miss}")
    print("\n=== baselines (test: 2017+), per-feature ===")
    print(f"persistence mean RMSE (per feat): {persist_mean:.6f}  | normalized: {n_persist:.6f}")
    print(f"ridge mean RMSE (per feat):       {ridge_mean:.6f}  | normalized: {n_ridge:.6f}")
    print(f"ridge beats persistence on {ridge_win}/{ridge_total} features")


if __name__ == "__main__":
    main()
