"""Bz-south family sweep (v2) — research bench only. Never writes issued p.

Version 2 corrections over the preserved v1 run:
  * Missing OMNI inputs stay NaN instead of becoming 0.0 / False ("off") flags.
  * Evaluates both 7-day and 30-day outcome horizons explicitly so driver lag
    is not conflated with outcome window length.
  * Uses causal decluster answer key version 2 (LABEL_V2) and records both
    horizon_days and label_version on every row.
  * Writes versioned outputs (bz_south_sweep_v2.{json,csv}), preserving v1 files.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eqpred.catalog import load_comcat
from eqpred.eval.decluster import LABEL_V2, fresh_hits
from eqpred.eval.honest import era_masks, week_mask
from eqpred.eval.hunt import _spearman, benjamini_hochberg
from eqpred.paths import data_dir, feature_dir
from eqpred.regions import REGIONS
from eqpred.stamp import parse_utc

TRAIN_END = "2018-12-31"
HOLDOUT_START = "2019-01-01"
HORIZONS = (7, 30)
LABEL_VERSION = LABEL_V2

TARGETS = (
    ("global", 7.0),
    ("hikurangi", 5.0),
    ("alpine", 5.0),
    ("kermadec", 6.0),
)

THRESHOLDS = (-2.0, -4.0, -5.0, -8.0, -10.0)
WINDOWS = (3, 7, 14, 27)
LAGS = (0, 1, 2, 3, 7, 14, 27)

HOLDOUT_P = 0.05
FDR_Q = 0.10


def _streak_run(flag: np.ndarray, n: int, min_valid: int) -> np.ndarray:
    """Longest consecutive True run within trailing window n; NaN if too few valid days."""
    res = np.full(len(flag), np.nan, dtype=float)
    arr = np.asarray(flag, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - n + 1)
        seg = arr[lo : i + 1]
        if int(np.isfinite(seg).sum()) < min_valid:
            continue
        best = cur = 0
        for x in seg:
            if np.isfinite(x) and x > 0.5:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        res[i] = float(best)
    return res


def _build_variants(feat: pd.DataFrame) -> pd.DataFrame:
    bz = pd.to_numeric(feat["imf_bz_nt"], errors="coerce")
    by = pd.to_numeric(feat["imf_by_nt"], errors="coerce") if "imf_by_nt" in feat.columns else pd.Series(np.nan, index=feat.index)
    wind = pd.to_numeric(feat["solar_wind_speed_kms"], errors="coerce")
    kp = pd.to_numeric(feat["kp"], errors="coerce")
    dst = pd.to_numeric(feat["dst_nt"], errors="coerce")

    bz_arr = bz.to_numpy(dtype=float)
    neg = np.where(np.isfinite(bz_arr), np.where(bz_arr < 0.0, -bz_arr, 0.0), np.nan)
    out = pd.DataFrame(index=feat.index)

    for w in WINDOWS:
        min_p = max(2, w // 2)
        out[f"south_min_{w}d"] = bz.rolling(w, min_periods=min_p).min().to_numpy()
        out[f"south_mean_{w}d"] = bz.rolling(w, min_periods=min_p).mean().to_numpy()
        out[f"south_sum_neg_{w}d"] = pd.Series(neg, index=feat.index).rolling(w, min_periods=min_p).sum().to_numpy()

    for thr in THRESHOLDS:
        below_arr = np.where(np.isfinite(bz_arr), (bz_arr < thr).astype(float), np.nan)
        below_s = pd.Series(below_arr, index=feat.index)
        tag = int(abs(thr))
        for w in WINDOWS:
            min_p = max(2, w // 2)
            out[f"south_days{tag}_{w}d"] = below_s.rolling(w, min_periods=min_p).sum().to_numpy()
            out[f"south_frac{tag}_{w}d"] = below_s.rolling(w, min_periods=min_p).mean().to_numpy()

        out[f"south_streak{tag}_14d"] = _streak_run(below_arr, 14, min_valid=7)

        onset = np.full(len(bz_arr), np.nan, dtype=float)
        last_cross: int | None = None
        for i in range(len(bz_arr)):
            if np.isfinite(below_arr[i]) and below_arr[i] > 0.5:
                last_cross = i
            if last_cross is not None and np.isfinite(bz_arr[i]):
                onset[i] = float(min(90, i - last_cross))
        out[f"south_onset{tag}"] = onset

    out["south_peak_14d"] = bz.rolling(14, min_periods=7).min().to_numpy()

    south = np.where(np.isfinite(bz_arr), np.clip(-bz_arr, 0.0, None), np.nan)
    out["south_by_3d"] = pd.Series(south * by.to_numpy(dtype=float), index=feat.index).rolling(3, min_periods=2).mean().to_numpy()

    kp_arr = kp.to_numpy(dtype=float)
    wind_arr = wind.to_numpy(dtype=float)
    dst_arr = dst.to_numpy(dtype=float)
    out["south_gate_kp_1d"] = south * np.where(np.isfinite(kp_arr), np.clip(kp_arr, 0.0, None), np.nan)
    out["south_gate_wind_1d"] = south * np.where(np.isfinite(wind_arr), np.clip(wind_arr, 0.0, None), np.nan)
    out["south_gate_dst_1d"] = south * np.where(np.isfinite(dst_arr), np.clip(-dst_arr, 0.0, None), np.nan)
    out["south_flux_x_wind_7d"] = pd.Series(south * wind_arr, index=feat.index).rolling(7, min_periods=4).sum().to_numpy()

    return out


def _shift(raw: np.ndarray, lag: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if lag <= 0:
        return arr.copy()
    out = np.full(len(arr), np.nan, dtype=float)
    if lag < len(arr):
        out[lag:] = arr[:-lag]
    return out


def main() -> None:
    root = Path.cwd()
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet").copy()
    feat["issue_time"] = parse_utc(feat["issue_time"])

    catalog = load_comcat(root).copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog["available_at"] = (
        parse_utc(catalog["available_at"]) if "available_at" in catalog.columns else catalog["observed_at"]
    )

    variants = _build_variants(feat)
    days = pd.DatetimeIndex(feat["issue_time"])
    catalog_end = catalog["observed_at"].max()

    trials: list[dict] = []
    confirm_starts: dict[int, str] = {}

    for horizon in HORIZONS:
        closed = days + pd.Timedelta(days=horizon) <= catalog_end
        discover_raw, confirm_raw, replay_raw, confirm_start = era_masks(
            days, closed, TRAIN_END, HOLDOUT_START, purge=horizon
        )
        confirm_starts[horizon] = str(confirm_start)
        discover_mask = week_mask(discover_raw, stride=horizon)
        confirm_mask = week_mask(confirm_raw, stride=horizon)
        replay_mask = week_mask(replay_raw, stride=horizon)

        for region_id, mag in TARGETS:
            region = REGIONS[region_id]
            hits = fresh_hits(catalog, region, mag, days, horizon, label_version=LABEL_VERSION).astype(float)
            for vcol in variants.columns:
                raw = variants[vcol].to_numpy(dtype=float)
                for lag in LAGS:
                    driver = _shift(raw, lag)
                    train_rho, train_p, train_n = _spearman(driver[discover_mask], hits[discover_mask])
                    confirm_rho, confirm_p, confirm_n = _spearman(driver[confirm_mask], hits[confirm_mask])
                    replay_rho, replay_p, replay_n = _spearman(driver[replay_mask], hits[replay_mask])
                    trials.append({
                        "variant": vcol,
                        "region": region_id,
                        "magnitude_min": float(mag),
                        "horizon_days": int(horizon),
                        "label_version": int(LABEL_VERSION),
                        "lag_days": int(lag),
                        "train_n": train_n,
                        "train_rho": train_rho,
                        "train_p": train_p,
                        "confirm_n": confirm_n,
                        "confirm_rho": confirm_rho,
                        "confirm_p": confirm_p,
                        "replay_n": replay_n,
                        "replay_rho": replay_rho,
                        "replay_p": replay_p,
                    })

    pvals = np.array([t["train_p"] if t["train_p"] is not None else 1.0 for t in trials], dtype=float)
    qvals = benjamini_hochberg(pvals)
    for t, q in zip(trials, qvals, strict=True):
        t["train_q"] = float(q) if t["train_p"] is not None else None
        t["discovered"] = bool(t["train_q"] is not None and t["train_q"] < FDR_Q)
        t["confirmed"] = bool(
            t["discovered"]
            and t["train_rho"] is not None
            and t["confirm_rho"] is not None
            and t["train_rho"] * t["confirm_rho"] > 0
            and t["confirm_p"] is not None
            and t["confirm_p"] < HOLDOUT_P
        )
        t["replayed"] = bool(
            t["confirmed"]
            and t["replay_rho"] is not None
            and t["train_rho"] is not None
            and t["train_rho"] * t["replay_rho"] > 0
            and t["replay_p"] is not None
            and t["replay_p"] < HOLDOUT_P
        )

    confirmed = [t for t in trials if t["confirmed"]]
    replayed = [t for t in trials if t["replayed"]]
    summary = {
        "version": 2,
        "train_end": TRAIN_END,
        "holdout_start": HOLDOUT_START,
        "confirm_starts": confirm_starts,
        "horizons_days": list(HORIZONS),
        "label_version": LABEL_VERSION,
        "n_variants": len(variants.columns),
        "n_trials": len(trials),
        "n_discovered": int(sum(1 for t in trials if t["discovered"])),
        "n_confirmed": len(confirmed),
        "n_replayed": len(replayed),
        "top_confirm": sorted(confirmed, key=lambda t: abs(t["confirm_rho"] or 0), reverse=True)[:30],
        "top_replay": sorted(replayed, key=lambda t: abs(t["replay_rho"] or 0), reverse=True)[:30],
        "note": (
            "Version 2 Bz-south sweep: NaN-preserving flags, explicit 7d and 30d outcome "
            "horizons, causal decluster label v2. Correlation screening only (not forecast "
            "calibration or usual-rate Brier lift). Nothing writes issued p; v1 files preserved."
        ),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }

    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    report_path = dest / "bz_south_sweep_v2.json"
    csv_path = dest / "bz_south_sweep_v2.csv"
    report_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(trials).to_csv(csv_path, index=False)

    print(
        f"v2 variants={len(variants.columns)} trials={len(trials)} "
        f"discovered={summary['n_discovered']} confirmed={summary['n_confirmed']} "
        f"replayed={summary['n_replayed']}"
    )


if __name__ == "__main__":
    main()
