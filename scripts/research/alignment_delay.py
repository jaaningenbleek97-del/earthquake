"""Alignment delay study (v2) — research bench only. Never writes issued p.

Version 2 corrections over the preserved v1 run:
  * Separates outcome window length (`horizon_days` in {5, 7, 30}) from driver
    delay (`delay_days` in 0..5), so a 5-day outcome test is never confused
    with a 30-day window shifted by 5 days.
  * Missing inputs stay NaN instead of turning into 0.0 ("off") flags.
  * Uses causal decluster label version 2 (LABEL_V2).
  * Writes versioned outputs (alignment_delay_v2.{json,csv}), preserving v1.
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
HORIZONS = (5, 7, 30)
LABEL_VERSION = LABEL_V2
TARGETS = (("global", 7.0), ("hikurangi", 5.0), ("alpine", 5.0), ("kermadec", 6.0))
DELAYS = (0, 1, 2, 3, 4, 5)
HOLDOUT_P = 0.05
FDR_Q = 0.10


def _z_rank(s: pd.Series, win: int = 3650) -> pd.Series:
    return s.rolling(win, min_periods=365).rank(pct=True)


def _storm_flag(dst: pd.Series, kp: pd.Series) -> np.ndarray:
    d = dst.to_numpy(dtype=float)
    k = kp.to_numpy(dtype=float)
    d_on = np.isfinite(d) & (d <= -50.0)
    k_on = np.isfinite(k) & (k >= 5.0)
    both_off = np.isfinite(d) & (d > -50.0) & np.isfinite(k) & (k < 5.0)
    return np.where(d_on | k_on, 1.0, np.where(both_off, 0.0, np.nan))


def _build_flags(feat: pd.DataFrame) -> pd.DataFrame:
    bz = pd.to_numeric(feat["imf_bz_nt"], errors="coerce")
    dst = pd.to_numeric(feat["dst_nt"], errors="coerce")
    kp = pd.to_numeric(feat["kp"], errors="coerce")
    f107 = pd.to_numeric(feat["f107"], errors="coerce")
    dist = pd.to_numeric(feat["lunar_distance_re"], errors="coerce")
    out = pd.DataFrame(index=feat.index)

    bz_arr = bz.to_numpy(dtype=float)
    out["bz_south"] = np.where(np.isfinite(bz_arr), (bz_arr < -5.0).astype(float), np.nan)
    out["storm"] = _storm_flag(dst, kp)

    f107_pct = _z_rank(f107).to_numpy(dtype=float)
    out["active_sun"] = np.where(np.isfinite(f107_pct), (f107_pct >= 0.9).astype(float), np.nan)

    dist_pct = (1.0 - _z_rank(dist)).to_numpy(dtype=float)
    out["moon_close"] = np.where(np.isfinite(dist_pct), (dist_pct >= 0.9).astype(float), np.nan)

    comp = out[["bz_south", "storm", "active_sun", "moon_close"]]
    all_valid = comp.notna().all(axis=1).to_numpy()
    raw_sum = comp.sum(axis=1, min_count=4).to_numpy(dtype=float)
    out["n_aligned"] = np.where(all_valid, raw_sum, np.nan)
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

    flags = _build_flags(feat)
    days = pd.DatetimeIndex(feat["issue_time"])
    catalog_end = catalog["observed_at"].max()

    drivers = ["bz_south", "storm", "active_sun", "moon_close", "n_aligned"]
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
            for drv in drivers:
                raw = flags[drv].to_numpy(dtype=float)
                for lag in DELAYS:
                    d = _shift(raw, lag)
                    tr, tp, tn = _spearman(d[discover_mask], hits[discover_mask])
                    cr, cp, cn = _spearman(d[confirm_mask], hits[confirm_mask])
                    rr, rp, rn = _spearman(d[replay_mask], hits[replay_mask])
                    trials.append({
                        "driver": drv,
                        "region": region_id,
                        "magnitude_min": float(mag),
                        "horizon_days": int(horizon),
                        "label_version": int(LABEL_VERSION),
                        "delay_days": int(lag),
                        "train_rho": tr, "train_p": tp, "train_n": tn,
                        "confirm_rho": cr, "confirm_p": cp, "confirm_n": cn,
                        "replay_rho": rr, "replay_p": rp, "replay_n": rn,
                    })

    pvals = np.array([t["train_p"] if t["train_p"] is not None else 1.0 for t in trials], dtype=float)
    qvals = benjamini_hochberg(pvals)
    for t, q in zip(trials, qvals, strict=True):
        t["train_q"] = float(q) if t["train_p"] is not None else None
        t["discovered"] = bool(t["train_q"] is not None and t["train_q"] < FDR_Q)
        t["confirmed"] = bool(
            t["discovered"] and t["train_rho"] is not None and t["confirm_rho"] is not None
            and t["train_rho"] * t["confirm_rho"] > 0
            and t["confirm_p"] is not None and t["confirm_p"] < HOLDOUT_P
        )
        t["replayed"] = bool(
            t["confirmed"] and t["replay_rho"] is not None and t["train_rho"] is not None
            and t["train_rho"] * t["replay_rho"] > 0
            and t["replay_p"] is not None and t["replay_p"] < HOLDOUT_P
        )

    discovered = [t for t in trials if t["discovered"]]
    confirmed = [t for t in trials if t["confirmed"]]
    replayed = [t for t in trials if t["replayed"]]

    summary = {
        "version": 2,
        "train_end": TRAIN_END,
        "holdout_start": HOLDOUT_START,
        "confirm_starts": confirm_starts,
        "horizons_days": list(HORIZONS),
        "label_version": LABEL_VERSION,
        "delays_days": list(DELAYS),
        "n_trials": len(trials),
        "n_discovered": len(discovered),
        "n_confirmed": len(confirmed),
        "n_replayed": len(replayed),
        "top_confirm": sorted(confirmed, key=lambda t: abs(t["confirm_rho"] or 0), reverse=True)[:30],
        "note": (
            "Version 2 alignment delay study: NaN-preserving flags, explicit 5d, 7d, and 30d "
            "outcome horizons separated from 0-5d driver delays, causal decluster label v2. "
            "Correlation screening only; nothing writes issued p; v1 files preserved."
        ),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }
    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "alignment_delay_v2.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(trials).to_csv(dest / "alignment_delay_v2.csv", index=False)

    print(f"v2 trials={len(trials)} discovered={len(discovered)} confirmed={len(confirmed)} replayed={len(replayed)}")


if __name__ == "__main__":
    main()
