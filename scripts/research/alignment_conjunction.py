"""Alignment conjunction test (v2) — research bench only. Never writes issued p.

Version 2 corrections over the preserved v1 run:
  * Missing inputs stay NaN instead of turning into 0.0 ("off") flags; conjunction
    flags (n_aligned, any_3plus, all_aligned) require all four component flags
    to be finite on that morning.
  * Evaluates explicit 5-day, 7-day, and 30-day outcome horizons under causal
    decluster label version 2 (LABEL_V2).
  * Explicitly marks cells with fewer than MIN_ON_EVENTS firing rows as
    `insufficient_sample=True` so 0 firing rows is never misread as evidence of
    zero physical effect.
  * Writes alignment_conjunction_v2.json, preserving v1 untouched.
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
HOLDOUT_P = 0.05
FDR_Q = 0.10
MIN_ON_SAMPLE = 5


def _z_rank(s: pd.Series, win: int = 3650) -> pd.Series:
    """Rolling percentile (0..1) relative to a trailing baseline."""
    return s.rolling(win, min_periods=365).rank(pct=True)


def _storm_flag(dst: pd.Series, kp: pd.Series) -> np.ndarray:
    """1.0 if either index crosses storm threshold; 0.0 if both finite and sub-storm; NaN otherwise."""
    d = dst.to_numpy(dtype=float)
    k = kp.to_numpy(dtype=float)
    d_on = np.isfinite(d) & (d <= -50.0)
    k_on = np.isfinite(k) & (k >= 5.0)
    both_off = np.isfinite(d) & (d > -50.0) & np.isfinite(k) & (k < 5.0)
    return np.where(d_on | k_on, 1.0, np.where(both_off, 0.0, np.nan))


def _build_flags(feat: pd.DataFrame, train_end: str | None = None) -> pd.DataFrame:
    _ = train_end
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
    out["all_aligned"] = np.where(all_valid, (raw_sum >= 4.0).astype(float), np.nan)
    out["any_3plus"] = np.where(all_valid, (raw_sum >= 3.0).astype(float), np.nan)
    return out


def _bench(mask: np.ndarray, driver: np.ndarray, hits: np.ndarray, label: str, on: bool = True) -> dict:
    """On/off hit rates restricted to mornings with a finite driver."""
    ok = mask & np.isfinite(driver)
    on_flag = (driver > 0.5) if on else (driver <= 0.5)
    onmask = ok & on_flag
    offmask = ok & ~on_flag
    n_on = int(onmask.sum())
    n_off = int(offmask.sum())
    r_on = float(hits[onmask].mean()) if n_on else None
    r_off = float(hits[offmask].mean()) if n_off else None
    lift = (r_on / r_off) if (r_on is not None and r_off is not None and r_off > 0) else None
    return {
        "label": label,
        "n_on": n_on,
        "n_off": n_off,
        "insufficient_sample": bool(n_on < MIN_ON_SAMPLE),
        "rate_on": r_on,
        "rate_off": r_off,
        "lift": lift,
    }


def main() -> None:
    root = Path.cwd()
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet").copy()
    feat["issue_time"] = parse_utc(feat["issue_time"])
    catalog = load_comcat(root).copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog["available_at"] = (
        parse_utc(catalog["available_at"]) if "available_at" in catalog.columns else catalog["observed_at"]
    )

    flags = _build_flags(feat, TRAIN_END)
    days = pd.DatetimeIndex(feat["issue_time"])
    catalog_end = catalog["observed_at"].max()

    flag_cols = [
        "bz_south", "storm", "active_sun", "moon_close",
        "any_3plus", "all_aligned", "n_aligned",
    ]

    per_horizon: dict[str, dict] = {}
    spearman_rows: list[dict] = []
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

        reg_out: dict[str, dict] = {}
        for region_id, mag in TARGETS:
            region = REGIONS[region_id]
            hits = fresh_hits(catalog, region, mag, days, horizon, label_version=LABEL_VERSION).astype(float)
            benches = {}
            for c in flag_cols:
                d = flags[c].to_numpy(dtype=float)
                if c == "n_aligned":
                    ok = discover_mask & np.isfinite(d)
                    hi = ok & (d >= 4.0)
                    lo = ok & (d <= 1.0)
                    n_hi, n_lo = int(hi.sum()), int(lo.sum())
                    r_hi = float(hits[hi].mean()) if n_hi else None
                    r_lo = float(hits[lo].mean()) if n_lo else None
                    benches[c] = {
                        "label": "n_aligned (4 vs 0-1)",
                        "n_hi": n_hi,
                        "n_lo": n_lo,
                        "insufficient_sample": bool(n_hi < MIN_ON_SAMPLE),
                        "rate_hi": r_hi,
                        "rate_lo": r_lo,
                        "lift": (r_hi / r_lo) if (r_hi is not None and r_lo is not None and r_lo > 0) else None,
                    }
                else:
                    benches[c] = _bench(discover_mask, d, hits, c)
            n_al = flags["n_aligned"].to_numpy(dtype=float)
            tr, tp, tn = _spearman(n_al[discover_mask], hits[discover_mask])
            cr, cp, cn = _spearman(n_al[confirm_mask], hits[confirm_mask])
            rr, rp, rn = _spearman(n_al[replay_mask], hits[replay_mask])
            spearman_rows.append({
                "region": region_id,
                "magnitude_min": float(mag),
                "horizon_days": int(horizon),
                "label_version": int(LABEL_VERSION),
                "driver": "n_aligned",
                "train_rho": tr, "train_p": tp, "train_n": tn,
                "confirm_rho": cr, "confirm_p": cp, "confirm_n": cn,
                "replay_rho": rr, "replay_p": rp, "replay_n": rn,
            })
            reg_out[f"{region_id} M{mag:g}"] = benches
        per_horizon[f"{horizon}d"] = reg_out

    pvals = np.array([r["train_p"] if r["train_p"] is not None else 1.0 for r in spearman_rows], dtype=float)
    qvals = benjamini_hochberg(pvals)
    for r, q in zip(spearman_rows, qvals, strict=True):
        r["train_q"] = float(q) if r["train_p"] is not None else None
        r["discovered"] = bool(r["train_q"] is not None and r["train_q"] < FDR_Q)
        r["confirmed"] = bool(
            r["discovered"] and r["train_rho"] is not None and r["confirm_rho"] is not None
            and r["train_rho"] * r["confirm_rho"] > 0
            and r["confirm_p"] is not None and r["confirm_p"] < HOLDOUT_P
        )

    flag_rates = {}
    for c in flag_cols:
        s = flags[c].dropna()
        flag_rates[c] = {"mean_when_valid": float(s.mean()) if len(s) else None, "n_valid_days": int(len(s))}

    summary = {
        "version": 2,
        "train_end": TRAIN_END,
        "holdout_start": HOLDOUT_START,
        "confirm_starts": confirm_starts,
        "horizons_days": list(HORIZONS),
        "label_version": LABEL_VERSION,
        "flags": flag_rates,
        "note": (
            "Version 2 conjunction test: NaN-preserving flags across 5d, 7d, and 30d "
            "outcome horizons under causal decluster label v2. Cells with <5 firing rows "
            "are marked insufficient_sample=True (cannot test an unpopulated conjunction). "
            "Correlation/rate screen only; nothing writes issued p; v1 file preserved."
        ),
        "per_horizon": per_horizon,
        "spearman": spearman_rows,
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }
    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "alignment_conjunction_v2.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    n_disc = sum(1 for r in spearman_rows if r["discovered"])
    n_conf = sum(1 for r in spearman_rows if r["confirmed"])
    print(f"v2 spearman_trials={len(spearman_rows)} discovered={n_disc} confirmed={n_conf}")


if __name__ == "__main__":
    main()
