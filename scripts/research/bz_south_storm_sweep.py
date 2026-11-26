"""Bz-south storm-state sweep (v2) — research bench only. Never writes issued p.

Version 2 corrections over the preserved v1 run:
  * Negative daily Dst drops are accurately labelled storm intensification
    (dst_intensification_*), not storm sudden commencement (SSC).
  * Retrospective diagnostic forward shifts slice cleanly with trailing NaNs
    (no np.roll wrap onto the final rows).
  * Missing inputs stay NaN instead of turning into 0.0 ("off") flags.
  * Evaluates explicit 7-day and 30-day outcome horizons under causal decluster
    label version 2 (LABEL_V2).
  * Writes versioned outputs (bz_south_storm_sweep_v2.{json,csv}), preserving v1.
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

LAGS = (0, 1, 2, 3, 7, 14, 27)
HOLDOUT_P = 0.05
FDR_Q = 0.10


def _forward_shift(arr: np.ndarray, steps: int) -> np.ndarray:
    """Shift future values backward by `steps` for retrospective-only diagnostics (trailing NaN, no wrap)."""
    x = np.asarray(arr, dtype=float)
    out = np.full(len(x), np.nan, dtype=float)
    if steps <= 0:
        return x.copy()
    if steps < len(x):
        out[:-steps] = x[steps:]
    return out


def _lag_shift(arr: np.ndarray, lag: int) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    if lag <= 0:
        return x.copy()
    out = np.full(len(x), np.nan, dtype=float)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def _build_variants(feat: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """Return (variants, retrospective_only_cols) with strict NaN propagation."""
    bz = pd.to_numeric(feat["imf_bz_nt"], errors="coerce")
    dst = pd.to_numeric(feat["dst_nt"], errors="coerce")
    ae = pd.to_numeric(feat["ae_nt"], errors="coerce")
    kp = pd.to_numeric(feat["kp"], errors="coerce")
    newell = pd.to_numeric(feat["solar_newell"], errors="coerce") if "solar_newell" in feat.columns else pd.Series(np.nan, index=feat.index)
    epsilon = pd.to_numeric(feat["solar_epsilon"], errors="coerce") if "solar_epsilon" in feat.columns else pd.Series(np.nan, index=feat.index)

    out = pd.DataFrame(index=feat.index)
    retro: set[str] = set()

    bz_arr = bz.to_numpy(dtype=float)
    dst_arr = dst.to_numpy(dtype=float)
    ae_arr = ae.to_numpy(dtype=float)
    kp_arr = kp.to_numpy(dtype=float)

    south = np.where(np.isfinite(bz_arr), np.clip(-bz_arr, 0.0, None), np.nan)

    # 1. Rate of change / southward swing size
    out["bz_drop_1d"] = (bz.shift(1) - bz).clip(lower=0.0).to_numpy()
    out["bz_drop_3d"] = (bz.shift(3) - bz).clip(lower=0.0).to_numpy()
    out["bz_dbdt_1d"] = (bz - bz.shift(1)).to_numpy()

    # 2. Storm-state gating: Bz south AND Dst drop / main-phase storm
    dst_drop_1d = (dst.shift(1) - dst).clip(lower=0.0).to_numpy(dtype=float)
    dst_drop_2d = (dst.shift(2) - dst).clip(lower=0.0).to_numpy(dtype=float)
    dst_storm = np.where(np.isfinite(dst_arr), (dst_arr <= -50.0).astype(float), np.nan)
    bz_south_flag = np.where(np.isfinite(bz_arr), (bz_arr < -5.0).astype(float), np.nan)

    out["dst_drop_1d"] = dst_drop_1d
    out["dst_storm_flag"] = dst_storm
    out["bz_south_x_dstdrop"] = south * dst_drop_1d
    dst_drop20 = np.where(np.isfinite(dst_drop_1d), (dst_drop_1d >= 20.0).astype(float), np.nan)
    out["bz_south_and_dstdrop"] = bz_south_flag * dst_drop20
    out["bz_south_and_storm"] = bz_south_flag * dst_storm

    # 3. Storm intensification (negative daily Dst step >= 30 nT; NOT sudden commencement)
    out["dst_intensification_1d"] = np.where(np.isfinite(dst_drop_1d), (dst_drop_1d >= 30.0).astype(float), np.nan)
    out["dst_intensification_2d"] = np.where(np.isfinite(dst_drop_2d), (dst_drop_2d >= 30.0).astype(float), np.nan)

    # 4. Substorm onset: AE jump (auroral electrojet)
    out["ae_jump_1d"] = (ae - ae.shift(1)).clip(lower=0.0).to_numpy()
    out["ae_substorm"] = np.where(np.isfinite(ae_arr), (ae_arr >= 400.0).astype(float), np.nan)
    out["ae_jump_x_bz_south"] = out["ae_jump_1d"].to_numpy(dtype=float) * south

    # 5. Coupling gating: Newell / epsilon high WHILE Bz south
    newell_arr = newell.to_numpy(dtype=float)
    epsilon_arr = epsilon.to_numpy(dtype=float)
    out["newell_x_south"] = newell_arr * south
    out["epsilon_x_south"] = epsilon_arr * south
    out["newell_x_south_7d"] = pd.Series(newell_arr * south, index=feat.index).rolling(7, min_periods=4).mean().to_numpy()

    # 6. Lead-lag chain: Bz south at t, Dst intensifies at t+1 / t+2 (retrospective-only, no wrap)
    dst_drop_next1 = _forward_shift(dst_drop_1d, 1)
    dst_drop_next2 = _forward_shift(dst_drop_1d, 2)
    next1_flag = np.where(np.isfinite(dst_drop_next1), (dst_drop_next1 >= 20.0).astype(float), np.nan)
    next2_flag = np.where(np.isfinite(dst_drop_next2), (dst_drop_next2 >= 20.0).astype(float), np.nan)
    out["bz_south_leads_dst_intens1"] = south * next1_flag
    out["bz_south_leads_dst_intens2"] = south * next2_flag
    retro.update({"bz_south_leads_dst_intens1", "bz_south_leads_dst_intens2"})

    kp_pos = np.where(np.isfinite(kp_arr), np.clip(kp_arr, 0.0, None), np.nan)
    for w in (1, 3, 7):
        min_p = 1 if w == 1 else max(2, w // 2 + 1)
        out[f"south_flux_{w}d"] = pd.Series(south, index=feat.index).rolling(w, min_periods=min_p).sum().to_numpy()
        out[f"bz_south_kp_{w}d"] = pd.Series(south * kp_pos, index=feat.index).rolling(w, min_periods=min_p).mean().to_numpy()

    return out, retro


def _mark(trials: list[dict]) -> None:
    pvals = np.array([t["train_p"] if t["train_p"] is not None else 1.0 for t in trials], dtype=float)
    qvals = benjamini_hochberg(pvals)
    for t, q in zip(trials, qvals, strict=True):
        t["train_q"] = float(q) if t["train_p"] is not None else None
        t["discovered"] = bool(t["train_q"] is not None and t["train_q"] < FDR_Q)
        t["confirmed"] = bool(
            t["discovered"]
            and t["train_rho"] is not None and t["confirm_rho"] is not None
            and t["train_rho"] * t["confirm_rho"] > 0
            and t["confirm_p"] is not None and t["confirm_p"] < HOLDOUT_P
        )
        t["replayed"] = bool(
            t["confirmed"]
            and t["replay_rho"] is not None and t["train_rho"] is not None
            and t["train_rho"] * t["replay_rho"] > 0
            and t["replay_p"] is not None and t["replay_p"] < HOLDOUT_P
        )


def main() -> None:
    root = Path.cwd()
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet").copy()
    feat["issue_time"] = parse_utc(feat["issue_time"])

    catalog = load_comcat(root).copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog["available_at"] = (
        parse_utc(catalog["available_at"]) if "available_at" in catalog.columns else catalog["observed_at"]
    )

    variants, retro_cols = _build_variants(feat)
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
                    driver = _lag_shift(raw, lag)
                    tr, tp, tn = _spearman(driver[discover_mask], hits[discover_mask])
                    cr, cp, cn = _spearman(driver[confirm_mask], hits[confirm_mask])
                    rr, rp, rn = _spearman(driver[replay_mask], hits[replay_mask])
                    trials.append({
                        "variant": vcol,
                        "region": region_id,
                        "magnitude_min": float(mag),
                        "horizon_days": int(horizon),
                        "label_version": int(LABEL_VERSION),
                        "lag_days": int(lag),
                        "train_n": tn, "train_rho": tr, "train_p": tp,
                        "confirm_n": cn, "confirm_rho": cr, "confirm_p": cp,
                        "replay_n": rn, "replay_rho": rr, "replay_p": rp,
                        "retrospective_only": vcol in retro_cols,
                    })

    _mark(trials)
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
        "retrospective_only_variants": sorted(retro_cols),
        "top_confirm": sorted(confirmed, key=lambda t: abs(t["confirm_rho"] or 0), reverse=True)[:30],
        "top_replay": sorted(replayed, key=lambda t: abs(t["replay_rho"] or 0), reverse=True)[:30],
        "note": (
            "Version 2 storm-state sweep: NaN-preserving flags, storm intensification "
            "terminology (negative Dst step), wrap-free diagnostic forward shifts, "
            "explicit 7d and 30d horizons, causal decluster label v2. Correlation "
            "screening only; nothing writes issued p; v1 files preserved."
        ),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }

    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "bz_south_storm_sweep_v2.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(trials).to_csv(dest / "bz_south_storm_sweep_v2.csv", index=False)

    print(
        f"v2 variants={len(variants.columns)} trials={len(trials)} "
        f"discovered={summary['n_discovered']} confirmed={summary['n_confirmed']} "
        f"replayed={summary['n_replayed']}"
    )


if __name__ == "__main__":
    main()
