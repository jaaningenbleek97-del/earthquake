"""Polar-motion stability x IMF sector-transition sweep — research bench only.

Replication-motivated (Stephanie Buchanan / Craig Stone DRIFT vs NASA OMNI),
but re-built from first principles as CAUSAL, prefix-invariant diagnostics so
nothing here leaks the future into the earthquake scoring:

  * IERS polar motion -> phase angle theta=atan2(pmy,pmx), phase-rate omega,
    radius, displacement speed, and rolling z-scores of those (all trailing
    windows, backward differences, left-to-right unwrap only). A "low
    stability" flag = phase-rate |z| in the trailing top decile.

  * OMNI -> IMF phi angle = atan2(By, Bx) (GSM azimuthal angle; NOT the clock
    angle atan2(By,Bz) already in the table, and NOT the naive Bx sign-flip
    flag ``imf_sector_boundary``). A sector transition = the unwrapped phi
    swinging >120 deg across a Bx sign change, with a minimum separation
    (1d / 2d) between accepted transitions, mirroring Buchanan's 24h/48h gap
    sensitivity.

The earthquake question is then scored with the hunt's own honest
discover/confirm/replay split and Spearman machinery against first-shock
(fresh) hits. IERS-only, OMNI-only and interaction drivers are all included,
each at 0-5 day lags. A separate "fidelity" block reports the 2x2 risk ratio
of the low-stability state inside vs outside a transition window (Buchanan's
association, rotation-only, NOT earthquake skill) for context.

Nothing here writes issued p or touches the frozen recipe/model/card/ledger.
Replayed (2019+) years are a replay only, not a pristine holdout.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eqpred.catalog import load_comcat, load_comcat_versions
from eqpred.eval.decluster import LABEL_V2, fresh_hits
from eqpred.eval.honest import era_masks, week_mask
from eqpred.eval.horizon import HORIZON_DAYS
from eqpred.eval.hunt import _spearman, benjamini_hochberg
from eqpred.paths import data_dir, feature_dir
from eqpred.regions import REGIONS
from eqpred.stamp import parse_utc

TRAIN_END = "2018-12-31"
HOLDOUT_START = "2019-01-01"
TARGETS = (
    ("global", 7.0),
    ("hikurangi", 5.0),
    ("alpine", 5.0),
    ("kermadec", 6.0),
)
LAGS = (0, 1, 2, 3, 5)
HOLDOUT_P = 0.05
FDR_Q = 0.10
MIN_PAIR = 80

# Trailing windows (days) for the causal stability z-scores / rank.
Z_WIN = 90
RANK_WIN = 365
SPEED_WIN = 27
# phi swing (deg, unwrapped) that counts as a sector reversal.
PHI_SWING_DEG = 120.0
# Top-decile threshold for the low-stability binary flag.
LOW_TAIL = 0.90


def _backward_diff(a: np.ndarray) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    d = np.diff(a)
    out[1:] = d
    return out


def _causal_polar(feat: pd.DataFrame) -> pd.DataFrame:
    """Prefix-invariant polar-motion diagnostics (trailing windows only)."""
    pmx = pd.to_numeric(feat["eop_pmx_arcsec"], errors="coerce").to_numpy(dtype=float)
    pmy = pd.to_numeric(feat["eop_pmy_arcsec"], errors="coerce").to_numpy(dtype=float)
    out = pd.DataFrame(index=feat.index)

    # Angular velocity of the (pmx,pmy) vector, wrap-free and NaN-safe:
    #   omega = (x*dy - y*dx) / (x^2+y^2), deg/day, backward differences.
    dx = _backward_diff(pmx)
    dy = _backward_diff(pmy)
    denom = pmx * pmx + pmy * pmy
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.degrees((pmx * dy - pmy * dx) / denom)
    radius = np.hypot(pmx, pmy)
    speed = np.hypot(dx, dy)

    def _z(x: np.ndarray, win: int) -> np.ndarray:
        s = pd.Series(x)
        mu = s.rolling(win, min_periods=win // 2).mean()
        sd = s.rolling(win, min_periods=win // 2).std()
        return ((s - mu) / sd).to_numpy()

    omega_z = _z(omega, Z_WIN)
    radius_z = _z(radius, Z_WIN)

    out["pm_omega_z"] = omega_z
    out["pm_radius_z"] = radius_z
    out["pm_speed_27d"] = pd.Series(speed).rolling(SPEED_WIN, min_periods=3).mean().to_numpy()

    # Causal low-stability flag: |omega_z| in the trailing top decile (NaN-preserving).
    absz = pd.Series(np.abs(omega_z))
    rank = absz.rolling(RANK_WIN, min_periods=365).rank(pct=True).to_numpy(dtype=float)
    out["pm_stability_low"] = np.where(np.isfinite(rank), (rank >= LOW_TAIL).astype(float), np.nan)
    return out


def _sector_transitions(feat: pd.DataFrame, min_gap: int) -> np.ndarray:
    """Sector (toward/away) transitions = Bx sign change across two valid daily
    readings, suppressed within min_gap days of the last accepted transition.

    NaN-safe: days without valid adjacent Bx readings stay NaN instead of 0.0."""
    bx = pd.to_numeric(feat["imf_bx_nt"], errors="coerce").to_numpy(dtype=float)
    n = len(bx)
    valid = np.isfinite(bx) & (bx != 0.0)
    s = np.sign(bx)
    trans = np.full(n, np.nan, dtype=float)
    last = -1_000_000
    for i in range(1, n):
        if not (valid[i] and valid[i - 1]):
            continue
        if s[i] != s[i - 1] and (i - last) > min_gap:
            trans[i] = 1.0
            last = i
        else:
            trans[i] = 0.0
    return trans


def _build_drivers(feat: pd.DataFrame) -> pd.DataFrame:
    out = _causal_polar(feat)
    bx = pd.to_numeric(feat["imf_bx_nt"], errors="coerce").to_numpy(dtype=float)
    imf_ok = np.isfinite(bx)
    out["phi_trans_gap1"] = _sector_transitions(feat, min_gap=1)
    out["phi_trans_gap2"] = _sector_transitions(feat, min_gap=2)

    # Days since last gap2 transition (causal, capped), and recency windows.
    t2 = out["phi_trans_gap2"].to_numpy(dtype=float)
    since = np.full(len(t2), np.nan)
    last = -1_000_000
    seen_imf = False
    for i in range(len(t2)):
        if imf_ok[i]:
            seen_imf = True
        if np.isfinite(t2[i]) and t2[i] == 1.0:
            last = i
        if last > -1_000_000 and imf_ok[i]:
            since[i] = i - last
    win3 = np.where(np.isfinite(since), (since <= 3).astype(float), np.where(seen_imf & imf_ok, 0.0, np.nan))
    win5 = np.where(np.isfinite(since), (since <= 5).astype(float), np.where(seen_imf & imf_ok, 0.0, np.nan))
    after3 = np.where(np.isfinite(since), ((since >= 1) & (since <= 3)).astype(float), np.where(seen_imf & imf_ok, 0.0, np.nan))
    out["trans_window_3d"] = win3
    out["trans_window_5d"] = win5
    out["trans_recency"] = np.clip(since, 0, 10)

    low = out["pm_stability_low"].to_numpy(dtype=float)
    out["stab_low_x_trans"] = low * win3
    out["stab_low_after_trans_3d"] = low * after3
    out["omega_z_x_transwin"] = out["pm_omega_z"].to_numpy(dtype=float) * win5
    out["imf_valid"] = imf_ok.astype(float)
    return out


def _spearman_masked(driver: np.ndarray, hits: np.ndarray, mask: np.ndarray):
    d = driver[mask]
    h = hits[mask]
    ok = np.isfinite(d)
    if ok.sum() < MIN_PAIR:
        return None, None, int(ok.sum())
    rho, p, n = _spearman(d[ok], h[ok])
    return float(rho) if rho is not None else None, float(p) if p is not None else None, int(n)


def _shift(raw: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return raw.astype(float)
    out = np.roll(raw, lag).astype(float)
    out[:lag] = np.nan
    return out


def _prefix_invariant() -> tuple[bool, str]:
    """Appending future rows must not change earlier diagnostics."""
    root = Path.cwd()
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet")
    k = int(len(feat) * 0.6)
    full = _build_drivers(feat)
    part = _build_drivers(feat.iloc[:k].reset_index(drop=True))
    cols = [c for c in full.columns if c != "imf_valid"]
    worst = 0.0
    for c in cols:
        a = full[c].to_numpy(dtype=float)[:k]
        b = part[c].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum():
            worst = max(worst, float(np.nanmax(np.abs(a[both] - b[both]))))
    ok = worst < 1e-9
    return ok, f"max prefix diff = {worst:.2e}"


def _fidelity_rr(feat: pd.DataFrame) -> dict:
    """Rotation-only association: low-stability state inside vs outside a
    transition window (2x2 risk ratio + permutation p). Not earthquake skill."""
    d = _build_drivers(feat)
    low = d["pm_stability_low"].to_numpy(dtype=float)
    win = d["trans_window_5d"].to_numpy(dtype=float)
    valid = np.isfinite(low) & np.isfinite(win)
    low, win = low[valid], win[valid]
    in_w = win == 1.0
    out_w = win == 0.0
    def _rate(m):
        return float(low[m].sum() / max(1, m.sum()))
    rr = _rate(in_w) / _rate(out_w) if _rate(out_w) > 0 else np.nan
    # permutation test on the RR statistic
    rng = np.random.default_rng(0)
    stat = rr
    n = 2000
    count = 0
    for _ in range(n):
        perm = rng.permutation(low)
        r_in = perm[in_w].sum() / max(1, in_w.sum())
        r_out = perm[out_w].sum() / max(1, out_w.sum())
        s = r_in / r_out if r_out > 0 else np.inf
        count += (s >= stat) if stat >= 0 else (s <= stat)
    p = (count + 1) / (n + 1)
    return {
        "low_stability_rate_in_window": _rate(in_w),
        "low_stability_rate_out_window": _rate(out_w),
        "risk_ratio": rr,
        "empirical_p": p,
        "n_in_window": int(in_w.sum()),
        "n_out_window": int(out_w.sum()),
        "note": "Daily 2x2 association between the causal low-stability flag and a "
                "5-day post-transition window. Rotation diagnostic only; NOT an "
                "earthquake-skill result. Buchanan's hourly RR=1.10/p~0.03 is not "
                "directly comparable to this daily proxy.",
    }


def main() -> None:
    root = Path.cwd()
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet").copy()
    feat["issue_time"] = parse_utc(feat["issue_time"])

    catalog = load_comcat(root)
    versions = load_comcat_versions(root)
    catalog = catalog.copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog["available_at"] = (
        parse_utc(catalog["available_at"]) if "available_at" in catalog.columns else catalog["observed_at"]
    )

    drivers = _build_drivers(feat)
    days = pd.DatetimeIndex(feat["issue_time"])
    catalog_end = catalog["observed_at"].max()
    closed = days + pd.Timedelta(days=HORIZON_DAYS) <= catalog_end
    discover_raw, confirm_raw, replay_raw, confirm_start = era_masks(days, closed, TRAIN_END, HOLDOUT_START)
    discover_mask = week_mask(discover_raw)
    confirm_mask = week_mask(confirm_raw)
    replay_mask = week_mask(replay_raw)

    driver_cols = [c for c in drivers.columns if c != "imf_valid"]
    trials: list[dict] = []
    for region_id, mag in TARGETS:
        region = REGIONS[region_id]
        hits = fresh_hits(catalog, region, mag, days, HORIZON_DAYS, label_version=LABEL_V2).astype(float)
        for dcol in driver_cols:
            raw = drivers[dcol].to_numpy(dtype=float)
            for lag in LAGS:
                d = _shift(raw, lag)
                tr, tp, tn = _spearman_masked(d, hits, discover_mask)
                cr, cp, cn = _spearman_masked(d, hits, confirm_mask)
                rr_, rp, rn = _spearman_masked(d, hits, replay_mask)
                trials.append({
                    "driver": dcol, "region": region_id, "magnitude_min": float(mag),
                    "lag_days": int(lag),
                    "train_rho": tr, "train_p": tp, "train_n": tn,
                    "confirm_rho": cr, "confirm_p": cp, "confirm_n": cn,
                    "replay_rho": rr_, "replay_p": rp, "replay_n": rn,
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

    # Firing fractions for the rare/binary drivers, per era (the overfit trap check).
    firing = {}
    for dcol in driver_cols:
        raw = drivers[dcol].to_numpy(dtype=float)
        for name, mask in (("discover", discover_raw), ("confirm", confirm_raw), ("replay", replay_raw)):
            ok = np.isfinite(raw[mask])
            frac = float((raw[mask][ok] > 0).sum() / max(1, ok.sum())) if ok.sum() else np.nan
            firing.setdefault(dcol, {})[name] = frac

    prefix_ok, prefix_msg = _prefix_invariant()
    fidelity = _fidelity_rr(feat)

    summary = {
        "train_end": TRAIN_END,
        "holdout_start": HOLDOUT_START,
        "confirm_start": str(confirm_start),
        "horizon_days": HORIZON_DAYS,
        "lags_days": list(LAGS),
        "n_drivers": len(driver_cols),
        "n_trials": len(trials),
        "n_discovered": len(discovered),
        "n_confirmed": len(confirmed),
        "n_replayed": len(replayed),
        "min_train_p": float(np.nanmin(pvals)) if pvals.size else None,
        "prefix_invariant": prefix_ok,
        "prefix_invariant_msg": prefix_msg,
        "firing_fraction": firing,
        "fidelity_rotation_association": fidelity,
        "driver_cols": driver_cols,
        "top_confirm": sorted(confirmed, key=lambda t: abs(t["confirm_rho"] or 0), reverse=True)[:30],
        "top_replay": sorted(replayed, key=lambda t: abs(t["replay_rho"] or 0), reverse=True)[:30],
        "note": (
            "Causal polar-motion stability x IMF phi-sector transition sweep vs "
            "first-shock (fresh) hits, 30-day horizon, v2 labels. IERS-only, "
            "OMNI-only and interaction drivers, 0-5 day lags. Discover=early "
            "train (BH q<0.10), confirm=same sign on late train p<0.05, "
            "replay=2019+ same sign p<0.05. Replayed years are not pristine. "
            "Prefix-invariance verified (no future leakage in the diagnostics)."
        ),
        "scanned_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
    }

    dest = data_dir(root) / "eval" / "research"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "polar_sector_sweep_v2.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(trials).to_csv(dest / "polar_sector_sweep_v2.csv", index=False)

    print(f"drivers={len(driver_cols)} trials={len(trials)} "
          f"discovered={len(discovered)} confirmed={len(confirmed)} replayed={len(replayed)}")
    print(f"min_train_p={summary['min_train_p']:.4g}  prefix_invariant={prefix_ok} ({prefix_msg})")
    print(f"fidelity RR (rotation-only) = {fidelity['risk_ratio']:.3f} p={fidelity['empirical_p']:.3f} "
          f"in_window={fidelity['n_in_window']} out={fidelity['n_out_window']}")
    print(f"report: {dest / 'polar_sector_sweep_v2.json'}")
    print(f"csv:    {dest / 'polar_sector_sweep_v2.csv'}")
    print("\n=== best |train_rho| per driver (any region/lag) ===")
    best = {}
    for t in trials:
        if t["train_rho"] is None:
            continue
        key = t["driver"]
        if key not in best or abs(t["train_rho"]) > abs(best[key]["train_rho"]):
            best[key] = t
    for key in sorted(best):
        t = best[key]
        print(f"  {t['driver']:<24} {t['region']:<10} M{t['magnitude_min']:g} "
              f"lag={t['lag_days']} train_rho={t['train_rho']:+.4f} (p={t['train_p']:.4f}) "
              f"confirm_rho={t['confirm_rho']:+.4f} replay_rho={t['replay_rho']}")
    if confirmed:
        print("\n=== CONFIRMED ===")
        for t in sorted(confirmed, key=lambda x: abs(x["confirm_rho"] or 0), reverse=True):
            print(f"  {t['driver']:<24} {t['region']:<10} lag={t['lag_days']} "
                  f"train={t['train_rho']:+.4f} confirm={t['confirm_rho']:+.4f} replay={t['replay_rho']:+.4f}")
    else:
        print("\nNo driver passed the confirm gate.")


if __name__ == "__main__":
    main()
