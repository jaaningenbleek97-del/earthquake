"""Version 2 per-box log-odds mainshock model (30-day, 7-day, and 3-day).

Built side-by-side with `fresh.mainshock.v1` without modifying frozen v1 models,
recipes, batches, or ledger history. Applies the five empirical lessons from
the forensic audit:

  1. Strict `LABEL_V2` causal declustering (Uhrhammer magnitude-scaled cross-box
     aftershock filter) for targets, rolling 5-year base rates, and scoring.
  2. Quarantines secular calendar clocks and control foils (`planet_*_lon_deg`,
     `*_uncorrected`, `*_pressure_mbar`, `dust_*`, `wiki_*`, `haarp_*`, weekday/
     payday controls) and uses zero `missing__*` indicator columns (missing
     readings sit out as 0.0 in z-space rather than acting as post-2016 clocks).
  3. Per-box regional models instead of `np.vstack([X]*4)` global pooling, so
     local Hikurangi/Alpine/Kermadec geodesy and fault stress stay on their own
     tectonic box.
  4. Promotes fault-projected Coulomb LURR, high-Coulomb b-positive drop,
     fixed-box 1–3 year Benioff strain acceleration (`amr_*`), and natural time
     (`crust_physics_frame`) as first-class candidate families.
  5. Anchors forecasts on each box's point-in-time rolling 5-year rate in
     log-odds space with capped family nudges, empirical-Bayes shrinkage, and
     a strict two-stage statistical stay-gate (fit |t| >= 2.0, 8-year purged
     validation z >= 1.65, and validation IG >= 0.005; otherwise shrink = 0.0).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eqpred.catalog import load_comcat
from eqpred.eval.brain import _design, _driver_columns
from eqpred.eval.decluster import LABEL_V1, LABEL_V2, fresh_hits
from eqpred.eval.honest import (
    brier_block_bootstrap,
    holm_adjust,
    purged_train_hold,
    rolling_climate_series,
    week_mask,
)
from eqpred.eval.lineup import three_day_targets
from eqpred.eval.mainshock import ISSUED_TARGETS, _chance, _place, read_mainshock
from eqpred.eval.skill import information_gain, skill_beats_climate
from eqpred.features.crust_physics import crust_physics_frame
from eqpred.features.fresh import fresh_derived
from eqpred.paths import data_dir, feature_dir
from eqpred.records import iso
from eqpred.regions import REGIONS
from eqpred.safe_io import write_json
from eqpred.stamp import parse_utc

V2_HORIZONS = (30, 7, 3)
V2_LAGS = (0, 1, 3, 7)
PRIOR_WINDOWS = 25.0
FAMILY_NUDGE_CAP = 0.30
TOTAL_LOGIT_CAP = 0.85
TOP_PER_FAMILY = 3
MIN_FIT_FINITE = 180
MIN_VAL_FINITE = 60
MIN_FIT_T = 2.0
MIN_VAL_Z = 1.65
MIN_VAL_GAIN = 0.005

# Secular calendar clocks and control foils barred from v2 predictive heads.
BANNED_SUBSTRINGS = (
    "_uncorrected",
    "_pressure_mbar",
    "dust_",
    "fireball",
    "wiki_",
    "haarp_",
    "cal_weekday",
    "cal_weekend",
    "cal_payday",
    "solar_bartels",
    "solar_days_since_max",
    "f107_trend",
    "earth_state_",
    "analog_",
    "_origin",
)
BANNED_PLANET_PREFIX = "planet_"
ALLOWED_PLANET_EXACT = frozenset({"planet_hard_on", "planet_align_count"})

FOREIGN_SITE_TAGS: dict[str, tuple[str, ...]] = {
    "hikurangi": ("japan", "chile", "usud", "sant", "radon", "strain_ee", "alpine_south", "alpine_central"),
    "alpine": ("japan", "chile", "usud", "sant", "radon", "strain_ee", "raul", "kermadec"),
    "kermadec": ("japan", "chile", "usud", "sant", "radon", "strain_ee", "alpine"),
    "global": ("hydro_", "well_", "pore_", "roti_nz", "era5_", "dvv_", "wspr_"),
}

PHYSICS_CORE_FAMILIES = frozenset(
    {
        "crust_coulomb_lurr",
        "crust_amr",
        "crust_natural_time",
        "crust_slab_coupling",
        "geodesy_gnss",
        "tides_coulomb",
        "ocean_hydro_loading",
        "fault_graph_migration",
        "slowslip_tremor",
        "earth_rotation",
    }
)


def _logit(p: np.ndarray | float) -> np.ndarray:
    x = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(x / (1.0 - x))


def _expit(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -20.0, 20.0)))


def _purged_fit_val_v2(
    days: pd.DatetimeIndex,
    train_mask: np.ndarray,
    purge: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Use an 8-year validation block on long archives (or 30% on shorter fixtures) with purge gap."""
    train_mask = np.asarray(train_mask, dtype=bool)
    idx = np.flatnonzero(train_mask)
    if idx.size < 280:
        return train_mask.copy(), np.zeros(len(train_mask), dtype=bool)
    train_days = days[train_mask]
    span_days = float((train_days[-1] - train_days[0]) / pd.Timedelta(days=1))
    gap = pd.Timedelta(days=max(int(purge), 0))
    if span_days >= 365.25 * 16:
        val_cut = train_days[-1] - pd.DateOffset(years=8)
    elif span_days >= 365.25 * 6:
        val_cut = train_days[-1] - pd.DateOffset(years=2)
    else:
        val_cut = days[idx[int(idx.size * 0.70)]]
    fit_mask = train_mask & (days + gap <= val_cut)
    val_mask = train_mask & (days >= val_cut)
    if int(fit_mask.sum()) < MIN_FIT_FINITE or not val_mask.any():
        val_cut = days[idx[int(idx.size * 0.70)]]
        fit_mask = train_mask & (days + gap <= val_cut)
        val_mask = train_mask & (days >= val_cut)
    return fit_mask, val_mask


def is_clean_v2_column(col: str) -> bool:
    """True if `col` is a physical/geophysical series rather than a clock or control foil."""
    base = str(col).split("__lag", 1)[0].lower()
    if base in {"issue_time", "cosmic_gle_id"} or base.startswith("rate_roll_"):
        return False
    if base.startswith(BANNED_PLANET_PREFIX) and base not in ALLOWED_PLANET_EXACT:
        return False
    if any(tag in base for tag in BANNED_SUBSTRINGS):
        return False
    return True


def is_region_relevant(col: str, region_id: str) -> bool:
    """Keep global drivers plus sensors belonging to `region_id` (or its coupled neighbor)."""
    base = str(col).split("__lag", 1)[0].lower()
    if base.startswith("crust_"):
        return base.endswith(f"_{region_id}") or (
            region_id in {"hikurangi", "kermadec"}
            and (base.endswith("_hikurangi") or base.endswith("_kermadec"))
        )
    for tag in FOREIGN_SITE_TAGS.get(region_id, ()):
        if tag in base:
            return False
    return True


def v2_family(col: str) -> str:
    base = str(col).split("__lag", 1)[0].lower()
    if base.startswith("crust_coulomb_"):
        return "crust_coulomb_lurr"
    if base.startswith("crust_amr_"):
        return "crust_amr"
    if base.startswith("crust_nt_"):
        return "crust_natural_time"
    if base.startswith("crust_slab_"):
        return "crust_slab_coupling"
    if base.startswith(("gnss", "roti", "insar")):
        return "geodesy_gnss"
    if base.startswith(("coulomb_", "tidal_", "tide_", "lunar_", "near_new")):
        return "tides_coulomb"
    if base.startswith(("dart_", "grace_", "era5_", "hydro_", "well_", "pore_", "smap_")):
        return "ocean_hydro_loading"
    if base.startswith(("mig_", "graph_", "b_fresh", "n_fresh", "days_since_fresh")):
        return "fault_graph_migration"
    if base.startswith(("sse_", "tremor_", "lfe_", "nied", "sws", "dvv_")):
        return "slowslip_tremor"
    if base.startswith(("eop_", "polar_")):
        return "earth_rotation"
    if base.startswith(("tec_", "scint_", "swarm_", "mag_", "ulf_", "cses_", "sdarn_", "wspr_", "schumann")):
        return "ionosphere_mag"
    return "space_weather"


def _fit_standardize_sitout(
    block: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
) -> tuple[np.ndarray, list[int], list[tuple[float, float]]]:
    """Vectorized sit-out standardization on `fit_mask` (missing -> 0.0, zero missingness flags)."""
    if block.shape[1] == 0:
        return np.zeros((block.shape[0], 0), dtype=float), [], []
    fit = np.asarray(fit_mask, dtype=bool)
    val = np.asarray(val_mask, dtype=bool)
    finite = np.isfinite(block)
    f_counts = finite[fit].sum(axis=0)
    min_v = min(MIN_VAL_FINITE, max(20, int(val.sum()) // 4)) if val.any() else 0
    v_counts = finite[val].sum(axis=0) if val.any() else np.full(block.shape[1], min_v)
    prelim = np.flatnonzero((f_counts >= MIN_FIT_FINITE) & (v_counts >= min_v))
    if prelim.size == 0:
        return np.zeros((block.shape[0], 0), dtype=float), [], []

    sub = block[:, prelim]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(np.where(fit[:, None], sub, np.nan), axis=0)
        sd = np.nanstd(np.where(fit[:, None], sub, np.nan), axis=0)
    good = np.isfinite(mu) & np.isfinite(sd) & (sd >= 1e-10)
    if not good.any():
        return np.zeros((block.shape[0], 0), dtype=float), [], []

    kept_idx = [int(i) for i in prelim[good]]
    mu_g = mu[good]
    sd_g = sd[good]
    sub_g = sub[:, good]
    ok_g = np.isfinite(sub_g)
    z = np.zeros_like(sub_g, dtype=float)
    raw_z = (np.where(ok_g, sub_g, mu_g) - mu_g) / sd_g
    z[ok_g] = np.clip(raw_z[ok_g], -3.5, 3.5)
    stats = [(float(m), float(s)) for m, s in zip(mu_g, sd_g, strict=True)]
    return z, kept_idx, stats


def _fit_family_nudge(
    z_mat: np.ndarray,
    col_names: list[str],
    y: np.ndarray,
    roll: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    horizon: int,
) -> dict[str, Any] | None:
    """Select statistically significant columns in `fit_mask` and verify one-sided z on `val_mask`."""
    if z_mat.shape[1] == 0:
        return None
    stride = max(1, int(horizon))
    fit_stride = week_mask(fit_mask, stride=stride, min_keep=40, fallback=False)
    ok_fit = fit_stride & np.isfinite(y) & np.isfinite(roll)
    n_fit = int(ok_fit.sum())
    if n_fit < 40:
        return None
    resid = y[ok_fit] - roll[ok_fit]
    resid = resid - float(np.mean(resid))
    r_sd = float(np.std(resid))
    if r_sd < 1e-10:
        return None

    zf = z_mat[ok_fit]
    zf_c = zf - np.mean(zf, axis=0, keepdims=True)
    z_sd = np.std(zf_c, axis=0)
    valid_c = z_sd >= 1e-8
    if not valid_c.any():
        return None
    corrs = np.zeros(z_mat.shape[1], dtype=float)
    corrs[valid_c] = (zf_c[:, valid_c].T @ resid) / (n_fit * z_sd[valid_c] * r_sd)
    t_stats = np.abs(corrs) * math.sqrt(n_fit)

    cand_idx = np.flatnonzero(valid_c & np.isfinite(corrs) & (t_stats >= MIN_FIT_T))
    if cand_idx.size == 0:
        return None
    order = cand_idx[np.argsort(-t_stats[cand_idx])]

    chosen: list[tuple[int, float]] = []
    seen_base: set[str] = set()
    for j_raw in order:
        j = int(j_raw)
        base = col_names[j].split("__lag", 1)[0]
        if base in seen_base:
            continue
        seen_base.add(base)
        chosen.append((j, 1.0 if corrs[j] > 0 else -1.0))
        if len(chosen) >= TOP_PER_FAMILY:
            break
    if not chosen:
        return None

    comp = np.mean(np.column_stack([sign * z_mat[:, j] for j, sign in chosen]), axis=1)
    comp = np.clip(comp, -3.0, 3.0)

    # Empirical-Bayes log-odds slope on fit_mask.
    z_fit = comp[ok_fit]
    y_fit = y[ok_fit]
    c_fit = np.clip(roll[ok_fit], 1e-4, 1.0 - 1e-4)
    w_var = c_fit * (1.0 - c_fit)
    denom = float(np.sum(w_var * z_fit * z_fit)) + PRIOR_WINDOWS
    numer = float(np.sum((y_fit - c_fit) * z_fit))
    slope_fit = numer / max(denom, 1.0)
    if not math.isfinite(slope_fit) or abs(slope_fit) < 1e-4:
        return None

    # Purged validation one-sided confirmation test: z_val >= MIN_VAL_Z in the fit direction.
    if val_mask.any():
        val_stride = week_mask(val_mask, stride=stride, min_keep=25, fallback=False)
        ok_val = val_stride & np.isfinite(y) & np.isfinite(roll)
        n_val = int(ok_val.sum())
        if n_val >= 25:
            z_val = comp[ok_val] - float(np.mean(comp[ok_val]))
            v_res = (y[ok_val] - np.clip(roll[ok_val], 1e-4, 1.0 - 1e-4))
            v_res = v_res - float(np.mean(v_res))
            zs = float(np.std(z_val))
            rs = float(np.std(v_res))
            if zs < 1e-8 or rs < 1e-8:
                return None
            r_val = float(np.mean(z_val * v_res)) / (zs * rs)
            signed_z_val = (1.0 if slope_fit > 0 else -1.0) * r_val * math.sqrt(n_val)
            if not math.isfinite(signed_z_val) or signed_z_val < MIN_VAL_Z:
                return None

    nudge = np.clip(slope_fit * comp, -FAMILY_NUDGE_CAP, FAMILY_NUDGE_CAP)
    return {
        "columns": [col_names[j] for j, _s in chosen],
        "signs": [float(s) for _j, s in chosen],
        "slope": float(slope_fit),
        "nudge": nudge,
    }


def fit_box_v2(
    *,
    region_id: str,
    mag: float,
    horizon: int,
    raw_x: np.ndarray,
    names: list[str],
    days: pd.DatetimeIndex,
    hits_v2: np.ndarray,
    train_mask: np.ndarray,
    hold_mask: np.ndarray,
) -> dict[str, Any]:
    """Fit and validate a clean per-box log-odds v2 model for one (region, horizon)."""
    y = hits_v2.astype(float)
    roll = rolling_climate_series(y, days, horizon=horizon)
    fallback_rate = float(np.nanmean(y[train_mask])) if train_mask.any() else 0.05
    base_p = np.where(np.isfinite(roll), roll, fallback_rate)
    base_p = np.clip(base_p, 1e-5, 1.0 - 1e-5)
    base_logit = _logit(base_p)

    fit_mask, val_mask = _purged_fit_val_v2(days, train_mask, purge=horizon)
    rel_idx = [
        i for i, name in enumerate(names)
        if is_clean_v2_column(name) and is_region_relevant(name, region_id)
    ]
    if not rel_idx or int(fit_mask.sum()) < MIN_FIT_FINITE:
        return _pack_box_result(
            region_id=region_id,
            mag=mag,
            horizon=horizon,
            days=days,
            p=base_p,
            base_p=base_p,
            y=y,
            hold_mask=hold_mask,
            mode="stay_usual",
            shrink=0.0,
            active_families=[],
            n_clean_cols=len(rel_idx),
        )

    sub_x = raw_x[:, rel_idx]
    sub_names = [names[i] for i in rel_idx]
    z_all, kept_local, _stats = _fit_standardize_sitout(sub_x, fit_mask, val_mask)
    kept_names = [sub_names[j] for j in kept_local]

    by_fam: dict[str, list[int]] = {}
    for k, cname in enumerate(kept_names):
        by_fam.setdefault(v2_family(cname), []).append(k)

    fitted_families: dict[str, dict[str, Any]] = {}
    for fam, idxs in sorted(by_fam.items()):
        fam_names = [kept_names[k] for k in idxs]
        res = _fit_family_nudge(z_all[:, idxs], fam_names, y, base_p, fit_mask, val_mask, horizon)
        if res is not None:
            fitted_families[fam] = res

    val_eval = week_mask(val_mask, stride=max(1, int(horizon)), min_keep=25, fallback=False)
    best_mode = "stay_usual"
    best_shrink = 0.0
    best_p = base_p.copy()
    best_val_ig = 0.0
    best_fams: list[str] = []
    base_val_brier = float(np.mean((base_p[val_eval] - y[val_eval]) ** 2)) if int(val_eval.sum()) >= 10 else None

    for mode_name, allowed in (
        ("physics_core", PHYSICS_CORE_FAMILIES),
        ("full_clean", None),
    ):
        fams = [f for f in fitted_families if allowed is None or f in allowed]
        if not fams:
            continue
        delta = np.clip(
            np.sum(np.column_stack([fitted_families[f]["nudge"] for f in fams]), axis=1),
            -TOTAL_LOGIT_CAP,
            TOTAL_LOGIT_CAP,
        )
        if not val_eval.any() or int(val_eval.sum()) < 12:
            continue
        for shrink in (0.15, 0.30, 0.50, 0.75, 1.0):
            cand = np.clip(_expit(base_logit + shrink * delta), 1e-5, 1.0 - 1e-5)
            ig = information_gain(cand[val_eval], y[val_eval], base_p[val_eval])
            cand_brier = float(np.mean((cand[val_eval] - y[val_eval]) ** 2))
            if (
                ig is not None
                and ig >= MIN_VAL_GAIN
                and base_val_brier is not None
                and cand_brier < base_val_brier - 1e-6
                and ig > best_val_ig
            ):
                best_val_ig = float(ig)
                best_mode = mode_name
                best_shrink = float(shrink)
                best_p = cand
                best_fams = fams

    active_details = []
    latest = len(days) - 1
    for fam in best_fams:
        info = fitted_families[fam]
        today_nudge = float(best_shrink * info["nudge"][latest]) if latest >= 0 else 0.0
        active_details.append(
            {
                "family": fam,
                "columns": info["columns"],
                "slope": round(info["slope"], 5),
                "today_logit_nudge": round(today_nudge, 5),
            }
        )
    active_details.sort(key=lambda d: abs(d["today_logit_nudge"]), reverse=True)

    return _pack_box_result(
        region_id=region_id,
        mag=mag,
        horizon=horizon,
        days=days,
        p=best_p,
        base_p=base_p,
        y=y,
        hold_mask=hold_mask,
        mode=best_mode,
        shrink=best_shrink,
        active_families=active_details,
        n_clean_cols=len(kept_names),
        val_ig=best_val_ig,
    )


def _pack_box_result(
    *,
    region_id: str,
    mag: float,
    horizon: int,
    days: pd.DatetimeIndex,
    p: np.ndarray,
    base_p: np.ndarray,
    y: np.ndarray,
    hold_mask: np.ndarray,
    mode: str,
    shrink: float,
    active_families: list[dict[str, Any]],
    n_clean_cols: int,
    val_ig: float = 0.0,
) -> dict[str, Any]:
    non_overlap = week_mask(hold_mask, stride=horizon, fallback=False)
    eval_mask = non_overlap if int(non_overlap.sum()) >= 20 else hold_mask
    daily_ticket = skill_beats_climate(p[hold_mask], y[hold_mask], base_p[hold_mask])
    stride_ig = information_gain(p[eval_mask], y[eval_mask], base_p[eval_mask])
    boot = brier_block_bootstrap(p, base_p, y, hold_mask, block=horizon)

    latest = len(days) - 1
    today_p = float(p[latest]) if latest >= 0 else None
    today_clim = float(base_p[latest]) if latest >= 0 else None
    issue_day = days[latest].date().isoformat() if latest >= 0 else None

    return {
        "region": region_id,
        "label": _place(region_id),
        "magnitude_min": float(mag),
        "horizon_days": int(horizon),
        "mode": mode,
        "shrink": float(shrink),
        "val_information_gain": round(float(val_ig), 5),
        "n_clean_columns": int(n_clean_cols),
        "active_families": active_families,
        "n_hold_days": int(hold_mask.sum()),
        "n_hold_windows": int(eval_mask.sum()),
        "hit_rate_v2": round(float(y[hold_mask].mean()), 4) if hold_mask.any() else None,
        "brier": daily_ticket.get("brier"),
        "climatology_brier": daily_ticket.get("climatology_brier"),
        "information_gain_daily": daily_ticket.get("information_gain"),
        "information_gain_nonoverlap": stride_ig,
        "brier_p_value": boot.get("p_value"),
        "beats_climatology": bool(
            daily_ticket.get("brier") is not None
            and daily_ticket.get("climatology_brier") is not None
            and daily_ticket["brier"] < daily_ticket["climatology_brier"] - 1e-9
            and (daily_ticket.get("information_gain") or 0.0) > 0.0
        ),
        "today": {
            "issue_day": issue_day,
            "p": today_p,
            "chance_plain": _chance(today_p),
            "climatology_p": today_clim,
            "climatology_chance_plain": _chance(today_clim),
            "held_to_usual": bool(shrink == 0.0),
        },
    }


def _v1_saved_benchmarks(root: Path | None) -> dict[tuple[int, str], dict[str, Any]]:
    """Read v1 holdout Brier & information gain from saved `mainshock.json` without refitting v1."""
    out: dict[tuple[int, str], dict[str, Any]] = {}
    ms = read_mainshock(root) or {}
    for r in ms.get("regions") or []:
        rid = str(r.get("region") or "")
        if rid:
            out[(30, rid)] = {
                "v1_brier": r.get("brier"),
                "v1_climatology_brier_v1label": r.get("climatology_brier"),
                "v1_information_gain": r.get("information_gain"),
            }
    for r in ms.get("short_horizons") or []:
        rid = str(r.get("region") or "")
        h = int(r.get("horizon_days") or 0)
        if rid and h in {3, 7}:
            out[(h, rid)] = {
                "v1_brier": r.get("brier"),
                "v1_climatology_brier_v1label": r.get("climatology_brier"),
                "v1_information_gain": r.get("information_gain"),
            }
    return out


def run_mainshock_v2(
    train_end: str = "2018-12-31",
    holdout_start: str = "2019-01-01",
    root: Path | None = None,
    seal_live: bool = True,
) -> dict[str, Any]:
    """Fit, benchmark, and optionally seal daily prospective calls for `v2.30d`, `v2.7d`, and `v2.3d`."""
    feat = pd.read_parquet(feature_dir(root) / "global_daily.parquet")
    feat = fresh_derived(feat.copy())
    feat["issue_time"] = parse_utc(feat["issue_time"])
    days = pd.DatetimeIndex(feat["issue_time"])

    catalog = load_comcat(root).copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog_end = catalog["observed_at"].max()

    print("mainshock-v2: building causal Coulomb LURR, AMR curvature, and natural-time features...", flush=True)
    crust = crust_physics_frame(days, catalog, root=root, train_end=train_end)
    crust_cols = [c for c in crust.columns if c != "issue_time" and c not in feat.columns]
    if crust_cols:
        feat = pd.concat([feat.reset_index(drop=True), crust[crust_cols].reset_index(drop=True)], axis=1)

    candidate_cols = [c for c in _driver_columns(feat, unconventional_only=False) if is_clean_v2_column(c)]
    raw_x, names = _design(feat, candidate_cols, V2_LAGS)
    print(f"mainshock-v2: {len(days)} mornings × {len(names)} clean lagged series (clocks & foils quarantined)", flush=True)

    v1_saved = _v1_saved_benchmarks(root)
    horizons_report: dict[str, Any] = {}
    sealed_rows: list[dict[str, Any]] = []

    for horizon in V2_HORIZONS:
        boxes = three_day_targets() if horizon == 3 else ISSUED_TARGETS
        closed = np.asarray(days + pd.Timedelta(days=horizon) <= catalog_end)
        train_mask, hold_mask = purged_train_hold(days, closed, train_end, holdout_start, purge=horizon)

        box_rows: list[dict[str, Any]] = []
        pvals: list[float | None] = []
        for region_id, mag in boxes:
            hits_v2 = fresh_hits(catalog, REGIONS[region_id], mag, days, horizon, label_version=LABEL_V2)
            hits_v1 = fresh_hits(catalog, REGIONS[region_id], mag, days, horizon, label_version=LABEL_V1)
            row = fit_box_v2(
                region_id=region_id,
                mag=mag,
                horizon=horizon,
                raw_x=raw_x,
                names=names,
                days=days,
                hits_v2=hits_v2,
                train_mask=train_mask,
                hold_mask=hold_mask,
            )
            row["hit_rate_v1_for_reference"] = round(float(hits_v1[hold_mask].mean()), 4) if hold_mask.any() else None
            v1_info = v1_saved.get((horizon, region_id)) or {}
            row["v1_brier"] = v1_info.get("v1_brier")
            row["v1_information_gain"] = v1_info.get("v1_information_gain")
            if row.get("brier") is not None and row.get("v1_brier") is not None:
                row["brier_improvement_vs_v1"] = round(float(row["v1_brier"] - row["brier"]), 5)
            else:
                row["brier_improvement_vs_v1"] = None
            pvals.append(row.get("brier_p_value"))
            box_rows.append(row)

            tw = row["today"]
            if tw.get("issue_day") and tw.get("p") is not None:
                sealed_rows.append(
                    {
                        "model_id": f"v2.{horizon}d",
                        "region": region_id,
                        "label": row["label"],
                        "magnitude_min": float(mag),
                        "horizon_days": int(horizon),
                        "issue_day": tw["issue_day"],
                        "p": tw["p"],
                        "chance_plain": tw["chance_plain"],
                        "climatology_p": tw["climatology_p"],
                        "climatology_chance_plain": tw["climatology_chance_plain"],
                        "information_gain": row.get("information_gain_daily"),
                    }
                )

        holm = holm_adjust(pvals)
        for r, hp in zip(box_rows, holm, strict=True):
            r["brier_p_holm"] = hp

        n_active = sum(1 for r in box_rows if r["shrink"] > 0.0)
        n_beats_usual = sum(1 for r in box_rows if r["beats_climatology"])
        # Only count active v2 models whose matched holdout performance beats the v1 baseline reference.
        n_improves_over_v1 = sum(
            1 for r in box_rows
            if r["shrink"] > 0.0
            and (
                (r.get("brier_improvement_vs_v1") is not None and r["brier_improvement_vs_v1"] > 0.0)
                or (
                    r.get("v1_information_gain") is not None
                    and r.get("information_gain_daily") is not None
                    and float(r["information_gain_daily"]) > float(r["v1_information_gain"])
                )
            )
        )
        horizons_report[str(horizon)] = {
            "horizon_days": int(horizon),
            "label_version": LABEL_V2,
            "n_boxes": len(box_rows),
            "n_active_models": n_active,
            "n_stayed_on_usual": len(box_rows) - n_active,
            "n_beats_usual_on_holdout": n_beats_usual,
            "n_improves_over_v1": n_improves_over_v1,
            "regions": box_rows,
        }

    if seal_live and sealed_rows:
        from eqpred.eval.vote_freeze import append_entries

        append_entries(sealed_rows, root=root)

    report = {
        "scanned_at": iso(datetime.now(timezone.utc)),
        "version": 2,
        "model_family": "fresh.mainshock.v2",
        "writes_issued_p": False,
        "label_version": LABEL_V2,
        "train_end": train_end,
        "holdout_start": holdout_start,
        "n_clean_series": len(names),
        "horizons": horizons_report,
        "note": (
            "Version 2 clean per-box log-odds models across 30-day, 7-day, and 3-day windows. "
            "Uses causal decluster label v2, fault-projected Coulomb LURR, fixed-box Benioff strain "
            "acceleration, natural time, and regional geodesy with secular clocks/foils removed and "
            "strict two-stage validation shrinkage onto the rolling 5-year rate. Runs side-by-side "
            "with v1; does not overwrite v1 batches or models."
        ),
    }
    dest = data_dir(root) / "eval" / "mainshock_v2.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, report, default=str)
    return report


def load_mainshock_v2(root: Path | None = None) -> dict[str, Any] | None:
    path = data_dir(root) / "eval" / "mainshock_v2.json"
    if not path.exists():
        return None
    import json

    return json.loads(path.read_text(encoding="utf-8"))
