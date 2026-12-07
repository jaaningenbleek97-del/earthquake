"""Point-in-time crustal & fault-projected tidal physics features for v2 heads.

Promotes the mechanisms that survived strict `fresh.v2` out-of-sample checks and
peer-reviewed scrutiny into leak-safe daily series (`available_at <= issue_time`):

  1. Fault-projected Coulomb Load/Unload Response Ratio (LURR; Yin et al. 1995/2000)
     and high-Coulomb b-positive drop (Ide, Yabe & Tanaka 2016; Scholz et al. 2019),
     using locked receiver fault planes (strike/dip/rake/mu) on regional boxes and
     epicentral lunisolar tide potential on Earth-wide events.
  2. Fixed-box, fixed-floor Benioff strain curvature & last-quarter acceleration
     over 365d and 1095d windows (Ben-Zion & Zaliapin 2020; avoids Hardebeck et al.
     2008 free-circle overfitting).
  3. Causal natural-time variance kappa1 and proximity to critical 0.070 over the
     last 40 and 100 known events (Varotsos et al. 2011).

All series use `known` morning indices derived strictly from `available_at` so no
future or unreported event ever enters morning `T`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from eqpred.eval.idea_bench import (
    FLOOR,
    _at_mornings,
    _daily_sum,
    _events,
    _last_n_mean,
    _segment_increments,
    _shift,
    _trailing,
    kappa1,
    tide_potential,
)
from eqpred.faults import FAULTS
from eqpred.features.coulomb import resolved_coulomb
from eqpred.regions import REGIONS, in_bbox
from eqpred.stamp import parse_utc

LOG10E = math.log10(math.e)
PLACES = ("global", "hikurangi", "alpine", "kermadec")
MIN_AMR_EVENTS = 120
MIN_TIDE_EVENTS = 80


def _lunar_decl_deg(unix_days: np.ndarray) -> np.ndarray:
    """Low-precision lunar declination (degrees) at arbitrary UTC unix days."""
    rad = np.pi / 180.0
    jd = np.asarray(unix_days, dtype=float) + 2440587.5
    cent = (jd - 2451545.0) / 36525.0
    lp = 218.3164477 + 481267.88123421 * cent
    elong = (297.8501921 + 445267.1114034 * cent) * rad
    sun_anom = (357.5291092 + 35999.0502909 * cent) * rad
    moon_anom = (134.9633964 + 477198.8675055 * cent) * rad
    node = (93.2720950 + 483202.0175233 * cent) * rad
    moon_lon = (
        lp
        + 6.289 * np.sin(moon_anom)
        + 1.274 * np.sin(2 * elong - moon_anom)
        + 0.658 * np.sin(2 * elong)
        + 0.214 * np.sin(2 * moon_anom)
        - 0.186 * np.sin(sun_anom)
        - 0.114 * np.sin(2 * node)
    ) * rad
    moon_lat = (
        5.128 * np.sin(node)
        + 0.2806 * np.sin(moon_anom + node)
        + 0.2777 * np.sin(moon_anom - node)
        + 0.1732 * np.sin(2 * elong - node)
    ) * rad
    tilt = (23.439291 - 0.0130042 * cent) * rad
    dec = np.arcsin(np.sin(moon_lat) * np.cos(tilt) + np.cos(moon_lat) * np.sin(tilt) * np.sin(moon_lon))
    return np.degrees(dec)


def _fault_coulomb_at(unix_days: np.ndarray, lat: np.ndarray, lon: np.ndarray, place: str) -> np.ndarray:
    """Fault-projected Coulomb tidal proxy on named faults, or local tide potential globally."""
    pot = tide_potential(unix_days, lat, lon)
    fault = FAULTS.get(place)
    if fault is None:
        return pot
    decl = _lunar_decl_deg(unix_days)
    return resolved_coulomb(pot, decl, **fault)


def _coulomb_marks(ev: dict[str, np.ndarray], start: pd.Timestamp, place: str) -> tuple[np.ndarray, np.ndarray]:
    """For each event: (is Coulomb stress rising at origin time, 24h peak-to-trough Coulomb range)."""
    unix0 = (start - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1)
    when = ev["t"] + unix0
    lat, lon = ev["lat"], ev["lon"]
    step = 0.25 / 24.0  # 15 minutes
    c_plus = _fault_coulomb_at(when + step, lat, lon, place)
    c_minus = _fault_coulomb_at(when - step, lat, lon, place)
    loading = c_plus > c_minus

    hours = np.arange(-12, 13, 2) / 24.0
    top = np.full(len(when), -np.inf)
    low = np.full(len(when), np.inf)
    for offset in hours:
        val = _fault_coulomb_at(when + offset, lat, lon, place)
        top = np.maximum(top, val)
        low = np.minimum(low, val)
    return loading, top - low


def _place_catalog(quakes: pd.DataFrame, geonet: pd.DataFrame | None, place: str) -> pd.DataFrame:
    region = REGIONS[place]
    base_q = quakes.loc[in_bbox(quakes, region)] if region.get("kind") == "bbox" else quakes
    if place in {"hikurangi", "alpine"} and geonet is not None and not geonet.empty:
        geo = geonet.loc[in_bbox(geonet, region)] if region.get("kind") == "bbox" else geonet
        if "event_id" in base_q.columns and "event_id" in geo.columns:
            geo = geo.loc[~geo["event_id"].astype(str).isin(set(base_q["event_id"].astype(str)))]
        if not base_q.empty and not geo.empty:
            from eqpred.eval.decluster import haversine_km

            t_q = parse_utc(base_q["observed_at"]).to_numpy(dtype="datetime64[s]").astype(np.int64)
            m_q = pd.to_numeric(base_q["magnitude"], errors="coerce").to_numpy(dtype=float)
            lat_q = pd.to_numeric(base_q["lat"], errors="coerce").to_numpy(dtype=float)
            lon_q = pd.to_numeric(base_q["lon"], errors="coerce").to_numpy(dtype=float)
            keep_geo = np.ones(len(geo), dtype=bool)
            t_g = parse_utc(geo["observed_at"]).to_numpy(dtype="datetime64[s]").astype(np.int64)
            m_g = pd.to_numeric(geo["magnitude"], errors="coerce").to_numpy(dtype=float)
            lat_g = pd.to_numeric(geo["lat"], errors="coerce").to_numpy(dtype=float)
            lon_g = pd.to_numeric(geo["lon"], errors="coerce").to_numpy(dtype=float)
            for idx in range(len(geo)):
                dt_mask = np.abs(t_q - t_g[idx]) <= 60
                if not dt_mask.any():
                    continue
                dm_mask = np.abs(m_q[dt_mask] - m_g[idx]) <= 0.5
                if not dm_mask.any():
                    continue
                dist = haversine_km(lon_g[idx], lat_g[idx], lon_q[dt_mask][dm_mask], lat_q[dt_mask][dm_mask])
                if np.any(dist <= 50.0):
                    keep_geo[idx] = False
            geo = geo.loc[keep_geo]
        return pd.concat([base_q, geo], ignore_index=True)
    return base_q


def _bpos_high_vs_low_coulomb(
    m: np.ndarray,
    known: np.ndarray,
    high: np.ndarray,
    n: int,
    size: int = 100,
    delta: float = 0.2,
) -> np.ndarray:
    """b-positive difference (b_low_stress - b_high_stress) over trailing magnitude-increase steps.

    Positive values mean high-Coulomb-amplitude quakes exhibit a lower b-value than
    low-amplitude quakes (Ide, Yabe & Tanaka 2016 stress sensitivity).
    """
    if len(m) < size + 10:
        return np.full(n, np.nan)
    steps = m[1:] - m[:-1]
    keep = steps >= delta
    if int(keep.sum()) < size:
        return np.full(n, np.nan)
    excess = steps[keep] - delta
    hi_step = high[1:][keep]
    seen = known[1:][keep]

    n_hi = _last_n_mean(hi_step.astype(float), size) * size
    n_lo = size - n_hi
    sum_hi = _last_n_mean(np.where(hi_step, excess, 0.0), size) * size
    sum_lo = _last_n_mean(np.where(hi_step, 0.0, excess), size) * size
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_hi = sum_hi / n_hi
        mean_lo = sum_lo / n_lo
        b_hi = np.where((n_hi >= 15) & (mean_hi > 1e-6), LOG10E / mean_hi, np.nan)
        b_lo = np.where((n_lo >= 15) & (mean_lo > 1e-6), LOG10E / mean_lo, np.nan)
    return _at_mornings(seen, b_lo - b_hi, n)


def _natural_time_series(ev: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """Causal natural-time kappa1 and closeness to critical 0.070."""
    from numpy.lib.stride_tricks import sliding_window_view

    m, known = ev["mag"], ev["known"]
    out: dict[str, np.ndarray] = {}
    for size in (40, 100):
        if len(m) < size + 5:
            out[f"k1_{size}"] = np.full(n, np.nan)
            out[f"crit_{size}"] = np.full(n, np.nan)
            continue
        wins = sliding_window_view(m, size)
        chi = np.arange(1, size + 1, dtype=float) / size
        chi2 = chi * chi
        vals = np.full(len(m), np.nan)
        for lo in range(0, wins.shape[0], 20000):
            block = wins[lo : lo + 20000]
            q = 10.0 ** (1.5 * (block - block.max(axis=1, keepdims=True)))
            p = q / q.sum(axis=1, keepdims=True)
            vals[size - 1 + lo : size - 1 + lo + block.shape[0]] = (p @ chi2) - (p @ chi) ** 2
        k_series = _at_mornings(known, vals, n)
        out[f"k1_{size}"] = k_series
        out[f"crit_{size}"] = -np.abs(k_series - 0.070)
    return out


def crust_physics_frame(
    days: pd.DatetimeIndex,
    quakes: pd.DataFrame,
    root: Path | None = None,
    train_end: str = "2018-12-31",
) -> pd.DataFrame:
    """Compute causal per-box Coulomb LURR, AMR curvature, and natural-time columns."""
    from eqpred.ingest.run import try_latest_raw

    days = pd.DatetimeIndex(parse_utc(days))
    n = len(days)
    out = pd.DataFrame({"issue_time": days})
    if n == 0 or quakes.empty:
        return out

    start = days[0]
    train_cut_days = float((pd.Timestamp(train_end, tz="UTC") - start) / pd.Timedelta(days=1))
    geonet = try_latest_raw("geonet.fdsn", root)

    cols: dict[str, np.ndarray] = {}
    for place in PLACES:
        floor = FLOOR[place]
        sub_cat = _place_catalog(quakes, geonet, place)
        ev = _events(sub_cat, start, n, floor)
        m, known, t = ev["mag"], ev["known"], ev["t"]

        # 1. Fault-projected Coulomb LURR & high-Coulomb b-positive drop
        if len(m) >= MIN_TIDE_EVENTS:
            loading, amp = _coulomb_marks(ev, start, place)
            in_train = known <= train_cut_days
            med_amp = float(np.median(amp[in_train])) if int(in_train.sum()) >= 1 else np.nan
            if not np.isfinite(med_amp):
                high_amp = np.zeros(len(amp), dtype=bool)
            else:
                high_amp = amp >= med_amp
            benioff_w = 10.0 ** (0.75 * np.clip(m - floor, 0.0, 4.5))
            load_ben = _daily_sum(known, np.where(loading, benioff_w, 0.0), n)
            unload_ben = _daily_sum(known, np.where(loading, 0.0, benioff_w), n)
            load_cnt = _daily_sum(known, np.where(loading, 1.0, 0.0), n)
            unload_cnt = _daily_sum(known, np.where(loading, 0.0, 1.0), n)
            for width in (90, 365):
                tot_cnt = _trailing(load_cnt + unload_cnt, width)
                lurr_ben = np.log((_trailing(load_ben, width) + 1.0) / (_trailing(unload_ben, width) + 1.0))
                lurr_cnt = np.log((_trailing(load_cnt, width) + 1.0) / (_trailing(unload_cnt, width) + 1.0))
                valid_w = np.isfinite(tot_cnt) & (tot_cnt >= 12)
                cols[f"crust_coulomb_lurr_ben_{place}_{width}d"] = np.where(valid_w, lurr_ben, np.nan)
                cols[f"crust_coulomb_lurr_cnt_{place}_{width}d"] = np.where(valid_w, lurr_cnt, np.nan)
            cols[f"crust_coulomb_bdrop_{place}_100"] = _bpos_high_vs_low_coulomb(m, known, high_amp, n, size=100)
        else:
            for width in (90, 365):
                cols[f"crust_coulomb_lurr_ben_{place}_{width}d"] = np.full(n, np.nan)
                cols[f"crust_coulomb_lurr_cnt_{place}_{width}d"] = np.full(n, np.nan)
            cols[f"crust_coulomb_bdrop_{place}_100"] = np.full(n, np.nan)

        # 2. Fixed-box Benioff strain AMR curvature (365d & 1095d)
        if len(m) >= MIN_AMR_EVENTS:
            amr = signals_amr_for_box(ev, n, floor)
            for k, arr in amr.items():
                cols[f"crust_{k}_{place}"] = arr
        else:
            for width in (365, 1095):
                cols[f"crust_amr_accel_{width}d_{place}"] = np.full(n, np.nan)
                cols[f"crust_amr_convex_{width}d_{place}"] = np.full(n, np.nan)
                cols[f"crust_amr_slope_{width}d_{place}"] = np.full(n, np.nan)

        # 3. Causal Natural Time
        nt = _natural_time_series(ev, n)
        cols[f"crust_nt_k1_40_{place}"] = nt["k1_40"]
        cols[f"crust_nt_crit_100_{place}"] = nt["crit_100"]

        # 4. Causal Deep Intraslab Coupling (depth >= 70 km)
        slab_names = (
            f"crust_slab_ben_ratio_90d_{place}",
            f"crust_slab_ben_ratio_365d_{place}",
            f"crust_slab_deep_shallow_90d_{place}",
            f"crust_slab_pulse_90d_lag180_{place}",
        )
        deep = ev["depth"] >= 70.0
        if int(deep.sum()) >= 40:
            shallow = ~deep
            ben_slab = 10.0 ** (0.75 * np.clip(m - floor, 0.0, 6.0))
            deep_b = _daily_sum(known, np.where(deep, ben_slab, 0.0), n)
            shallow_b = _daily_sum(known, np.where(shallow, ben_slab, 0.0), n)
            base_deep = _trailing(deep_b, 1826) / 1826.0
            ratio_90 = np.log(((_trailing(deep_b, 90) / 90.0) + 1e-4) / (base_deep + 1e-4))
            cols[slab_names[0]] = ratio_90
            cols[slab_names[1]] = np.log(((_trailing(deep_b, 365) / 365.0) + 1e-4) / (base_deep + 1e-4))
            cols[slab_names[2]] = np.log((_trailing(deep_b, 90) + 1.0) / (_trailing(shallow_b, 90) + 1.0))
            cols[slab_names[3]] = _shift(ratio_90, 180)
        else:
            for name in slab_names:
                cols[name] = np.full(n, np.nan)

    return pd.concat([out, pd.DataFrame(cols)], axis=1)


def signals_amr_for_box(ev: dict[str, np.ndarray], n: int, floor: float) -> dict[str, np.ndarray]:
    """Fixed-box Benioff strain acceleration, gated when a lookback window has <20 events."""
    m, known = ev["mag"], ev["known"]
    benioff = _daily_sum(known, 10.0 ** (0.75 * np.clip(m - floor, 0.0, 4.5)), n)
    counts = _daily_sum(known, None, n)
    prefix = np.concatenate([[0.0], np.cumsum(benioff)])
    x = np.array([-1.5, -0.5, 0.5, 1.5])
    out: dict[str, np.ndarray] = {}
    for width in (365, 1095):
        n_win = _trailing(counts, width)
        enough = np.isfinite(n_win) & (n_win >= 20)
        inc = _segment_increments(prefix, width)
        total = np.nansum(inc, axis=1)
        logged = np.log(inc + 1e-6)
        slope = (logged @ x) / float(x @ x)
        accel = np.log((inc[:, 3] + 1.0) / (np.median(inc[:, :3], axis=1) + 1.0))
        convex = (inc[:, 3] - inc[:, 0]) / np.maximum(total, 1.0)
        out[f"amr_accel_{width}d"] = np.where(enough, accel, np.nan)
        out[f"amr_convex_{width}d"] = np.where(enough, convex, np.nan)
        out[f"amr_slope_{width}d"] = np.where(enough, slope, np.nan)
    return out
