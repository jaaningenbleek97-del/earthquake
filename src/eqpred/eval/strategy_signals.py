"""Causal daily signal builders and probability mappers for all research strategies.

Extends Strategy Desk beyond the 69 core rules to cover every idea-bench physics
signal, standalone model/sensor feature family, and recent research experiment.
Strictly point-in-time: signal generation respects `available_at`, and odds
mappings fit either strictly on pre-2009 `fit`/`val` or strictly causally over
closed past windows (`<= t - horizon`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from eqpred.paths import data_dir, feature_dir
from eqpred.regions import REGIONS, in_bbox
from eqpred.safe_io import replace_file, write_json
from eqpred.stamp import parse_utc

REGIONS_ORDER = ("global", "hikurangi", "alpine", "kermadec")

IDEA_SIGNALS: tuple[tuple[str, str, str], ...] = (
    ("idea_bpositive", "Idea: b-positive stress meter", "idea_bench"),
    ("idea_tidal", "Idea: tidal Coulomb stress", "idea_bench"),
    ("idea_natural_time", "Idea: natural-time variance 0.070", "idea_bench"),
    ("idea_etas_quiet", "Idea: ETAS quiescence deficit", "idea_bench"),
    ("idea_quiet_aftershocks", "Idea: fast-decaying aftershocks", "idea_bench"),
    ("idea_localization", "Idea: small-quake spatial localization", "idea_bench"),
    ("idea_coalescence", "Idea: small-quake cluster coalescence", "idea_bench"),
    ("idea_earth_rotation", "Idea: Earth rotation slowdown", "idea_bench"),
    ("idea_hidden_state", "Idea: hidden Markov catalog state", "idea_bench"),
    ("idea_crowd", "Idea: ensemble crowd of group logits", "idea_bench"),
    ("idea_nowcast_eps", "Idea: nowcasting small-quake EPS", "idea_bench"),
    ("idea_burstiness", "Idea: interevent burstiness & memory", "idea_bench"),
    ("idea_rtl_score", "Idea: Region-Time-Length quiescence", "idea_bench"),
    ("idea_m8_tip", "Idea: M8 seismic flow & Benioff tip", "idea_bench"),
    ("idea_depth_shift", "Idea: hypocentral depth shallowing", "idea_bench"),
    ("idea_rake_regime", "Idea: CMT slip thrust balance", "idea_bench"),
    ("idea_polar_wobble", "Idea: Chandler wobble excitation", "idea_bench"),
    ("idea_spatial_migration", "Idea: epicentral migration drift", "idea_bench"),
    ("idea_volcano_magmatic", "Idea: volcanic eruption pulse", "idea_bench"),
    ("idea_hedge_expert", "Idea: online exponential-weights hedge", "idea_bench"),
    ("idea_pattern_informatics", "Idea: pattern informatics hotspot", "idea_bench"),
    ("idea_amr_curvature", "Idea: accelerating moment release curvature", "idea_bench"),
    ("idea_fractal_entropy", "Idea: fractal dimension & spatial entropy", "idea_bench"),
    ("idea_etas_residual", "Idea: ETAS transformed-time residual", "idea_bench"),
    ("idea_network_graph", "Idea: event-network clustering & hubs", "idea_bench"),
    ("idea_bath_gap", "Idea: Bath's-law aftershock gap", "idea_bench"),
    ("idea_stochastic_background", "Idea: stochastic background rate", "idea_bench"),
    ("idea_moment_balance", "Idea: seismic moment budget deficit", "idea_bench"),
    ("idea_inverse_omori", "Idea: inverse-Omori foreshock rate", "idea_bench"),
    ("idea_reversal_entropy", "Idea: natural-time reversal entropy", "idea_bench"),
    ("idea_slab_coupling", "Idea: deep intraslab Benioff coupling", "idea_bench"),
    ("idea_tele_trigger", "Idea: global teleseismic dynamic strain", "idea_bench"),
    ("idea_mjo_loading", "Idea: MJO ocean-mass loading", "idea_bench"),
)

FEATURE_MODEL_SIGNALS: tuple[tuple[str, str, str], ...] = (
    ("feat_earth_state", "Model: Earth-state anomaly", "feature_model"),
    ("feat_fault_graph", "Model: fault-network stress inflow", "feature_model"),
    ("feat_waiting_gap", "Model: fresh-shock inter-event gap", "feature_model"),
    ("feat_eepas", "Model: EEPAS medium-term rate ratio", "feature_model"),
    ("feat_quiet_residual", "Model: geomagnetically quiet residual", "feature_model"),
    ("feat_foreshock_seq", "Model: foreshock sequence count", "feature_model"),
    ("feat_repeaters", "Sensor: Hikurangi interface repeaters", "feature_model"),
    ("feat_migration_cluster", "Sensor: fault-zone migration drift", "feature_model"),
    ("feat_crust_tidal", "Sensor: fault-projected tidal strain", "feature_model"),
    ("feat_gnss_slip", "Sensor: GNSS extra transient slip", "feature_model"),
    ("feat_gnss_strain", "Sensor: GNSS horizontal strain rate", "feature_model"),
    ("feat_coulomb", "Sensor: cumulative Coulomb stress", "feature_model"),
    ("feat_cusp_align", "Sensor: magnetospheric cusp alignment", "feature_model"),
    ("feat_davidson_spf", "Sensor: Davidson solar polar field", "feature_model"),
    ("feat_slow_slip_tremor", "Sensor: slow-slip & tremor activity", "feature_model"),
    ("feat_hydro_wells", "Sensor: GeoNet groundwater levels", "feature_model"),
    ("feat_so2_volcano", "Sensor: volcanic SO2 degassing flux", "feature_model"),
    ("feat_grace_mass", "Sensor: GRACE crustal mass LWE", "feature_model"),
    ("feat_dvv_velocity", "Sensor: ambient seismic dv/v velocity", "feature_model"),
    ("feat_superdarn", "Sensor: SuperDARN Unwin ionospheric scatter", "feature_model"),
    ("feat_wspr_radio", "Sensor: WSPR HF propagation SNR", "feature_model"),
    ("feat_radon", "Sensor: crustal radon emanation", "feature_model"),
    ("feat_tir_thermal", "Sensor: satellite TIR thermal anomaly", "feature_model"),
    ("feat_cosmic_gle_dust", "Sensor: cosmic GLE & meteoric dust", "feature_model"),
    ("feat_haarp_foil", "Foil: HAARP ionospheric campaigns", "feature_model"),
    ("feat_wiki_foil", "Foil: Wikipedia earthquake pageviews", "feature_model"),
)

RECENT_RESEARCH_SIGNALS: tuple[tuple[str, str, str], ...] = (
    ("res_southward_bz", "Research: southward IMF Bz integral", "recent_research"),
    ("res_bz_storm_state", "Research: Bz x geomagnetic storm state", "recent_research"),
    ("res_polar_sector", "Research: polar-motion x IMF sector flip", "recent_research"),
    ("res_solar_lowflux", "Research: solar low-flux x southward Bz", "recent_research"),
    ("res_alignment_conj", "Research: tidal/cusp alignment conjunction", "recent_research"),
    ("res_world_surprise", "Research: Wave-1 world-model surprise", "recent_research"),
    ("res_world_adaptive", "Research: adaptive detrended world surprise", "recent_research"),
    ("res_world_latent", "Research: Wave-1 causal latent state", "recent_research"),
    ("res_small_quake_rate", "Research: deep microquake rate ratio", "recent_research"),
    ("res_stress_loading", "Research: static 1/r^3 stress loading", "recent_research"),
    ("res_carbon_weakstack", "Research: Carbon 3-driver weak stack", "recent_research"),
    ("res_grace_gradient", "Research: GRACE directional mass gradient", "recent_research"),
    ("res_insar_pattern", "Research: LiCSAR InSAR spatial gradient", "recent_research"),
    ("res_raw_waveform", "Research: Hikurangi raw waveform log-RMS", "recent_research"),
    ("res_hikurangi_exchange", "Research: north-south boundary exchange", "recent_research"),
    ("res_hikurangi_shadow", "Research: stress-shadow reactivation", "recent_research"),
    ("res_nz_sse_gnss_burst", "NZ Tectonics: GNSS slow-slip velocity burst", "recent_research"),
    ("res_nz_micro_depth_shift", "NZ Tectonics: deep-vs-shallow microseismicity shift", "recent_research"),
)

SIGNAL_STRATEGIES: tuple[tuple[str, str, str], ...] = (
    IDEA_SIGNALS + FEATURE_MODEL_SIGNALS + RECENT_RESEARCH_SIGNALS
)
SIGNAL_STRATEGY_IDS: frozenset[str] = frozenset(sid for sid, _lbl, _cat in SIGNAL_STRATEGIES)
SIGNAL_CATEGORY: dict[str, str] = {sid: cat for sid, _lbl, cat in SIGNAL_STRATEGIES}

_SIGNAL_CACHE: dict[str, dict[str, np.ndarray]] = {}
PRIOR_WINDOWS = 20.0
MIN_FIT = 40
MIN_WALK_CLOSED = 30
PRE2009_CUT = pd.Timestamp("2009-01-01", tz="UTC")
EARLY_CUT = pd.Timestamp("1990-01-01", tz="UTC")


def clear_signal_cache() -> None:
    _SIGNAL_CACHE.clear()


def signals_path(root: Path | None = None) -> Path:
    return data_dir(root) / "eval" / "strategy_signals.npz"


def signals_meta_path(root: Path | None = None) -> Path:
    return data_dir(root) / "eval" / "strategy_signals_meta.json"


def _clip(p: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray | float) -> np.ndarray:
    x = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(x / (1.0 - x))


def _expit(z: np.ndarray | float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -20.0, 20.0)))


def _shift(values: np.ndarray, days: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    d = int(days or 0)
    if d <= 0:
        return arr.copy()
    out = np.full(len(arr), np.nan, dtype=float)
    if d < len(arr):
        out[d:] = arr[:-d]
    return out


def _gain(p: np.ndarray, y: np.ndarray, c: np.ndarray, mask: np.ndarray) -> float | None:
    from eqpred.eval.skill import information_gain

    m = np.asarray(mask, dtype=bool) & np.isfinite(p) & np.isfinite(y) & np.isfinite(c)
    if int(m.sum()) < 8:
        return None
    return float(information_gain(p[m], y[m], c[m]))


def _odds_shift(y: np.ndarray, sel: np.ndarray, base: float) -> float:
    cnt = float(sel.sum())
    share = (float(y[sel].sum()) + PRIOR_WINDOWS * base) / (cnt + PRIOR_WINDOWS)
    return float(np.clip(_logit(share) - _logit(base), -2.5, 2.5))


def apply_signal_strategy(
    signal: np.ndarray | None,
    hits: np.ndarray,
    climate: np.ndarray,
    fit: np.ndarray,
    val: np.ndarray,
    *,
    horizon: int,
    alarm_share: float = 0.2,
    rarity_n0: float = 50.0,
    bins: int = 5,
    shrink: float = 1.0,
    odds: float = 1.0,
    lag_days: int = 0,
) -> tuple[np.ndarray, str]:
    """Turn one daily causal signal into a calibrated probability series without future leakage."""
    _ = rarity_n0
    c = np.asarray(climate, dtype=float)
    if signal is None:
        return _clip(c), "no_coverage"
    sig = _shift(np.asarray(signal, dtype=float), lag_days)
    if sig.shape != c.shape:
        return _clip(c), "no_coverage"

    y = np.asarray(hits, dtype=float)
    finite = np.isfinite(sig)
    if int(finite.sum()) < MIN_FIT:
        return _clip(c), "no_coverage"

    fit_mask = np.asarray(fit, dtype=bool) & finite & np.isfinite(y) & np.isfinite(c)
    val_mask = np.asarray(val, dtype=bool) & finite & np.isfinite(y) & np.isfinite(c)
    shrink_f = float(np.clip(shrink, 0.0, 1.0))
    odds_f = float(np.clip(odds, 0.0, 2.0))
    share = float(np.clip(alarm_share, 0.05, 0.9))

    if int(fit_mask.sum()) >= MIN_FIT:
        base = float(np.mean(y[fit_mask]))
        if 0.0 < base < 1.0:
            vals = sig[fit_mask]
            center = _logit(c)
            candidates: list[np.ndarray] = []
            for side in ("high", "low"):
                q = 1.0 - share if side == "high" else share
                cut = float(np.quantile(vals, q))
                on = finite & ((sig >= cut) if side == "high" else (sig <= cut))
                off = finite & ~on
                if int((on & fit_mask).sum()) >= 8 and int((off & fit_mask).sum()) >= 8:
                    up = _odds_shift(y[fit_mask], on[fit_mask], base)
                    dn = _odds_shift(y[fit_mask], off[fit_mask], base)
                    sh = np.where(on, up, np.where(off, dn, 0.0))
                    candidates.append(sh)
            n_bins = max(2, int(bins))
            edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
            if edges.size >= 1:
                band = np.digitize(sig, edges)
                shifts = []
                ok_bins = True
                for b_idx in range(edges.size + 1):
                    sel = (band == b_idx) & finite
                    if int((sel & fit_mask).sum()) < 8:
                        ok_bins = False
                        break
                    shifts.append(_odds_shift(y[fit_mask], sel[fit_mask], base))
                if ok_bins:
                    lut = np.asarray(shifts, dtype=float)
                    candidates.append(np.where(finite, lut[np.clip(band, 0, len(shifts) - 1)], 0.0))
            if candidates:
                score_mask = val_mask if int(val_mask.sum()) >= 12 else fit_mask
                best_p = _clip(c)
                best_gain = -1e9
                for sh in candidates:
                    cand_p = _clip(_expit(center + odds_f * sh))
                    cand_p = _clip(c + shrink_f * (cand_p - c))
                    g = _gain(cand_p, y, c, score_mask)
                    if g is not None and g > best_gain:
                        best_gain = g
                        best_p = cand_p
                if best_gain > -1e8:
                    return np.where(finite, best_p, _clip(c)), "frozen_pre2009"

    # Strictly causal expanding walk-forward for post-2008 modern sensors.
    n = len(c)
    step = max(int(horizon), 1)
    out = _clip(c).copy()
    valid_hist = finite & np.isfinite(y) & np.isfinite(c)
    first_finite = int(np.argmax(valid_hist)) if valid_hist.any() else n
    center = _logit(c)

    cur_side: str | None = None
    cur_cut = 0.0
    cur_up = 0.0
    cur_dn = 0.0

    for t in range(first_finite, n):
        if (t - first_finite) % 7 == 0 or cur_side is None:
            hist_end = t - step + 1
            if hist_end > MIN_WALK_CLOSED:
                hm = valid_hist[:hist_end]
                if int(hm.sum()) >= MIN_WALK_CLOSED:
                    sv = sig[:hist_end][hm]
                    yv = y[:hist_end][hm]
                    cv = c[:hist_end][hm]
                    base_w = float(np.mean(yv))
                    if 0.0 < base_w < 1.0:
                        best_mode = None
                        best_ll = -1e9
                        for side in ("high", "low"):
                            q = 1.0 - share if side == "high" else share
                            cut = float(np.quantile(sv, q))
                            on_w = (sv >= cut) if side == "high" else (sv <= cut)
                            off_w = ~on_w
                            if int(on_w.sum()) < 6 or int(off_w.sum()) < 6:
                                continue
                            up = _odds_shift(yv, on_w, base_w)
                            dn = _odds_shift(yv, off_w, base_w)
                            sh_w = np.where(on_w, up, dn)
                            pw = _clip(_expit(_logit(cv) + odds_f * sh_w))
                            pw = _clip(cv + shrink_f * (pw - cv))
                            ll = float(
                                np.mean(
                                    (yv * np.log(pw) + (1.0 - yv) * np.log(1.0 - pw))
                                    - (yv * np.log(_clip(cv)) + (1.0 - yv) * np.log(1.0 - _clip(cv)))
                                )
                            )
                            if ll > best_ll:
                                best_ll = ll
                                best_mode = (side, cut, up, dn)
                        if best_mode is not None:
                            cur_side, cur_cut, cur_up, cur_dn = best_mode
                        else:
                            cur_side = None
        if cur_side is not None and np.isfinite(sig[t]):
            is_on = (sig[t] >= cur_cut) if cur_side == "high" else (sig[t] <= cur_cut)
            sh_t = cur_up if is_on else cur_dn
            pt = float(_expit(center[t] + odds_f * sh_t))
            out[t] = float(np.clip(c[t] + shrink_f * (pt - c[t]), 1e-6, 1.0 - 1e-6))

    return out, "causal_walkforward"


def _trailing_mean(arr: np.ndarray, width: int, min_periods: int | None = None) -> np.ndarray:
    mp = max(1, width // 2) if min_periods is None else min_periods
    return pd.Series(arr, dtype=float).rolling(width, min_periods=mp).mean().to_numpy(dtype=float)


def _trailing_sum(arr: np.ndarray, width: int, min_periods: int = 1) -> np.ndarray:
    return pd.Series(arr, dtype=float).rolling(width, min_periods=min_periods).sum().to_numpy(dtype=float)


def _zscore_pre2009(arr: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    pre = (days < PRE2009_CUT) & np.isfinite(a)
    if int(pre.sum()) >= 30:
        mu = float(np.mean(a[pre]))
        sd = float(np.std(a[pre]))
    else:
        fin = np.isfinite(a)
        if int(fin.sum()) < 10:
            return np.full(len(a), np.nan, dtype=float)
        mu = float(np.mean(a[fin]))
        sd = float(np.std(a[fin]))
    if not np.isfinite(sd) or sd < 1e-9:
        sd = 1.0
    return np.where(np.isfinite(a), (a - mu) / sd, np.nan)


def _align_features(days: pd.DatetimeIndex, root: Path | None) -> pd.DataFrame:
    path = feature_dir(root) / "global_daily.parquet"
    if not path.exists():
        return pd.DataFrame({"issue_time": days})
    feat = pd.read_parquet(path)
    feat["issue_time"] = parse_utc(feat["issue_time"]).dt.normalize()
    feat = feat.drop_duplicates("issue_time").set_index("issue_time").reindex(days)
    return feat


def _first_series(feat: pd.DataFrame, candidates: Sequence[str], n: int) -> np.ndarray:
    for col in candidates:
        if col in feat.columns:
            vals = pd.to_numeric(feat[col], errors="coerce").to_numpy(dtype=float)
            if int(np.isfinite(vals).sum()) >= 10:
                return vals
    return np.full(n, np.nan, dtype=float)


def _mean_cols(feat: pd.DataFrame, cols: Sequence[str], n: int) -> np.ndarray:
    arrays = []
    for col in cols:
        if col in feat.columns:
            v = pd.to_numeric(feat[col], errors="coerce").to_numpy(dtype=float)
            if int(np.isfinite(v).sum()) >= 10:
                arrays.append(v)
    if not arrays:
        return np.full(n, np.nan, dtype=float)
    mat = np.vstack(arrays)
    with np.errstate(all="ignore"):
        return np.nanmean(mat, axis=0)


def _region_tag(place: str) -> str:
    return "alpine" if place == "alpine" else place


def _pick_representative_variation(
    variations: dict[str, np.ndarray],
    hits: np.ndarray,
    usual: np.ndarray,
    days: pd.DatetimeIndex,
) -> np.ndarray:
    """Select one representative daily series from an idea's variations using ONLY <=2008."""
    n = len(days)
    if not variations:
        return np.full(n, np.nan, dtype=float)
    early = (days < EARLY_CUT) & np.isfinite(hits) & np.isfinite(usual)
    dev = (days >= EARLY_CUT) & (days < PRE2009_CUT) & np.isfinite(hits) & np.isfinite(usual)
    pre = (days < PRE2009_CUT) & np.isfinite(hits) & np.isfinite(usual)

    best_score = -1e9
    best_arr: np.ndarray | None = None
    fallback_arr: np.ndarray | None = None
    best_finite = -1

    for _name, raw in variations.items():
        arr = np.asarray(raw, dtype=float)
        if arr.shape != (n,):
            continue
        n_fin = int(np.isfinite(arr).sum())
        if n_fin > best_finite:
            best_finite = n_fin
            fallback_arr = arr
        if int((early & np.isfinite(arr)).sum()) >= 40 and int((dev & np.isfinite(arr)).sum()) >= 30:
            fin_e = early & np.isfinite(arr)
            fin_d = dev & np.isfinite(arr)
            base = float(np.mean(hits[fin_e]))
            if 0.0 < base < 1.0:
                for side in ("high", "low"):
                    cut = float(np.quantile(arr[fin_e], 0.8 if side == "high" else 0.2))
                    on = np.isfinite(arr) & ((arr >= cut) if side == "high" else (arr <= cut))
                    off = np.isfinite(arr) & ~on
                    if int((on & fin_e).sum()) < 8 or int((off & fin_e).sum()) < 8:
                        continue
                    up = _odds_shift(hits[fin_e], on[fin_e], base)
                    dn = _odds_shift(hits[fin_e], off[fin_e], base)
                    sh = np.where(on, up, np.where(off, dn, 0.0))
                    p = _clip(_expit(_logit(usual) + sh))
                    g = _gain(p, hits, usual, fin_d)
                    if g is not None and g > best_score:
                        best_score = g
                        best_arr = arr
        elif int((pre & np.isfinite(arr)).sum()) >= 40:
            fin_p = pre & np.isfinite(arr)
            x = arr[fin_p]
            y = hits[fin_p]
            if float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
                corr = abs(float(np.corrcoef(x, y)[0, 1]))
                if np.isfinite(corr) and corr > best_score:
                    best_score = corr
                    best_arr = arr

    if best_arr is not None:
        return best_arr
    if fallback_arr is not None:
        return fallback_arr
    return np.full(n, np.nan, dtype=float)


def _waiting_gap_signal(ev: dict[str, np.ndarray], n: int, target_mag: float) -> np.ndarray:
    known = ev["known"]
    mag = ev["mag"]
    hits_day = np.zeros(n, dtype=float)
    big = mag >= target_mag
    for idx in known[big]:
        if 0 <= idx < n:
            hits_day[idx] = 1.0
    out = np.full(n, np.nan, dtype=float)
    last = -1
    for i in range(n):
        if hits_day[i] > 0:
            last = i
        if last >= 0:
            out[i] = float(i - last)
    return np.log1p(np.maximum(out, 0.0))


def _eepas_signal(ev: dict[str, np.ndarray], n: int) -> np.ndarray:
    known = ev["known"]
    cnt = np.zeros(n, dtype=float)
    np.add.at(cnt, np.clip(known, 0, n - 1), 1.0)
    short = _trailing_sum(cnt, 365, min_periods=90) / 365.0
    long = _trailing_sum(cnt, 1826, min_periods=365) / 1826.0
    return np.log((short + 1e-4) / (long + 1e-4))


def _small_quake_rate_signal(ev: dict[str, np.ndarray], n: int) -> np.ndarray:
    known = ev["known"]
    cnt = np.zeros(n, dtype=float)
    np.add.at(cnt, np.clip(known, 0, n - 1), 1.0)
    short = _trailing_sum(cnt, 30, min_periods=15) / 30.0
    long = _trailing_sum(cnt, 1826, min_periods=180) / 1826.0
    return np.log((short + 1e-4) / (long + 1e-4))


def _stress_loading_signal(ev: dict[str, np.ndarray], place: str, n: int) -> np.ndarray:
    from eqpred.eval.idea_bench import haversine_km
    from eqpred.regions import region_centroid_lat, region_centroid_lon

    if len(ev["mag"]) == 0:
        return np.full(n, np.nan, dtype=float)
    m0 = 10.0 ** (1.5 * np.clip(ev["mag"], 2.0, 9.2) + 9.1)
    if place == "global":
        load = np.minimum(m0 / 1e18, 1e6)
    else:
        reg = REGIONS[place]
        d_km = np.maximum(
            haversine_km(region_centroid_lon(reg), region_centroid_lat(reg), ev["lon"], ev["lat"]),
            15.0,
        )
        load = np.minimum((m0 / 1e15) / (d_km ** 3), 1e6)
    daily = np.zeros(n, dtype=float)
    ok = (ev["known"] >= 0) & (ev["known"] < n)
    np.add.at(daily, ev["known"][ok], load[ok])
    return np.log1p(np.maximum(_trailing_sum(daily, 90, min_periods=15), 0.0))


def _hikurangi_exchange_and_shadow(
    cat: pd.DataFrame, start: pd.Timestamp, n: int, place: str
) -> tuple[np.ndarray, np.ndarray]:
    if cat.empty:
        empty = np.full(n, np.nan, dtype=float)
        return empty, empty
    work = cat.copy()
    work["observed_at"] = parse_utc(work["observed_at"])
    avail = parse_utc(work["available_at"]) if "available_at" in work.columns else work["observed_at"]
    work = work.assign(_avail=avail).dropna(subset=["_avail", "magnitude", "lat", "lon"]).sort_values("observed_at")
    seen = ((work["_avail"] - start) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    known = np.clip(np.maximum.accumulate(np.floor(seen).astype(np.int64) + 1), 0, n - 1)
    lat = pd.to_numeric(work["lat"], errors="coerce").to_numpy(dtype=float)
    mag = pd.to_numeric(work["magnitude"], errors="coerce").to_numpy(dtype=float)
    mid_lat = float(np.nanmedian(lat)) if place != "hikurangi" else -40.0
    north = (lat >= mid_lat).astype(float)
    south = (lat < mid_lat).astype(float)
    dn = np.zeros(n, dtype=float)
    ds = np.zeros(n, dtype=float)
    np.add.at(dn, known, north)
    np.add.at(ds, known, south)
    ex = np.log1p(_trailing_sum(dn, 30, 10) * _trailing_sum(ds, 30, 10))

    big_day = np.zeros(n, dtype=float)
    for idx in known[mag >= 5.5]:
        big_day[idx] = 1.0
    days_since_big = np.full(n, np.nan, dtype=float)
    last = -1
    for i in range(n):
        if big_day[i] > 0:
            last = i
        if last >= 0:
            days_since_big[i] = float(i - last)
    shadow = np.log((_trailing_sum(dn + ds, 30, 10) + 1.0) / (_trailing_sum(dn + ds, 180, 30) / 6.0 + 1.0))
    shadow = np.where(np.isfinite(days_since_big) & (days_since_big <= 180.0), shadow, 0.0)
    return ex, shadow


def _causal_roll_z(values: np.ndarray, window: int = 180, min_periods: int = 30) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype=float))
    mu = s.rolling(window, min_periods=min_periods).mean().to_numpy(dtype=float)
    sd = s.rolling(window, min_periods=min_periods).std().to_numpy(dtype=float)
    return np.where(np.isfinite(values) & np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-6), (values - mu) / sd, np.nan)


def _nz_sse_gnss_burst_signal(
    days: pd.DatetimeIndex,
    place: str,
    *,
    gnss_df: pd.DataFrame | None = None,
    sse_df: pd.DataFrame | None = None,
    root: Path | None = None,
) -> np.ndarray:
    """Strictly causal NZ GNSS slow-slip velocity burst blended with SSE catalog activity."""
    from eqpred.ingest.run import latest_raw

    n = len(days)
    start = pd.Timestamp(days[0]).normalize()
    gnss_z = np.full(n, np.nan, dtype=float)
    sse_z = np.full(n, np.nan, dtype=float)

    if gnss_df is None:
        try:
            gnss_df = latest_raw("geonet.gnss", root)
        except FileNotFoundError:
            gnss_df = pd.DataFrame()
    if not gnss_df.empty and {"east_mm", "north_mm", "site"}.issubset(gnss_df.columns):
        work = gnss_df.copy()
        avail = parse_utc(work["available_at"] if "available_at" in work.columns else work["observed_at"])
        idx = np.floor((avail - start) / pd.Timedelta(days=1)).to_numpy(dtype=float)
        ok = np.isfinite(idx)
        work = work.loc[ok].copy()
        day_pos = np.floor(idx[ok]).astype(np.int64) + 1
        in_range = (day_pos >= 0) & (day_pos < n)
        if in_range.any():
            work = work.loc[in_range].copy()
            work["_day"] = days[day_pos[in_range]]
            work["east_mm"] = pd.to_numeric(work["east_mm"], errors="coerce")
            work["north_mm"] = pd.to_numeric(work["north_mm"], errors="coerce")
            work = work.dropna(subset=["east_mm", "north_mm", "site"])
            if not work.empty:
                east = work.pivot_table(index="_day", columns="site", values="east_mm", aggfunc="mean").reindex(days)
                north = work.pivot_table(index="_day", columns="site", values="north_mm", aggfunc="mean").reindex(days)
                de = east - east.shift(7)
                dn = north - north.shift(7)
                vel = np.hypot(de, dn) / 7.0
                burst = vel.quantile(0.9, axis=1, numeric_only=True).to_numpy(dtype=float)
                gnss_z = _causal_roll_z(burst, window=180, min_periods=30)

    if sse_df is None:
        try:
            sse_df = latest_raw("slowslip.sse", root)
        except FileNotFoundError:
            sse_df = pd.DataFrame()
    if not sse_df.empty and "observed_at" in sse_df.columns:
        sw = sse_df.copy()
        avail = parse_utc(sw["available_at"] if "available_at" in sw.columns else sw["observed_at"])
        day_pos = np.floor((avail - start) / pd.Timedelta(days=1)).to_numpy(dtype=float)
        ok = np.isfinite(day_pos) & (day_pos >= -1) & (day_pos < n - 1)
        if ok.any():
            sw = sw.loc[ok].copy()
            sw["_day"] = days[day_pos[ok].astype(np.int64) + 1]
            col_map = {
                "hikurangi": ["sse_hikurangi"],
                "alpine": ["sse_alpine"],
                "kermadec": ["sse_kermadec"],
                "global": ["sse_hikurangi", "sse_alpine", "sse_kermadec"],
            }
            cols = [c for c in col_map.get(place, ["sse_hikurangi"]) if c in sw.columns]
            if cols:
                sval = sw.groupby("_day")[cols].mean().mean(axis=1).reindex(days).to_numpy(dtype=float)
                sse_z = _causal_roll_z(sval, window=180, min_periods=30)

    has_g = np.isfinite(gnss_z)
    has_s = np.isfinite(sse_z)
    out = np.full(n, np.nan, dtype=float)
    both = has_g & has_s
    out[both] = 0.5 * (gnss_z[both] + sse_z[both])
    out[has_g & ~both] = gnss_z[has_g & ~both]
    out[has_s & ~both] = sse_z[has_s & ~both]
    return out


def _nz_micro_depth_shift_signal(
    days: pd.DatetimeIndex,
    place: str,
    *,
    fdsn_df: pd.DataFrame | None = None,
    root: Path | None = None,
) -> np.ndarray:
    """Strictly causal log-odds shift in GeoNet M>=2.5 deep (>=35 km) vs shallow (<35 km) rate."""
    from eqpred.ingest.run import latest_raw

    n = len(days)
    start = pd.Timestamp(days[0]).normalize()
    if fdsn_df is None:
        try:
            fdsn_df = latest_raw("geonet.fdsn", root)
        except FileNotFoundError:
            fdsn_df = pd.DataFrame()
    if fdsn_df.empty or not {"magnitude", "depth_km", "lat", "lon"}.issubset(fdsn_df.columns):
        return np.full(n, np.nan, dtype=float)

    work = fdsn_df
    if place in {"hikurangi", "alpine", "kermadec"}:
        reg = REGIONS[place]
        mask = in_bbox(work, reg)
        work = work.loc[mask]
    if work.empty:
        return np.full(n, np.nan, dtype=float)

    mag = pd.to_numeric(work["magnitude"], errors="coerce").to_numpy(dtype=float)
    dep = pd.to_numeric(work["depth_km"], errors="coerce").to_numpy(dtype=float)
    avail = parse_utc(work["available_at"] if "available_at" in work.columns else work["observed_at"])
    seen = np.floor((avail - start) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    ok = np.isfinite(mag) & np.isfinite(dep) & np.isfinite(seen) & (mag >= 2.5)
    if not ok.any():
        return np.full(n, np.nan, dtype=float)

    known = seen[ok].astype(np.int64) + 1
    in_range = (known >= 0) & (known < n)
    if not in_range.any():
        return np.full(n, np.nan, dtype=float)

    k_use = known[in_range]
    d_use = dep[ok][in_range]
    deep_daily = np.zeros(n, dtype=float)
    shal_daily = np.zeros(n, dtype=float)
    np.add.at(deep_daily, k_use[d_use >= 35.0], 1.0)
    np.add.at(shal_daily, k_use[d_use < 35.0], 1.0)

    d14 = _trailing_sum(deep_daily, 14, min_periods=5)
    s14 = _trailing_sum(shal_daily, 14, min_periods=5)
    d90 = _trailing_sum(deep_daily, 90, min_periods=20)
    s90 = _trailing_sum(shal_daily, 90, min_periods=20)
    return np.log1p(d14 / (s14 + 1.0)) - np.log1p(d90 / (s90 + 1.0))


def _world_model_signals(
    feat: pd.DataFrame, days: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal AR(1) surprise, adaptive detrended surprise, and <=2008 PC1 latent state."""
    from eqpred.eval.hunt import driver_family

    n = len(days)
    pre = np.asarray(days < PRE2009_CUT, dtype=bool)
    num_cols: list[np.ndarray] = []
    for col in feat.columns:
        if col == "issue_time":
            continue
        low = col.lower()
        if low.startswith(("n_geonet_", "n_fdsn_")) or driver_family(col) in {
            "catalog",
            "fresh_catalog",
            "migration",
            "sequence",
            "wave2",
            "foil",
        }:
            continue
        vals = pd.to_numeric(feat[col], errors="coerce").to_numpy(dtype=float)
        if vals.shape != (n,):
            continue
        fin_pre = vals[pre]
        fin_pre = fin_pre[np.isfinite(fin_pre)]
        if fin_pre.size < 100 or float(np.std(fin_pre)) < 1e-9:
            continue
        if float(fin_pre.size) / max(int(pre.sum()), 1) < 0.25 and not low.startswith("spf_"):
            continue
        z = np.clip((vals - float(np.mean(fin_pre))) / float(np.std(fin_pre)), -8.0, 8.0)
        num_cols.append(z)

    if len(num_cols) < 5:
        nan = np.full(n, np.nan, dtype=float)
        return nan, nan, nan

    mat = np.column_stack(num_cols)  # (n, p)
    # Causal AR(1) fit strictly on pre-2009 consecutive pairs.
    x_prev = mat[:-1]
    x_next = mat[1:]
    pre_pairs = pre[:-1] & pre[1:]
    valid_pair = pre_pairs[:, None] & np.isfinite(x_prev) & np.isfinite(x_next)
    x0 = np.where(valid_pair, x_prev, 0.0)
    x1 = np.where(valid_pair, x_next, 0.0)
    denom = np.sum(x0 * x0, axis=0)
    phi = np.where(denom > 10.0, np.clip(np.sum(x0 * x1, axis=0) / np.maximum(denom, 1.0), -0.99, 0.99), 0.5)

    pred_next = phi[None, :] * x_prev
    err = np.where(np.isfinite(x_next) & np.isfinite(pred_next), (x_next - pred_next) ** 2, np.nan)
    surprise = np.full(n, np.nan, dtype=float)
    with np.errstate(all="ignore"):
        cnt_ok = np.sum(np.isfinite(err), axis=1)
        rms = np.sqrt(np.nanmean(err, axis=1))
    surprise[1:] = np.where(cnt_ok >= 3, rms, np.nan)

    roll_mu = pd.Series(surprise).rolling(365, min_periods=60).mean().to_numpy(dtype=float)
    roll_sd = pd.Series(surprise).rolling(365, min_periods=60).std().to_numpy(dtype=float)
    adaptive = np.where(
        np.isfinite(surprise) & np.isfinite(roll_mu) & (roll_sd > 1e-6),
        (surprise - roll_mu) / roll_sd,
        np.nan,
    )

    # Causal PC1 on <= 2008 imputed zero-mean standardized matrix.
    train_mat = np.where(np.isfinite(mat[pre]), mat[pre], 0.0)
    try:
        cov = (train_mat.T @ train_mat) / max(len(train_mat), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        pc1 = eigvecs[:, -1]
    except Exception:
        pc1 = np.ones(mat.shape[1], dtype=float) / math.sqrt(mat.shape[1])
    fin_mask = np.isfinite(mat)
    num = np.where(fin_mask, mat, 0.0) @ pc1
    wt = fin_mask @ np.abs(pc1)
    latent = np.where(wt > 1e-6, num / np.maximum(wt, 1e-6), np.nan)
    return surprise, adaptive, latent


def _load_insar_csv(root: Path | None, days: pd.DatetimeIndex, place: str) -> np.ndarray:
    res = data_dir(root) / "eval" / "research"
    slug_map = {
        "alpine": ["insar_los_pattern_alpine_grad_mm_gappatched.csv", "insar_los_pattern_alpine_grad_mm.csv"],
        "hikurangi": [
            "insar_los_pattern_hikurangi_grad_mm_gappatched.csv",
            "insar_los_pattern_hikurangi_grad_mm.csv",
            "insar_los_pattern_hawkes_grad_mm_gappatched.csv",
        ],
        "global": ["insar_los_pattern_hikurangi_grad_mm_gappatched.csv", "insar_los_pattern_alpine_grad_mm_gappatched.csv"],
        "kermadec": ["insar_los_pattern_bop_grad_mm.csv", "insar_los_pattern_hawkes_grad_mm_gappatched.csv"],
    }
    n = len(days)
    for fname in slug_map.get(place, []):
        path = res / fname
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "epoch" not in df.columns or "los_mm" not in df.columns:
            continue
        df["epoch"] = parse_utc(df["epoch"]).dt.normalize() + pd.Timedelta(days=12)
        s = pd.to_numeric(df["los_mm"], errors="coerce")
        series = pd.Series(s.to_numpy(dtype=float), index=df["epoch"]).groupby(level=0).mean().sort_index()
        aligned = series.reindex(days).ffill(limit=30).to_numpy(dtype=float)
        if int(np.isfinite(aligned).sum()) >= 20:
            return aligned
    return np.full(n, np.nan, dtype=float)


def _load_waveform_csv(root: Path | None, days: pd.DatetimeIndex) -> np.ndarray:
    path = data_dir(root) / "eval" / "research" / "raw_waveform_scores_final1" / "waveform_features.csv"
    n = len(days)
    if not path.exists():
        return np.full(n, np.nan, dtype=float)
    try:
        df = pd.read_csv(path)
    except Exception:
        return np.full(n, np.nan, dtype=float)
    if "issue_time" not in df.columns:
        return np.full(n, np.nan, dtype=float)
    df["issue_time"] = parse_utc(df["issue_time"]).dt.normalize()
    cols = [c for c in ("BFZ_log_rms", "PUZ_log_rms") if c in df.columns]
    if not cols:
        return np.full(n, np.nan, dtype=float)
    df = df.set_index("issue_time").reindex(days)
    return _mean_cols(df, cols, n)


def _tape_group_crowd_and_hedge(
    tape: dict[str, Any] | None, region: str, n: int, horizon: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    if tape is None:
        nan = np.full(n, np.nan, dtype=float)
        return nan, nan
    packed = tape["npz"]
    meta = tape["meta"]
    info = (meta.get("horizons") or {}).get(str(horizon)) or {}
    groups = (info.get("groups") or {}).get(region) or []
    y_key = f"{horizon}_{region}_y"
    c_key = f"{horizon}_{region}_c"
    if not groups or y_key not in packed or c_key not in packed:
        nan = np.full(n, np.nan, dtype=float)
        return nan, nan

    g_arrs = [np.asarray(packed[f"{horizon}_{region}_g{i}"], dtype=float) for i in range(len(groups))]
    mat = np.column_stack(g_arrs)  # (n, k) logits
    with np.errstate(all="ignore"):
        crowd = np.nanmean(mat, axis=1)

    y = np.asarray(packed[y_key], dtype=float)
    c = np.asarray(packed[c_key], dtype=float)
    base_z = _logit(c)
    k = len(groups)
    weights = np.full(k, 1.0 / k, dtype=float)
    eta = 0.05
    step = max(int(horizon), 1)
    hedge = np.full(n, np.nan, dtype=float)
    probs = _expit(base_z[:, None] + np.where(np.isfinite(mat), mat, 0.0))

    for t in range(n):
        hedge[t] = float(np.dot(weights, np.where(np.isfinite(mat[t]), mat[t], 0.0)))
        done = t - step
        if done >= 0 and np.isfinite(y[done]):
            p_d = np.clip(probs[done], 1e-4, 1.0 - 1e-4)
            loss = -(y[done] * np.log(p_d) + (1.0 - y[done]) * np.log(1.0 - p_d))
            weights = weights * np.exp(-eta * np.clip(loss, 0.0, 10.0))
            s = float(weights.sum())
            weights = weights / s if s > 0 else np.full(k, 1.0 / k)
    return crowd, hedge


def build_strategy_signals(
    root: Path | None = None,
    tape_name: str = "strategy_tape_2008_v2",
    force: bool = False,
) -> Path:
    """Build causal daily float32 arrays for every research, idea, and sensor strategy."""
    from eqpred.eval import idea_bench as ib
    from eqpred.eval.strategy_desk import DEFAULT_TAPE, load_tape
    from eqpred.ingest.run import latest_raw

    tape = load_tape(root, name=tape_name) or load_tape(root, name=DEFAULT_TAPE)
    if tape is None:
        raise FileNotFoundError(f"Strategy tape {tape_name!r} is not built yet.")

    meta = tape["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    n = len(days)

    out_path = signals_path(root)
    meta_path = signals_meta_path(root)
    if not force and out_path.exists() and meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                existing_meta.get("tape") == tape["requested_name"]
                and existing_meta.get("start") == meta["start"]
                and int(existing_meta.get("days") or 0) == n
                and int(existing_meta.get("n_strategies") or 0) == len(SIGNAL_STRATEGIES)
            ):
                print(f"signals up to date ({n} days, {len(SIGNAL_STRATEGIES)} strategies)", flush=True)
                return out_path
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    start = days[0]
    early_end = int((EARLY_CUT - start) / pd.Timedelta(days=1))

    print("loading features & catalogs...", flush=True)
    feat = _align_features(days, root)
    catalogs = ib._catalogs(root)
    for cname, frame in catalogs.items():
        if not frame.empty and "observed_at" in frame.columns:
            work = frame.copy()
            work["observed_at"] = parse_utc(work["observed_at"])
            if "available_at" in work.columns:
                work["available_at"] = parse_utc(work["available_at"])
            catalogs[cname] = work.sort_values("observed_at").reset_index(drop=True)
    try:
        cmt = latest_raw("gcmt.cmt", root).copy()
        if not cmt.empty and "observed_at" in cmt.columns:
            cmt["observed_at"] = parse_utc(cmt["observed_at"])
        if not cmt.empty and "available_at" in cmt.columns:
            cmt["available_at"] = parse_utc(cmt["available_at"])
    except FileNotFoundError:
        cmt = pd.DataFrame()

    context = {
        "start": start,
        "n": n,
        "early_end": early_end,
        "place_catalogs": {place: ib._place_catalog(catalogs, place) for place in REGIONS_ORDER},
        "etas": ib._etas_params(root),
        "rotation": ib.signals_earth_rotation(root, days),
        "wobble": ib.signals_polar_wobble(root, days),
        "volcano": ib.signals_volcano_magmatic(root, days),
        "cmt": cmt,
        "global_usgs_m65": ib._events(catalogs["usgs"], start, n, 6.5),
        "mjo": ib.signals_mjo_loading(root, days),
    }

    arrays: dict[str, np.ndarray] = {}
    coverage: dict[str, dict[str, int]] = {}
    ref_h = 3 if "3" in (meta.get("horizons") or {}) else int(next(iter(meta["horizons"])))

    # 1. All 33 idea_bench families
    for place in REGIONS_ORDER:
        print(f"building idea signals: {place}", flush=True)
        hits = np.asarray(tape["npz"][f"{ref_h}_{place}_y"], dtype=float)
        usual = np.asarray(tape["npz"][f"{ref_h}_{place}_c"], dtype=float)
        crowd_sig, hedge_sig = _tape_group_crowd_and_hedge(tape, place, n, horizon=ref_h)
        arrays[f"idea_crowd__{place}"] = crowd_sig.astype(np.float32)
        arrays[f"idea_hedge_expert__{place}"] = hedge_sig.astype(np.float32)

        for name, _lbl, _src in ib.IDEAS:
            if name in {"crowd", "hedge_expert"}:
                continue
            try:
                vars_map = ib._signals_for(name, place, context)
            except Exception:
                vars_map = {}
            chosen = _pick_representative_variation(vars_map, hits, usual, days)
            arrays[f"idea_{name}__{place}"] = chosen.astype(np.float32)

    # 2. Shared Wave-1 world model signals
    print("building Wave-1 world-model & sensor/research signals...", flush=True)
    world_surp, world_adapt, world_lat = _world_model_signals(feat, days)

    # 3. Sensor / model features & recent research signals per region
    bz = _first_series(feat, ("imf_bz_nt",), n)
    dst = _first_series(feat, ("dst_nt",), n)
    kp = _first_series(feat, ("kp",), n)
    pmx = _first_series(feat, ("eop_pmx_arcsec",), n)
    pmy = _first_series(feat, ("eop_pmy_arcsec",), n)
    bx = _first_series(feat, ("imf_bx_nt", "imf_by_nt"), n)
    f107 = _first_series(feat, ("solar_f107", "solar_tsi_wm2"), n)
    waveform_nz = _load_waveform_csv(root, days)

    bz_neg = np.where(np.isfinite(bz), np.maximum(-bz, 0.0), np.nan)
    south_bz_7d = _trailing_sum(bz_neg, 7, min_periods=3)
    bz_storm = np.where(np.isfinite(bz_neg) & np.isfinite(dst), bz_neg * np.maximum(-dst, 0.0) / 100.0, np.nan)
    dpm = np.hypot(pmx - _shift(pmx, 1), pmy - _shift(pmy, 1))
    sector_flip = np.where(np.isfinite(bx) & np.isfinite(_shift(bx, 1)), (np.sign(bx) != np.sign(_shift(bx, 1))).astype(float), np.nan)
    polar_sector = dpm * _trailing_mean(sector_flip, 7, min_periods=3)
    lowflux = -_zscore_pre2009(f107, days)
    solar_lowflux = np.where(np.isfinite(lowflux) & np.isfinite(bz_neg), lowflux * (1.0 + bz_neg / 5.0), np.nan)
    quiet_gate = np.where(np.isfinite(dst) & np.isfinite(kp) & (dst > -20.0) & (kp < 3.0), 1.0, np.nan)

    from eqpred.ingest.run import latest_raw

    try:
        gnss_raw = latest_raw("geonet.gnss", root)
    except FileNotFoundError:
        gnss_raw = pd.DataFrame()
    try:
        sse_raw = latest_raw("slowslip.sse", root)
    except FileNotFoundError:
        sse_raw = pd.DataFrame()
    fdsn_raw = catalogs.get("geonet") if isinstance(catalogs.get("geonet"), pd.DataFrame) else pd.DataFrame()

    for place in REGIONS_ORDER:
        tag = _region_tag(place)
        ev_all = ib._events(context["place_catalogs"][place], start, n, ib.FLOOR[place])

        # Standalone model & sensor features (26)
        es = _first_series(feat, ("earth_state_mahal", "earth_state_z", "earth_state_recon"), n)
        arrays[f"feat_earth_state__{place}"] = es.astype(np.float32)
        arrays[f"feat_fault_graph__{place}"] = _mean_cols(
            feat,
            [c for c in feat.columns if c.startswith("graph_inflow_") and (place == "global" or tag in c)]
            or [c for c in feat.columns if c.startswith("graph_stress_")],
            n,
        ).astype(np.float32)
        arrays[f"feat_waiting_gap__{place}"] = _waiting_gap_signal(ev_all, n, ib.TARGET[place]).astype(np.float32)
        arrays[f"feat_eepas__{place}"] = _eepas_signal(ev_all, n).astype(np.float32)
        arrays[f"feat_quiet_residual__{place}"] = np.where(np.isfinite(quiet_gate), es, 0.0).astype(np.float32)
        arrays[f"feat_foreshock_seq__{place}"] = _first_series(
            feat,
            (f"seq_n_{tag}", f"seq_active_{tag}", "seq_n_hikurangi", f"n_m45_7d"),
            n,
        ).astype(np.float32)
        arrays[f"feat_repeaters__{place}"] = _first_series(feat, ("days_since_hikurangi_repeater",), n).astype(np.float32)
        arrays[f"feat_migration_cluster__{place}"] = _first_series(
            feat,
            (f"mig_along_{tag}", f"mig_swarm_{tag}", "mig_along_hikurangi", "mig_swarm_hikurangi"),
            n,
        ).astype(np.float32)
        arrays[f"feat_crust_tidal__{place}"] = _first_series(
            feat,
            (f"tidal_{tag}_coulomb", "tidal_strain_z30", "tidal_strain", "tide_wellington_mm"),
            n,
        ).astype(np.float32)
        arrays[f"feat_gnss_slip__{place}"] = _first_series(
            feat,
            (f"gnss_{tag}_slip", "gnss_east_7d", "gnss_vert_7d", "gnss_east_mm"),
            n,
        ).astype(np.float32)
        arrays[f"feat_gnss_strain__{place}"] = _first_series(
            feat,
            (f"gnss_strain_{tag}_dilatation_30d", "gnss_strain_nz_dilatation_30d", "gnss_strain_nz_shear_30d"),
            n,
        ).astype(np.float32)
        arrays[f"feat_coulomb__{place}"] = _mean_cols(
            feat,
            [f"coulomb_{tag}"] if place != "global" else ["coulomb_hikurangi", "coulomb_alpine", "coulomb_kermadec"],
            n,
        ).astype(np.float32)
        arrays[f"feat_cusp_align__{place}"] = _mean_cols(
            feat,
            [f"cusp_align_{tag}"] if place != "global" else ["cusp_align_hikurangi", "cusp_align_alpine", "cusp_align_kermadec"],
            n,
        ).astype(np.float32)
        arrays[f"feat_davidson_spf__{place}"] = _first_series(
            feat, ("spf_strength_z30", "spf_strength", "spf_significant_window"), n
        ).astype(np.float32)
        arrays[f"feat_slow_slip_tremor__{place}"] = _first_series(
            feat, (f"sse_{tag}", f"tremor_{tag}", "sse_hikurangi", "tremor_n"), n
        ).astype(np.float32)
        arrays[f"feat_hydro_wells__{place}"] = _first_series(
            feat, ("well_nz_d1_m", "well_d1_m", "well_level_m"), n
        ).astype(np.float32)
        arrays[f"feat_so2_volcano__{place}"] = _first_series(
            feat, (f"so2_{tag}_kgm2", "so2_kermadec_kgm2", "volcano_eruption"), n
        ).astype(np.float32)
        grace = _first_series(feat, (f"grace_{tag}_lwe_cm", "grace_lwe_cm"), n)
        arrays[f"feat_grace_mass__{place}"] = grace.astype(np.float32)
        arrays[f"feat_dvv_velocity__{place}"] = _first_series(
            feat, (f"dvv_{tag}", "dvv_nz_z30", "dvv_nz", "dvv_hikurangi"), n
        ).astype(np.float32)
        arrays[f"feat_superdarn__{place}"] = _first_series(feat, ("sdarn_iono_share", "sdarn_abs_v"), n).astype(np.float32)
        arrays[f"feat_wspr_radio__{place}"] = _first_series(
            feat, ("wspr_nz_snr" if place != "global" else "wspr_snr_med", "wspr_snr_med", "wspr_n"), n
        ).astype(np.float32)
        arrays[f"feat_radon__{place}"] = _first_series(feat, ("radon_dbdt_bq_m3", "radon_bq_m3_z30", "radon_bq_m3"), n).astype(np.float32)
        arrays[f"feat_tir_thermal__{place}"] = _first_series(
            feat, (f"tir_{tag}", "tir_hikurangi", "tir_ts_z30", "tir_ts"), n
        ).astype(np.float32)
        arrays[f"feat_cosmic_gle_dust__{place}"] = _mean_cols(
            feat, ("cosmic_gle_7d", "dust_fireball_kt_z30", "dust_fireball"), n
        ).astype(np.float32)
        arrays[f"feat_haarp_foil__{place}"] = _first_series(feat, ("haarp_campaigns", "haarp_on_z30", "haarp_on"), n).astype(np.float32)
        arrays[f"feat_wiki_foil__{place}"] = _first_series(feat, ("wiki_eq_views_z30", "wiki_eq_views"), n).astype(np.float32)

        # Recent research signals (16)
        arrays[f"res_southward_bz__{place}"] = south_bz_7d.astype(np.float32)
        arrays[f"res_bz_storm_state__{place}"] = bz_storm.astype(np.float32)
        arrays[f"res_polar_sector__{place}"] = polar_sector.astype(np.float32)
        arrays[f"res_solar_lowflux__{place}"] = solar_lowflux.astype(np.float32)
        arrays[f"res_alignment_conj__{place}"] = _mean_cols(
            feat, [f"cusp_align_{tag}", "tidal_strain_z30", "planet_jupiter_lon_deg"], n
        ).astype(np.float32)
        arrays[f"res_world_surprise__{place}"] = world_surp.astype(np.float32)
        arrays[f"res_world_adaptive__{place}"] = world_adapt.astype(np.float32)
        arrays[f"res_world_latent__{place}"] = world_lat.astype(np.float32)
        arrays[f"res_small_quake_rate__{place}"] = _small_quake_rate_signal(ev_all, n).astype(np.float32)
        arrays[f"res_stress_loading__{place}"] = _stress_loading_signal(ev_all, place, n).astype(np.float32)
        with np.errstate(all="ignore"):
            weak_stack = np.nanmean(
                np.vstack(
                    [
                        _zscore_pre2009(arrays[f"idea_amr_curvature__{place}"], days),
                        _zscore_pre2009(arrays[f"idea_rtl_score__{place}"], days),
                        _zscore_pre2009(arrays[f"idea_tidal__{place}"], days),
                    ]
                ),
                axis=0,
            )
        arrays[f"res_carbon_weakstack__{place}"] = weak_stack.astype(np.float32)
        grace_grad = grace - _shift(grace, 30)
        arrays[f"res_grace_gradient__{place}"] = grace_grad.astype(np.float32)
        arrays[f"res_insar_pattern__{place}"] = _load_insar_csv(root, days, place).astype(np.float32)
        arrays[f"res_raw_waveform__{place}"] = waveform_nz.astype(np.float32)
        ex, sh = _hikurangi_exchange_and_shadow(context["place_catalogs"][place], start, n, place)
        arrays[f"res_hikurangi_exchange__{place}"] = ex.astype(np.float32)
        arrays[f"res_hikurangi_shadow__{place}"] = sh.astype(np.float32)
        arrays[f"res_nz_sse_gnss_burst__{place}"] = _nz_sse_gnss_burst_signal(
            days, place, gnss_df=gnss_raw, sse_df=sse_raw, root=root
        ).astype(np.float32)
        arrays[f"res_nz_micro_depth_shift__{place}"] = _nz_micro_depth_shift_signal(
            days, place, fdsn_df=fdsn_raw, root=root
        ).astype(np.float32)

    for sid, _lbl, _cat in SIGNAL_STRATEGIES:
        coverage[sid] = {
            place: int(np.isfinite(arrays[f"{sid}__{place}"]).sum())
            for place in REGIONS_ORDER
        }

    out_path = signals_path(root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    replace_file(tmp, out_path)
    write_json(
        meta_path,
        {
            "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "tape": tape["requested_name"],
            "start": meta["start"],
            "days": n,
            "n_strategies": len(SIGNAL_STRATEGIES),
            "coverage": coverage,
        },
    )
    clear_signal_cache()
    return out_path


def load_strategy_signals(root: Path | None = None) -> dict[str, np.ndarray] | None:
    path = signals_path(root)
    if not path.exists():
        return None
    key = str(path.resolve())
    stamp = path.stat().st_mtime_ns
    cached = _SIGNAL_CACHE.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    with np.load(path, allow_pickle=False) as packed:
        loaded = {name: np.asarray(packed[name], dtype=np.float32) for name in packed.files}
    _SIGNAL_CACHE[key] = (stamp, loaded)
    return loaded
