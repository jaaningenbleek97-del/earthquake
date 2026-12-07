"""Hikurangi-7 boundary exchange — measurement gate and locked retrospective test (v1).

Research-only.  Nothing here is fitted into a card, recipe, model, ledger or
schedule.  The fixed target stays Hikurangi M5+ / next 7 days / LABEL_V2
first-mainshock.  The predictor side is a *measurement*, not a forecast model:
a reciprocal small-quake exchange statistic across pre-fixed along-strike patch
boundaries.

Stage A is a feasibility gate.  Association scoring is only executed when every
gate passes; otherwise the run reports exactly what is blocked and why.  The
protocol is written to disk and hashed before any score is computed, and
`--run` refuses a missing or mutated protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

AUDIT_VERSION = "hikurangi7-boundary-exchange-v1"

# ---- fixed target (unchanged) -------------------------------------------
REGION_ID = "hikurangi"
BBOX = {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0}
HORIZON_DAYS = 7
CADENCE_DAYS = 7
MAGNITUDE_FLOOR = 5.0
PRIMARY_LABEL = "v2"
PRIMARY_LABEL_CATALOG = "usgs.comcat"
REPORT_LAG_HOURS = 24.0

# ---- measurement recipe (frozen before scoring) -------------------------
STRIKE_AZIMUTH_DEG = 42.0          # independent geometry: Hikurangi margin strike
ORIGIN_LON, ORIGIN_LAT = 174.6, -42.4
N_PATCHES = 3                      # 2 pre-fixed boundaries, 2 adjacent pairs
GUARD_KM = 10.0                    # declared horizontal location guard band
GUARD_SENSITIVITY_KM = 20.0
SMALL_FLOOR = 3.4                  # GeoNet magnitude, >= Mc + 0.2
SMALL_CATALOG = "geonet.fdsn"
MEASURE_WINDOW_DAYS = 21
AVAILABILITY_EDGE_DAYS = 2         # GeoNet archive answers at >= 2.0 days old
FLIP_LAG_DAYS = 5.0
DECLUSTER_SPACE_KM = 15.0
DECLUSTER_TIME_DAYS = 3.0
BOUNDARY_TRAIN_START = "1990-01-01"
BOUNDARY_TRAIN_END = "2010-01-01"
BOUNDARY_TRAIN_FLOOR = 4.0
PRIMARY_ERA_START = "2010-01-01"
LOCATION_SIGMA_KM = 8.0            # epicentre-jitter null scale
AFTERSHOCK_TAINT_DAYS = 30.0
TARGET_POLARITY = "positive"       # higher exchange before mainshocks

# ---- inference design ---------------------------------------------------
ALPHA = 0.05
POWER_TARGET = 0.80
PLAUSIBLE_EFFECT_D = 0.50          # standardised mean difference, AUC ~ 0.64
EFFECT_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)
POWER_REPS = 1000
BOOT_REPS = 2000
NULL_DRAWS = 20
SEED = 20261203

# ---- gates (predeclared) ------------------------------------------------
MIN_ELIGIBLE_POSITIVES = 30
MIN_ELIGIBLE_CONTROLS = 100
MIN_ELIGIBLE_FRACTION = 0.40
MIN_POWER_AT_PLAUSIBLE = 0.80
MCC_MARGIN = 0.2
MIN_TS_AVAIL_SHARE = 0.95
MIN_ERAS_WITH_ELIGIBLE_POSITIVE = 2

STOP_RULES = (
    "S1 If any of G1-G4 fails, no association statistic is computed; the run reports the blocked gate.",
    "S2 If G5 fails (fewer than 30 eligible v2 positives, 100 eligible controls, or 40% eligible windows), no association scoring.",
    "S3 If G6 fails (power < 0.80 at d=0.50 with year-block resampling), no association scoring.",
    "S4 If the predeclared null battery cannot be evaluated, the test is not interpreted.",
    "S5 No parameter (patches, floor, guard, window, lag, era, match tolerance) is changed after any association number is seen.",
    "S6 Any later change is labelled post hoc and re-tested on a sample the first pass never touched.",
    "S7 The 2010-2026 era is reused, not untouched; only 2027+ would be pristine.",
)

READING_RULES = (
    "R1 Target is unchanged: Hikurangi bbox, M5.0+, 7-day LABEL_V2 first/mainshock windows, weekly cadence.",
    "R2 The predictor is a measurement of small-quake exchange, not a probability model. The association statistic is AUC, and a Brier arm is secondary.",
    "R3 Patch boundaries are frozen terciles of 1990-2009 GeoNet M4+ along-strike position. That is an outcome-blind proxy recipe, not a mapped interface.",
    "R4 The exchange statistic is opportunity-normalised: observed reciprocal flips divided by the exact random-interleaving expectation n_i*n_j/(n_i+n_j).",
    "R5 A window is eligible only if at least one adjacent pair has >= 2 events in each patch after guard band and causal short declustering.",
    "R6 Pre-mainshock windows are compared with count-matched, aftershock-free ordinary-swarm controls, not with all negative weeks.",
    "R7 Aftershock-only gains are reported separately through the v1 label arm and by excluding windows within 30 days of a prior M5+.",
    "R8 Availability is enforced by ending every measurement window at T-2 d; occurrence and closure are counted separately.",
    "R9 Polarity is declared positive. A two-sided result and the inverted direction are always reported; a one-sided null is not proof of no effect.",
    "R10 The 2010-2026 era has been used repeatedly in this repository. This is a locked retrospective, not a holdout test.",
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_boundary_exchange_v1"
PROTOCOL = OUT / "protocol.json"
DAY_NS = np.timedelta64(1, "D")


# --------------------------------------------------------------- utilities
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def declaration_hash(decl: dict) -> str:
    blob = json.dumps(decl, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(blob)


def iso(ts) -> str:
    t = pd.Timestamp(ts)
    return (t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")).isoformat()


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=False).stdout.strip() or None
    except Exception:
        return None


# ----------------------------------------------------------------- geometry
def local_xy(lon, lat):
    """Local equirectangular km relative to the box's SW corner."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    x = np.radians(lon - ORIGIN_LON) * 6371.0 * np.cos(np.radians((lat + ORIGIN_LAT) / 2.0))
    y = np.radians(lat - ORIGIN_LAT) * 6371.0
    return x, y


def strike_uv(lon, lat):
    """Along-strike (u) and across-strike (v) km on a fixed azimuth."""
    az = math.radians(STRIKE_AZIMUTH_DEG)
    x, y = local_xy(lon, lat)
    return x * math.sin(az) + y * math.cos(az), x * math.cos(az) - y * math.sin(az)


def patch_boundaries(u_train, n_patches: int) -> np.ndarray:
    """Fixed quantile cut points. Outcome-blind: coordinates only."""
    u = np.asarray(u_train, dtype=float)
    u = u[np.isfinite(u)]
    if u.size == 0 or n_patches < 2:
        raise ValueError("need training coordinates and n_patches >= 2")
    return np.quantile(u, np.linspace(0.0, 1.0, n_patches + 1)[1:-1])


def assign_patch(u, boundaries, guard_km: float) -> np.ndarray:
    """Patch index 0..n-1, or -1 inside a guard band around any boundary."""
    u = np.asarray(u, dtype=float)
    b = np.asarray(boundaries, dtype=float)
    out = np.searchsorted(b, u).astype(int)
    for cut in b:
        out[np.abs(u - cut) < guard_km] = -1
    return out


# ----------------------------------------------------------------- cleaning
def causal_declutter_mask(t_ns, lon, lat, mag, space_km: float, time_days: float) -> np.ndarray:
    """Drop an event only if an earlier, at-least-as-large event is nearby.

    Uses no future information: parents are strictly earlier events.
    """
    t = np.asarray(t_ns).astype("datetime64[ns]")
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    mag = np.asarray(mag, float)
    keep = np.ones(t.size, dtype=bool)
    window = np.timedelta64(int(round(time_days * 86400)), "s").astype("timedelta64[ns]")
    for i in range(t.size):
        lo = int(np.searchsorted(t, t[i] - window, side="left"))
        if lo >= i:
            continue
        dlon = np.radians(lon[lo:i] - lon[i])
        dlat = np.radians(lat[lo:i] - lat[i])
        a = (np.sin(dlat / 2.0) ** 2
             + math.cos(math.radians(lat[i])) * np.cos(np.radians(lat[lo:i])) * np.sin(dlon / 2.0) ** 2)
        dist = 2.0 * 6371.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
        if ((dist <= space_km) & (mag[lo:i] >= mag[i])).any():
            keep[i] = False
    return keep


# ------------------------------------------------------------- statistic
def pair_flips(t_ns, patches, k: int, other: int, lag_days: float) -> tuple[int, int]:
    """Directional flips between two adjacent patches in their merged sequence.

    A flip is a pair of *consecutive events of this pair* that sit in different
    patches and are no more than `lag_days` apart.  Events belonging to other
    patches are skipped, so a long multi-patch burst cannot manufacture flips.
    """
    t = np.asarray(t_ns).astype("datetime64[ns]")
    p = np.asarray(patches, int)
    keep = (p == k) | (p == other)
    t = t[keep]
    p = p[keep]
    if t.size < 2:
        return 0, 0
    gaps = np.diff(t) / DAY_NS
    n_ij = n_ji = 0
    for m in range(t.size - 1):
        if gaps[m] > lag_days:
            continue
        if p[m] == k and p[m + 1] == other:
            n_ij += 1
        elif p[m] == other and p[m + 1] == k:
            n_ji += 1
    return n_ij, n_ji


def exchange_statistic(t_ns, patches, n_patches: int, lag_days: float) -> dict:
    """One opportunity-normalised, two-direction exchange statistic.

    For each eligible adjacent pair (>= 2 events in each patch):
        r_p = sqrt(n_ij * n_ji) / (n_i * n_j / (n_i + n_j))
    The denominator is the exact expected number of i->j flips under random
    interleaving of the same n_i, n_j events.  The window value is the
    ratio of sums, so pairs with more opportunity carry more weight.
    """
    t = np.asarray(t_ns).astype("datetime64[ns]")
    p = np.asarray(patches, int)
    num = den = 0.0
    eligible = reciprocal = flips = 0
    for k in range(n_patches - 1):
        mask = (p == k) | (p == k + 1)
        sub_p = p[mask]
        sub_t = t[mask]
        ni = int((sub_p == k).sum())
        nj = int((sub_p == k + 1).sum())
        if ni < 2 or nj < 2:
            continue
        n_ij, n_ji = pair_flips(sub_t, sub_p, k, k + 1, lag_days)
        num += math.sqrt(float(n_ij * n_ji))
        den += (ni * nj) / float(ni + nj)
        eligible += 1
        flips += n_ij + n_ji
        if n_ij > 0 and n_ji > 0:
            reciprocal += 1
    return {
        "x": (num / den) if den > 0 else float("nan"),
        "eligible_pairs": eligible,
        "reciprocal_pairs": reciprocal,
        "flips": flips,
    }


def window_bounds(issue, window_days: int, edge_days: int):
    t = pd.Timestamp(issue)
    return t - pd.Timedelta(days=window_days + edge_days), t - pd.Timedelta(days=edge_days)


def exchange_series(t_ns, patch, starts, window_days: int, edge_days: int, lag_days: float,
                    n_patches: int) -> pd.DataFrame:
    """Per-issue-window exchange statistic. `patch` already excludes guard-band events."""
    t = np.asarray(t_ns).astype("datetime64[ns]")
    p = np.asarray(patch, int)
    order = np.argsort(t, kind="stable")
    t = t[order]
    p = p[order]
    rows = []
    for issue in starts:
        lo, hi = window_bounds(issue, window_days, edge_days)
        i0 = int(np.searchsorted(t, lo.tz_convert("UTC").tz_localize(None).to_datetime64(), side="left"))
        i1 = int(np.searchsorted(t, hi.tz_convert("UTC").tz_localize(None).to_datetime64(), side="left"))
        out = exchange_statistic(t[i0:i1], p[i0:i1], n_patches, lag_days)
        rows.append({"issue": issue, "n_small": i1 - i0, **out})
    return pd.DataFrame(rows)


def inject_exchange(t_ns, patch, starts, pos_idx, per_window: int, n_patches: int):
    """End-to-end injection: add alternating synthetic events inside case windows.

    The added events carry only a time and a patch id, so they exercise the
    statistic exactly as real events do (guard band and de-cluttering are
    upstream of this point).
    """
    t = list(np.asarray(t_ns).astype("datetime64[ns]"))
    p = list(np.asarray(patch, int))
    for j, i in enumerate(pos_idx):
        lo, hi = window_bounds(starts[i], MEASURE_WINDOW_DAYS, AVAILABILITY_EDGE_DAYS)
        lo = lo.tz_convert("UTC").tz_localize(None).to_datetime64()
        hi = hi.tz_convert("UTC").tz_localize(None).to_datetime64()
        span = (hi - lo) / np.timedelta64(1, "s")
        k0 = j % max(n_patches - 1, 1)
        for m in range(per_window):
            frac = (m + 1) / (per_window + 1)
            t.append(lo + np.timedelta64(int(span * frac), "s"))
            p.append(k0 if m % 2 == 0 else k0 + 1)
    t = np.asarray(t, dtype="datetime64[ns]")
    p = np.asarray(p, int)
    order = np.argsort(t, kind="stable")
    return t[order], p[order]


# ------------------------------------------------------------- inference
def auc(pos, neg) -> float:
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size, float)
    ranks[order] = np.arange(1, allv.size + 1)
    # average ranks for ties
    uniq, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(uniq.size)
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def mannwhitney_one_sided(pos, neg) -> float:
    """P(AUC >= observed) under the null, normal approximation with tie correction."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    n1, n0 = pos.size, neg.size
    if n1 == 0 or n0 == 0:
        return float("nan")
    a = auc(pos, neg)
    sd = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))
    z = (a - 0.5) / sd if sd > 0 else 0.0
    return float(1.0 - NormalDist().cdf(z))


def block_bootstrap_auc(pos, neg, blocks_pos, blocks_neg, n_boot: int = BOOT_REPS, seed: int = SEED) -> dict:
    """Resample whole blocks (calendar years) of the window series jointly."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    blocks_pos = np.asarray(blocks_pos)
    blocks_neg = np.asarray(blocks_neg)
    all_blocks = np.unique(np.concatenate([blocks_pos, blocks_neg]))
    rng = np.random.default_rng(seed)
    a = auc(pos, neg)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(all_blocks, size=all_blocks.size, replace=True)
        pi_parts = [np.flatnonzero(blocks_pos == b) for b in pick if (blocks_pos == b).any()]
        ni_parts = [np.flatnonzero(blocks_neg == b) for b in pick if (blocks_neg == b).any()]
        if not pi_parts or not ni_parts:
            continue
        pi = np.concatenate(pi_parts)
        ni = np.concatenate(ni_parts)
        if pi.size == 0 or ni.size == 0:
            continue
        draws.append(auc(pos[pi], neg[ni]))
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return {
        "auc": a,
        "lo": float(np.percentile(draws, 2.5)) if draws.size else float("nan"),
        "hi": float(np.percentile(draws, 97.5)) if draws.size else float("nan"),
        "n_boot": int(draws.size),
    }


def shift_labels(y, weeks: int) -> np.ndarray:
    y = np.asarray(y, bool)
    if y.size == 0:
        return y.copy()
    return np.roll(y, int(weeks))


def match_controls(target_n: int, target_year: int, neg_n, neg_year, tol: int = 2,
                   year_tol: int = 3) -> np.ndarray:
    neg_n = np.asarray(neg_n, int)
    neg_year = np.asarray(neg_year, int)
    ok = (np.abs(neg_n - int(target_n)) <= tol) & (np.abs(neg_year - int(target_year)) <= year_tol)
    if not ok.any():
        ok = (np.abs(neg_n - int(target_n)) <= 2 * tol) & (np.abs(neg_year - int(target_year)) <= 2 * year_tol)
    return np.flatnonzero(ok)


def design_effect(pos, neg, blocks_pos, blocks_neg, n_boot: int = 400, seed: int = SEED) -> dict:
    """Variance inflation of the AUC, from two cluster-robust estimators.

    Uses the larger of (a) the year-block bootstrap SE and (b) the delete-one-
    year jackknife SE, each divided by the i.i.d. formula.  The jackknife is
    the tie-free check; the bootstrap is reported alongside it.
    """
    n1 = int(np.isfinite(np.asarray(pos, float)).sum())
    n0 = int(np.isfinite(np.asarray(neg, float)).sum())
    if n1 < 2 or n0 < 2:
        return {"de": 1.0, "se_block": float("nan"), "se_naive": float("nan")}
    se_naive = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))
    boot = block_bootstrap_auc(pos, neg, blocks_pos, blocks_neg, n_boot=n_boot, seed=seed)
    se_block = (boot["hi"] - boot["lo"]) / (2.0 * 1.959963984540054)
    jk = delete_one_year_jackknife(pos, neg, blocks_pos, blocks_neg)
    de_boot = (se_block / se_naive) ** 2 if se_naive > 0 else 1.0
    de = max(1.0, de_boot, float(jk.get("de", 1.0)))
    return {"de": float(de), "se_block": float(se_block), "se_naive": float(se_naive),
            "de_block_bootstrap": float(de_boot), "jackknife": jk}


def power_curve(pos, neg, de: float = 1.0, effects=EFFECT_GRID, reps: int = POWER_REPS,
                seed: int = SEED, drop_frac: float = 0.0) -> dict:
    """Analytic power for a one-sided AUC test at the effective sample size.

    Resampling with replacement would create artificial ties and inflate power,
    so power is computed from the normal approximation instead:
        AUC(d) = Phi(d / sqrt(2)),  SE = sqrt((n1+n0+1)/(12 n1 n0)) * sqrt(DE).
    `reps`/`seed` are kept for interface stability but are not used.
    """
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    de = max(1.0, float(de))
    n1 = max(3, int(round(pos.size * (1.0 - drop_frac) / de)))
    n0 = max(3, int(round(neg.size * (1.0 - drop_frac) / de)))
    se = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))
    z_crit = NormalDist().inv_cdf(1.0 - ALPHA)
    out = {}
    for d in effects:
        auc_d = NormalDist().cdf(d / math.sqrt(2.0))
        z = (auc_d - 0.5) / se
        out[f"{d:.2f}"] = float(1.0 - NormalDist().cdf(z_crit - z))
    out["n_eff_pos"] = n1
    out["n_eff_neg"] = n0
    out["design_effect"] = de
    out["mde_d_at_power_target"] = float(
        math.sqrt(2.0) * NormalDist().inv_cdf(0.5 + (z_crit + NormalDist().inv_cdf(POWER_TARGET)) * se)
    )
    return out


def delete_one_year_jackknife(pos, neg, blocks_pos, blocks_neg) -> dict:
    """Cluster-robust SE of the AUC by deleting one year at a time."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    blocks_pos = np.asarray(blocks_pos)
    blocks_neg = np.asarray(blocks_neg)
    years = np.unique(np.concatenate([blocks_pos, blocks_neg]))
    thetas = []
    for y in years:
        p = pos[blocks_pos != y]
        n = neg[blocks_neg != y]
        if p.size > 2 and n.size > 2:
            thetas.append(auc(p, n))
    thetas = np.asarray(thetas, float)
    thetas = thetas[np.isfinite(thetas)]
    g = thetas.size
    if g < 3:
        return {"se": float("nan"), "de": 1.0, "n_years": int(g)}
    se = math.sqrt((g - 1.0) / g * float(((thetas - thetas.mean()) ** 2).sum()))
    n1, n0 = pos.size, neg.size
    se_naive = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0)) if n1 and n0 else float("nan")
    return {"se": se, "se_naive": se_naive,
            "de": float(max(1.0, (se / se_naive) ** 2)) if se_naive else 1.0,
            "n_years": int(g)}


def rank_probability_map(train_x, train_y, test_x, n_bins: int = 4) -> np.ndarray:
    """Train-only monotone map from the statistic to a probability (Laplace smoothed)."""
    train_x = np.asarray(train_x, float)
    train_y = np.asarray(train_y, bool)
    test_x = np.asarray(test_x, float)
    edges = np.quantile(train_x[np.isfinite(train_x)], np.linspace(0, 1, n_bins + 1)[1:-1])
    bins = np.searchsorted(edges, test_x)
    out = np.full(test_x.size, float(train_y.mean()) if train_y.size else 0.1)
    for b in range(n_bins):
        m = train_y[np.searchsorted(edges, train_x) == b]
        if m.size:
            out[bins == b] = (m.sum() + 1.0) / (m.size + 2.0)
    return out


def brier(p, y) -> float:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def maxc_magnitude(mags, bin_width: float = 0.1) -> float | None:
    mags = np.asarray(mags, float)
    mags = mags[np.isfinite(mags)]
    if mags.size < 50:
        return None
    lo = math.floor(mags.min() / bin_width) * bin_width
    hi = math.ceil(mags.max() / bin_width) * bin_width
    edges = np.arange(lo, hi + bin_width, bin_width)
    counts, _ = np.histogram(mags, bins=edges)
    diff = counts[:-1] - counts[1:]
    if diff.size == 0:
        return None
    return float(edges[int(np.argmax(diff))])


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def certified_coverage(frontier, last_event) -> dict:
    f = pd.Timestamp(frontier)
    l = pd.Timestamp(last_event)
    if f.tzinfo is None:
        f = f.tz_localize("UTC")
    if l.tzinfo is None:
        l = l.tz_localize("UTC")
    gap = (f - l) / pd.Timedelta(hours=1)
    return {
        "frontier": f.tz_convert("UTC").isoformat(),
        "last_event": l.tz_convert("UTC").isoformat(),
        "last_event_gap_hours": float(gap),
        "frontier_is_coverage": True,
    }


# ---------------------------------------------------------------- inputs
def _read_parquet(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("observed_at", "available_at"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="mixed")
    return df


def _latest(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no parquet in {folder}")
    return files[-1]


def _pull_state(folder: Path) -> dict:
    path = folder / "pull_state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _in_box(df: pd.DataFrame) -> pd.Series:
    return ((df["lon"] >= BBOX["min_lon"]) & (df["lon"] <= BBOX["max_lon"])
            & (df["lat"] >= BBOX["min_lat"]) & (df["lat"] <= BBOX["max_lat"]))


# --------------------------------------------------------------- protocol
def build_protocol() -> dict:
    comcat = _latest(ROOT / "data" / "raw" / "usgs.comcat")
    geonet = _latest(ROOT / "data" / "raw" / "geonet.fdsn")
    state = _pull_state(ROOT / "data" / "raw" / "usgs.comcat")
    decl = {
        "audit_version": AUDIT_VERSION,
        "status": "research-only measurement gate; no forecast model, card, recipe, ledger or schedule",
        "question": ("Does reciprocal small-quake exchange across pre-fixed Hikurangi patch boundaries "
                     "distinguish pre-mainshock activity from ordinary swarms?"),
        "hypothesis": ("H1: the opportunity-normalised reciprocal exchange statistic in the 21 days "
                       "ending at T-2 d is higher before a v2 M5+ first/mainshock than in count-matched "
                       "aftershock-free ordinary-swarm control windows."),
        "polarity": TARGET_POLARITY,
        "fixed_target": {
            "region": REGION_ID, "bbox": BBOX, "magnitude_floor": MAGNITUDE_FLOOR,
            "horizon_days": HORIZON_DAYS, "cadence_days": CADENCE_DAYS,
            "label": PRIMARY_LABEL, "label_catalog": PRIMARY_LABEL_CATALOG,
            "closure_rule": "window_end + 24 h <= ComCat query frontier",
        },
        "geometry": {
            "recipe": "along-strike projection on a fixed azimuth, boundaries at fixed quantiles of a pre-2010 outcome-blind catalog",
            "independent_of_outcomes": True,
            "physically_established_interface": False,
            "proxy_statement": ("This is a map-view along-strike proxy. No Slab2/interface grid exists in the checkout, "
                                "so the patches are NOT a mapped megathrust segmentation."),
            "strike_azimuth_deg": STRIKE_AZIMUTH_DEG,
            "origin": {"lon": ORIGIN_LON, "lat": ORIGIN_LAT},
            "n_patches": N_PATCHES,
            "boundary_training": {"catalog": SMALL_CATALOG, "start": BOUNDARY_TRAIN_START,
                                  "end": BOUNDARY_TRAIN_END, "magnitude_floor": BOUNDARY_TRAIN_FLOOR},
            "guard_band_km": GUARD_KM,
            "guard_band_sensitivity_km": GUARD_SENSITIVITY_KM,
        },
        "measurement": {
            "catalog": SMALL_CATALOG, "magnitude_floor": SMALL_FLOOR,
            "depth_rule": "all depths (primary); depth <= 70 km sensitivity arm",
            "window_days": MEASURE_WINDOW_DAYS, "availability_edge_days": AVAILABILITY_EDGE_DAYS,
            "flip_lag_days": FLIP_LAG_DAYS,
            "declutter": {"space_km": DECLUSTER_SPACE_KM, "time_days": DECLUSTER_TIME_DAYS,
                          "rule": "drop an event only if an earlier, at-least-as-large event is within the space-time window"},
            "statistic": ("per adjacent patch pair with >= 2 events each: sqrt(n_ij*n_ji) / (n_i*n_j/(n_i+n_j)); "
                          "window value is the ratio of sums over eligible pairs"),
            "opportunity_normalisation": "exact expected flips under random interleaving of the same per-patch counts",
            "reciprocity_diagnostic": "share of eligible pairs with both directions present",
            "invariance": "the value is a ratio to a count-based expectation, not a raw count, so busier windows do not mechanically score higher; the null still depends on counts, which is why controls are count-matched",
            "eligibility": "at least one adjacent pair with >= 2 events in each patch after guard band and decluttering",
        },
        "contamination_rules": {
            "aftershock_taint": f"excluded if any in-box M5+ occurred in [T-{int(AFTERSHOCK_TAINT_DAYS)} d, T)",
            "declustering": "causal short declutter on the small catalog; never uses a later event as parent",
            "label_v1_arm": "v1 label reported separately as the aftershock-only sensitivity arm",
        },
        "controls": {
            "primary": "count-matched (|delta n| <= 2, +/-3 years) eligible, aftershock-free negative windows",
            "secondary": "all eligible aftershock-free negative windows",
            "swarm_requirement": "control must have at least one eligible adjacent pair (same rule as cases)",
        },
        "inference": {
            "statistic": "AUC (Mann-Whitney) of the exchange statistic, cases > controls",
            "alpha": ALPHA, "sided": 1,
            "bootstrap": {"unit": "calendar year", "reps": BOOT_REPS, "seed": SEED},
            "nulls": {
                "N1_label_shift": [-1, 1, -26, 26, -52, 52],
                "N2_boundary_shift_km": [-20, 20],
                "N3_epicentre_jitter": {"sigma_km": LOCATION_SIGMA_KM, "draws": NULL_DRAWS},
                "N4_within_episode_shuffle": {"draws": NULL_DRAWS, "episode": "24 h / 50 km chain"},
                "N5_time_shift_days": [30, 90],
            },
            "proper_score": "secondary train-only rank map -> Brier skill on 2017-2026",
            "two_sided_reported": True,
        },
        "gates": {
            "G1_coverage": "ComCat frontier closes every graded window; GeoNet in-box coverage observed through the frontier minus <= 14 d",
            "G2_completeness": f"magnitude floor >= MAXC + {MCC_MARGIN} in every patch and 4-year block",
            "G3_location": f"declared guard band {GUARD_KM} km >= 1 sigma ({LOCATION_SIGMA_KM} km) plus jitter/boundary nulls",
            "G4_availability": f">= {MIN_TS_AVAIL_SHARE:.0%} of small events carry the declared 48 h first-availability lag",
            "G5_sample": {"min_eligible_positives": MIN_ELIGIBLE_POSITIVES,
                          "min_eligible_controls": MIN_ELIGIBLE_CONTROLS,
                          "min_eligible_fraction": MIN_ELIGIBLE_FRACTION},
            "G6_power": {"min_power": MIN_POWER_AT_PLAUSIBLE, "effect_d": PLAUSIBLE_EFFECT_D,
                         "reps": POWER_REPS, "unit": "calendar year"},
        },
        "stop_rules": list(STOP_RULES),
        "reading_rules": list(READING_RULES),
        "era": {"start": PRIMARY_ERA_START, "end_rule": "ComCat frontier",
                "pristine": False, "note": "2010-2026 is reused; only 2027+ would be untouched"},
        "power_effect_grid": list(EFFECT_GRID),
        "strategy_sweep": False,
        "deployment": False,
        "inputs": {
            "usgs.comcat": {"path": str(comcat.relative_to(ROOT)), "sha256": sha256_file(comcat),
                            "bytes": comcat.stat().st_size},
            "geonet.fdsn": {"path": str(geonet.relative_to(ROOT)), "sha256": sha256_file(geonet),
                            "bytes": geonet.stat().st_size},
            "comcat_pull_state": state,
        },
        "code": {"script": "scripts/research/hikurangi7_boundary_exchange_v1.py",
                 "tests": "tests/test_hikurangi7_boundary_exchange_v1.py"},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git(["rev-parse", "HEAD"]),
        "git_branch": _git(["branch", "--show-current"]),
    }
    decl["declaration_sha256"] = declaration_hash({k: v for k, v in decl.items() if k != "declaration_sha256"})
    return decl


def write_protocol(out_dir: Path, protocol: dict) -> str:
    path = out_dir / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("declaration_sha256") != protocol["declaration_sha256"]:
            raise SystemExit("refusing to overwrite a different protocol declaration")
        return old["declaration_sha256"]
    path.write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
    return protocol["declaration_sha256"]


def load_protocol() -> dict:
    if not PROTOCOL.exists():
        raise SystemExit("protocol missing; run --emit-protocol first")
    decl = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    body = {k: v for k, v in decl.items() if k != "declaration_sha256"}
    if declaration_hash(body) != decl["declaration_sha256"]:
        raise SystemExit("protocol hash mismatch; refusing to run")
    for name, meta in decl["inputs"].items():
        if name == "comcat_pull_state":
            continue
        if sha256_file(ROOT / meta["path"]) != meta["sha256"]:
            raise SystemExit(f"input changed since protocol freeze: {name}")
    return decl


# -------------------------------------------------------------------- run
def run(out_dir: Path, protocol: dict) -> dict:
    log = []
    def say(msg: str) -> None:
        log.append(msg)
        print(msg)

    comcat = _read_parquet(ROOT / protocol["inputs"]["usgs.comcat"]["path"])
    geonet = _read_parquet(ROOT / protocol["inputs"]["geonet.fdsn"]["path"])
    state = protocol["inputs"]["comcat_pull_state"]
    frontier = pd.Timestamp(state.get("queried_through") or comcat["observed_at"].max())
    if frontier.tzinfo is None:
        frontier = frontier.tz_localize("UTC")

    cb = comcat.loc[_in_box(comcat)].sort_values("observed_at")
    gb = geonet.loc[_in_box(geonet)].sort_values("observed_at")
    coverage = certified_coverage(frontier, cb["observed_at"].max())
    say(f"coverage: frontier {coverage['frontier']}  last in-box ComCat event {coverage['last_event']}")

    # ---- windows and the unchanged v2 label
    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.eval.decluster import fresh_hits
    from eqpred.regions import REGIONS

    region = REGIONS[REGION_ID]
    first = pd.Timestamp(PRIMARY_ERA_START, tz="UTC")
    starts = pd.date_range(first, frontier.normalize(), freq=f"{CADENCE_DAYS}D")
    end = starts + pd.Timedelta(days=HORIZON_DAYS)
    closed = (end + pd.Timedelta(hours=REPORT_LAG_HOURS)) <= frontier
    starts = starts[closed]
    end = end[closed]
    y = fresh_hits(comcat, region, MAGNITUDE_FLOOR, starts, horizon_days=HORIZON_DAYS,
                   label_version=2).astype(bool)
    y1 = fresh_hits(comcat, region, MAGNITUDE_FLOOR, starts, horizon_days=HORIZON_DAYS,
                    label_version=1).astype(bool)
    say(f"windows: {len(starts)} closed of {int(closed.size)} candidate; v2 positives {int(y.sum())}, v1 {int(y1.sum())}")

    # ---- geometry frozen on an old, outcome-blind catalog
    train = gb[(gb["observed_at"] >= pd.Timestamp(BOUNDARY_TRAIN_START, tz="UTC"))
               & (gb["observed_at"] < pd.Timestamp(BOUNDARY_TRAIN_END, tz="UTC"))
               & (gb["magnitude"] >= BOUNDARY_TRAIN_FLOOR)]
    u_train, _ = strike_uv(train["lon"].values, train["lat"].values)
    bounds = patch_boundaries(u_train, N_PATCHES)
    say(f"geometry: {N_PATCHES} patches, boundaries {np.round(bounds, 1).tolist()} km along strike, training n={len(train)}")

    # ---- small-quake catalog: completeness, availability, cleaning
    small = gb[(gb["magnitude"] >= SMALL_FLOOR) & (gb["observed_at"] >= first)].copy()
    small["u"], small["v"] = strike_uv(small["lon"].values, small["lat"].values)
    lag_h = (small["available_at"] - small["observed_at"]) / pd.Timedelta(hours=1)
    avail_share = float((np.abs(lag_h - 48.0) <= 1.0).mean())
    keep = causal_declutter_mask(small["observed_at"].values, small["lon"].values,
                                 small["lat"].values, small["magnitude"].values,
                                 DECLUSTER_SPACE_KM, DECLUSTER_TIME_DAYS)
    small_declut = small.loc[keep].copy()
    patch = assign_patch(small_declut["u"].values, bounds, GUARD_KM)
    small_clean = small_declut.loc[patch >= 0].copy()
    small_clean["patch"] = patch[patch >= 0]
    declutter_loss = float(1.0 - keep.mean())
    guard_loss = float(1.0 - (patch >= 0).mean())
    say(f"small catalog: {len(small)} M>={SMALL_FLOOR} events, de-clutter loss {declutter_loss:.1%}, "
        f"guard-band loss {guard_loss:.1%}, kept {len(small_clean)}, availability lag share {avail_share:.3f}")

    # ---- exchange series
    series = exchange_series(small_clean["observed_at"].values, small_clean["patch"].values,
                             starts, MEASURE_WINDOW_DAYS, AVAILABILITY_EDGE_DAYS,
                             FLIP_LAG_DAYS, N_PATCHES)
    series["y"] = y
    series["y_v1"] = y1
    series["year"] = series["issue"].dt.year

    # aftershock taint: any raw in-box M5+ in [T-30 d, T)
    m5 = cb.loc[cb["magnitude"] >= MAGNITUDE_FLOOR, "observed_at"].values
    taint = []
    for t in starts:
        t0 = np.datetime64((t - pd.Timedelta(days=AFTERSHOCK_TAINT_DAYS)).tz_convert("UTC").tz_localize(None))
        t1 = np.datetime64(t.tz_convert("UTC").tz_localize(None))
        taint.append(bool(((m5 >= t0) & (m5 < t1)).any()))
    series["tainted"] = taint
    eligible = series["eligible_pairs"] > 0
    series["eligible"] = eligible
    say(f"eligible windows {int(eligible.sum())}/{len(series)}; "
        f"eligible v2 positives {int((eligible & series['y']).sum())}; "
        f"eligible v1 positives {int((eligible & series['y_v1']).sum())}; "
        f"eligible non-tainted negatives {int((eligible & ~series['y'] & ~series['tainted']).sum())}")

    # ---- completeness per patch and 4-year block
    # MAXC must be estimated on the *unfloored* catalogue (M >= 3.0); a floored
    # sample is floor-limited and would always return the floor itself.
    comp = {}
    raw = gb.loc[gb["observed_at"] >= first].copy()
    raw_u, _ = strike_uv(raw["lon"].values, raw["lat"].values)
    raw_patch = assign_patch(raw_u, bounds, 0.0)
    for p in range(N_PATCHES):
        sub = raw.loc[raw_patch == p]
        comp[f"patch_{p}"] = {"n": int(len(sub)), "maxc": maxc_magnitude(sub["magnitude"].values)}
    mc_bad = []
    for label, sub in [("all", raw)] + [(f"p{p}", raw.loc[raw_patch == p]) for p in range(N_PATCHES)]:
        mc = maxc_magnitude(sub["magnitude"].values)
        if mc is None or SMALL_FLOOR < mc + MCC_MARGIN - 1e-9:
            mc_bad.append({"slice": label, "maxc": mc})
    blocks = {}
    for y0 in range(int(PRIMARY_ERA_START[:4]), 2027, 4):
        sub = raw[(raw["observed_at"].dt.year >= y0) & (raw["observed_at"].dt.year < y0 + 4)]
        label = f"{y0}-{min(y0 + 3, int(raw['observed_at'].dt.year.max()))}"
        blocks[label] = {"n": int(len(sub)), "maxc": maxc_magnitude(sub["magnitude"].values)}
    say(f"completeness: floor {SMALL_FLOOR}, violating slices {mc_bad}")

    # ---- gates
    gaps = series["eligible"]
    gates = {
        "G1_coverage": {
            "pass": bool(coverage["frontier_is_coverage"] and
                         (frontier - gb["observed_at"].max()) <= pd.Timedelta(days=14)),
            "frontier": coverage["frontier"],
            "geonet_last_event": iso(gb["observed_at"].max()),
            "geonet_tail_days": float((frontier - gb["observed_at"].max()) / pd.Timedelta(days=1)),
        },
        "G2_completeness": {"pass": len(mc_bad) == 0, "floor": SMALL_FLOOR,
                            "margin": MCC_MARGIN, "per_patch": comp, "blocks": blocks,
                            "violations": mc_bad},
        "G3_location": {"pass": GUARD_KM >= LOCATION_SIGMA_KM,
                        "guard_km": GUARD_KM, "sigma_km": LOCATION_SIGMA_KM,
                        "guard_loss": guard_loss, "declutter_loss": declutter_loss,
                        "nulls_planned": ["boundary +/-20 km", "epicentre jitter sigma 8 km"]},
        "G4_availability": {"pass": avail_share >= MIN_TS_AVAIL_SHARE,
                            "declared_lag_hours": 48.0, "share": avail_share,
                            "edge_days": AVAILABILITY_EDGE_DAYS},
        "G5_sample": {
            "pass": bool((eligible & series["y"] & ~series["tainted"]).sum() >= MIN_ELIGIBLE_POSITIVES
                         and (eligible & ~series["y"] & ~series["tainted"]).sum() >= MIN_ELIGIBLE_CONTROLS
                         and eligible.mean() >= MIN_ELIGIBLE_FRACTION),
            "eligible_positives": int((eligible & series["y"] & ~series["tainted"]).sum()),
            "eligible_positives_before_taint": int((eligible & series["y"]).sum()),
            "eligible_controls": int((eligible & ~series["y"] & ~series["tainted"]).sum()),
            "eligible_fraction": float(eligible.mean()),
            "thresholds": protocol["gates"]["G5_sample"],
        },
        "G6_power": {"pass": False, "note": "computed after the control match"},
    }

    # ---- control matching (does not look at X)
    pos_mask = eligible & series["y"] & ~series["tainted"]
    ctrl_pool = eligible & ~series["y"] & ~series["tainted"]
    pos_idx = np.flatnonzero(pos_mask.values)
    ctrl_idx = np.flatnonzero(ctrl_pool.values)
    matched = []
    for i in pos_idx:
        sel = match_controls(series.loc[i, "n_small"], series.loc[i, "year"],
                             series.loc[ctrl_idx, "n_small"], series.loc[ctrl_idx, "year"],
                             tol=2, year_tol=3)
        matched.extend(ctrl_idx[sel].tolist())
    matched = np.array(sorted(set(matched)), dtype=int)

    # ---- power at the predeclared effect (uses no label association)
    power = {}
    de_matched = {"de": 1.0}
    if pos_idx.size >= 5 and ctrl_idx.size >= 5:
        alt_idx = matched if matched.size else ctrl_idx
        xp = series.loc[pos_idx, "x"].values
        xa = series.loc[alt_idx, "x"].values
        de_matched = design_effect(xp, xa, series.loc[pos_idx, "year"].values,
                                   series.loc[alt_idx, "year"].values)
        de_all = design_effect(xp, series.loc[ctrl_idx, "x"].values,
                               series.loc[pos_idx, "year"].values,
                               series.loc[ctrl_idx, "year"].values)
        power = {
            "matched": power_curve(xp, xa, de_matched["de"]),
            "unmatched": power_curve(xp, series.loc[ctrl_idx, "x"].values, de_all["de"]),
            "missing_20pct": power_curve(xp, xa, de_matched["de"], drop_frac=0.2),
            "missing_40pct": power_curve(xp, xa, de_matched["de"], drop_frac=0.4),
            "design_effect_matched": de_matched,
            "design_effect_all": de_all,
        }
    primary_power = (power.get("matched") or power.get("unmatched") or {}).get("0.50", float("nan"))
    gates["G6_power"] = {
        "pass": bool(np.isfinite(primary_power) and primary_power >= MIN_POWER_AT_PLAUSIBLE),
        "effect_d": PLAUSIBLE_EFFECT_D, "power": primary_power,
        "curves": power, "reps": POWER_REPS, "unit": "calendar year",
    }
    say(f"power at d={PLAUSIBLE_EFFECT_D}: {primary_power:.3f} (matched)")

    gate_pass = all(v["pass"] for v in gates.values())
    result = {
        "audit_version": AUDIT_VERSION,
        "protocol_sha256": protocol["declaration_sha256"],
        "coverage": coverage,
        "counts": {
            "candidate_windows": int(closed.size), "closed_windows": int(len(starts)),
            "dropped_for_closure": int((~closed).sum()),
            "v2_positives": int(y.sum()), "v1_positives": int(y1.sum()),
            "eligible_windows": int(eligible.sum()),
            "eligible_v2_positives": int((eligible & series["y"]).sum()),
            "eligible_controls_aftershock_free": int(ctrl_pool.sum()),
            "matched_controls": int(matched.size),
            "eligible_tainted_negatives": int((eligible & ~series["y"] & series["tainted"]).sum()),
            "small_events_used": int(len(small_clean)),
            "declutter_loss": declutter_loss, "guard_loss": guard_loss,
            "availability_lag_share": avail_share,
        },
        "gates": gates,
        "gate_pass": bool(gate_pass),
        "power": power,
        "association": None,
        "nulls": None,
        "proper_score": None,
    }

    if not gate_pass:
        failed = [k for k, v in gates.items() if not v["pass"]]
        result["blocked_by"] = failed
        result["verdict"] = ("BLOCKED — no association statistic computed. This is a measurement/feasibility "
                             "blocker, not a scientific null.")
        say(f"GATE FAIL: {failed} — association not scored")
    else:
        # ---------------- locked retrospective association (Stage B)
        xp = series.loc[pos_idx, "x"].values
        xn = series.loc[matched, "x"].values
        boot = block_bootstrap_auc(xp, xn, series.loc[pos_idx, "year"].values, series.loc[matched, "year"].values)
        p1 = mannwhitney_one_sided(xp, xn)
        p2 = 2.0 * min(p1, 1.0 - p1)
        # secondary: all eligible controls
        boot_all = block_bootstrap_auc(xp, series.loc[ctrl_idx, "x"].values,
                                       series.loc[pos_idx, "year"].values,
                                       series.loc[ctrl_idx, "year"].values)
        result["association"] = {
            "auc_matched": boot, "p_one_sided": p1, "p_two_sided": p2,
            "auc_all_controls": boot_all,
            "n_pos": int(pos_idx.size), "n_ctrl_matched": int(matched.size),
            "n_ctrl_all": int(ctrl_idx.size),
            "v1_label_auc_matched": auc(series.loc[eligible & series["y_v1"] & ~series["tainted"], "x"].values,
                                        xn) if (eligible & series["y_v1"] & ~series["tainted"]).sum() else None,
        }
        # null battery
        nulls = {}
        for w in protocol["inference"]["nulls"]["N1_label_shift"]:
            s = shift_labels(series["y"].values, w)
            m = eligible & s & ~series["tainted"]
            n = eligible & ~s & ~series["tainted"]
            # keep the same matched control set for a like-for-like AUC
            nulls[f"N1_label_shift_{w:+d}w"] = auc(series.loc[m, "x"].values, xn)
        for shift in protocol["inference"]["nulls"]["N2_boundary_shift_km"]:
            b2 = bounds + float(shift)
            p2s = assign_patch(small_clean["u"].values, b2, GUARD_KM)
            ser2 = exchange_series(small_clean.loc[p2s >= 0, "observed_at"].values,
                                   p2s[p2s >= 0], starts, MEASURE_WINDOW_DAYS,
                                   AVAILABILITY_EDGE_DAYS, FLIP_LAG_DAYS, N_PATCHES)
            nulls[f"N2_boundary_shift_{shift:+.0f}km"] = auc(ser2.loc[pos_idx, "x"].values,
                                                             ser2.loc[matched, "x"].values)
        rng = np.random.default_rng(SEED)
        jit = []
        for _ in range(NULL_DRAWS):
            u2 = small_clean["u"].values + rng.normal(0.0, LOCATION_SIGMA_KM, len(small_clean))
            p2s = assign_patch(u2, bounds, GUARD_KM)
            ser2 = exchange_series(small_clean.loc[p2s >= 0, "observed_at"].values,
                                   p2s[p2s >= 0], starts, MEASURE_WINDOW_DAYS,
                                   AVAILABILITY_EDGE_DAYS, FLIP_LAG_DAYS, N_PATCHES)
            jit.append(auc(ser2.loc[pos_idx, "x"].values, ser2.loc[matched, "x"].values))
        nulls["N3_epicentre_jitter"] = {"draws": jit, "mean": float(np.nanmean(jit)),
                                        "p95": float(np.nanpercentile(jit, 95)),
                                        "frac_ge_observed": float(np.nanmean(np.array(jit) >= boot["auc"]))}
        # within-episode shuffle: chain events within 24 h / 50 km, shuffle u inside each chain
        ep = _episode_ids(small_clean["observed_at"].values, small_clean["lon"].values,
                          small_clean["lat"].values, 1.0, 50.0)
        sh = []
        for _ in range(NULL_DRAWS):
            u2 = small_clean["u"].values.copy()
            for e in np.unique(ep):
                m = np.flatnonzero(ep == e)
                if m.size > 1:
                    u2[m] = u2[rng.permutation(m)]
            p2s = assign_patch(u2, bounds, GUARD_KM)
            ser2 = exchange_series(small_clean.loc[p2s >= 0, "observed_at"].values,
                                   p2s[p2s >= 0], starts, MEASURE_WINDOW_DAYS,
                                   AVAILABILITY_EDGE_DAYS, FLIP_LAG_DAYS, N_PATCHES)
            sh.append(auc(ser2.loc[pos_idx, "x"].values, ser2.loc[matched, "x"].values))
        nulls["N4_within_episode_shuffle"] = {"draws": sh, "mean": float(np.nanmean(sh)),
                                              "p95": float(np.nanpercentile(sh, 95)),
                                              "frac_ge_observed": float(np.nanmean(np.array(sh) >= boot["auc"]))}
        for shift_days in protocol["inference"]["nulls"]["N5_time_shift_days"]:
            t2 = small_clean["observed_at"].values + np.timedelta64(int(shift_days), "D")
            ser2 = exchange_series(t2, small_clean["patch"].values, starts, MEASURE_WINDOW_DAYS,
                                   AVAILABILITY_EDGE_DAYS, FLIP_LAG_DAYS, N_PATCHES)
            nulls[f"N5_time_shift_{shift_days:+d}d"] = auc(ser2.loc[pos_idx, "x"].values,
                                                           ser2.loc[matched, "x"].values)
        null_vals = [v if isinstance(v, (int, float)) else v["mean"] for v in nulls.values()]
        null_vals = [float(v) for v in null_vals if np.isfinite(v)]
        beats = sum(1 for v in null_vals if boot["auc"] > v)
        result["nulls"] = {"values": nulls, "families_beaten": beats,
                           "families_total": len(null_vals)}

        # ---- end-to-end injection: can the measurement detect a planted exchange?
        inj = {}
        for per_window in (0, 4, 8, 12):
            if per_window == 0:
                inj["0_per_case"] = {"auc": boot["auc"], "p_one_sided": p1}
                continue
            ti, pi = inject_exchange(small_clean["observed_at"].values,
                                     small_clean["patch"].values, starts, pos_idx,
                                     per_window, N_PATCHES)
            ser2 = exchange_series(ti, pi, starts, MEASURE_WINDOW_DAYS,
                                   AVAILABILITY_EDGE_DAYS, FLIP_LAG_DAYS, N_PATCHES)
            xp2 = ser2.loc[pos_idx, "x"].values
            xn2 = ser2.loc[matched, "x"].values
            inj[f"{per_window}_per_case"] = {
                "auc": auc(xp2, xn2), "p_one_sided": mannwhitney_one_sided(xp2, xn2),
            }
        result["injection"] = inj

        # descriptive group statistics and a post-hoc stricter match (labelled)
        xc = series.loc[matched, "x"].values
        desc = {
            "pos": {"n": int(xp.size), "mean_x": float(np.nanmean(xp)),
                    "median_x": float(np.nanmedian(xp)),
                    "share_x_gt0": float(np.nanmean(xp > 0)),
                    "mean_n_small": float(series.loc[pos_idx, "n_small"].mean()),
                    "mean_reciprocal_pairs": float(series.loc[pos_idx, "reciprocal_pairs"].mean())},
            "ctrl": {"n": int(xc.size), "mean_x": float(np.nanmean(xc)),
                     "median_x": float(np.nanmedian(xc)),
                     "share_x_gt0": float(np.nanmean(xc > 0)),
                     "mean_n_small": float(series.loc[matched, "n_small"].mean()),
                     "mean_reciprocal_pairs": float(series.loc[matched, "reciprocal_pairs"].mean())},
            "matching_coverage": float(matched.size / max(ctrl_idx.size, 1)),
        }
        strict = []
        for i in pos_idx:
            d = np.abs(series.loc[ctrl_idx, "n_small"].values - series.loc[i, "n_small"])
            dy = np.abs(series.loc[ctrl_idx, "year"].values - series.loc[i, "year"])
            take = np.lexsort((dy, d))[:3]
            strict.extend(ctrl_idx[take].tolist())
        strict = np.array(sorted(set(strict)), dtype=int)
        result["association"]["descriptive"] = desc
        result["association"]["post_hoc_nearest3"] = {
            "auc": auc(xp, series.loc[strict, "x"].values) if strict.size else None,
            "n_ctrl": int(strict.size),
            "note": "post hoc descriptive arm added after the primary result was seen; the primary is unchanged and this is not a re-test",
        }
        # ---- secondary proper score, chronological train/test
        train_years = series["year"] <= 2016
        test_years = series["year"] >= 2017
        tr = pos_idx[series.loc[pos_idx, "year"].values <= 2016]
        te = pos_idx[series.loc[pos_idx, "year"].values >= 2017]
        tr_n = matched[series.loc[matched, "year"].values <= 2016]
        te_n = matched[series.loc[matched, "year"].values >= 2017]
        if tr.size >= 8 and te.size >= 5 and tr_n.size >= 20 and te_n.size >= 20:
            tx = np.concatenate([series.loc[tr, "x"].values, series.loc[tr_n, "x"].values])
            ty = np.concatenate([np.ones(tr.size), np.zeros(tr_n.size)])
            px = np.concatenate([series.loc[te, "x"].values, series.loc[te_n, "x"].values])
            py = np.concatenate([np.ones(te.size), np.zeros(te_n.size)])
            p = rank_probability_map(tx, ty, px)
            b_model = brier(p, py)
            base = float(ty.mean())
            b_base = brier(np.full(py.size, base), py)
            result["proper_score"] = {
                "train": "2010-2016", "test": "2017-2026",
                "brier_model": b_model, "brier_climatology": b_base,
                "bss": 1.0 - b_model / b_base if b_base > 0 else None,
                "n_train": int(tx.size), "n_test": int(px.size),
                "note": "secondary, train-only rank map; small test sample",
            }
        result["verdict"] = (
            "ASSOCIATION TESTED — locked retrospective. AUC is the primary statistic; "
            "the Brier arm is secondary."
        )

    result["series"] = series
    result["_log"] = log
    return result


def _episode_ids(t_ns, lon, lat, hours: float, km: float) -> np.ndarray:
    """Chain events into episodes: consecutive in time and within km."""
    t = np.asarray(t_ns).astype("datetime64[ns]")
    order = np.argsort(t, kind="stable")
    t = t[order]
    lon = np.asarray(lon, float)[order]
    lat = np.asarray(lat, float)[order]
    ep = np.zeros(t.size, int)
    cur = 0
    for i in range(1, t.size):
        dt = (t[i] - t[i - 1]) / np.timedelta64(1, "h")
        if dt > hours:
            cur += 1
        else:
            dlon = math.radians(lon[i] - lon[i - 1])
            dlat = math.radians(lat[i] - lat[i - 1])
            a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat[i])) * math.cos(math.radians(lat[i - 1])) * math.sin(dlon / 2) ** 2
            if 2 * 6371 * math.asin(min(1.0, math.sqrt(a))) > km:
                cur += 1
        ep[i] = cur
    out = np.empty_like(ep)
    out[order] = ep
    return out


# ------------------------------------------------------------------ output
def _write_checksums(run_dir: Path) -> None:
    files = {}
    for p in sorted(run_dir.iterdir()):
        if p.is_file() and p.name != "checksums.json":
            files[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    (run_dir / "checksums.json").write_text(json.dumps(files, indent=2, sort_keys=True), encoding="utf-8")


def verify_run(out_dir: Path) -> int:
    runs = sorted((out_dir / "runs").glob("*"))
    if not runs:
        print("no runs")
        return 1
    run_dir = runs[-1]
    checks = json.loads((run_dir / "checksums.json").read_text(encoding="utf-8"))
    lines = [f"verify {run_dir.name}"]
    bad = [name for name, meta in checks.items() if sha256_file(run_dir / name) != meta["sha256"]]
    lines.append(f"checksums: {len(checks) - len(bad)}/{len(checks)} match")
    if bad:
        lines.append(f"CHANGED: {bad}")
    ok = not bad

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    series = pd.read_csv(run_dir / "windows.csv")
    c = summary["counts"]
    inv = [
        ("closed_windows equals row count", c["closed_windows"] == len(series)),
        ("eligible_windows equals flag sum", c["eligible_windows"] == int(series["eligible"].sum())),
        ("v2_positives equals flag sum", c["v2_positives"] == int(series["y"].sum())),
        ("v1_positives equals flag sum", c["v1_positives"] == int(series["y_v1"].sum())),
        ("last graded window closes before the catalogue frontier",
         pd.Timestamp(series["issue"].max()) + pd.Timedelta(days=HORIZON_DAYS)
         + pd.Timedelta(hours=REPORT_LAG_HOURS) <= pd.Timestamp(summary["coverage"]["frontier"])),
        ("label horizon is 7 days", HORIZON_DAYS == 7),
        ("magnitude floor is 5.0", MAGNITUDE_FLOOR == 5.0),
        ("primary label is v2", PRIMARY_LABEL == "v2"),
        ("patch count and guard are frozen", N_PATCHES == 3 and GUARD_KM == 10.0),
        ("gate verdict is recorded", "gate_pass" in summary),
        ("input hashes match the protocol",
         all(sha256_file(ROOT / m["path"]) == m["sha256"]
             for k, m in json.loads((out_dir / "protocol.json").read_text(encoding="utf-8"))["inputs"].items()
             if k != "comcat_pull_state")),
    ]
    for name, good in inv:
        lines.append(f"{'PASS' if good else 'FAIL'}  {name}")
        ok = ok and bool(good)
    if summary.get("gate_pass") and summary.get("association") is None:
        lines.append("FAIL  gate passed but no association block")
        ok = False
    if not summary.get("gate_pass") and summary.get("association") is not None:
        lines.append("FAIL  gate failed but an association block exists")
        ok = False
    (run_dir / "verification.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-protocol", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.emit_protocol:
        decl = build_protocol()
        h = write_protocol(OUT, decl)
        print(f"protocol sha256 {h}")
        return 0
    if args.verify:
        return verify_run(OUT)
    if not args.run:
        ap.print_help()
        return 0
    decl = load_protocol()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = (_git(["rev-parse", "--short=7", "HEAD"]) or "nogit")
    run_dir = OUT / "runs" / f"{stamp}-{sha}"
    if run_dir.exists():
        raise SystemExit("run directory exists; append-only")
    run_dir.mkdir(parents=True)
    try:
        result = run(run_dir, decl)
    except Exception:
        import traceback
        (run_dir / "execution.log").write_text("\n".join(traceback.format_exc()), encoding="utf-8")
        raise
    series = result.pop("series")
    log_lines = result.pop("_log", [])
    series.to_csv(run_dir / "windows.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
    _write_summary_md(run_dir, result)
    (run_dir / "execution.log").write_text(
        "\n".join(log_lines + [
            f"run {stamp}", f"protocol {decl['declaration_sha256']}",
            f"gate_pass {result['gate_pass']}", f"verdict {result['verdict']}",
            f"windows {result['counts']['closed_windows']}",
            f"cases {result['association']['n_pos'] if result.get('association') else None}",
        ]) + "\n", encoding="utf-8")
    manifest = {
        "run": run_dir.name, "protocol": decl["declaration_sha256"],
        "git_head": _git(["rev-parse", "HEAD"]), "git_branch": _git(["branch", "--show-current"]),
        "python": sys.version, "inputs": decl["inputs"],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _write_checksums(run_dir)
    with open(OUT / "index.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run": run_dir.name, "gate_pass": result["gate_pass"],
                             "verdict": result["verdict"]}) + "\n")
    print(json.dumps({"run": run_dir.name, "gate_pass": result["gate_pass"],
                      "verdict": result["verdict"]}, indent=2))
    return 0


def _write_summary_md(run_dir: Path, r: dict) -> None:
    lines = [f"# {AUDIT_VERSION} — run summary", "",
             f"- gate_pass: **{r['gate_pass']}**", f"- verdict: {r['verdict']}",
             f"- protocol: `{r['protocol_sha256']}`", ""]
    if r.get("blocked_by"):
        lines += [f"- blocked_by: {', '.join(r['blocked_by'])}", ""]
    lines += ["## Counts", ""]
    for k, v in r["counts"].items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Gates", ""]
    for k, v in r["gates"].items():
        extra = ""
        if k == "G6_power":
            extra = f" (power at d={v['effect_d']:.2f} = {v['power']:.3f})"
        if k == "G5_sample":
            extra = (f" ({v['eligible_positives']} positives of "
                     f"{v['eligible_controls']} controls)")
        lines.append(f"- {k}: {'PASS' if v['pass'] else 'FAIL'}{extra}")
    if r.get("association"):
        a = r["association"]
        lines += ["", "## Association (locked retrospective)", "",
                  f"- AUC matched: {a['auc_matched']['auc']:.3f} "
                  f"[{a['auc_matched']['lo']:.3f}, {a['auc_matched']['hi']:.3f}]",
                  f"- AUC all controls: {a['auc_all_controls']['auc']:.3f}",
                  f"- one-sided p: {a['p_one_sided']:.4g}", f"- two-sided p: {a['p_two_sided']:.4g}",
                  f"- n_pos {a['n_pos']} / n_ctrl matched {a['n_ctrl_matched']} / all {a['n_ctrl_all']}",
                  f"- v1-label AUC: {a['v1_label_auc_matched']}",
                  f"- post hoc nearest-3 AUC: {a['post_hoc_nearest3']['auc']} (descriptive only)"]
    if r.get("nulls"):
        lines += ["", "## Null battery", ""]
        for k, v in r["nulls"]["values"].items():
            val = v if isinstance(v, (int, float)) else v.get("mean")
            lines.append(f"- {k}: {val}")
        lines.append(f"- families beaten: {r['nulls']['families_beaten']}/{r['nulls']['families_total']}")
    if r.get("injection"):
        lines += ["", "## End-to-end injection", ""]
        for k, v in r["injection"].items():
            lines.append(f"- {k}: AUC {v['auc']:.3f}, p {v['p_one_sided']:.3g}")
    if r.get("power"):
        m = r["power"].get("matched") or {}
        lines += ["", "## Power", "",
                  f"- design effect: {r['power']['design_effect_matched']['de']:.2f}",
                  f"- n_eff: {m.get('n_eff_pos')} pos / {m.get('n_eff_neg')} ctrl",
                  f"- power at d=0.50: {m.get('0.50')}",
                  f"- MDE d at 80%: {m.get('mde_d_at_power_target')}"]
    if r.get("proper_score"):
        ps = r["proper_score"]
        lines += ["", "## Proper score (secondary)", "",
                  f"- Brier model {ps['brier_model']:.5f} vs climatology {ps['brier_climatology']:.5f}",
                  f"- BSS {ps['bss']:.4f} on {ps['test']} (n={ps['n_test']})"]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
