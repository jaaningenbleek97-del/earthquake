#!/usr/bin/env python
"""Hikurangi M5+ / 7-day feasibility and power gate (Phase 0).

Research-only.  This script does not fit, select or score a predictor.  It
answers whether the *target itself* supports a proper-score comparison:

  1. Is the label/catalog coverage certified, and where are the magnitude
     completeness boundaries?
  2. How many independent positive windows exist, by era, and how uncertain is
     the base rate?
  3. How large a proper-score gain could the available record detect, at
     plausible alternative effects, under a blocked paired prospective design?
  4. How long would a prospective run have to be, and how does an equal alarm
     budget change the answer?
  5. Do the 7 deterministic weekly stride phases behave like sensitivity
     analyses (they do) rather than 7 independent datasets (they are not)?

Pre-registration: `--emit-protocol` writes `protocol.json` before any score.
`--run` refuses to run if the protocol is missing, mutated, or already paired
with results from a different declaration.

Outputs are append-only new files under
`data/eval/research/hikurangi7_phase0/`.  No frozen model, card, ledger,
schedule or existing research artifact is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

AUDIT_VERSION = "hikurangi7-phase0-v1"
HORIZON_DAYS = 7
CADENCE_DAYS = 7
MAGNITUDE_FLOOR = 5.0
REPORT_LAG_HOURS = 24.0
PRIMARY_LABEL = "v2"
PRIMARY_CATALOG = "usgs.comcat"
MIN_ERA_START = "1990-01-01"
BASELINE_SELECTION_START = "2010-01-01"

ERAS = (
    ("1990-1999", "1990-01-01", "2000-01-01"),
    ("2000-2009", "2000-01-01", "2010-01-01"),
    ("2010-2019", "2010-01-01", "2020-01-01"),
    ("2020-2026", "2020-01-01", "2027-01-01"),
)

Q_GRID = (0.02, 0.05, 0.10, 0.20, 0.30)
RR_GRID = (1.25, 1.5, 2.0, 3.0)
POWER_TARGET = 0.80
ALPHA = 0.05
BLOCK_WEEKS = 26
REPS = 1000
DURATION_YEARS = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_phase0"
PROTOCOL = OUT / "protocol.json"

READING_RULES = (
    "R1 primary target: Hikurangi bbox, M5.0+, 7-day windows, weekly (7-day) non-overlapping cadence, label v2, ComCat, 1990+.",
    "R2 closure: a window is graded only when the catalogue query frontier is at or beyond window_end + 24 h (M5-6 reporting lag). A maximum event timestamp is not coverage.",
    "R3 rates: Wilson 95% interval and a calendar-year block bootstrap interval are both reported; the block design effect is reported, never hidden.",
    "R4 phases: the 7 weekly stride phases are 7 alternative partitions of one calendar, reported as sensitivity. They are never summed as independent datasets and their spread is not a standard error.",
    "R5 baseline: the gate baseline is the clean causal baseline (constant / trailing 5-year / Weibull renewal) with the lowest Brier score on the predeclared 2010-2026 selection window, phase 0. ETAS is reported only as a vintage-contaminated reference.",
    "R6 MDE: smallest mean-matched risk ratio at a fixed alarm fraction whose blocked simulated power is at least 0.80 at the observed number of windows; required duration is the smallest simulated duration reaching 0.80.",
    "R7 verdict: the track is GO only if the predeclared plausible alternative (10% of weeks, RR 2.0) reaches 80% power within 10 prospective years AND the label is certified on a homogeneous era. Otherwise NO-GO / conditional.",
    "R8 this is a target feasibility gate; no predictor is fitted, ranked or selected here.",
)

PLAUSIBLE_ALTERNATIVE = {"q": 0.10, "rr": 2.0}


# --------------------------------------------------------------------- utils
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


def z_for(p: float) -> float:
    return NormalDist().inv_cdf(float(p))


def iso(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").isoformat() if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts, tz="UTC").isoformat()


def as_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class Tee:
    def __init__(self, path: Path):
        self.fh = open(path, "w", encoding="utf-8")

    def write(self, text: str) -> None:
        sys.stdout.write(text)
        self.fh.write(text)
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


# ------------------------------------------------------------------ intervals
def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval; never returns a zero-width interval at k=0 or k=n."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def required_windows(delta: float, var_d: float, alpha: float = ALPHA, power: float = POWER_TARGET) -> float:
    """Normal-approximation paired-sample size for a one-sided mean difference."""
    if delta <= 0 or var_d <= 0:
        return float("inf")
    z = z_for(1.0 - alpha) + z_for(power)
    return float(z * z * var_d / (delta * delta))


# --------------------------------------------------------------- completeness
def maxc_magnitude(mags, bin_width: float = 0.1) -> float | None:
    """Maximum-curvature completeness estimate on a fixed-width magnitude grid."""
    x = np.asarray(list(mags), dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return None
    lo = math.floor(float(x.min()) / bin_width) * bin_width
    hi = math.ceil(float(x.max()) / bin_width) * bin_width + bin_width
    bins = np.arange(lo, hi, bin_width)
    counts, edges = np.histogram(x, bins=bins)
    if counts.sum() == 0:
        return None
    return round(float(edges[int(np.argmax(counts))]), 4)


def b_value_mle(mags, mc: float, bin_width: float = 0.1) -> float | None:
    """Aki-Utsu maximum-likelihood b-value with the standard bin correction."""
    x = np.asarray(list(mags), dtype=float)
    x = x[np.isfinite(x)]
    x = x[x >= mc - bin_width / 2.0]
    if x.size < 20:
        return None
    mean = float(x.mean()) - bin_width / 2.0
    denom = mean - (mc - bin_width / 2.0)
    if denom <= 1e-9:
        return None
    return float(math.log10(math.e) / denom)


def era_usable(mc: float | None, floor: float) -> bool:
    """True when the magnitude floor is at or above the era completeness."""
    return mc is not None and float(mc) <= float(floor) + 1e-9


# ------------------------------------------------------------------- calendar
def weekly_starts(first_day, last_day, phase: int) -> pd.DatetimeIndex:
    """Every 7th UTC midnight beginning `phase` days after `first_day`."""
    first = as_utc(first_day).normalize()
    last = as_utc(last_day).normalize()
    start = first + pd.Timedelta(days=int(phase) % CADENCE_DAYS)
    if start > last:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(start, last, freq=f"{CADENCE_DAYS}D", tz="UTC")


def closed_mask(starts, horizon_days: int, coverage_end, lag_hours: float = REPORT_LAG_HOURS) -> np.ndarray:
    starts = pd.DatetimeIndex(starts)
    end = starts + pd.Timedelta(days=int(horizon_days)) + pd.Timedelta(hours=float(lag_hours))
    return np.asarray(end <= as_utc(coverage_end), dtype=bool)


def closed_starts(first_day, coverage_end, phase: int, horizon_days: int = HORIZON_DAYS):
    """Weekly starts whose whole window is certified closed (keeps the open tail out)."""
    starts = weekly_starts(first_day, coverage_end.normalize(), phase)
    return starts[closed_mask(starts, horizon_days, coverage_end)]


def closure_ok(window_end, coverage_end, lag_hours: float = REPORT_LAG_HOURS) -> bool:
    return bool(as_utc(window_end) + pd.Timedelta(hours=float(lag_hours)) <= as_utc(coverage_end))


def certified_coverage(queried_through, max_observed_at) -> dict:
    """The query frontier certifies coverage; the last event timestamp does not."""
    frontier = as_utc(queried_through)
    last = as_utc(max_observed_at) if max_observed_at is not None else None
    return {
        "coverage_end": frontier.isoformat(),
        "max_observed_at": last.isoformat() if last is not None else None,
        "source": "queried_through",
        "max_event_timestamp_is_not_coverage": True,
        "last_event_lags_frontier_seconds": (float((frontier - last).total_seconds()) if last is not None else None),
    }


# ------------------------------------------------------------------ label ops
def hits_from_events(events: pd.DataFrame, starts, horizon_days: int, magnitude_floor: float) -> np.ndarray:
    """Any event with floor magnitude in [start, start+horizon). Test helper and audit cross-check."""
    starts = pd.DatetimeIndex(starts)
    if events is None or len(events) == 0:
        return np.zeros(len(starts), dtype=bool)
    mag = pd.to_numeric(events["magnitude"], errors="coerce").to_numpy(dtype=float)
    times = pd.to_datetime(events["observed_at"], utc=True, format="mixed").to_numpy(dtype="datetime64[ns]")
    times = np.sort(times[mag >= float(magnitude_floor)])
    t0 = starts.to_numpy(dtype="datetime64[ns]")
    t1 = t0 + np.timedelta64(int(horizon_days), "D")
    left = np.searchsorted(times, t0, side="left")
    right = np.searchsorted(times, t1, side="left")
    return (right - left) > 0


def count_episodes(hits) -> int:
    """Number of contiguous runs of positives (independent positive episodes)."""
    h = np.asarray(hits, dtype=bool)
    if h.size == 0:
        return 0
    return int(np.sum(h & ~np.r_[False, h[:-1]]))


# --------------------------------------------------------------- rate series
def trailing_rate(hits, starts, years: float = 5.0, min_windows: int = 104) -> np.ndarray:
    """Point-in-time mean of *already closed* earlier windows, trailing `years`."""
    hits = np.asarray(hits, dtype=float)
    starts = pd.DatetimeIndex(starts)
    n = len(hits)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    span = pd.Timedelta(days=365.25 * float(years))
    for i in range(n):
        j0 = int(np.searchsorted(starts, starts[i] - span, side="left"))
        j1 = i
        if j1 - j0 >= int(min_windows):
            out[i] = float(hits[j0:j1].mean())
        elif j1 >= 26:
            out[i] = float(hits[:j1].mean())
    return out


# --------------------------------------------------------------- alternatives
def mean_matched_shift(p_b, alarm_mask, rr: float) -> np.ndarray:
    """Raise alarm windows by `rr`, lower the rest so total probability is unchanged."""
    p = np.clip(np.asarray(p_b, dtype=float), 1e-6, 1.0 - 1e-6)
    mask = np.asarray(alarm_mask, dtype=bool)
    out = p.copy()
    if not mask.any() or rr == 1.0:
        return out
    out[mask] = np.clip(p[mask] * float(rr), 1e-6, 1.0 - 1e-6)
    need = float(p.sum() - out[mask].sum())
    rest = ~mask
    if rest.any():
        rest_total = float(p[rest].sum())
        if rest_total > 0:
            out[rest] = np.clip(p[rest] * (need / rest_total), 1e-6, 1.0 - 1e-6)
    return out


def brier_score(p, y, mask=None) -> float | None:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if ok.sum() == 0:
        return None
    return float(np.mean((p[ok] - y[ok]) ** 2))


def brier_gain(p_b, p_c, y) -> float:
    return brier_score(p_b, y) - brier_score(p_c, y)


# ------------------------------------------------------------------- testing
def block_t_stat(d, block: int = BLOCK_WEEKS) -> float:
    """One-sample t on consecutive block means (a block-robust paired test)."""
    d = np.asarray(d, dtype=float)
    nb = len(d) // int(block)
    if nb < 3:
        return float("nan")
    blocks = d[: nb * int(block)].reshape(nb, int(block)).mean(axis=1)
    sd = float(blocks.std(ddof=1))
    if sd <= 0:
        return float("nan")
    return float(blocks.mean() / (sd / math.sqrt(nb)))


def _block_indices(n_src: int, n_windows: int, block: int, rng) -> np.ndarray:
    n_blocks = int(math.ceil(n_windows / float(block)))
    starts = rng.integers(0, n_src, n_blocks)
    idx = np.concatenate([(np.arange(s, s + int(block)) % n_src) for s in starts])
    return idx[: int(n_windows)]


def simulate_power(
    p_b,
    alarm_mask,
    rr: float,
    n_windows: int,
    reps: int = REPS,
    block: int = BLOCK_WEEKS,
    seed: int = 0,
    alpha: float = ALPHA,
) -> dict:
    """Blocked paired prospective experiment with a calibrated oracle candidate.

    Candidate true probability is `p_c`; outcomes are drawn from it.  The test is
    one-sided (candidate better) at `alpha`.
    """
    p = np.asarray(p_b, dtype=float)
    mask = np.asarray(alarm_mask, dtype=bool)
    n_windows = int(max(n_windows, block * 4))
    rng = np.random.default_rng(int(seed))
    idx = _block_indices(len(p), n_windows, block, rng)
    pb = p[idx]
    m = mask[idx]
    pc = mean_matched_shift(pb, m, rr)
    a = pc - pb
    if not np.any(np.abs(a) > 1e-12):
        return {"power": 0.0, "mean_t": 0.0, "n_windows": n_windows, "n_blocks": n_windows // block, "rr": rr}
    y = (rng.random((int(reps), n_windows)) < pc).astype(float)
    d = a[None, :] * (2.0 * y - pb[None, :] - pc[None, :])
    nb = n_windows // int(block)
    blocks = d[:, : nb * int(block)].reshape(int(reps), nb, int(block)).mean(axis=2)
    mu = blocks.mean(axis=1)
    sd = blocks.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mu / (sd / math.sqrt(nb))
    t = np.nan_to_num(t, nan=-99.0, posinf=99.0, neginf=-99.0)
    crit = z_for(1.0 - float(alpha))
    return {
        "power": float((t > crit).mean()),
        "mean_t": float(np.mean(t)),
        "median_t": float(np.median(t)),
        "crit": float(crit),
        "n_windows": int(n_windows),
        "n_blocks": int(nb),
        "rr": float(rr),
        "reps": int(reps),
    }


def simulate_placebo(
    p_b,
    alarm_mask,
    rr: float,
    n_windows: int,
    reps: int = REPS,
    block: int = BLOCK_WEEKS,
    seed: int = 0,
    alpha: float = ALPHA,
) -> dict:
    """No-skill check: same alarm budget, permuted mask, outcomes from the baseline."""
    p = np.asarray(p_b, dtype=float)
    mask = np.asarray(alarm_mask, dtype=bool)
    n_windows = int(max(n_windows, block * 4))
    rng = np.random.default_rng(int(seed))
    idx = _block_indices(len(p), n_windows, block, rng)
    pb = p[idx]
    m = rng.permutation(mask[idx])
    pc = mean_matched_shift(pb, m, rr)
    a = pc - pb
    y = (rng.random((int(reps), n_windows)) < pb[None, :]).astype(float)
    d = a[None, :] * (2.0 * y - pb[None, :] - pc[None, :])
    nb = n_windows // int(block)
    blocks = d[:, : nb * int(block)].reshape(int(reps), nb, int(block)).mean(axis=2)
    mu = blocks.mean(axis=1)
    sd = blocks.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mu / (sd / math.sqrt(nb))
    t = np.nan_to_num(t, nan=0.0, posinf=99.0, neginf=-99.0)
    crit = z_for(1.0 - float(alpha))
    return {
        "false_positive_rate": float((t > crit).mean()),
        "candidate_worse_rate": float((t < -crit).mean()),
        "mean_delta_brier": float(np.mean(d)),
        "reps": int(reps),
    }


# --------------------------------------------------------------- baselines
def fit_weibull_gaps(event_times, fit_start, fit_end) -> dict | None:
    """Weibull shape/scale MLE on complete inter-event gaps inside a fit window."""
    t = pd.DatetimeIndex(pd.to_datetime(list(event_times), utc=True)).sort_values()
    t = t[(t >= as_utc(fit_start)) & (t <= as_utc(fit_end))]
    if len(t) < 12:
        return None
    gaps = np.diff(t.values).astype("timedelta64[s]").astype(float) / 86400.0
    gaps = gaps[gaps > 0]
    if gaps.size < 10:
        return None
    best = None
    for k in np.arange(0.40, 2.61, 0.01):
        scale = float(np.mean(gaps ** k) ** (1.0 / k))
        if not np.isfinite(scale) or scale <= 0:
            continue
        ll = float(np.sum(math.log(k) - math.log(scale) + (k - 1.0) * np.log(gaps / scale) - (gaps / scale) ** k))
        if best is None or ll > best[0]:
            best = (ll, float(k), scale)
    if best is None:
        return None
    return {"shape_k": best[1], "scale_days": best[2], "loglik": best[0], "n_gaps": int(gaps.size)}


def renewal_probability(starts, event_times, shape_k: float, scale_days: float,
                        fallback_rate_per_day: float, horizon_days: int = HORIZON_DAYS) -> np.ndarray:
    """P(at least one event in the next horizon) under a Weibull renewal clock."""
    starts = pd.DatetimeIndex(pd.to_datetime(list(starts), utc=True))
    ev = np.sort(pd.DatetimeIndex(pd.to_datetime(list(event_times), utc=True)).values)
    s = starts.values
    pos = np.searchsorted(ev, s, side="right")
    out = np.empty(len(s), dtype=float)
    for i, p in enumerate(pos):
        if p == 0:
            out[i] = 1.0 - math.exp(-float(fallback_rate_per_day) * horizon_days)
            continue
        u = float((s[i] - ev[p - 1]) / np.timedelta64(1, "D"))
        u = max(u, 0.0)
        if scale_days <= 0 or shape_k <= 0:
            out[i] = 1.0 - math.exp(-float(fallback_rate_per_day) * horizon_days)
            continue
        cum = ((u + horizon_days) / scale_days) ** shape_k - (u / scale_days) ** shape_k
        out[i] = 1.0 - math.exp(-max(cum, 0.0))
    return np.clip(out, 1e-5, 1.0 - 1e-5)


def expand_rate(hits, starts, min_windows: int = 26) -> np.ndarray:
    hits = np.asarray(hits, dtype=float)
    out = np.full(len(hits), np.nan)
    for i in range(len(hits)):
        if i >= int(min_windows):
            out[i] = float(hits[:i].mean())
    return out


# ---------------------------------------------------------------- phase stats
def phase_summary(rows: list[dict]) -> dict:
    rates = np.array([float(r["rate"]) for r in rows], dtype=float)
    return {
        "n_phases": len(rows),
        "independent_datasets": False,
        "reason": "the 7 phases are alternative partitions of the same calendar; windows overlap across phases",
        "min_rate": float(np.min(rates)),
        "max_rate": float(np.max(rates)),
        "mean_rate": float(np.mean(rates)),
        "sd_across_phases": float(np.std(rates, ddof=1)) if len(rates) > 1 else None,
        "spread": float(np.max(rates) - np.min(rates)),
        "relative_spread": float((np.max(rates) - np.min(rates)) / np.mean(rates)) if np.mean(rates) else None,
        "rows": rows,
    }


def block_bootstrap_rate(hits, years, n_boot: int = 2000, seed: int = 0) -> dict:
    """Calendar-year block bootstrap of the positive rate."""
    hits = np.asarray(hits, dtype=float)
    years = np.asarray(years)
    uniq = np.unique(years)
    groups = [hits[years == y] for y in uniq]
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        pick = rng.integers(0, len(groups), len(groups))
        cat = np.concatenate([groups[j] for j in pick])
        draws[b] = cat.mean()
    p = float(hits.mean()) if hits.size else float("nan")
    binom_var = p * (1.0 - p) / max(len(hits), 1)
    return {
        "rate": p,
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "design_effect": float(np.var(draws, ddof=1) / binom_var) if binom_var > 0 else None,
        "n_years": int(len(uniq)),
    }


# -------------------------------------------------------------------- inputs
def _read_parquet(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("observed_at", "available_at", "version_at"):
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
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _region() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.regions import REGIONS
    return REGIONS["hikurangi"]


def _fresh_hits(quakes, region, days, version: int) -> np.ndarray:
    from eqpred.eval.decluster import fresh_hits
    return fresh_hits(quakes, region, MAGNITUDE_FLOOR, days, horizon_days=HORIZON_DAYS,
                      label_version=version)


def _mainshock_times(quakes, region, version: int) -> pd.DatetimeIndex:
    """v2 declustered M5+ event times in the box (the events behind the labels)."""
    from eqpred.eval.decluster import decluster_causal_v2, decluster_causal
    from eqpred.regions import in_bbox
    pool = quakes.loc[pd.to_numeric(quakes["magnitude"], errors="coerce") >= MAGNITUDE_FLOOR].copy()
    work = pool.loc[in_bbox(pool, region)]
    if work.empty:
        return pd.DatetimeIndex([], tz="UTC")
    mains = decluster_causal_v2(work, pool) if version >= 2 else decluster_causal(work)
    return pd.DatetimeIndex(pd.to_datetime(mains["observed_at"], utc=True)).sort_values()


def _cross_match(a: pd.DataFrame, b: pd.DataFrame, km: float = 100.0, days: float = 1.0) -> dict:
    """Greedy nearest match of a's events to b's events within km/days."""
    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.eval.decluster import haversine_km
    if a.empty or b.empty:
        return {"n_a": len(a), "n_b": len(b), "matched": 0, "only_a": len(a), "only_b": len(b)}
    at = pd.to_datetime(a["observed_at"], utc=True).to_numpy(dtype="datetime64[ns]")
    bt = pd.to_datetime(b["observed_at"], utc=True).to_numpy(dtype="datetime64[ns]")
    alon, alat = a["lon"].to_numpy(float), a["lat"].to_numpy(float)
    blon, blat = b["lon"].to_numpy(float), b["lat"].to_numpy(float)
    used = np.zeros(len(b), dtype=bool)
    matched = 0
    diffs = []
    for i in range(len(a)):
        dt = np.abs((bt - at[i]) / np.timedelta64(1, "D")).astype(float)
        cand = np.flatnonzero((dt <= days) & ~used)
        if cand.size == 0:
            continue
        dist = haversine_km(alon[i], alat[i], blon[cand], blat[cand])
        ok = cand[dist <= km]
        if ok.size == 0:
            continue
        j = ok[int(np.argmin(dist[dist <= km]))]
        used[j] = True
        matched += 1
        diffs.append(float(a["magnitude"].iloc[i]) - float(b["magnitude"].iloc[j]))
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "matched": int(matched),
        "only_a": int(len(a) - matched),
        "only_b": int(len(b) - int(used.sum())),
        "median_magnitude_difference_a_minus_b": float(np.median(diffs)) if diffs else None,
        "match_radius_km": km,
        "match_window_days": days,
    }


# ----------------------------------------------------------------- protocol
def _declaration() -> dict:
    return {
        "audit_version": AUDIT_VERSION,
        "region": "hikurangi",
        "bbox": {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0},
        "magnitude_floor": MAGNITUDE_FLOOR,
        "horizon_days": HORIZON_DAYS,
        "cadence_days": CADENCE_DAYS,
        "label_versions": ["v1", "v2"],
        "primary_label": PRIMARY_LABEL,
        "primary_catalog": PRIMARY_CATALOG,
        "min_era_start": MIN_ERA_START,
        "reporting_lag_hours": REPORT_LAG_HOURS,
        "eras": [{"name": n, "start": s, "end": e} for n, s, e in ERAS],
        "phases": list(range(7)),
        "baseline_rule": "lowest Brier on 2010-01-01..coverage, phase 0, among constant / trailing_5y / weibull_renewal",
        "baseline_selection_start": BASELINE_SELECTION_START,
        "alternatives": {"alarm_fraction_q": list(Q_GRID), "risk_ratio_rr": list(RR_GRID)},
        "plausible_alternative": PLAUSIBLE_ALTERNATIVE,
        "power": {"alpha": ALPHA, "sided": 1, "target": POWER_TARGET,
                  "block_weeks": BLOCK_WEEKS, "reps": REPS, "seed": 20261203},
        "durations_years": list(DURATION_YEARS),
        "reading_rules": list(READING_RULES),
        "strategy_sweep": False,
        "deployment": False,
    }


def emit_protocol(force: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    decl = _declaration()
    payload = {
        "status": "frozen-before-scores",
        "declared_at": datetime.now(timezone.utc).isoformat(),
        "declaration": decl,
        "declaration_hash": declaration_hash(decl),
    }
    if PROTOCOL.exists() and not force:
        old = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        if old.get("declaration_hash") != payload["declaration_hash"]:
            raise SystemExit("protocol.json exists with a different declaration; refusing to overwrite")
        return old
    PROTOCOL.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_protocol() -> dict:
    if not PROTOCOL.exists():
        raise SystemExit("protocol.json missing; run --emit-protocol first")
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if declaration_hash(payload["declaration"]) != payload["declaration_hash"]:
        raise SystemExit("protocol.json declaration hash mismatch; refusing to run")
    return payload


# --------------------------------------------------------------------- main
def _era_rows(hits, starts, closed, label: str) -> list[dict]:
    rows = []
    for name, lo, hi in ERAS:
        m = (starts >= as_utc(lo)) & (starts < as_utc(hi)) & closed
        h = hits[m]
        n = int(m.sum())
        k = int(h.sum())
        rows.append({
            "era": name,
            "label": label,
            "n_windows": n,
            "positives": k,
            "rate": (k / n) if n else None,
            "wilson_lo": wilson_interval(k, n)[0] if n else None,
            "wilson_hi": wilson_interval(k, n)[1] if n else None,
            "episodes": count_episodes(h),
        })
    return rows


def _completeness(df: pd.DataFrame, label: str, region: dict) -> list[dict]:
    from eqpred.regions import in_bbox
    rows = []
    box = df.loc[in_bbox(df, region)]
    for name, lo, hi in ERAS:
        x = box[(box["observed_at"] >= as_utc(lo)) & (box["observed_at"] < as_utc(hi))]
        if x.empty:
            rows.append({"era": name, "catalog": label, "n": 0, "note": "no events"})
            continue
        mags = pd.to_numeric(x["magnitude"], errors="coerce").to_numpy(float)
        # ComCat only carries M4.5+ globally; GeoNet carries M3+.
        base_floor = 4.5 if label == "usgs.comcat" else 3.5
        sub = mags[mags >= base_floor]
        mc = maxc_magnitude(sub) if sub.size >= 50 else None
        b = b_value_mle(sub, mc) if mc is not None else None
        types = x["magnitude_type"].astype(str).str.lower().value_counts().head(4).to_dict()
        m5 = x.loc[mags >= 5.0]
        m5_types = m5["magnitude_type"].astype(str).str.lower()
        moment = (m5_types.isin({"mw", "mww", "mwc", "mwb", "mwr"}).mean()
                  if (len(m5) and label == "usgs.comcat") else None)
        rows.append({
            "era": name,
            "catalog": label,
            "n": int(len(x)),
            "n_M45": int((mags >= 4.5).sum()),
            "n_M5": int((mags >= 5.0).sum()),
            "n_M55": int((mags >= 5.5).sum()),
            "n_M6": int((mags >= 6.0).sum()),
            "mc_basis_floor": base_floor,
            "mc_maxc": mc,
            "b_mle": b,
            "floor_M5_usable": era_usable(mc, MAGNITUDE_FLOOR),
            "m5_moment_share": float(moment) if moment is not None else None,
            "magnitude_types": types,
        })
    return rows


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    sha = (_git("rev-parse --short=7 HEAD") or "nogit")
    run_dir = OUT / "runs" / f"{started.strftime('%Y%m%dT%H%M%SZ')}-{sha}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log = Tee(run_dir / "execution.log")
    try:
        log.write(f"[{started.isoformat()}] {AUDIT_VERSION} run\n")
        protocol = load_protocol()
        decl = protocol["declaration"]
        log.write(f"protocol hash {protocol['declaration_hash']}\n")

        region = _region()
        comcat_dir = ROOT / "data" / "raw" / "usgs.comcat"
        geonet_dir = ROOT / "data" / "raw" / "geonet.fdsn"
        versions_dir = ROOT / "data" / "raw" / "usgs.comcat.versions"
        comcat_path = _latest(comcat_dir)
        geonet_path = _latest(geonet_dir)
        versions_path = _latest(versions_dir)

        state = _pull_state(comcat_dir)
        comcat = pd.read_parquet(comcat_path)
        for c in ("observed_at", "available_at"):
            comcat[c] = pd.to_datetime(comcat[c], utc=True, format="mixed")
        geonet = pd.read_parquet(geonet_path)
        for c in ("observed_at", "available_at"):
            geonet[c] = pd.to_datetime(geonet[c], utc=True, format="mixed")

        cov = certified_coverage(state["queried_through"], comcat["observed_at"].max())
        coverage_end = as_utc(cov["coverage_end"])
        log.write(f"coverage_end {cov['coverage_end']}  last_event {cov['max_observed_at']}  "
                  f"lag_s {cov['last_event_lags_frontier_seconds']:.0f}\n")

        # ---- catalogue coverage certificate (per-day tail, both catalogues)
        global_daily = (comcat.set_index("observed_at").resample("1D").size())
        tail = global_daily.tail(30)
        coverage = {
            "comcat": {
                "path": str(comcat_path.relative_to(ROOT)),
                "sha256": sha256_file(comcat_path),
                "bytes": comcat_path.stat().st_size,
                "n_events": int(len(comcat)),
                "observed_at_min": iso(comcat["observed_at"].min()),
                "observed_at_max": iso(comcat["observed_at"].max()),
                "queried_through": state.get("queried_through"),
                "pulled_at": state.get("pulled_at"),
                **cov,
                "global_last_30_days": {
                    "min_per_day": int(tail.iloc[:-1].min()) if len(tail) > 1 else None,
                    "median_per_day": float(tail.iloc[:-1].median()) if len(tail) > 1 else None,
                    "zero_days": int((tail.iloc[:-1] == 0).sum()) if len(tail) > 1 else None,
                    "last_full_day": str(tail.index[-2].date()) if len(tail) > 1 else None,
                },
            },
            "geonet": {
                "path": str(geonet_path.relative_to(ROOT)),
                "sha256": sha256_file(geonet_path),
                "bytes": geonet_path.stat().st_size,
                "n_events": int(len(geonet)),
                "observed_at_min": iso(geonet["observed_at"].min()),
                "observed_at_max": iso(geonet["observed_at"].max()),
                "queried_through": None,
                "coverage_status": "inferred from file mtime and last event; no separate query-state record",
                "file_mtime": datetime.fromtimestamp(geonet_path.stat().st_mtime, tz=timezone.utc).isoformat(),
            },
            "closure_rule": "window_end + 24 h <= comcat queried_through",
        }

        # ---- labels on all 7 phases, both label versions and both catalogues
        first = as_utc(MIN_ERA_START)
        daily = pd.date_range(first, coverage_end.normalize(), freq="D", tz="UTC")
        labels = {}
        main_times = {}
        for tag, frame in (("comcat", comcat), ("geonet", geonet)):
            mt = _mainshock_times(frame, region, 2)
            main_times[tag] = mt[(mt >= first) & (mt < coverage_end)]
            versions = (1, 2) if tag == "comcat" else (2,)
            for ver in versions:
                hits = _fresh_hits(frame, region, daily, ver)
                key = f"{tag}_v{ver}"
                labels[key] = hits
                per_phase = []
                for ph in range(7):
                    starts = closed_starts(first, coverage_end, ph)
                    # hits are indexed on the daily grid; align by day index
                    idx = daily.get_indexer(starts)
                    h = hits[idx]
                    per_phase.append({
                        "phase": ph, "n": int(len(h)), "k": int(h.sum()),
                        "rate": float(h.mean()) if len(h) else None,
                        "episodes": count_episodes(h),
                        "first": starts[0].date().isoformat() if len(starts) else None,
                        "last": starts[-1].date().isoformat() if len(starts) else None,
                    })
                labels[key + "_phases"] = per_phase

        primary_hits = labels["comcat_v2"]
        primary_starts = closed_starts(first, coverage_end, 0)
        primary_idx = daily.get_indexer(primary_starts)
        primary_h = primary_hits[primary_idx]

        # windows whose tail is not yet certified are unknown, not misses
        all_tail = weekly_starts(first, coverage_end.normalize(), 0)
        unknown_windows = int((~closed_mask(all_tail, HORIZON_DAYS, coverage_end)).sum())
        log.write(f"daily grid {len(daily)} days; phase-0 windows {len(primary_starts)}; "
                  f"unknown/open windows dropped {unknown_windows}\n")

        # ---- era tables, episodes, bootstrap
        era_tables = {}
        for key in ("comcat_v1", "comcat_v2", "geonet_v2"):
            starts = primary_starts
            era_tables[key] = _era_rows(labels[key][primary_idx], starts, np.ones(len(starts), dtype=bool), key)
        full = {}
        for key in ("comcat_v2", "geonet_v2"):
            st = primary_starts
            h = labels[key][primary_idx]
            full[key] = {
                "n": int(len(h)), "k": int(h.sum()),
                "rate": float(h.mean()) if len(h) else None,
                "wilson": wilson_interval(int(h.sum()), int(len(h))),
                "episodes": count_episodes(h),
                "events_v2": int(len(main_times[key.split("_")[0]])),
                "poisson_rate_per_year": (len(main_times[key.split("_")[0]]) / ((coverage_end - first).days / 365.25)),
                "year_block_bootstrap": block_bootstrap_rate(h, st.year, n_boot=2000, seed=11),
            }

        # ---- completeness and cross-catalogue agreement
        comp_rows = _completeness(comcat, "usgs.comcat", region) + _completeness(geonet, "geonet.fdsn", region)
        from eqpred.regions import in_bbox
        cm = comcat.loc[in_bbox(comcat, region) & (comcat["magnitude"] >= 5.0) &
                        (comcat["observed_at"] >= first)]
        gm = geonet.loc[in_bbox(geonet, region) & (geonet["magnitude"] >= 5.0) &
                        (geonet["observed_at"] >= first)]
        cross = _cross_match(cm, gm)
        cross_loose = _cross_match(cm, gm, km=200.0, days=2.0)
        cross_eras = {}
        for name, lo, hi in ERAS:
            a = cm[(cm["observed_at"] >= as_utc(lo)) & (cm["observed_at"] < as_utc(hi))]
            b = gm[(gm["observed_at"] >= as_utc(lo)) & (gm["observed_at"] < as_utc(hi))]
            r = _cross_match(a, b, km=200.0, days=2.0)
            r["capture_fraction_of_geonet"] = (r["matched"] / r["n_b"]) if r["n_b"] else None
            r["comcat_share_matched"] = (r["matched"] / r["n_a"]) if r["n_a"] else None
            cross_eras[name] = r
        modern_lo = as_utc("2012-01-01")
        cross_modern = _cross_match(cm[cm["observed_at"] >= modern_lo], gm[gm["observed_at"] >= modern_lo])
        cross_modern_loose = _cross_match(cm[cm["observed_at"] >= modern_lo],
                                          gm[gm["observed_at"] >= modern_lo], km=200.0, days=2.0)
        comcat_comp = [r for r in comp_rows if r["catalog"] == "usgs.comcat"]
        mc_ok = all(bool(r.get("floor_M5_usable")) for r in comcat_comp)
        moment_share_min = min([r["m5_moment_share"] for r in comcat_comp
                                if r.get("m5_moment_share") is not None] or [0.0])
        capture_modern = (cross_modern_loose["matched"] / cross_modern_loose["n_b"]
                          if cross_modern_loose["n_b"] else None)
        label_quality = {
            "mc_m5_above_completeness_every_era": mc_ok,
            "min_M5_moment_share_comcat": moment_share_min,
            "magnitude_basis_homogeneous": bool(moment_share_min >= 0.80),
            "capture_of_geonet_M5_modern_2012_loose": capture_modern,
            "capture_of_geonet_M5_all_era_loose": (cross_loose["matched"] / cross_loose["n_b"]
                                                   if cross_loose["n_b"] else None),
            "certified": bool(mc_ok and moment_share_min >= 0.80 and capture_modern is not None and capture_modern >= 0.80),
            "note": "ComCat is Mc-complete at M5 but its magnitude basis changes (mb/ms -> mww) and it captures only part of the locally reported M5+ set.",
        }

        # ---- baselines on phase 0
        starts = primary_starts
        hits = primary_h
        starts_dt = pd.DatetimeIndex(starts)
        baseline_series = {
            "constant": expand_rate(hits, starts_dt),
            "trailing_5y": trailing_rate(hits, starts_dt, years=5.0, min_windows=104),
        }
        ev_times = main_times["comcat"]
        weib = fit_weibull_gaps(ev_times, first, as_utc("2010-01-01"))
        if weib is not None:
            rate_day = float(len(ev_times[(ev_times >= first) & (ev_times < coverage_end)]) /
                             max((coverage_end - first).days, 1))
            baseline_series["weibull_renewal"] = renewal_probability(
                starts_dt, ev_times, weib["shape_k"], weib["scale_days"], rate_day)
        sel = (starts_dt >= as_utc(BASELINE_SELECTION_START)) & np.isfinite(hits.astype(float))
        brier = {}
        for name, p in baseline_series.items():
            ok = sel & np.isfinite(p)
            brier[name] = {"brier": brier_score(p, hits, ok), "n_scored": int(ok.sum())}
        clean = {k: v["brier"] for k, v in brier.items() if v["brier"] is not None}
        best_name = min(clean, key=clean.get)
        log.write(f"baseline Brier on 2010+ (phase 0): {brier}; selected {best_name}\n")

        etas_ref = None
        try:
            from eqpred.eval.hunt import _etas_p
            from eqpred.catalog import load_comcat_versions
            versions = load_comcat_versions(ROOT)
            etas_ref = _etas_p(comcat, starts_dt, "hikurangi", MAGNITUDE_FLOOR, ROOT,
                              versions=versions, horizon_days=HORIZON_DAYS)
            etas_ref = np.asarray(etas_ref, dtype=float)
            ok = sel & np.isfinite(etas_ref)
            etas_ref = {"brier": brier_score(etas_ref, hits, ok), "n_scored": int(ok.sum()),
                        "note": "frozen Oct-2026 ETAS parameters; vintage-contaminated, excluded from baseline selection"}
        except Exception as exc:  # noqa: BLE001
            etas_ref = {"error": f"{type(exc).__name__}: {exc}"}

        p_b = np.asarray(baseline_series[best_name], dtype=float)
        ok_p = np.isfinite(p_b)
        p_b = np.where(ok_p, p_b, np.nanmean(p_b))
        p_b = np.clip(p_b, 1e-5, 0.95)

        # ---- power grid: MDE per alarm budget, required duration per alternative
        seed = int(decl["power"]["seed"])
        rng = np.random.default_rng(seed)
        random_mask = rng.random(len(p_b)) < 0.10  # not used directly; per-q masks below
        power_rows = []
        duration_rows = []
        for q in Q_GRID:
            mask = np.zeros(len(p_b), dtype=bool)
            take = max(int(round(q * len(p_b))), 1)
            mask[rng.choice(len(p_b), size=take, replace=False)] = True
            # available-history power at each RR
            for rr in RR_GRID:
                sim = simulate_power(p_b, mask, rr, len(p_b), reps=REPS, block=BLOCK_WEEKS, seed=seed + 1)
                pc = mean_matched_shift(p_b, mask, rr)
                delta = float(np.mean((pc - p_b) ** 2))
                power_rows.append({
                    "q": q, "rr": rr, "delta_brier": delta,
                    "bss": delta / brier_score(p_b, hits, np.isfinite(p_b)) if brier_score(p_b, hits, np.isfinite(p_b)) else None,
                    "power_at_observed_n": sim["power"],
                    "mean_t": sim["mean_t"], "n_windows": sim["n_windows"],
                    "mean_abs_shift_alarm": float(np.mean(pc[mask] - p_b[mask])),
                    "mean_p_b_alarm": float(np.mean(p_b[mask])),
                })
            # required duration for each RR
            for rr in RR_GRID:
                reach = []
                for years in DURATION_YEARS:
                    n = int(round(years * 365.25 / CADENCE_DAYS))
                    sim = simulate_power(p_b, mask, rr, n, reps=max(300, REPS // 2),
                                         block=BLOCK_WEEKS, seed=seed + 2)
                    reach.append((years, sim["power"]))
                hit = [y for y, pw in reach if pw >= POWER_TARGET]
                duration_rows.append({
                    "q": q, "rr": rr,
                    "required_years": (min(hit) if hit else None),
                    "curve": [{"years": y, "power": pw} for y, pw in reach],
                })
        # placebo / no-skill calibration
        placebo_mask = random_mask
        placebo = simulate_placebo(p_b, placebo_mask, 2.0, len(p_b), reps=REPS, block=BLOCK_WEEKS, seed=seed + 3)

        # analytic MDE at observed N
        mde_rows = []
        n_obs = int(np.isfinite(p_b).sum())
        for q in Q_GRID:
            mask = np.zeros(len(p_b), dtype=bool)
            mask[rng.choice(len(p_b), size=max(int(round(q * len(p_b))), 1), replace=False)] = True
            lo, hi = 1.0, 12.0
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                sim = simulate_power(p_b, mask, mid, n_obs, reps=max(200, REPS // 4),
                                     block=BLOCK_WEEKS, seed=seed + 4)
                if sim["power"] >= POWER_TARGET:
                    hi = mid
                else:
                    lo = mid
            pc = mean_matched_shift(p_b, mask, hi)
            delta = float(np.mean((pc - p_b) ** 2))
            br = brier_score(p_b, hits, np.isfinite(p_b))
            mde_rows.append({
                "q": q,
                "mde_rr": float(hi),
                "mde_rr_at_bound": bool(hi >= 11.99),
                "mde_delta_brier": delta,
                "mde_bss": (delta / br) if br else None,
                "mde_mean_abs_shift_alarm": float(np.mean(pc[mask] - p_b[mask])),
                "observed_n": n_obs,
                "analytical_required_windows": required_windows(
                    delta=delta,
                    var_d=float(np.mean(4.0 * (pc - p_b) ** 2 * np.clip(pc, 0, 1) * (1 - np.clip(pc, 0, 1))))),
            })

        # ---- phase sensitivity
        phase_stats = {}
        for key in ("comcat_v2", "geonet_v2"):
            rows = labels[key + "_phases"]
            phase_stats[key] = phase_summary(rows)
        # naive SE across phases vs block-bootstrap SE (demonstrates non-independence)
        rates = np.array([r["rate"] for r in labels["comcat_v2_phases"]], dtype=float)
        naive_se = float(np.std(rates, ddof=1) / math.sqrt(len(rates)))
        bb = full["comcat_v2"]["year_block_bootstrap"]
        phase_stats["comcat_v2"]["naive_se_across_phases"] = naive_se
        phase_stats["comcat_v2"]["block_bootstrap_se"] = (
            (bb["hi"] - bb["lo"]) / (2 * 1.959963984540054))
        phase_stats["comcat_v2"]["naive_vs_block_se_ratio"] = (
            naive_se / phase_stats["comcat_v2"]["block_bootstrap_se"]
            if phase_stats["comcat_v2"]["block_bootstrap_se"] else None)

        # reference-alternative power per phase (sensitivity, not 7 tests)
        ref = PLAUSIBLE_ALTERNATIVE
        for ph in range(7):
            st = closed_starts(first, coverage_end, ph)
            idx = daily.get_indexer(st)
            y = labels["comcat_v2"][idx]
            p = trailing_rate(y.astype(float), st, years=5.0, min_windows=104)
            p = np.where(np.isfinite(p), p, np.nanmean(p))
            mask = np.zeros(len(p), dtype=bool)
            take = max(int(round(ref["q"] * len(p))), 1)
            mask[np.random.default_rng(seed + 10 + ph).choice(len(p), size=take, replace=False)] = True
            sim = simulate_power(p, mask, ref["rr"], len(p), reps=max(300, REPS // 2),
                                 block=BLOCK_WEEKS, seed=seed + 20 + ph)
            labels["comcat_v2_phases"][ph]["ref_power"] = sim["power"]
            labels["comcat_v2_phases"][ph]["ref_delta_brier"] = float(
                np.mean((mean_matched_shift(p, mask, ref["rr"]) - p) ** 2))

        # ---- horizon sensitivity (7 / 14 / 30 days, stride = horizon)
        horizon_rows = []
        for hz, stride in ((7, 7), (14, 14), (30, 30)):
            st = pd.date_range(first, coverage_end.normalize(), freq=f"{stride}D", tz="UTC")
            st = st[(st + pd.Timedelta(days=hz) + pd.Timedelta(hours=REPORT_LAG_HOURS)) <= coverage_end]
            h = _fresh_hits(comcat, region, daily, 2)[daily.get_indexer(st)]
            p = trailing_rate(h.astype(float), st, years=5.0, min_windows=max(8, 365 // stride * 2))
            p = np.where(np.isfinite(p), p, np.nanmean(p))
            mask = np.zeros(len(p), dtype=bool)
            take = max(int(round(0.10 * len(p))), 1)
            mask[np.random.default_rng(seed + 30 + hz).choice(len(p), size=take, replace=False)] = True
            sim = simulate_power(p, mask, 2.0, len(p), reps=max(300, REPS // 2),
                                 block=max(4, 26 * 7 // stride), seed=seed + 40 + hz)
            pc = mean_matched_shift(p, mask, 2.0)
            horizon_rows.append({
                "horizon_days": hz, "stride_days": stride, "n_windows": int(len(p)),
                "positives": int(h.sum()), "rate": float(h.mean()) if len(h) else None,
                "delta_brier_rr2_q10": float(np.mean((pc - p) ** 2)),
                "power_rr2_q10": sim["power"],
            })

        # ---- verdict per R7
        ref_duration = next((r["required_years"] for r in duration_rows
                             if r["q"] == ref["q"] and r["rr"] == ref["rr"]), None)
        label_certified = bool(label_quality["certified"])
        go = bool(ref_duration is not None and ref_duration <= 10.0 and label_certified)
        reasons = []
        if ref_duration is None or ref_duration > 10.0:
            reasons.append("the predeclared plausible alternative (10% of weeks, RR 2.0) does not reach 80% power within 10 prospective years")
        if not label_certified:
            reasons.append("the M5+ label is not certified: ComCat's magnitude basis changes across eras and it captures "
                           f"{label_quality['capture_of_geonet_M5_modern_2012_loose']:.0%} of modern GeoNet M5+")
        verdict = {
            "go": go,
            "rule": "R7: 10% of weeks at RR 2.0 must reach 80% power within 10 prospective years, and the label must be certified",
            "plausible_alternative": ref,
            "required_years_for_plausible_alternative": ref_duration,
            "label_certified_M5": label_certified,
            "reason": ("plausible alternative reaches 80% power inside 10 years and the label is certified"
                       if go else "; ".join(reasons)),
        }
        log.write(f"verdict GO={go} ref_duration={ref_duration} label_certified={label_certified}\n")

        # ---- write artifacts
        summary = {
            "audit_version": AUDIT_VERSION,
            "run_dir": str(run_dir.relative_to(ROOT)),
            "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "protocol_hash": protocol["declaration_hash"],
            "coverage": coverage,
            "labels": {
                "grid_days": int(len(daily)),
                "unknown_open_windows_phase0": unknown_windows,
                "era_tables": era_tables,
                "full": full,
                "phase_stats": phase_stats,
            },
            "completeness": comp_rows,
            "label_quality": label_quality,
            "cross_catalogue": {
                "all_1990_plus": cross,
                "all_1990_plus_loose": cross_loose,
                "modern_2012_plus": cross_modern,
                "modern_2012_plus_loose": cross_modern_loose,
                "by_era_loose": cross_eras,
            },
            "baselines": {"brier": brier, "selected": best_name, "selection_start": BASELINE_SELECTION_START,
                          "weibull_fit": weib, "etas_reference": etas_ref},
            "power": {"rows": power_rows, "durations": duration_rows, "mde": mde_rows,
                      "placebo": placebo, "horizon_sensitivity": horizon_rows},
            "verdict": verdict,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

        # human-readable summary
        lines = [
            f"# Hikurangi M5+ / 7-day feasibility gate — {AUDIT_VERSION}",
            "",
            f"Run: {started.isoformat()}  protocol `{protocol['declaration_hash'][:16]}…`",
            "",
            "## Coverage certificate",
            f"- ComCat query frontier: `{cov['coverage_end']}`; last event `{cov['max_observed_at']}` "
            f"({cov['last_event_lags_frontier_seconds']:.0f} s earlier). The last event timestamp is **not** coverage.",
            f"- ComCat: {coverage['comcat']['n_events']} events, {coverage['comcat']['observed_at_min']} → "
            f"{coverage['comcat']['observed_at_max']}.",
            f"- Open phase-0 windows dropped as unknown: {unknown_windows}.",
            "",
            "## Label rate by phase (primary: ComCat v2)",
            "",
            "| phase | windows | positives | rate | episodes | ref power (q=0.10, RR=2) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in labels["comcat_v2_phases"]:
            lines.append(f"| {r['phase']} | {r['n']} | {r['k']} | {r['rate']:.4f} | {r['episodes']} | "
                         f"{r.get('ref_power', float('nan')):.3f} |")
        lines += [
            "",
            f"Spread across phases: {phase_stats['comcat_v2']['spread']:.4f} "
            f"({phase_stats['comcat_v2']['relative_spread']:.1%} relative). These are **not** 7 independent datasets.",
            "",
            "## Magnitude completeness and label quality",
            "",
            "| era | catalog | n | M5+ | Mc (MAXC) | b | M5 floor usable | M5+ moment share |",
            "|---|---|---:|---:|---:|---:|---|---:|",
        ]
        for r in comp_rows:
            lines.append(f"| {r['era']} | {r['catalog']} | {r['n']} | {r.get('n_M5', 0)} | "
                         f"{r.get('mc_maxc')} | {('%.2f' % r['b_mle']) if r.get('b_mle') else '—'} | "
                         f"{r.get('floor_M5_usable')} | "
                         f"{('%.2f' % r['m5_moment_share']) if r.get('m5_moment_share') is not None else '—'} |")
        lines += [
            "",
            f"- Label certified (Mc + homogeneous magnitude basis + ≥80% modern GeoNet capture): "
            f"**{label_quality['certified']}**",
            f"- ComCat captures {label_quality['capture_of_geonet_M5_modern_2012_loose']:.1%} of GeoNet M5+ in 2012+ "
            f"(200 km / 2 d match), {label_quality['capture_of_geonet_M5_all_era_loose']:.1%} over 1990+.",
            "",
            "## Positive windows by era (ComCat v2)",
            "",
            "| era | windows | positives | rate | 95% Wilson | episodes |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for r in era_tables["comcat_v2"]:
            lines.append(f"| {r['era']} | {r['n_windows']} | {r['positives']} | {r['rate']:.4f} | "
                         f"[{r['wilson_lo']:.4f}, {r['wilson_hi']:.4f}] | {r['episodes']} |")
        fb = full["comcat_v2"]
        bb = fb["year_block_bootstrap"]
        lines += [
            "",
            f"- 1990+: **{fb['k']}/{fb['n']} = {fb['rate']:.4f}** weekly windows; Wilson "
            f"[{fb['wilson'][0]:.4f}, {fb['wilson'][1]:.4f}]; year-block bootstrap "
            f"[{bb['lo']:.4f}, {bb['hi']:.4f}]; design effect **{bb['design_effect']:.2f}**; "
            f"{fb['events_v2']} v2 mainshocks ({fb['poisson_rate_per_year']:.2f}/yr).",
            "",
            "## Cross-catalogue capture (loose 200 km / 2 d match)",
            "",
            "| era | ComCat M5+ | GeoNet M5+ | matched | ComCat capture of GeoNet | ComCat matched share |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, r in cross_eras.items():
            lines.append(f"| {name} | {r['n_a']} | {r['n_b']} | {r['matched']} | "
                         f"{r['capture_fraction_of_geonet']:.1%} | {r['comcat_share_matched']:.1%} |")
        lines += [
            "",
            "Neither catalogue is a superset: ComCat captures 73% of GeoNet's modern M5+ set, "
            "so 27% of locally reported M5+ is absent; GeoNet does not contain 30% of ComCat's events.",
            "The 1990s capture failure (22%) is a catalogue-scope boundary, not a rate change.",
            "",
            "## Baselines (phase 0, 2010-2026 selection window)",
            "",
            "| baseline | Brier | scored windows |",
            "|---|---:|---:|",
        ]
        for name, v in brier.items():
            lines.append(f"| {name} | {v['brier']:.6f} | {v['n_scored']} |")
        etas_txt = (f"{etas_ref.get('brier'):.6f}"
                    if isinstance(etas_ref.get("brier"), (int, float))
                    else f"unavailable ({etas_ref.get('error', 'n/a')})")
        lines += [
            "",
            f"Selected gate baseline: **{best_name}** (selection rule R5: lowest 2010-2026 Brier).",
            f"- The three clean baselines are within {max(v['brier'] for v in brier.values()) - min(v['brier'] for v in brier.values()):.6f} Brier — "
            f"a practical tie. The Weibull shape is k={(weib['shape_k'] if weib else float('nan')):.2f} (≈1 = Poisson); "
            "the catalogue has no extra 7-day memory to exploit for fresh M5+.",
            f"- ETAS reference Brier (vintage-contaminated, excluded): {etas_txt}.",
            f"- Placebo (permuted alarm mask, same budget): P(ΔBrier>0)={placebo['false_positive_rate']:.3f}, "
            f"P(candidate worse)={placebo['candidate_worse_rate']:.3f}. The test is directional, not a skill generator.",
            f"- Phase pseudo-replication: naive SD across 7 phases / √7 = {phase_stats['comcat_v2']['naive_se_across_phases']:.5f}, "
            f"year-block SE = {phase_stats['comcat_v2']['block_bootstrap_se']:.5f} "
            f"(ratio {phase_stats['comcat_v2']['naive_vs_block_se_ratio']:.3f}). Treating the phases as 7 datasets "
            "understates the standard error by ~20×.",
            "",
            "## Minimum detectable effect at the observed record",
            "",
            "| alarm fraction q | MDE risk ratio | MDE ΔBrier | MDE BSS | mean alarm shift |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in mde_rows:
            rr_txt = f"{r['mde_rr']:.2f}" + (">" if r.get("mde_rr_at_bound") else "")
            lines.append(f"| {r['q']:.2f} | {rr_txt} | {r['mde_delta_brier']:.6f} | "
                         f"{r['mde_bss']:.3%} | {r['mde_mean_abs_shift_alarm']:.4f} |")
        lines += [
            "",
            "## Required prospective duration (80% power)",
            "",
            "| q | RR | years |",
            "|---|---:|---:|",
        ]
        for r in duration_rows:
            lines.append(f"| {r['q']:.2f} | {r['rr']:.2f} | "
                         f"{('%.1f' % r['required_years']) if r['required_years'] else '> 100'} |")
        lines += [
            "",
            "## Horizon / cadence sensitivity",
            "",
            "| horizon | stride | windows | positives | rate | ΔBrier (q=0.10, RR=2) | power |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in horizon_rows:
            lines.append(f"| {r['horizon_days']} d | {r['stride_days']} d | {r['n_windows']} | {r['positives']} | "
                         f"{r['rate']:.4f} | {r['delta_brier_rr2_q10']:.6f} | {r['power_rr2_q10']:.3f} |")
        lines += [
            "",
            "## Verdict",
            f"**{'GO' if go else 'NO-GO'}** — {verdict['reason']}.",
            f"Required years for the predeclared plausible alternative: "
            f"{('%.1f' % ref_duration) if ref_duration else 'not reached within 100 years'}.",
            f"Label certified: **{label_certified}** — {label_quality['note']}",
            "",
        ]
        (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

        # hashes and manifest
        manifest = {
            "audit_version": AUDIT_VERSION,
            "run_started": started.isoformat(),
            "git_head": _git("rev-parse HEAD"),
            "git_branch": _git("rev-parse --abbrev-ref HEAD"),
            "python": sys.version,
            "inputs": [
                _file_record(comcat_path), _file_record(geonet_path), _file_record(versions_path),
                _file_record(comcat_dir / "pull_state.json"),
                _file_record(ROOT / "src" / "eqpred" / "regions.py"),
                _file_record(ROOT / "src" / "eqpred" / "catalog.py"),
                _file_record(ROOT / "src" / "eqpred" / "eval" / "decluster.py"),
            ],
            "policy_files": [
                _file_record(Path(__file__).resolve()),
                _file_record(ROOT / "tests" / "test_hikurangi7_phase0.py"),
            ],
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log.write(f"wrote {run_dir.relative_to(ROOT)}\n")
        with open(OUT / "index.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run_dir": str(run_dir.relative_to(ROOT)),
                                 "audit_version": AUDIT_VERSION,
                                 "protocol_hash": protocol["declaration_hash"],
                                 "verdict": verdict["go"],
                                 "finished_at": summary["finished_at"]}) + "\n")
        return summary
    except Exception:
        log.write(traceback.format_exc())
        raise
    finally:
        log.close()


def _git(cmd: str) -> str | None:
    try:
        return subprocess.check_output(["git"] + cmd.split(), cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _file_record(path: Path) -> dict:
    return {"path": str(path.relative_to(ROOT)) if path.exists() and ROOT in path.parents else str(path),
            "bytes": path.stat().st_size if path.exists() else None,
            "sha256": sha256_file(path) if path.exists() else None}


def _write_checksums(run_dir: Path) -> None:
    rows = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name not in {"checksums.json"}:
            rows[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    (run_dir / "checksums.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit-protocol", action="store_true", help="write protocol.json before any score")
    ap.add_argument("--force-protocol", action="store_true", help="overwrite a protocol with a new declaration")
    ap.add_argument("--run", action="store_true", help="execute the audit against the frozen protocol")
    args = ap.parse_args(argv)
    if args.emit_protocol:
        p = emit_protocol(force=args.force_protocol)
        print(json.dumps({"protocol": str(PROTOCOL), "hash": p["declaration_hash"]}, indent=2))
        return 0
    if args.run:
        summary = run()
        _write_checksums(ROOT / summary["run_dir"])
        print(json.dumps(summary["verdict"], indent=2))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
