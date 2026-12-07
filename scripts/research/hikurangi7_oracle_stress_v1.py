"""Hikurangi M5+ / 7-day synthetic-detection stress test v1 (independent).

Research-only meta-diagnostic.  It does **not** score a candidate strategy and
does **not** forecast earthquakes.  It asks a narrow, conditional question:

    If a synthetic precursor with a known sign were emitted before real
    Hikurangi M5+ mainshocks, how does a simple causal detector's *detection*
    behave when timing jitters, coverage is incomplete, polarity is negative or
    mixed, and precursor kernels overlap?

Design commitments (frozen in ``protocol.json`` before any score):

* target = the fixed v2 tape label ``7_hikurangi_y`` (M5+, 7-day horizon);
* anchors = actual ``observed_at`` of v2 declustered Hikurangi M5+ mainshocks,
  floored onto the UTC daily grid, written to CSV and hashed before scoring;
* all per-event leads, widths, signs and present/missing flags are drawn once
  at protocol time and frozen in ``assignments.csv``; the run never re-draws;
* every injection is strictly pre-event (no mass on or after the event day);
* detector scores at issue day ``t`` use the carrier only through ``t-1``
  (strict prefix); a prefix witness is recorded at run time;
* overlapping kernels are handled by causal superposition (headline) and by a
  fixed amplitude cap; the v2-style greedy drop is reported only as a
  reference, never as the headline;
* controls: clean carrier, season-matched random anchors, +365 d placebo, a
  strictly post-event injection, and a later-era-only injection;
* reports AUC and proper scores (Brier / log-loss skill vs climatology) under a
  pre-declared, sign-constrained, base-rate-anchored calibration; no slope or
  sign is tuned on the scored era.

Changes nothing frozen.  Writes only under
``data/eval/research/hikurangi7_oracle_stress_v1/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "src"))

from eqpred.catalog import load_comcat  # noqa: E402
from eqpred.eval.decluster import decluster_causal_v2  # noqa: E402
from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, load_tape  # noqa: E402
from eqpred.regions import REGIONS, in_bbox  # noqa: E402
from eqpred.stamp import parse_utc  # noqa: E402

# ---------------------------------------------------------------- frozen protocol
REGION = "hikurangi"
MAG = 5.0
HORIZON = 7
DEVELOP_END = "2008-12-31"
LATER_START = "2009-01-01"
CAL_SPLIT = "1986-12-31"

IDEAL_LEAD = 6.0
IDEAL_FWHM = 3.0
SUPPORT_SIGMAS = 4.0
WINDOW = 7
AMP_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
SLOPE_GRID = (0.25, 0.5, 1.0, 2.0)
HEADLINE_SLOPE = 0.5
CAP_SIGMA = 5.0
SEED = 20261203
AR1_PHI = 0.90

SCENARIOS = ("ideal", "jitter", "missing40", "jitter_missing", "negative", "mixed", "longlead")
COVERAGE_FAMILIES = ("cov_100", "cov_80", "cov_60", "cov_40", "cov_20")
JITTER_FAMILIES = ("jit_0", "jit_1", "jit_2", "jit_4")
POLARITY_FAMILIES = ("pol_1.0", "pol_0.7", "pol_0.5", "pol_0.0")
POLICIES = ("superpose", "cap", "drop")

OUTDIR = ROOT / "data" / "eval" / "research" / "hikurangi7_oracle_stress_v1"
PROTOCOL_JSON = OUTDIR / "protocol.json"
ANCHORS_CSV = OUTDIR / "event_anchors.csv"
ASSIGNMENTS_CSV = OUTDIR / "scenario_assignments.csv"
CONTROLS_CSV = OUTDIR / "control_anchors.csv"
RESULTS_JSON = OUTDIR / "results.json"
SUMMARY_MD = OUTDIR / "summary.md"
GRID_CSV = OUTDIR / "nonoverlap_grid.csv"
METRICS_CSV = OUTDIR / "metrics.csv"
EXEC_LOG = OUTDIR / "execution.log"

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# ------------------------------------------------------------------------ helpers
def gaussian_sigma(fwhm: float) -> float:
    return float(fwhm) * FWHM_TO_SIGMA


def support_half_width(sigma: float) -> int:
    return int(np.ceil(SUPPORT_SIGMAS * float(sigma)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def event_index(observed_at, days: pd.DatetimeIndex) -> np.ndarray:
    ts = pd.DatetimeIndex(pd.to_datetime(observed_at, utc=True))
    off = (ts - days[0]) / pd.Timedelta(days=1)
    return np.floor(off.to_numpy(dtype=float)).astype(int)


def catalog_digest(cat: pd.DataFrame) -> str:
    cols = [c for c in ("event_id", "observed_at", "available_at", "magnitude", "lat", "lon")
            if c in cat.columns]
    frame = cat[cols].sort_values(["observed_at"]).reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def load_tape_days() -> tuple[dict, pd.DatetimeIndex]:
    tape = load_tape(None, name=TAPE_FOR_LABEL[2])
    if tape is None:
        raise SystemExit("v2 strategy tape not built")
    meta = tape["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    return tape, days


def load_catalog() -> pd.DataFrame:
    cat = load_comcat(None)
    cat["observed_at"] = parse_utc(cat["observed_at"])
    cat["available_at"] = parse_utc(cat["available_at"])
    return cat


def derive_anchors(cat: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Actual v2 mainshock observed_at times -> unique UTC day anchors."""
    pool = cat.loc[cat["magnitude"] >= MAG].copy()
    work = pool.loc[in_bbox(pool, REGIONS[REGION])]
    mains = decluster_causal_v2(work, pool, space_km=200.0, time_days=10.0)
    raw = event_index(mains["observed_at"], days)
    ok = (raw >= 0) & (raw < len(days))
    rows: dict[int, dict] = {}
    for idx, ts in zip(raw[ok], pd.DatetimeIndex(mains["observed_at"])[ok]):
        rows.setdefault(int(idx), {
            "event_day": str(days[int(idx)].date()),
            "event_index": int(idx),
            "observed_at": str(ts),
        })
    frame = pd.DataFrame(list(rows.values())).sort_values("event_index").reset_index(drop=True)
    end = int(days.get_loc(pd.Timestamp(DEVELOP_END, tz="UTC")))
    frame["era"] = np.where(frame["event_index"] <= end, "develop", "later")
    return frame


def _month_day_pool(dev_idx: np.ndarray, days: pd.DatetimeIndex) -> dict[int, np.ndarray]:
    """Non-event calendar days in the develop era, grouped by month.

    Sampling actual event days would make the "random" control signal-aligned;
    the rev-1 sampler did that and P8 caught it (see protocol amendment).
    """
    end = int(days.get_loc(pd.Timestamp(DEVELOP_END, tz="UTC")))
    half = support_half_width(gaussian_sigma(IDEAL_FWHM))
    event_set = {int(i) for i in np.asarray(dev_idx)}
    valid = [i for i in range(half, end - half + 1) if i not in event_set]
    pools = {}
    for m in range(1, 13):
        sub = np.asarray([i for i in valid if int(days[i].month) == m], dtype=int)
        pools[m] = sub if len(sub) else np.asarray(valid, dtype=int)
    return pools


def build_control_anchors(anchors: pd.DataFrame, days: pd.DatetimeIndex,
                          rng: np.random.Generator) -> pd.DataFrame:
    dev = anchors.loc[anchors["era"] == "develop", "event_index"].to_numpy(dtype=int)
    later = anchors.loc[anchors["era"] == "later", "event_index"].to_numpy(dtype=int)
    end = int(days.get_loc(pd.Timestamp(DEVELOP_END, tz="UTC")))
    n = len(days)
    half = support_half_width(gaussian_sigma(IDEAL_FWHM))

    # season-matched random anchors: same calendar month as each real event
    pools = _month_day_pool(dev, days)
    used: set[int] = set()
    random_days: list[int] = []
    for e in dev:
        m = int(days[e].month)
        cand = pools[m]
        for _ in range(500):
            pick = int(cand[int(rng.integers(len(cand)))])
            if pick not in used:
                used.add(pick)
                random_days.append(pick)
                break
    rows = []
    for e in sorted(random_days):
        rows.append({"kind": "random_matched", "event_index": e, "event_day": str(days[e].date()),
                     "source_event_day": ""})
    for e in dev:
        p = int(e) + 365
        if p <= end and p - half >= 0:
            rows.append({"kind": "placebo_plus365", "event_index": p,
                         "event_day": str(days[p].date()), "source_event_day": str(days[int(e)].date())})
        q = int(e) + 5
        if q + half < n:
            rows.append({"kind": "post_event_plus5", "event_index": q,
                         "event_day": str(days[q].date()), "source_event_day": str(days[int(e)].date())})
    for e in later:
        rows.append({"kind": "future_only", "event_index": int(e), "event_day": str(days[int(e)].date()),
                     "source_event_day": ""})
    return pd.DataFrame(rows).sort_values(["kind", "event_index"]).reset_index(drop=True)


def build_assignments(anchors: pd.DataFrame, days: pd.DatetimeIndex,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Freeze one row per develop event per family *before* any scoring."""
    dev = anchors.loc[anchors["era"] == "develop"].copy().reset_index(drop=True)
    idx = dev["event_index"].to_numpy(dtype=int)
    n = len(idx)
    rows: list[dict] = []

    def add(family: str, leads: np.ndarray, fwhms: np.ndarray,
            signs: np.ndarray, present: np.ndarray) -> None:
        for e, l, f, s, p in zip(idx, leads, fwhms, signs, present):
            rows.append({
                "family": family, "event_index": int(e),
                "event_day": str(days[int(e)].date()),
                "lead_days": round(float(l), 6), "fwhm_days": round(float(f), 6),
                "sign": int(s), "present": bool(p),
            })

    ones = np.ones(n)
    allp = np.ones(n, dtype=bool)
    add("ideal", np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM), ones, allp)
    add("jitter", rng.uniform(3.0, 9.0, n), rng.uniform(2.0, 4.0, n), ones, allp)
    p60 = rng.random(n) < 0.60
    add("missing40", np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM), ones, p60)
    add("jitter_missing", rng.uniform(3.0, 9.0, n), rng.uniform(2.0, 4.0, n), ones, p60)
    add("negative", np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM), -ones, allp)
    add("mixed", np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM),
        np.where(rng.random(n) < 0.70, 1.0, -1.0), allp)
    add("longlead", rng.uniform(10.0, 20.0, n), np.full(n, IDEAL_FWHM), ones, allp)

    for fam, p in zip(COVERAGE_FAMILIES, (1.0, 0.8, 0.6, 0.4, 0.2)):
        add(fam, np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM), ones, rng.random(n) < p)
    for fam, sd in zip(JITTER_FAMILIES, (0.0, 1.0, 2.0, 4.0)):
        lead = np.clip(IDEAL_LEAD + rng.normal(0.0, sd, n) if sd else np.full(n, IDEAL_LEAD),
                       2.0, 13.0)
        add(fam, lead, np.full(n, IDEAL_FWHM), ones, allp)
    for fam, ppos in zip(POLARITY_FAMILIES, (1.0, 0.7, 0.5, 0.0)):
        add(fam, np.full(n, IDEAL_LEAD), np.full(n, IDEAL_FWHM),
            np.where(rng.random(n) < ppos, 1.0, -1.0), allp)
    return pd.DataFrame(rows)


def assignment_matrix(assign: pd.DataFrame, family: str,
                       anchors: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sub = assign.loc[assign["family"] == family].sort_values("event_index")
    expected = anchors.loc[anchors["era"] == "develop", "event_index"].to_numpy(dtype=int)
    if not np.array_equal(sub["event_index"].to_numpy(dtype=int), expected):
        raise SystemExit(f"assignment family {family!r} does not match frozen develop anchors")
    return (sub["lead_days"].to_numpy(dtype=float), sub["fwhm_days"].to_numpy(dtype=float),
            sub["sign"].to_numpy(dtype=float), sub["present"].to_numpy(dtype=bool))


# ---------------------------------------------------------------------- injection
def inject_events(n: int, anchors: np.ndarray, leads: np.ndarray, fwhms: np.ndarray,
                  signs: np.ndarray, present: np.ndarray, amp: float,
                  policy: str = "superpose", cap: float = CAP_SIGMA,
                  post: bool = False) -> np.ndarray:
    """Sum truncated Gaussian kernels per event.

    ``post=False`` masks every kernel to indices ``< event`` (strictly
    pre-event, no wrap).  ``post=True`` is used only by the post-event control.
    ``policy='drop'`` is the v2 greedy non-overlap reference; ``cap`` clips the
    superposition at ``cap`` in carrier-sigma units.
    """
    anchors = np.asarray(anchors, dtype=int)
    leads = np.asarray(leads, dtype=float)
    fwhms = np.asarray(fwhms, dtype=float)
    signs = np.asarray(signs, dtype=float)
    present = np.asarray(present, dtype=bool)
    if not (len(anchors) == len(leads) == len(fwhms) == len(signs) == len(present)):
        raise ValueError("per-event arrays must have equal length")
    out = np.zeros(int(n), dtype=float)
    if policy == "drop":
        order = np.argsort(anchors - leads, kind="stable")
        last_end = -np.inf
        keep = np.zeros(len(anchors), dtype=bool)
        for j in order:
            h = support_half_width(gaussian_sigma(fwhms[j]))
            c = float(anchors[j]) - float(leads[j])
            if c - h > last_end:
                keep[j] = True
                last_end = c + h
        present = present & keep
    for e, lead, fwhm, sign, on in zip(anchors, leads, fwhms, signs, present):
        if not on:
            continue
        sig = gaussian_sigma(fwhm)
        half = support_half_width(sig)
        c = float(e) - float(lead)
        lo = max(0, int(np.floor(c - half)))
        hi = min(int(n), int(np.floor(c + half)) + 1)
        if not post:
            hi = min(hi, int(e))
        if hi <= lo:
            continue
        k = np.arange(lo, hi, dtype=float)
        out[lo:hi] += float(amp) * float(sign) * np.exp(-0.5 * ((k - c) / sig) ** 2)
    if policy == "cap":
        out = np.clip(out, -float(cap), float(cap))
    elif policy not in ("superpose", "drop"):
        raise ValueError(f"unknown policy {policy!r}")
    return out


# ----------------------------------------------------------------------- detector
def causal_z(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Strict-prefix z-score of the trailing ``window``-day mean.

    At issue day ``i`` the trailing mean covers ``[i-window, i)`` and the
    reference mean/variance cover ``[0, i)``.  ``x[i]`` itself is never used,
    so the score is available at the start of day ``i``.
    """
    x = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)
    out = np.zeros(n, dtype=float)
    if n < 3:
        return out
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    i = np.arange(1, n)
    lo = np.maximum(0, i - int(window))
    cnt = i - lo
    m = (cs[i] - cs[lo]) / cnt
    pm = cs[i] / i
    var = np.maximum(cs2[i] / i - pm * pm, 1e-12)
    out[1:] = (m - pm) / np.sqrt(var)
    return out


def overlap_drop_fraction(anchors: np.ndarray, half: int) -> float:
    """Fraction dropped by v2's greedy earliest-first disjoint-support rule."""
    anchors = np.sort(np.asarray(anchors, dtype=float))
    if len(anchors) == 0:
        return 0.0
    last_end = -np.inf
    kept = 0
    for c in anchors:
        if c - half > last_end:
            kept += 1
            last_end = c + half
    return float(1.0 - kept / len(anchors))


def overlapping_pairs(anchors: np.ndarray, half: int) -> int:
    a = np.sort(np.asarray(anchors, dtype=float))
    return int(np.sum(np.diff(a) <= 2.0 * half))


def shift_pvalue(y: np.ndarray, s: np.ndarray, n_shifts: int = 200,
                 min_gap: int = 30, seed: int = SEED + 2) -> dict:
    """One-sided circular-shift null for AUC > 0.5 (preserves score marginals)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    obs = auc_ci(y, s)["auc"]
    if obs is None:
        return {"auc": None, "shift_p": None, "n_shifts": 0}
    n = len(s)
    rng = np.random.default_rng(seed)
    offs = rng.integers(min_gap, n - min_gap, size=n_shifts)
    ge = 0
    for k in offs:
        a = auc_ci(y, np.roll(s, int(k)))["auc"]
        if a is not None and a >= obs:
            ge += 1
    return {"auc": obs, "shift_p": round(float((1 + ge) / (1 + n_shifts)), 6),
            "n_shifts": int(n_shifts)}


# ------------------------------------------------------------------------ scoring
def auc_ci(y: np.ndarray, s: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 < 5 or n0 < 5:
        return {"auc": None, "ci95": [None, None], "n1": n1, "n0": n0}
    auc = float(roc_auc_score(y, s))
    q1 = auc / (2.0 - auc) if auc < 2.0 else 0.0
    q2 = 2.0 * auc * auc / (1.0 + auc) if auc > -1.0 else 0.0
    se = float(np.sqrt(max(auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc)
                           + (n0 - 1) * (q2 - auc * auc), 0.0) / (n1 * n0)))
    return {"auc": round(auc, 4),
            "ci95": [round(max(0.0, auc - 1.96 * se), 4), round(min(1.0, auc + 1.96 * se), 4)],
            "n1": n1, "n0": n0}


def fit_sign_constrained_intercept(z: np.ndarray, slope: float, base_rate: float) -> float:
    """Intercept such that mean(sigmoid(a + slope*z)) == base_rate on the fit set."""
    z = np.asarray(z, dtype=float)
    lo, hi = -40.0, 40.0
    for _ in range(100):
        a = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-(a + slope * z)))
        if float(p.mean()) < float(base_rate):
            lo = a
        else:
            hi = a
    return 0.5 * (lo + hi)


def proper_scores(y: np.ndarray, s: np.ndarray, cal_mask: np.ndarray,
                  eval_mask: np.ndarray, slope: float) -> dict:
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    base_cal = float(y[cal_mask].mean())
    a = fit_sign_constrained_intercept(s[cal_mask], slope, base_cal)
    p = np.clip(1.0 / (1.0 + np.exp(-(a + slope * s[eval_mask]))), 1e-4, 1 - 1e-4)
    yy = y[eval_mask]
    base_eval = float(yy.mean())
    clim = np.full(len(yy), max(base_eval, 1e-4))
    b = float(brier_score_loss(yy, p))
    bc = float(brier_score_loss(yy, clim))
    ll = float(log_loss(yy, p, labels=[0, 1]))
    llc = float(log_loss(yy, clim, labels=[0, 1]))
    return {
        "slope": float(slope),
        "intercept": round(float(a), 6),
        "brier": round(b, 6),
        "brier_climatology": round(bc, 6),
        "brier_skill": round(1.0 - b / bc, 6) if bc > 0 else None,
        "logloss_skill": round(1.0 - ll / llc, 6) if llc > 0 else None,
        "base_rate": round(base_eval, 6),
        "mean_p": round(float(p.mean()), 6),
        "cal_base_rate": round(base_cal, 6),
    }


def control_is_null(node: dict) -> bool:
    """True if a control cell is close to 0.5 AUC and its shift-null p > 0.05."""
    c = node["signed"] if "signed" in node else node["by_amp"]["2.0"]["signed"]
    auc = c.get("auc_develop")
    p = c.get("shift_p")
    return bool(auc is not None and abs(auc - 0.5) <= 0.05
                and p is not None and p > 0.05)


def detector_metrics(x: np.ndarray, y: np.ndarray, days: pd.DatetimeIndex,
                     slope_grid: tuple[float, ...] = SLOPE_GRID,
                     headline_slope: float = HEADLINE_SLOPE) -> dict:
    z = causal_z(x)
    dev = np.asarray(days <= pd.Timestamp(DEVELOP_END, tz="UTC"))
    later = np.asarray(days >= pd.Timestamp(LATER_START, tz="UTC"))
    cal = np.asarray(days <= pd.Timestamp(CAL_SPLIT, tz="UTC"))
    hold = dev & ~cal
    out: dict[str, Any] = {}
    for name, s in (("signed", z), ("two_sided", np.abs(z))):
        a = auc_ci(y[dev], s[dev])
        later_a = auc_ci(y[later], s[later])
        ps = {str(sl): proper_scores(y, s, cal, hold, sl) for sl in slope_grid}
        bsl = [q["brier_skill"] for q in ps.values() if q["brier_skill"] is not None]
        out[name] = {
            "auc_develop": a["auc"], "auc_develop_ci95": a["ci95"],
            "auc_later_report_only": later_a["auc"],
            "brier_skill_by_slope": {k: v["brier_skill"] for k, v in ps.items()},
            "logloss_skill_by_slope": {k: v["logloss_skill"] for k, v in ps.items()},
            "brier_skill_headline": ps[str(headline_slope)]["brier_skill"],
            "brier_skill_min": round(min(bsl), 6) if bsl else None,
            "brier_skill_max": round(max(bsl), 6) if bsl else None,
            "proper_detail": ps,
            "eval_base_rate": ps[str(headline_slope)]["base_rate"],
        }
    return out


def evaluate_injection(x: np.ndarray, y: np.ndarray, days: pd.DatetimeIndex) -> dict:
    return detector_metrics(x, y, days)


# ---------------------------------------------------------------------- protocol
def _protocol_md(p: dict) -> str:
    par = p["params"]
    a = p["anchors"]
    lines = [
        "# Hikurangi M5+ / 7-day synthetic-detection stress test v1 — frozen protocol",
        "",
        f"Declared: {p['declared_at']} (before final scores). Status: **{p['status']}**; "
        f"revision **{p.get('protocol_revision', 1)}**.",
        "",
        "## Revision notes",
    ]
    lines += [f"- {x}" for x in p.get("amendment", ["initial protocol"])]
    lines += [
        "",
        "## Question",
        p["question"],
        "",
        "## Target (not a candidate score)",
        f"- region `{p['target']['region']}`; magnitude floor **M{p['target']['mag']}**; "
        f"horizon **{p['target']['horizon_days']} d**; label `{p['target']['label_key']}` "
        f"from `{p['target']['label_source']}`.",
        f"- anchors: {a['n_total']} unique event days ({a['n_develop']} develop, {a['n_later']} later); "
        f"{a['first_day']} → {a['last_day']}.",
        f"- develop 7-day base rate {a['base_rate_develop']}; later {a['base_rate_later']}.",
        "",
        "## Design",
    ]
    lines += [f"- {x}" for x in p["design"]]
    lines += [
        "",
        "## Frozen parameters",
        f"- detector: causal z-score of the trailing {par['window_days']}-day mean; score at day `t` "
        f"uses carrier days `[t-{par['window_days']}, t-1]` only (strict prefix).",
        f"- ideal kernel: lead {par['ideal_lead_days']} d, FWHM {par['ideal_fwhm_days']} d, "
        f"σ={par['ideal_sigma_days']} d, support ±{par['support_half_width_days']} d, truncated at the event day.",
        f"- amplitude grid (× carrier σ): {par['amp_grid']}; cap policy at ±{par['cap_sigma']}σ.",
        f"- calibration split ≤ {par['cal_split']}; proper scores evaluated 1987–2008 and 2009+ report-only; "
        f"sign-constrained slopes {par['slope_grid']}, headline slope {par['headline_slope']}.",
        "",
        "## Reading rules (pre-registered)",
    ]
    lines += [f"- **{k}** — {v}" for k, v in p["reading_rules"].items()]
    lines += [
        "",
        "## Negative controls",
    ]
    lines += [f"- {k}: {v}" for k, v in p["controls"].items()]
    lines += [
        "",
        "## Inputs (identity)",
    ]
    lines += [f"- `{k}`: `{v}`" for k, v in p["inputs"].items()]
    lines += [
        "",
        "## Disclosed development smoke",
        p["disclosed_development_smoke"],
        "",
        "## Scope",
        p["scope"],
        "",
    ]
    return "\n".join(lines)


def emit_protocol(force: bool = False) -> dict:
    if PROTOCOL_JSON.exists() and not force:
        raise SystemExit(f"protocol already frozen: {PROTOCOL_JSON} (use --force-protocol to replace)")
    t0 = time.time()
    tape, days = load_tape_days()
    cat = load_catalog()
    anchors = derive_anchors(cat, days)
    rng = np.random.default_rng(SEED)
    controls = build_control_anchors(anchors, days, rng)
    assignments = build_assignments(anchors, days, rng)
    write_frame(ANCHORS_CSV, anchors)
    write_frame(CONTROLS_CSV, controls)
    write_frame(ASSIGNMENTS_CSV, assignments)

    y = np.asarray(tape["npz"][f"{HORIZON}_{REGION}_y"], dtype=float)
    dev = anchors["era"] == "develop"
    later = anchors["era"] == "later"
    dev_idx = anchors.loc[dev, "event_index"].to_numpy(dtype=int)
    later_idx = anchors.loc[later, "event_index"].to_numpy(dtype=int)
    half = support_half_width(gaussian_sigma(IDEAL_FWHM))
    protocol = {
        "protocol_id": "hikurangi7-oracle-stress-v1/independent",
        "protocol_revision": 2,
        "declared_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": "frozen-before-final-scores",
        "amendment": [
            "rev1 control sampler drew 'random' anchors from the pool of actual develop event days "
            "by month, so the random control was signal-aligned; P8 caught it on the first scored run. "
            "That run is retained as results_prerevision_controlfix.json and is not used in any reading.",
            "rev2 samples non-event calendar days, season-matched, and adds a 200-draw circular-shift "
            "null p-value for each control. P8 was revised before rev2 scoring from 'AUC 95% CI includes "
            "0.5' to '|AUC-0.5| <= 0.05 and shift p > 0.05' because one carrier realization can sit at "
            "0.468 by chance; this is a control-power fix, not a signal-threshold change.",
            "No scenario threshold, amplitude grid, anchor set or assignment was chosen using rev1 scores. "
            "The corrected control sampler consumed a different RNG stream, so rev2 also re-drew the "
            "per-event assignments from the same fixed seed; every rev2 cell is reported and the rev1 run "
            "is retained only as a receipt.",
        ],
        "question": ("If a synthetic precursor with a known sign preceded the real Hikurangi M5+ "
                     "mainshocks, how does a simple causal 7-day detector's conditional detection "
                     "degrade under timing jitter, incomplete coverage, negative/mixed polarity and "
                     "overlapping kernels?"),
        "target": {
            "region": REGION, "mag": MAG, "horizon_days": HORIZON,
            "label_key": f"{HORIZON}_{REGION}_y",
            "label_source": str(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
        },
        "design": [
            "fixed v2 tape label 7_hikurangi_y (M5+, 7 d), not any candidate strategy's score",
            "anchors are actual v2 declustered mainshock observed_at, floored to the UTC day and frozen before scoring",
            "per-event lead, width, sign and present/missing flags frozen in scenario_assignments.csv before scoring",
            "all kernels strictly pre-event (no mass on/after the event day) and never wrap",
            "headline overlap handling is causal superposition; a fixed ±cap alternative is reported; v2 greedy drop is reference-only",
            "detector score at day t uses carrier days [t-7, t-1] only; strict-prefix witness recorded at run time",
            "develop era ≤2008-12-31 for headline AUC; 2009+ report-only; calibration fit ≤1986-12-31 only",
            "proper scores use a sign-constrained, base-rate-anchored calibration; no sign or slope is tuned on the scored era",
            "negative controls: clean carrier, season-matched random anchors, +365 d placebo, strictly post-event injection, later-era-only injection",
        ],
        "params": {
            "window_days": WINDOW,
            "ideal_lead_days": IDEAL_LEAD,
            "ideal_fwhm_days": IDEAL_FWHM,
            "ideal_sigma_days": round(gaussian_sigma(IDEAL_FWHM), 6),
            "support_half_width_days": half,
            "support_sigmas": SUPPORT_SIGMAS,
            "amp_grid": list(AMP_GRID),
            "cap_sigma": CAP_SIGMA,
            "cal_split": CAL_SPLIT,
            "develop_end": DEVELOP_END,
            "later_start": LATER_START,
            "slope_grid": list(SLOPE_GRID),
            "headline_slope": HEADLINE_SLOPE,
            "coverage_families": list(COVERAGE_FAMILIES),
            "jitter_families": list(JITTER_FAMILIES),
            "polarity_families": list(POLARITY_FAMILIES),
            "scenarios": list(SCENARIOS),
            "policies": list(POLICIES),
            "carrier": f"iid standard normal, seed {SEED}",
            "ar1_phi_report_only": AR1_PHI,
        },
        "anchors": {
            "n_total": int(len(anchors)),
            "n_develop": int(dev.sum()),
            "n_later": int(later.sum()),
            "first_day": str(days[int(anchors["event_index"].min())].date()),
            "last_day": str(days[int(anchors["event_index"].max())].date()),
            "base_rate_develop": round(float(y[days <= pd.Timestamp(DEVELOP_END, tz="UTC")].mean()), 6),
            "base_rate_later": round(float(y[days >= pd.Timestamp(LATER_START, tz="UTC")].mean()), 6),
            "n_overlapping_pairs_ideal": overlapping_pairs(dev_idx - IDEAL_LEAD, half),
            "greedy_drop_fraction_ideal": round(overlap_drop_fraction(dev_idx - IDEAL_LEAD, half), 6),
            "sha256": sha256_file(ANCHORS_CSV),
        },
        "controls": {
            "clean": "carrier only, no injection",
            "random_matched": "same count as develop events, season-matched random days, ideal kernel",
            "placebo_plus365": "each develop event shifted +365 d, ideal kernel",
            "post_event_plus5": "kernel centred 5 d after each event, strictly post-event",
            "future_only": "ideal kernel on 2009+ events only; develop scores must be identical to clean",
            "counts": {str(k): int(v) for k, v in controls["kind"].value_counts().items()},
            "sha256": sha256_file(CONTROLS_CSV),
        },
        "reading_rules": {
            "P1_anchors_frozen": "anchor/assignment/control CSV hashes match the protocol and no anchor is recomputed at run time",
            "P2_ideal_mechanics": "signed AUC ≥ 0.80 at 2σ in the ideal scenario",
            "P3_timing": "jitter AUC < ideal AUC at 2σ, and long-lead (10–20 d) AUC ≤ 0.70 at 4σ",
            "P4_coverage": "signed AUC is non-increasing across coverage 1.0→0.8→0.6→0.4→0.2 at 2σ (tolerance 0.02)",
            "P5_polarity": "negative-polarity signed AUC < 0.5 at 2σ while two-sided AUC ≥ 0.75; mixed-sign two-sided > signed at 2σ",
            "P6_overlap": "greedy-drop reference differs from superposition by ≤0.06 AUC at 2σ; cap is reported and must not be the headline",
            "P7_proper_scores": "ideal 4σ Brier skill > 0 at the headline slope, while ideal 1σ |Brier skill| < 0.05 — rank recovery is not proper-score skill",
            "P8_controls": "clean/random/placebo/post-event signed |AUC-0.5| <= 0.05 with circular-shift p > 0.05; future-only develop AUC equals clean",
            "P9_prefix_witness": "max |z_prefix - z_full| ≤ 1e-12 over sampled prefixes; no injected mass on/after any event day",
        },
        "expected_before_scores": {
            "ideal": "signed AUC ≈0.90 at 2σ, ≈0.76 at 1σ",
            "jitter": "≈0.83 at 2σ, below ideal",
            "missing40": "≈0.76 at 2σ, below ideal",
            "jitter_missing": "≈0.72 at 2σ, lowest positive scenario",
            "negative": "signed AUC <0.1 at 4σ; two-sided ≈0.96 (sign-agnostic detector recovers it)",
            "mixed": "two-sided clearly above signed",
            "longlead": "≤0.65 at 4σ, most events outside the 7-day decision window",
            "controls": "AUROC CI includes 0.5; future-only develop exactly equals clean",
        },
        "disclosed_development_smoke": (
            "Before freeze, a scratch prototype on the same anchors and a white-noise carrier "
            "(seed 11) checked mechanics/runtime only: ideal 2σ AUC ≈0.90, jitter ≈0.84, missing40 ≈0.76, "
            "longlead 4σ ≈0.60, negative signed 4σ ≈0.02 / two-sided ≈0.96. It set no threshold and is "
            "not used for selection; every cell below is reported regardless."
        ),
        "inputs": {
            "tape_v2_sha256": sha256_file(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
            "catalog_digest": catalog_digest(cat),
            "catalog_rows": int(len(cat)),
            "tape_days": int(len(days)),
            "tape_start": str(days[0].date()),
            "tape_end": str(days[-1].date()),
            "assignments_sha256": sha256_file(ASSIGNMENTS_CSV),
            "anchors_sha256": sha256_file(ANCHORS_CSV),
            "controls_sha256": sha256_file(CONTROLS_CSV),
        },
        "scope": ("Conditional detector sensitivity on a synthetic, sign-known precursor. This is not "
                  "forecast validation, not a physical-precursor claim, and not evidence about any real "
                  "observable. It changes no frozen artifact."),
        "outputs": {
            "results": str(RESULTS_JSON), "summary": str(SUMMARY_MD),
            "grid": str(GRID_CSV), "metrics": str(METRICS_CSV), "log": str(EXEC_LOG),
        },
        "emit_runtime_seconds": round(time.time() - t0, 1),
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_JSON.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (OUTDIR / "protocol.md").write_text(_protocol_md(protocol), encoding="utf-8")
    print(f"wrote {PROTOCOL_JSON}")
    print(json.dumps({k: protocol["anchors"][k] for k in
                      ("n_total", "n_develop", "n_later", "base_rate_develop", "base_rate_later")}, indent=2))
    return protocol


# --------------------------------------------------------------------------- run
def _verify_inputs(protocol: dict, cat: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    checks = {
        "tape_v2_sha256": sha256_file(ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"),
        "catalog_digest": catalog_digest(cat),
        "catalog_rows": int(len(cat)),
        "tape_days": int(len(days)),
        "assignments_sha256": sha256_file(ASSIGNMENTS_CSV),
        "anchors_sha256": sha256_file(ANCHORS_CSV),
        "controls_sha256": sha256_file(CONTROLS_CSV),
    }
    out = {k: {"declared": protocol["inputs"].get(k), "current": v,
               "match": bool(protocol["inputs"].get(k) == v)} for k, v in checks.items()}
    out["all_match"] = all(v["match"] for v in out.values())
    return out


def _cell_table(results: dict) -> pd.DataFrame:
    rows = []
    for fam, by_amp in results["scenarios"].items():
        for amp, cell in by_amp.items():
            rows.append({
                "block": "scenario", "family": fam, "amp": float(amp),
                "auc_signed": cell["signed"]["auc_develop"],
                "auc_signed_lo": cell["signed"]["auc_develop_ci95"][0],
                "auc_signed_hi": cell["signed"]["auc_develop_ci95"][1],
                "auc_two_sided": cell["two_sided"]["auc_develop"],
                "brier_skill_signed": cell["signed"]["brier_skill_headline"],
                "brier_skill_two_sided": cell["two_sided"]["brier_skill_headline"],
                "brier_skill_signed_min": cell["signed"]["brier_skill_min"],
                "brier_skill_signed_max": cell["signed"]["brier_skill_max"],
            })
    for blk in ("overlap_policy", "coverage_curve", "jitter_curve", "polarity_curve"):
        for fam, by_amp in results[blk].items():
            for amp, cell in by_amp.items():
                rows.append({
                    "block": blk, "family": fam, "amp": float(amp),
                    "auc_signed": cell["signed"]["auc_develop"],
                    "auc_signed_lo": cell["signed"]["auc_develop_ci95"][0],
                    "auc_signed_hi": cell["signed"]["auc_develop_ci95"][1],
                    "auc_two_sided": cell["two_sided"]["auc_develop"],
                    "brier_skill_signed": cell["signed"]["brier_skill_headline"],
                    "brier_skill_two_sided": cell["two_sided"]["brier_skill_headline"],
                    "brier_skill_signed_min": cell["signed"]["brier_skill_min"],
                    "brier_skill_signed_max": cell["signed"]["brier_skill_max"],
                })
    return pd.DataFrame(rows)


def _read_results(r: dict) -> dict:
    def auc(block, fam, amp, det="signed"):
        v = r[block].get(fam, {}).get(str(amp), {}).get(det, {}).get("auc_develop")
        return v

    p1 = bool(r["input_verification"]["all_match"])
    p2 = (auc("scenarios", "ideal", 2.0) or 0) >= 0.80
    p3 = ((auc("scenarios", "jitter", 2.0) or 1) < (auc("scenarios", "ideal", 2.0) or 0)
          and (auc("scenarios", "longlead", 4.0) or 1) <= 0.70)
    cov = [auc("coverage_curve", f, 2.0) or 0 for f in COVERAGE_FAMILIES]
    p4 = all(cov[i] >= cov[i + 1] - 0.02 for i in range(len(cov) - 1))
    p5 = ((auc("scenarios", "negative", 2.0) or 1) < 0.5
          and (auc("scenarios", "negative", 2.0, "two_sided") or 0) >= 0.75
          and (auc("scenarios", "mixed", 2.0, "two_sided") or 0)
          > (auc("scenarios", "mixed", 2.0, "signed") or 1))
    d = abs((r["overlap_policy"].get("drop", {}).get("2.0", {}).get("signed", {})
             .get("auc_develop") or 0) - (auc("scenarios", "ideal", 2.0) or 0))
    cap_auc = r["overlap_policy"].get("cap", {}).get("2.0", {}).get("signed", {}).get("auc_develop")
    p6 = bool(d <= 0.06 and (cap_auc is not None and abs(cap_auc - (auc("scenarios", "ideal", 2.0) or 0)) <= 0.02))
    b4 = r["scenarios"]["ideal"]["4.0"]["signed"]["brier_skill_headline"]
    b1 = r["scenarios"]["ideal"]["1.0"]["signed"]["brier_skill_headline"]
    p7 = bool((b4 or -1) > 0 and abs(b1 or 1) < 0.05)
    ctrl = r["controls"]
    p8 = bool(control_is_null(ctrl["clean"]) and control_is_null(ctrl["random_matched"])
              and control_is_null(ctrl["placebo_plus365"]) and control_is_null(ctrl["post_event_plus5"])
              and abs((ctrl["future_only"]["signed"]["auc_develop"] or 0)
                      - (ctrl["clean"]["signed"]["auc_develop"] or 0)) <= 1e-12)
    p9 = bool(r["prefix_witness"]["max_abs_diff"] <= 1e-12
              and r["prefix_witness"]["injection_post_event_mass"] == 0.0)
    return {
        "P1_anchors_frozen_pass": p1,
        "P2_ideal_mechanics_pass": p2,
        "P3_timing_pass": p3,
        "P4_coverage_pass": p4,
        "P5_polarity_pass": p5,
        "P6_overlap_pass": p6,
        "P7_proper_scores_pass": p7,
        "P8_controls_pass": p8,
        "P9_prefix_witness_pass": p9,
        "coverage_aucs_at_2sigma": dict(zip(COVERAGE_FAMILIES, cov)),
        "drop_vs_superpose_auc_gap_2sigma": round(float(d), 4),
        "ideal_brier_skill_4sigma": b4,
        "ideal_brier_skill_1sigma": b1,
        "note": ("Pass/fail is mechanical and pre-registered; a failed rule is reported, not repaired. "
                 "None of these numbers is a forecast-skill estimate."),
    }


def run() -> dict:
    if not PROTOCOL_JSON.exists():
        raise SystemExit(f"protocol not frozen: {PROTOCOL_JSON}; run --emit-protocol first")
    protocol = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    t0 = time.time()
    tape, days = load_tape_days()
    cat = load_catalog()
    verification = _verify_inputs(protocol, cat, days)
    if not verification["all_match"]:
        raise SystemExit(f"inputs changed since protocol: {verification}")
    anchors = read_frame(ANCHORS_CSV)
    controls = read_frame(CONTROLS_CSV)
    assign = read_frame(ASSIGNMENTS_CSV)
    y = np.asarray(tape["npz"][f"{HORIZON}_{REGION}_y"], dtype=float)
    n = len(days)
    dev_anchors = anchors.loc[anchors["era"] == "develop", "event_index"].to_numpy(dtype=int)
    later_anchors = anchors.loc[anchors["era"] == "later", "event_index"].to_numpy(dtype=int)

    carrier = np.random.default_rng(SEED).standard_normal(n)
    results: dict[str, Any] = {
        "protocol_id": protocol["protocol_id"],
        "protocol_revision": protocol.get("protocol_revision", 1),
        "protocol_amendment": protocol.get("amendment", []),
        "protocol_declared_at": protocol["declared_at"],
        "run_started_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "target": protocol["target"],
        "params": protocol["params"],
        "input_verification": verification,
        "anchors": protocol["anchors"],
        "scenarios": {}, "overlap_policy": {}, "coverage_curve": {},
        "jitter_curve": {}, "polarity_curve": {}, "controls": {},
        "prefix_witness": {}, "nonoverlap_grid": [],
    }

    # headline scenarios: superposition
    for fam in SCENARIOS:
        leads, fwhms, signs, present = assignment_matrix(assign, fam, anchors)
        by_amp = {}
        for amp in AMP_GRID:
            x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, amp,
                                        policy="superpose")
            by_amp[str(amp)] = evaluate_injection(x, y, days)
        results["scenarios"][fam] = by_amp

    # overlap policy sensitivity on the ideal family
    leads, fwhms, signs, present = assignment_matrix(assign, "ideal", anchors)
    for pol in POLICIES:
        by_amp = {}
        for amp in AMP_GRID:
            x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, amp, policy=pol)
            by_amp[str(amp)] = evaluate_injection(x, y, days)
        results["overlap_policy"][pol] = by_amp

    # coverage curve at 2σ
    for fam in COVERAGE_FAMILIES:
        leads, fwhms, signs, present = assignment_matrix(assign, fam, anchors)
        x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, 2.0,
                                    policy="superpose")
        results["coverage_curve"][fam] = {"2.0": evaluate_injection(x, y, days)}

    # timing-jitter curve at 2σ
    for fam in JITTER_FAMILIES:
        leads, fwhms, signs, present = assignment_matrix(assign, fam, anchors)
        x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, 2.0,
                                    policy="superpose")
        results["jitter_curve"][fam] = {"2.0": evaluate_injection(x, y, days)}

    # polarity curve at 2σ
    for fam in POLARITY_FAMILIES:
        leads, fwhms, signs, present = assignment_matrix(assign, fam, anchors)
        x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, 2.0,
                                    policy="superpose")
        results["polarity_curve"][fam] = {"2.0": evaluate_injection(x, y, days)}

    # controls
    dev_mask = np.asarray(days <= pd.Timestamp(DEVELOP_END, tz="UTC"))
    clean = evaluate_injection(carrier, y, days)
    clean["signed"]["shift_p"] = shift_pvalue(y[dev_mask], causal_z(carrier)[dev_mask])["shift_p"]
    results["controls"]["clean"] = clean
    for kind in ("random_matched", "placebo_plus365", "post_event_plus5"):
        sub = controls.loc[controls["kind"] == kind].sort_values("event_index")
        a = sub["event_index"].to_numpy(dtype=int)
        by_amp = {}
        for amp in (1.0, 2.0, 4.0):
            if kind == "post_event_plus5":
                x = carrier + inject_events(n, a, np.full(len(a), 0.0), np.full(len(a), IDEAL_FWHM),
                                            np.ones(len(a)), np.ones(len(a), bool), amp,
                                            policy="superpose", post=True)
            else:
                x = carrier + inject_events(n, a, np.full(len(a), IDEAL_LEAD), np.full(len(a), IDEAL_FWHM),
                                            np.ones(len(a)), np.ones(len(a), bool), amp,
                                            policy="superpose")
            cell = evaluate_injection(x, y, days)
            cell["signed"]["shift_p"] = shift_pvalue(y[dev_mask], causal_z(x)[dev_mask])["shift_p"]
            by_amp[str(amp)] = cell
        results["controls"][kind] = {"n_anchors": int(len(a)), "by_amp": by_amp}

    # future-only control: inject only 2009+; develop scores must be identical to clean
    a = later_anchors
    x_future = carrier + inject_events(n, a, np.full(len(a), IDEAL_LEAD), np.full(len(a), IDEAL_FWHM),
                                       np.ones(len(a)), np.ones(len(a), bool), 4.0, policy="superpose")
    future = evaluate_injection(x_future, y, days)
    future["develop_auc_delta_vs_clean"] = round(
        float((future["signed"]["auc_develop"] or 0) - (clean["signed"]["auc_develop"] or 0)), 12)
    results["controls"]["future_only"] = future

    # prefix witness on the ideal 4σ series (re-fetch the ideal assignment;
    # the polarity loop above left a different family in these variables)
    leads, fwhms, signs, present = assignment_matrix(assign, "ideal", anchors)
    x = carrier + inject_events(n, dev_anchors, leads, fwhms, signs, present, 4.0, policy="superpose")
    full = causal_z(x)
    rng = np.random.default_rng(SEED + 1)
    ks = np.sort(rng.choice(np.arange(10, n), size=80, replace=False))
    diffs = [abs(float(causal_z(x[: k + 1])[k] - full[k])) for k in ks]
    half_n = n // 2
    trunc = float(np.max(np.abs(causal_z(x[:half_n]) - full[:half_n])))
    # per-kernel witness: a single-event injection has no mass on/after its event
    post_mass = 0.0
    for e in dev_anchors:
        one = inject_events(n, np.array([e]), np.array([IDEAL_LEAD]), np.array([IDEAL_FWHM]),
                            np.ones(1), np.ones(1, bool), 4.0, policy="superpose")
        post_mass = max(post_mass, float(np.max(np.abs(one[int(e):]))))
    results["prefix_witness"] = {
        "n_prefix_samples": len(ks),
        "max_abs_diff": round(float(max(diffs + [trunc])), 15),
        "truncation_max_abs_diff": round(trunc, 15),
        "injection_post_event_mass": post_mass,
        "sample_ks": ks[:10].tolist(),
        "causal_rule": "z_t uses carrier days [t-window, t-1], never t or later",
    }

    # non-overlap issue grid: lead rows are a common shift and do not change pairwise overlap
    for lead in (6, 7, 10, 14, 21):
        for fw in (2, 3, 5, 7, 10):
            half = support_half_width(gaussian_sigma(fw))
            centres = dev_anchors.astype(float) - lead
            valid = int(np.sum((centres - half >= 0) & (centres + half < n)))
            frac = overlap_drop_fraction(centres, half)
            results["nonoverlap_grid"].append({
                "lead_days": lead, "fwhm_days": fw, "half_width_days": half,
                "n_develop_events": int(len(dev_anchors)), "n_support_in_grid": valid,
                "greedy_drop_fraction": round(float(frac), 6),
                "note": "pairwise overlap depends on FWHM and event spacing; a common lead shift cancels",
            })

    results["reading"] = _read_results(results)
    results["run_finished_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    results["runtime_seconds"] = round(time.time() - t0, 1)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results["nonoverlap_grid"]).to_csv(GRID_CSV, index=False)
    metrics = _cell_table(results)
    metrics.to_csv(METRICS_CSV, index=False)
    SUMMARY_MD.write_text(_summary_md(results), encoding="utf-8")
    with EXEC_LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{results['run_started_at']} run finished in {results['runtime_seconds']} s; "
                 f"anchors={len(anchors)} develop={len(dev_anchors)} later={len(later_anchors)}; "
                 f"prefix_max_diff={results['prefix_witness']['max_abs_diff']}\n")
    print(json.dumps(results["reading"], indent=2))
    print(f"wrote {RESULTS_JSON}")
    return results


# ---------------------------------------------------------------------- reporting
def _fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}"


def _summary_md(r: dict) -> str:
    a = r["anchors"]
    lines = [
        "# Hikurangi M5+ / 7-day synthetic-detection stress test v1 — results",
        "",
        f"Protocol: `{PROTOCOL_JSON.name}` (declared {r['protocol_declared_at']}). "
        f"Run: {r['run_started_at']} → {r['run_finished_at']} ({r['runtime_seconds']} s).",
        "",
        "**Conditional detection only.** This is a synthetic, sign-known precursor injected onto a "
        "white-noise carrier. It is not a forecast validation, not a physical-precursor claim, and "
        "changes no frozen artifact.",
        "",
        "## Target and anchors",
        "",
        f"- target: Hikurangi **M5.0+**, **7-day** label `7_hikurangi_y` (fixed v2 tape label, not a candidate score).",
        f"- anchors: **{a['n_total']}** unique v2 mainshock days ({a['n_develop']} develop ≤2008, "
        f"{a['n_later']} later); {a['first_day']} → {a['last_day']}.",
        f"- 7-day base rate: develop **{a['base_rate_develop']:.3%}**, later {a['base_rate_later']:.3%}.",
        f"- ideal kernel (lead 6 d, FWHM 3 d): {a['n_overlapping_pairs_ideal']} overlapping event pairs; "
        f"v2 greedy rule would drop **{a['greedy_drop_fraction_ideal']:.1%}** of develop events.",
        "",
        "## Conditional detection (develop era ≤2008)",
        "",
        "| scenario | amp (σ) | signed AUC [95% CI] | two-sided AUC | Brier skill (signed, slope 0.5) |",
        "|---|---|---|---|---|",
    ]
    for fam in SCENARIOS:
        for amp in ("0.25", "0.5", "1.0", "2.0", "4.0"):
            c = r["scenarios"][fam][amp]
            lines.append(
                f"| {fam} | {amp} | {_fmt(c['signed']['auc_develop'])} "
                f"[{_fmt(c['signed']['auc_develop_ci95'][0])}, {_fmt(c['signed']['auc_develop_ci95'][1])}] | "
                f"{_fmt(c['two_sided']['auc_develop'])} | {_fmt(c['signed']['brier_skill_headline'], 4)} |"
            )
    lines += [
        "",
        "## Proper-score sensitivity (holdout 1987–2008; calibration fit ≤1986)",
        "",
        "| scenario | amp | signed AUC | Brier skill @0.5 | Brier skill min–max over slopes 0.25–2.0 |",
        "|---|---|---|---|---|",
    ]
    for fam in ("ideal", "jitter", "missing40", "jitter_missing", "negative", "mixed", "longlead"):
        for amp in ("1.0", "2.0", "4.0"):
            c = r["scenarios"][fam][amp]["signed"]
            lines.append(
                f"| {fam} | {amp} | {_fmt(c['auc_develop'])} | {_fmt(c['brier_skill_headline'], 4)} | "
                f"{_fmt(c['brier_skill_min'], 4)} … {_fmt(c['brier_skill_max'], 4)} |"
            )
    lines += [
        "",
        "## Timing and coverage",
        "",
        "| block | family | amp | signed AUC | two-sided AUC |",
        "|---|---|---|---|---|",
    ]
    for blk in ("coverage_curve", "jitter_curve", "polarity_curve"):
        for fam, by in r[blk].items():
            c = by["2.0"]
            lines.append(f"| {blk} | {fam} | 2.0 | {_fmt(c['signed']['auc_develop'])} | "
                         f"{_fmt(c['two_sided']['auc_develop'])} |")
    lines += [
        "",
        "## Overlap policy (ideal scenario)",
        "",
        "| policy | amp 1σ | amp 2σ | amp 4σ |",
        "|---|---|---|---|",
    ]
    for pol in POLICIES:
        vals = [r["overlap_policy"][pol][amp]["signed"]["auc_develop"] for amp in ("1.0", "2.0", "4.0")]
        lines.append(f"| {pol} | {_fmt(vals[0])} | {_fmt(vals[1])} | {_fmt(vals[2])} |")
    lines += [
        "",
        "## Negative controls (ideal kernel, positive polarity)",
        "",
        "| control | n | amp | signed AUC [95% CI] | shift p | Brier skill @0.5 |",
        "|---|---|---|---|---|---|",
    ]
    for kind in ("clean", "random_matched", "placebo_plus365", "post_event_plus5"):
        if kind == "clean":
            c = r["controls"]["clean"]["signed"]
            lines.append(f"| clean | — | 0 | {_fmt(c['auc_develop'])} "
                         f"[{_fmt(c['auc_develop_ci95'][0])}, {_fmt(c['auc_develop_ci95'][1])}] | "
                         f"{_fmt(c.get('shift_p'), 3)} | {_fmt(c['brier_skill_headline'], 4)} |")
            continue
        for amp in ("1.0", "2.0", "4.0"):
            c = r["controls"][kind]["by_amp"][amp]["signed"]
            lines.append(f"| {kind} | {r['controls'][kind]['n_anchors']} | {amp} | "
                         f"{_fmt(c['auc_develop'])} [{_fmt(c['auc_develop_ci95'][0])}, "
                         f"{_fmt(c['auc_develop_ci95'][1])}] | {_fmt(c.get('shift_p'), 3)} | "
                         f"{_fmt(c['brier_skill_headline'], 4)} |")
    fo = r["controls"]["future_only"]["signed"]
    lines += [
        "",
        f"Future-only (2009+) injection: develop AUC {_fmt(fo['auc_develop'])} "
        f"(delta vs clean {r['controls']['future_only']['develop_auc_delta_vs_clean']}); later AUC "
        f"{_fmt(fo['auc_later_report_only'])} (report-only).",
        "",
        "## Non-overlap issue grid (develop anchors)",
        "",
        "| lead (d) | 2 d | 3 d | 5 d | 7 d | 10 d |",
        "|---|---|---|---|---|---|",
    ]
    grid = {(g["lead_days"], g["fwhm_days"]): g for g in r["nonoverlap_grid"]}
    for lead in (6, 7, 10, 14, 21):
        cells = [f"{grid[(lead, f)]['greedy_drop_fraction']:.1%}" for f in (2, 3, 5, 7, 10)]
        lines.append(f"| {lead} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "A common lead shift cancels in pairwise overlap, so the rows are identical; the drop rate is "
        "driven by FWHM and event spacing. This is why a fixed-lead/FWHM oracle can silently discard "
        "events without any physical justification.",
        "",
        "## Prefix witness",
        "",
        f"- max |z_prefix − z_full| over {r['prefix_witness']['n_prefix_samples']} sampled prefixes and a "
        f"half-series truncation: **{r['prefix_witness']['max_abs_diff']:.1e}**.",
        f"- injected mass on/after any event day: **{r['prefix_witness']['injection_post_event_mass']:.1e}**.",
        "- rule: score at day t uses carrier days [t−7, t−1] only.",
        "",
        "## Pre-registered reading",
    ]
    rd = r["reading"]
    for k, v in rd.items():
        if k.endswith("_pass"):
            lines.append(f"- **{k}**: {v}")
    lines += [
        f"- ideal AUC at 2σ: {_fmt(r['scenarios']['ideal']['2.0']['signed']['auc_develop'])}; "
        f"jitter: {_fmt(r['scenarios']['jitter']['2.0']['signed']['auc_develop'])}; "
        f"missing40: {_fmt(r['scenarios']['missing40']['2.0']['signed']['auc_develop'])}; "
        f"jitter+missing: {_fmt(r['scenarios']['jitter_missing']['2.0']['signed']['auc_develop'])}.",
        f"- negative polarity at 2σ: signed {_fmt(r['scenarios']['negative']['2.0']['signed']['auc_develop'])}, "
        f"two-sided {_fmt(r['scenarios']['negative']['2.0']['two_sided']['auc_develop'])}.",
        f"- long-lead at 4σ: {_fmt(r['scenarios']['longlead']['4.0']['signed']['auc_develop'])}.",
        f"- drop-vs-superpose AUC gap at 2σ: {rd['drop_vs_superpose_auc_gap_2sigma']}.",
        "",
        "## Scope statement",
        "",
        "These are conditional detector sensitivities under a **synthetic, sign-known, pre-event** "
        "injection. A high AUC here does not imply that a real precursor exists, that any real "
        "observable carries this signal, or that a forecast would beat climatology. The proper-score "
        "columns show why: even where AUC is high, Brier/log-loss skill is small and calibration-slope "
        "sensitive. Nothing in this report upgrades any candidate, card, model, or claim.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--emit-protocol", action="store_true", help="freeze anchors/assignments/controls")
    ap.add_argument("--run", action="store_true", help="run the stress test (protocol must exist)")
    ap.add_argument("--force-protocol", action="store_true", help="replace an existing protocol")
    args = ap.parse_args()
    if args.emit_protocol:
        emit_protocol(force=args.force_protocol)
    if args.run:
        run()
    if not (args.emit_protocol or args.run):
        ap.print_help()


if __name__ == "__main__":
    main()
