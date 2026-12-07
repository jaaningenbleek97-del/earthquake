"""Carbon weak-driver stack v1 — research-only, frozen protocol.

Three already-known weak modulators (AMR curvature, polar motion, solar-cycle
phase) are combined with equal weights and one heavily L2-shrunk residual
log-odds coefficient on top of the v2 five-year rolling climate, then scored
with a purged walk-forward over Hikurangi and Kermadec.

Everything here is research output. No live card, ledger, recipe, model JSON,
batch or schedule is read for writing or modified. See
`docs/carbon-weakstack-protocol-v1.md` for the frozen protocol; the runner
records that file's SHA-256, so a protocol edit after the fact is visible.

Usage:
    .venv/Scripts/python.exe scripts/research/carbon_weakstack.py
    .venv/Scripts/python.exe scripts/research/carbon_weakstack.py --out data/eval/research/carbon_weakstack_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eqpred.catalog import load_comcat  # noqa: E402
from eqpred.eval.decluster import LABEL_V2, fresh_hits  # noqa: E402
from eqpred.eval.honest import rolling_climate_series, week_mask  # noqa: E402
from eqpred.eval.idea_bench import signals_polar_wobble  # noqa: E402
from eqpred.features.crust_physics import crust_physics_frame  # noqa: E402
from eqpred.ingest.run import latest_raw_path  # noqa: E402
from eqpred.regions import REGIONS  # noqa: E402
from eqpred.stamp import parse_utc  # noqa: E402

BASE = ROOT / "data" / "eval" / "research" / "carbon_weakstack_v1"
PROTOCOL_DOC = ROOT / "docs" / "carbon-weakstack-protocol-v1.md"

# ---------------------------------------------------------------------------
# Frozen protocol, embedded so the digest can be checked against the doc.
# ---------------------------------------------------------------------------
PROTOCOL: dict[str, Any] = {
    "name": "carbon.weakstack.v1",
    "regions": {"hikurangi": 5.0, "kermadec": 6.0},
    "horizons": [30, 7, 3],
    "primary_horizon": 30,
    "label_version": int(LABEL_V2),
    "climate_years": 5.0,
    "climate_min_periods": 40,
    "drivers": {
        "amr": "crust_amr_convex_1095d_{region}",
        "polar": "polar wobble excitation, 90 days",
        "solar": "solar_cycle_phase",
    },
    "amr_predeclared_sign": 1,
    "orient_min_t": 1.0,
    "clip_z": 3.5,
    "ridge_C": 0.05,
    "walk_forward_years": [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
    "single_split_train_end": "2018-12-31",
    "single_split_holdout_start": "2019-01-01",
    "block_bootstrap_draws": 2000,
    "block_bootstrap_seed": 7,
}


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


# ---------------------------------------------------------------------------
# Stack mechanics (pure, unit-testable)
# ---------------------------------------------------------------------------


def standardise_sitout(x: np.ndarray, fit_mask: np.ndarray, clip: float = 3.5) -> tuple[np.ndarray, dict]:
    """Fit-block mean/sd; missing (and degenerate columns) sit out as 0.0."""
    x = np.asarray(x, dtype=float)
    fit = np.asarray(fit_mask, dtype=bool)
    finite = np.isfinite(x)
    if int((finite & fit).sum()) < 40:
        return np.zeros_like(x), {"mu": None, "sd": None, "n_fit": int((finite & fit).sum())}
    mu = float(np.mean(x[finite & fit]))
    sd = float(np.std(x[finite & fit]))
    if not math.isfinite(sd) or sd < 1e-12:
        return np.zeros_like(x), {"mu": mu, "sd": sd, "degenerate": True}
    z = np.zeros_like(x)
    ok = np.isfinite(x)
    z[ok] = np.clip((x[ok] - mu) / sd, -clip, clip)
    return z, {"mu": mu, "sd": sd, "n_fit": int((finite & fit).sum())}


def weighted_corr_t(z: np.ndarray, resid: np.ndarray, mask: np.ndarray, weight: np.ndarray) -> tuple[float, float, int]:
    """Weighted Pearson correlation and its t statistic on `mask`."""
    ok = np.asarray(mask, dtype=bool) & np.isfinite(z) & np.isfinite(resid) & np.isfinite(weight)
    n = int(ok.sum())
    if n < 20:
        return 0.0, 0.0, n
    zz = z[ok]
    rr = resid[ok]
    ww = weight[ok]
    zbar = float(np.sum(ww * zz) / np.sum(ww))
    rbar = float(np.sum(ww * rr) / np.sum(ww))
    cov = float(np.sum(ww * (zz - zbar) * (rr - rbar)))
    vz = float(np.sum(ww * (zz - zbar) ** 2))
    vr = float(np.sum(ww * (rr - rbar) ** 2))
    if vz < 1e-12 or vr < 1e-12:
        return 0.0, 0.0, n
    r = cov / math.sqrt(vz * vr)
    r = max(-0.999999, min(0.999999, r))
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    return r, t, n


def orient_drivers(
    z_drivers: dict[str, np.ndarray],
    y: np.ndarray,
    climate: np.ndarray,
    fit_mask: np.ndarray,
) -> dict[str, dict]:
    """Sign per driver on the fit block only, with the frozen amr keep-plus rule."""
    resid = np.asarray(y, float) - np.asarray(climate, float)
    weight = np.clip(np.asarray(climate, float), 1e-3, 1 - 1e-3)
    weight = weight * (1.0 - weight)
    out: dict[str, dict] = {}
    for name, z in z_drivers.items():
        r, t, n = weighted_corr_t(z, resid, fit_mask, weight)
        sign = int(1 if r >= 0 else -1)
        kept = sign
        rule = "data"
        if name == "amr":
            rule = "predeclared_plus"
            if t <= -float(PROTOCOL["orient_min_t"]):
                kept = -1
                rule = "data_flip"
            else:
                kept = int(PROTOCOL["amr_predeclared_sign"])
        elif abs(t) < float(PROTOCOL["orient_min_t"]):
            kept = 0
            rule = "sit_out"
        out[name] = {"sign": int(kept), "corr": float(r), "t": float(t), "n": int(n), "rule": rule}
    return out


DRIVER_ORDER = ("amr", "polar", "solar")


def stack_series(
    z_drivers: dict[str, np.ndarray],
    signs: dict[str, int],
    names: tuple[str, ...] = DRIVER_ORDER,
) -> np.ndarray:
    cols = [float(signs[name]) * z_drivers[name] for name in names]
    return np.mean(np.column_stack(cols), axis=1)


def _expit(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1.0 - p))


def fit_ridge_logit(
    z_climate: np.ndarray,
    stack: np.ndarray | None,
    y: np.ndarray,
    mask: np.ndarray,
    *,
    C: float = 0.05,
    iters: int = 25,
) -> dict[str, Any]:
    """IRLS for logit p = z_c + a + (b-1)(z_c-m_c) [+ s*S], ridge 1/C."""
    ok = np.asarray(mask, dtype=bool) & np.isfinite(z_climate) & np.isfinite(y)
    if stack is not None:
        ok = ok & np.isfinite(stack)
    n = int(ok.sum())
    if n < 80:
        return {"ok": False, "reason": "too_few_rows", "n": n}
    zc = z_climate[ok]
    m_c = float(np.mean(zc))
    cols = [np.ones(n, dtype=float), zc - m_c]
    names = ["a", "b_minus_1"]
    if stack is not None:
        cols.append(stack[ok])
        names.append("s")
    X = np.column_stack(cols)
    yy = np.asarray(y, float)[ok]
    lam = 1.0 / float(C)
    theta = np.zeros(X.shape[1], dtype=float)
    eta0 = zc
    for _ in range(int(iters)):
        eta = eta0 + X @ theta
        p = _expit(eta)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        grad = X.T @ (p - yy) + lam * theta
        hess = X.T @ (X * w[:, None]) + lam * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return {"ok": False, "reason": "singular_hessian", "n": n}
        theta -= step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    eta = eta0 + X @ theta
    fitted = _expit(eta)
    logloss = float(np.mean(yy * np.log(np.clip(fitted, 1e-9, 1)) + (1 - yy) * np.log(np.clip(1 - fitted, 1e-9, 1))))
    return {
        "ok": True,
        "n": n,
        "m_c": m_c,
        "theta": {name: float(val) for name, val in zip(names, theta)},
        "logloss_fit": logloss,
    }


def apply_ridge_logit(
    model: dict[str, Any],
    z_climate: np.ndarray,
    stack: np.ndarray | None,
) -> np.ndarray:
    if not model.get("ok"):
        p = np.clip(np.asarray(z_climate, float), -30, 30)
        return _expit(p)
    zc = np.asarray(z_climate, float)
    m_c = float(model["m_c"])
    eta = zc + model["theta"]["a"] + model["theta"]["b_minus_1"] * (zc - m_c)
    if stack is not None and "s" in model["theta"]:
        eta = eta + model["theta"]["s"] * np.asarray(stack, float)
    return _expit(eta)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def log_score(p: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    ls = y * np.log(p) + (1 - y) * np.log(1 - p)
    if mask is not None:
        m = np.asarray(mask, bool)
        return ls[m]
    return ls


def brier(p: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    if mask is not None:
        ok = ok & np.asarray(mask, bool)
    if int(ok.sum()) < 10:
        return None
    return float(np.mean((p[ok] - y[ok]) ** 2))


def block_bootstrap_ci(
    diff: np.ndarray,
    *,
    block: int,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, float | None]:
    """Moving-block bootstrap CI for the mean of `diff` and one-sided p(mean<=0)."""
    d = np.asarray([v for v in np.asarray(diff, float) if math.isfinite(v)], dtype=float)
    n = d.size
    if n < 10:
        return {"mean": None, "lo": None, "hi": None, "p_le_zero": None, "n": n}
    width = max(1, int(block))
    n_blocks = int(math.ceil(n / width))
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        starts = rng.integers(0, n, size=n_blocks)
        vals = np.concatenate([d[(np.arange(width) + int(s)) % n] for s in starts])[:n]
        means[b] = float(np.mean(vals))
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_le = float((np.sum(means <= 0.0) + 1) / (len(means) + 1))
    return {"mean": float(np.mean(d)), "lo": float(lo), "hi": float(hi), "p_le_zero": p_le, "n": n}


def cluster_bootstrap_ci(
    diff: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, float | None]:
    """Bootstrap over non-overlap windows (already approximately independent)."""
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 10:
        return {"mean": None, "lo": None, "hi": None, "n": n}
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        means[b] = float(np.mean(d[rng.integers(0, n, size=n)]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(np.mean(d)), "lo": float(lo), "hi": float(hi), "n": int(n)}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    if n <= 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"k": int(k), "n": int(n), "p": float(p), "lo": float(centre - half), "hi": float(centre + half)}


def holm(pvals: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    out: list[float | None] = [None] * len(pvals)
    if not idx:
        return out
    ordered = sorted(idx, key=lambda i: pvals[i])
    m = len(ordered)
    running = 0.0
    for rank, i in enumerate(ordered):
        adj = min(1.0, (m - rank) * float(pvals[i]))
        running = max(running, adj)
        out[i] = running
    return out


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------


def build_days(feature_path: Path) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    feat = pd.read_parquet(feature_path, columns=["issue_time", "solar_cycle_phase"])
    feat["issue_time"] = parse_utc(feat["issue_time"])
    days = pd.DatetimeIndex(feat["issue_time"])
    return days, feat


def build_drivers(
    days: pd.DatetimeIndex,
    catalog: pd.DataFrame,
    region: str,
    train_end: str,
    solar_phase: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    crust = crust_physics_frame(days, catalog, train_end=train_end)
    polar = signals_polar_wobble(None, days)

    amr_col = f"crust_amr_convex_1095d_{region}"
    if amr_col not in crust.columns:
        raise KeyError(f"missing frozen AMR column {amr_col}")
    polar_key = "polar wobble excitation, 90 days"
    if polar_key not in polar:
        raise KeyError("IERS EOP polar motion unavailable")
    return {
        "amr": crust[amr_col].to_numpy(dtype=float),
        "polar": np.asarray(polar[polar_key], dtype=float),
        "solar": np.asarray(solar_phase, dtype=float),
    }, {"amr_column": amr_col, "polar_column": polar_key, "solar_column": "solar_cycle_phase"}


def eval_nonoverlap(mask: np.ndarray, horizon: int) -> np.ndarray:
    """One morning every `horizon` days; never falls back to overlapping days."""
    return week_mask(np.asarray(mask, bool), stride=int(horizon), min_keep=1, fallback=False)


def phase_offsets(
    daily_y: list[np.ndarray],
    daily_p: list[np.ndarray],
    daily_p0: list[np.ndarray],
    horizon: int,
) -> dict[str, Any]:
    """IG across every possible stride phase, so a lucky start day is visible.

    Every `horizon`-th day is non-overlapping, but which day the stride starts on
    is arbitrary. The whole family is reported; no offset is chosen.
    """
    values: list[float] = []
    for offset in range(int(horizon)):
        gaps = []
        for y, p, p0 in zip(daily_y, daily_p, daily_p0):
            n = len(y)
            if n <= offset:
                continue
            sel = np.arange(offset, n, int(horizon))
            gaps.append(log_score(p[sel], y[sel]) - log_score(p0[sel], y[sel]))
        if gaps:
            values.append(float(np.mean(np.concatenate(gaps))))
    if not values:
        return {"n_offsets": 0, "min": None, "median": None, "max": None, "share_positive": None}
    arr = np.asarray(values, dtype=float)
    return {
        "n_offsets": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
        "share_positive": float(np.mean(arr > 0)),
    }


def information_gains(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, pc: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The decomposition of stack-vs-climate into calibration and stack pieces.

    IG(stack, climate) == IG(calibrated, climate) + IG(stack, calibrated), exactly.
    A mislabelled component would break this identity, so it is asserted in tests.
    """
    ls0, ls1, ls2, lsc = (log_score(v, y) for v in (p0, p1, p2, pc))
    return {
        "calibrated_vs_climate": float(np.mean(ls1 - ls0)),
        "stack_vs_calibrated": float(np.mean(ls2 - ls1)),
        "stack_vs_climate": float(np.mean(ls2 - ls0)),
        "constant_vs_climate": float(np.mean(lsc - ls0)),
        "calibrated_vs_constant": float(np.mean(ls1 - lsc)),
    }


# ---------------------------------------------------------------------------
# One (region, horizon) evaluation
# ---------------------------------------------------------------------------


def evaluate(
    *,
    region: str,
    mag: float,
    horizon: int,
    days: pd.DatetimeIndex,
    y: np.ndarray,
    drivers: dict[str, np.ndarray],
    catalog_end: pd.Timestamp,
    fold_years: list[int],
    single_split: bool = False,
    driver_names: tuple[str, ...] = DRIVER_ORDER,
) -> dict[str, Any]:
    closed = np.asarray(days + pd.Timedelta(days=int(horizon)) <= catalog_end)
    climate = rolling_climate_series(y, days, years=5.0, horizon=horizon, min_periods=40)
    base_p = np.clip(np.where(np.isfinite(climate), climate, float(np.nanmean(y[closed]))), 1e-5, 1 - 1e-5)
    z_c = _logit(base_p)

    # Fold boundaries: [(fit_mask, eval_mask)].
    folds: list[tuple[np.ndarray, np.ndarray, str]] = []
    if single_split:
        train_end = pd.Timestamp(PROTOCOL["single_split_train_end"], tz="UTC")
        hold = pd.Timestamp(PROTOCOL["single_split_holdout_start"], tz="UTC")
        fit = closed & (days + pd.Timedelta(days=horizon) <= hold) & (days <= train_end)
        ev = closed & (days >= hold)
        folds.append((fit, ev, "2019-01-01.."))
    else:
        for year in fold_years:
            t0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
            t1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
            fit = closed & (days + pd.Timedelta(days=horizon) <= t0)
            ev = closed & (days >= t0) & (days < t1)
            if int(fit.sum()) >= 500 and int(ev.sum()) >= horizon:
                folds.append((fit, ev, f"{year}"))

    rows: list[dict[str, Any]] = []
    fold_diag: list[dict[str, Any]] = []
    for fit_mask, ev_mask, label in folds:
        if int((np.isfinite(y) & fit_mask).sum()) < 400:
            continue
        z = {k: standardise_sitout(drivers[k], fit_mask)[0] for k in driver_names}
        ori = orient_drivers(z, y, base_p, fit_mask)
        signs = {k: v["sign"] for k, v in ori.items()}
        stack = stack_series(z, signs, driver_names)

        m1 = fit_ridge_logit(z_c, None, y, fit_mask, C=PROTOCOL["ridge_C"])
        m2 = fit_ridge_logit(z_c, stack, y, fit_mask, C=PROTOCOL["ridge_C"])
        p1 = apply_ridge_logit(m1, z_c, None)
        p2 = apply_ridge_logit(m2, z_c, stack)
        # Diagnostic only (added at analysis time): a constant fitted rate on the
        # same rows. If M1 (calibration) beats it, recalibration is the whole gain.
        p_const = np.full(len(days), float(np.mean(y[fit_mask])), dtype=float)

        non_overlap = eval_nonoverlap(ev_mask, horizon)
        rows.append(
            {
                "fold": label,
                "idx": np.flatnonzero(non_overlap),
                "y": y[non_overlap],
                "p0": base_p[non_overlap],
                "p1": p1[non_overlap],
                "p2": p2[non_overlap],
                "pc": p_const[non_overlap],
                "daily_idx": np.flatnonzero(ev_mask),
                "daily_y": y[ev_mask],
                "daily_p0": base_p[ev_mask],
                "daily_p1": p1[ev_mask],
                "daily_p2": p2[ev_mask],
                "daily_pc": p_const[ev_mask],
                "daily_stack": stack[ev_mask],
            }
        )
        fold_diag.append(
            {
                "fold": label,
                "n_fit": int(fit_mask.sum()),
                "n_eval_days": int(ev_mask.sum()),
                "n_windows": int(non_overlap.sum()),
                "orientation": ori,
                "calibration_theta": m1.get("theta"),
                "stack_theta": m2.get("theta"),
                "stack_sd_fit": float(np.std(stack[fit_mask])) if int(fit_mask.sum()) else None,
                "collapsed": bool(all(s == 0 for s in signs.values())),
            }
        )

    if not rows:
        return {"region": region, "horizon": horizon, "status": "no_supported_folds", "folds": fold_diag}

    idx = np.concatenate([r["idx"] for r in rows])
    yy = np.concatenate([r["y"] for r in rows]).astype(float)
    p0 = np.concatenate([r["p0"] for r in rows])
    p1 = np.concatenate([r["p1"] for r in rows])
    p2 = np.concatenate([r["p2"] for r in rows])
    pc = np.concatenate([r["pc"] for r in rows])
    didx = np.concatenate([r["daily_idx"] for r in rows])
    dy = np.concatenate([r["daily_y"] for r in rows]).astype(float)
    dp0 = np.concatenate([r["daily_p0"] for r in rows])
    dp1 = np.concatenate([r["daily_p1"] for r in rows])
    dp2 = np.concatenate([r["daily_p2"] for r in rows])
    dpc = np.concatenate([r["daily_pc"] for r in rows])

    def metrics(p: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        ls = log_score(p, target, mask)
        br = brier(p, target, mask)
        return {"brier": br, "log_score": float(np.mean(ls)) if ls.size else None, "n": int(mask.sum())}

    m0 = metrics(p0, yy, np.ones(len(yy), bool))
    m1 = metrics(p1, yy, np.ones(len(yy), bool))
    m2 = metrics(p2, yy, np.ones(len(yy), bool))

    ig_windows = information_gains(p0, p1, p2, pc, yy)
    diff_windows = log_score(p2, yy) - log_score(p0, yy)
    diff_windows_cal = log_score(p2, yy) - log_score(p1, yy)
    daily_diff = log_score(dp2, dy) - log_score(dp0, dy)
    daily_diff_cal = log_score(dp2, dy) - log_score(dp1, dy)

    ci_block = block_bootstrap_ci(daily_diff, block=horizon, n_boot=PROTOCOL["block_bootstrap_draws"], seed=PROTOCOL["block_bootstrap_seed"])
    ci_block_cal = block_bootstrap_ci(daily_diff_cal, block=horizon, n_boot=PROTOCOL["block_bootstrap_draws"], seed=PROTOCOL["block_bootstrap_seed"])
    ci_win = cluster_bootstrap_ci(diff_windows, n_boot=PROTOCOL["block_bootstrap_draws"], seed=PROTOCOL["block_bootstrap_seed"])
    ci_win_cal = cluster_bootstrap_ci(diff_windows_cal, n_boot=PROTOCOL["block_bootstrap_draws"], seed=PROTOCOL["block_bootstrap_seed"])

    # Placebo: all 8 sign orientations, same folds, same penalty.
    placebo: list[dict[str, Any]] = []
    if len(driver_names) == 3:
        for bits in range(8):
            signs = {name: (1 if bits >> j & 1 else -1) for j, name in enumerate(driver_names)}
            p2p_parts = []
            for (fit_mask, ev_mask, _label) in folds:
                if int((np.isfinite(y) & fit_mask).sum()) < 400:
                    continue
                z = {k: standardise_sitout(drivers[k], fit_mask)[0] for k in driver_names}
                sp = stack_series(z, signs, driver_names)
                model = fit_ridge_logit(z_c, sp, y, fit_mask, C=PROTOCOL["ridge_C"])
                pred = apply_ridge_logit(model, z_c, sp)
                no = eval_nonoverlap(ev_mask, horizon)
                p2p_parts.append((log_score(pred[no], y[no]) - log_score(base_p[no], y[no])))
            if p2p_parts:
                gap = np.concatenate(p2p_parts)
                placebo.append({"signs": [signs[n] for n in driver_names], "ig": float(np.mean(gap))})

    placebo_igs = sorted([p["ig"] for p in placebo])
    median_placebo = float(np.median(placebo_igs)) if placebo_igs else None
    beats_median = bool(ci_win["mean"] is not None and median_placebo is not None and ci_win["mean"] > median_placebo)

    return {
        "region": region,
        "magnitude_min": float(mag),
        "horizon_days": int(horizon),
        "status": "scored",
        "n_windows": int(len(yy)),
        "n_hits": int(np.sum(yy)),
        "hit_rate": float(np.mean(yy)) if len(yy) else None,
        "n_daily_days": int(len(dy)),
        "n_daily_hits": int(np.sum(dy)),
        "mean_p": {"climate": float(np.mean(p0)), "calibrated": float(np.mean(p1)), "stack": float(np.mean(p2))},
        "nonoverlap": {
            "climate": {"brier": m0["brier"], "information_gain_vs_self": 0.0},
            "calibrated": {"brier": m1["brier"], "ig_vs_climate": ig_windows["calibrated_vs_climate"]},
            "stack": {"brier": m2["brier"], "ig_vs_climate": ig_windows["stack_vs_climate"],
                      "ig_vs_calibrated": ig_windows["stack_vs_calibrated"]},
            "constant_rate": {"brier": brier(pc, yy), "ig_vs_climate": ig_windows["constant_vs_climate"],
                              "calibrated_ig_vs_constant": ig_windows["calibrated_vs_constant"]},
        },
        "bss_stack_vs_climate": (
            None if (m0["brier"] in (None, 0) or m2["brier"] is None) else float(1.0 - m2["brier"] / m0["brier"])
        ),
        "bss_calibrated_vs_climate": (
            None if (m0["brier"] in (None, 0) or m1["brier"] is None) else float(1.0 - m1["brier"] / m0["brier"])
        ),
        "ci_block_daily_stack_vs_climate": ci_block,
        "ci_block_daily_stack_vs_calibrated": ci_block_cal,
        "ci_window_stack_vs_climate": ci_win,
        "ci_window_stack_vs_calibrated": ci_win_cal,
        "ig_daily_overlapping_stack_vs_climate": float(np.mean(daily_diff)),
        "phase_sensitivity_stack_vs_climate": phase_offsets(
            [r["daily_y"] for r in rows], [r["daily_p2"] for r in rows], [r["daily_p0"] for r in rows], horizon
        ),
        "phase_sensitivity_stack_vs_calibrated": phase_offsets(
            [r["daily_y"] for r in rows], [r["daily_p2"] for r in rows], [r["daily_p1"] for r in rows], horizon
        ),
        "alarm_top20_hit_rate": wilson(
            int(np.sum(yy[p2 >= np.quantile(p2, 0.8)])), int((p2 >= np.quantile(p2, 0.8)).sum())
        ) if len(yy) >= 10 else None,
        "base_hit_rate_wilson": wilson(int(np.sum(yy)), len(yy)),
        "placebo_orientations": placebo,
        "placebo_median_ig": median_placebo,
        "declared_orientation_beats_median": beats_median,
        "folds": fold_diag,
        "_arrays": {"idx": idx, "y": yy, "p0": p0, "p1": p1, "p2": p2, "pc": pc},
    }


def decide(result: dict[str, Any], holm_p: float | None) -> str:
    if result.get("status") != "scored":
        return "unsupported_no_folds"
    ig = result["nonoverlap"]["stack"]["ig_vs_climate"]
    bss = result.get("bss_stack_vs_climate")
    ok = (
        ig is not None and ig > 0
        and holm_p is not None and holm_p < 0.05
        and bss is not None and bss > 0
        and result.get("declared_orientation_beats_median") is True
    )
    return "supported" if ok else "not_supported"


def run(out: Path, protocol_doc: Path) -> dict[str, Any]:
    feature_path = ROOT / "data" / "features" / "global_daily.parquet"
    days, feat = build_days(feature_path)
    solar_phase = pd.to_numeric(feat["solar_cycle_phase"], errors="coerce").to_numpy(dtype=float)
    catalog = load_comcat().copy()
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    catalog_end = catalog["observed_at"].max()

    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("rev-parse --abbrev-ref HEAD"),
        "git_head": _git("rev-parse HEAD"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "feature_parquet": {"path": str(feature_path.relative_to(ROOT)), "sha256": sha256(feature_path),
                            "rows": int(len(days)), "first_day": days.min().isoformat(), "last_day": days.max().isoformat()},
        "catalog": {"path": str(latest_raw_path("usgs.comcat").relative_to(ROOT)),
                    "sha256": sha256(latest_raw_path("usgs.comcat")),
                    "rows": int(len(catalog)), "last_observed_at": catalog_end.isoformat()},
        "eop": {"path": str(latest_raw_path("iers.eop").relative_to(ROOT)),
                "sha256": sha256(latest_raw_path("iers.eop"))},
        "silso": {"path": str(latest_raw_path("sidc.silso").relative_to(ROOT)),
                  "sha256": sha256(latest_raw_path("sidc.silso"))},
        "protocol_doc": {"path": str(protocol_doc.relative_to(ROOT)), "sha256": sha256(protocol_doc)},
        "runner": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": sha256(Path(__file__).resolve())},
        "protocol": PROTOCOL,
    }

    drivers_by_region: dict[str, tuple[dict[str, np.ndarray], dict[str, str]]] = {}
    for region in PROTOCOL["regions"]:
        drivers_by_region[region] = build_drivers(
            days, catalog, region, PROTOCOL["single_split_train_end"], solar_phase
        )

    results: list[dict[str, Any]] = []
    for region, mag in PROTOCOL["regions"].items():
        drivers, columns = drivers_by_region[region]
        for horizon in PROTOCOL["horizons"]:
            y = fresh_hits(catalog, REGIONS[region], mag, days, horizon, label_version=LABEL_V2).astype(float)
            res = evaluate(
                region=region, mag=mag, horizon=horizon, days=days, y=y, drivers=drivers,
                catalog_end=catalog_end, fold_years=PROTOCOL["walk_forward_years"], single_split=False,
            )
            res["driver_columns"] = columns
            res["split"] = "purged_walk_forward"
            results.append(res)
            print(f"{region} h={horizon}: windows={res.get('n_windows')} "
                  f"IG={res.get('nonoverlap', {}).get('stack', {}).get('ig_vs_climate')} "
                  f"p={res.get('ci_block_daily_stack_vs_climate', {}).get('p_le_zero')}", flush=True)

    pvals = [r.get("ci_block_daily_stack_vs_climate", {}).get("p_le_zero") for r in results]
    adjusted = holm(pvals)
    for res, hp in zip(results, adjusted):
        res["holm_p_stack_vs_climate"] = hp
        res["decision"] = decide(res, hp)

    # Single-split sensitivity, primary horizon only (v2 comparability).
    single: list[dict[str, Any]] = []
    for region, mag in PROTOCOL["regions"].items():
        drivers, columns = drivers_by_region[region]
        h = PROTOCOL["primary_horizon"]
        y = fresh_hits(catalog, REGIONS[region], mag, days, h, label_version=LABEL_V2).astype(float)
        res = evaluate(region=region, mag=mag, horizon=h, days=days, y=y, drivers=drivers,
                       catalog_end=catalog_end, fold_years=[], single_split=True)
        res["driver_columns"] = columns
        res["split"] = "single_split_2019"
        single.append(res)

    # Per-window scores, so the claims can be re-scored without this file.
    # Post-hoc driver ablation on the primary horizon: which single driver carries
    # the Kermadec signal, and does removing the near-clock solar phase kill it?
    ablation: list[dict[str, Any]] = []
    for region, mag in PROTOCOL["regions"].items():
        drivers, _columns = drivers_by_region[region]
        h = PROTOCOL["primary_horizon"]
        y = fresh_hits(catalog, REGIONS[region], mag, days, h, label_version=LABEL_V2).astype(float)
        for names in (("amr",), ("polar",), ("solar",), ("amr", "polar"), ("amr", "solar"), ("polar", "solar")):
            res = evaluate(region=region, mag=mag, horizon=h, days=days, y=y, drivers=drivers,
                           catalog_end=catalog_end, fold_years=PROTOCOL["walk_forward_years"],
                           driver_names=names)
            res.pop("_arrays", None)
            ablation.append(
                {
                    "region": region,
                    "drivers": list(names),
                    "n_windows": res.get("n_windows"),
                    "ig_vs_climate": res.get("nonoverlap", {}).get("stack", {}).get("ig_vs_climate"),
                    "ig_vs_calibrated": res.get("nonoverlap", {}).get("stack", {}).get("ig_vs_calibrated"),
                }
            )

    out.mkdir(parents=True, exist_ok=True)
    frame_rows = []
    for res in results:
        arr = res.pop("_arrays")
        for i, j, yy_, a, b, c, d in zip(
            range(len(arr["y"])), arr["idx"], arr["y"], arr["p0"], arr["p1"], arr["p2"], arr["pc"]
        ):
            frame_rows.append({"region": res["region"], "horizon": res["horizon_days"], "window": i,
                               "day_index": int(j), "day": days[int(j)].date().isoformat(),
                               "y": float(yy_), "climate": float(a), "calibrated": float(b),
                               "stack": float(c), "constant": float(d)})
    for res in single:
        res.pop("_arrays", None)
    pd.DataFrame(frame_rows).to_csv(out / "windows.csv", index=False)

    payload = {
        "experiment": "carbon.weakstack.v1",
        "status": "research_only",
        "writes_issued_p": False,
        "touches_live_cards": False,
        "protocol_sha256": provenance["protocol_doc"]["sha256"],
        "protocol": PROTOCOL,
        "provenance": provenance,
        "walk_forward": results,
        "single_split_primary": single,
        "post_hoc_ablation_30d": ablation,
        "summary": _summary(results, single),
        "caveats": [
            "2019-2026 is a reused period in this lab; it is not a pristine holdout.",
            "The rolling 5-year climate is a point-in-time v2 hit rate, not a seismicity forecast model.",
            "C=0.05 ridge shrinks a, (b-1) and s toward zero/one; a null here is a null under heavy regularisation, not proof of no physical coupling.",
            "Three weak drivers have only 8 sign orientations; all 8 are reported.",
            "Hikurangi and Kermadec overlap the same subduction system; their scores are not independent.",
        ],
    }
    (out / "results.json").write_text(json.dumps(_jsonable(payload), indent=2, allow_nan=False), encoding="utf-8")

    # Markdown table for the doc.
    lines = ["| region | h | windows | hits | IG vs climate | 95% CI | Holm p | BSS | decision |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        ci = r["ci_block_daily_stack_vs_climate"]
        lines.append(
            f"| {r['region']} | {r['horizon_days']} | {r['n_windows']} | {r['n_hits']} | "
            f"{_fmt(r['nonoverlap']['stack']['ig_vs_climate'])} | "
            f"[{_fmt(ci['lo'])}, {_fmt(ci['hi'])}] | {_fmt(r['holm_p_stack_vs_climate'])} | "
            f"{_fmt(r.get('bss_stack_vs_climate'))} | {r['decision']} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return payload


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "—"
    return f"{f:+.{nd}f}" if abs(f) < 10 else f"{f:.{nd}f}"


def _summary(results: list[dict[str, Any]], single: list[dict[str, Any]]) -> dict[str, Any]:
    igs = [r["nonoverlap"]["stack"]["ig_vs_climate"] for r in results
           if r.get("nonoverlap", {}).get("stack", {}).get("ig_vs_climate") is not None]
    return {
        "n_tests": len(results),
        "n_supported": sum(1 for r in results if r.get("decision") == "supported"),
        "n_not_supported": sum(1 for r in results if r.get("decision") == "not_supported"),
        "best_ig": max(igs) if igs else None,
        "worst_ig": min(igs) if igs else None,
        "median_ig": float(np.median(igs)) if igs else None,
        "single_split": [
            {"region": s["region"], "horizon": s["horizon_days"], "n_windows": s.get("n_windows"),
             "ig_vs_climate": s.get("nonoverlap", {}).get("stack", {}).get("ig_vs_climate"),
             "ig_vs_calibrated": s.get("nonoverlap", {}).get("stack", {}).get("ig_vs_calibrated")}
            for s in single
        ],
    }


def _git(args: str) -> str | None:
    import subprocess

    try:
        return subprocess.check_output(f"git {args}", cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=BASE)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_DOC)
    args = ap.parse_args()
    run(args.out, args.protocol)


if __name__ == "__main__":
    main()
