"""Anytime-valid E-values (e-processes) and strictly causal online meta-learning (Hedge).

Implements Kelly-damped likelihood-ratio e-values over strictly non-overlapping
forecast windows so closed 3-day cards can be monitored continuously without
p-hacking or optional-stopping inflation, plus a causal Hedge ensemble that
shifts weight dynamically toward strategies earning real skill.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd


def _clip_prob(values: np.ndarray | float) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 1e-4, 1.0 - 1e-4)


def non_overlapping_indices(
    issue_days: Sequence[str] | pd.DatetimeIndex | None,
    n: int,
    horizon_days: int,
) -> np.ndarray:
    """Return sorted integer indices spaced by at least `horizon_days` calendar days."""
    if n <= 0:
        return np.zeros(0, dtype=int)
    gap_days = max(int(horizon_days), 1)
    if issue_days is None:
        return np.arange(0, n, gap_days, dtype=int)
    stamps = pd.DatetimeIndex(pd.to_datetime(list(issue_days), utc=True)).normalize()
    order = np.argsort(stamps.asi8)
    kept: list[int] = []
    last_ts: pd.Timestamp | None = None
    gap = pd.Timedelta(days=gap_days)
    for idx in order:
        ts = stamps[int(idx)]
        if last_ts is None or ts >= last_ts + gap:
            kept.append(int(idx))
            last_ts = ts
    return np.asarray(kept, dtype=int)


def e_process(
    p: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float | int | bool],
    c: np.ndarray | Sequence[float],
    *,
    damping: float = 0.5,
    horizon_days: int = 3,
    issue_days: Sequence[str] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """Compute Kelly-damped sequential likelihood-ratio E-process against climatology null `c`.

    Under the null hypothesis `Y_t ~ Bernoulli(c_t)`, `E[e_t | past] == 1.0` for
    any non-overlapping window sequence, so `P(exists t: E_t >= 1/alpha) <= alpha`.
    """
    p_arr = _clip_prob(p)
    c_arr = _clip_prob(c)
    y_arr = np.asarray(y, dtype=float)
    ok = np.isfinite(p_arr) & np.isfinite(c_arr) & np.isfinite(y_arr)
    idx_ok = np.flatnonzero(ok)
    if idx_ok.size == 0:
        return {
            "e_value": 1.0,
            "log_e": 0.0,
            "max_e": 1.0,
            "n_non_overlap": 0,
            "n_losses": 0,
            "e_status": "neutral",
        }

    days_sub = None if issue_days is None else [issue_days[i] for i in idx_ok]
    sel_local = non_overlapping_indices(days_sub, len(idx_ok), horizon_days)
    sel = idx_ok[sel_local]

    p_use = p_arr[sel]
    c_use = c_arr[sel]
    y_use = (y_arr[sel] > 0.5).astype(float)

    lr = np.where(y_use > 0.5, p_use / c_use, (1.0 - p_use) / (1.0 - c_use))
    damp = float(np.clip(damping, 0.05, 1.0))
    # Mixing (1 - damp) * 1 + damp * LR guarantees E[e_t] == 1 under H0 and bounds downside.
    factors = np.clip(1.0 + damp * (lr - 1.0), 1e-6, 1e6)
    logs = np.log(factors)
    cum_logs = np.cumsum(logs)
    log_e = float(cum_logs[-1]) if cum_logs.size else 0.0
    max_log_e = float(np.max(cum_logs)) if cum_logs.size else 0.0
    e_val = float(math.exp(max(-30.0, min(30.0, log_e))))
    max_e = float(math.exp(max(-30.0, min(30.0, max_log_e))))
    n_non_overlap = int(sel.size)
    n_losses = int(np.sum(factors < 1.0))

    if e_val >= 20.0:
        status = "strong_edge"
    elif e_val >= 2.0:
        status = "positive"
    elif n_losses >= 30 and e_val < 0.25:
        status = "retire_candidate"
    else:
        status = "neutral"

    return {
        "e_value": round(e_val, 4),
        "log_e": round(log_e, 4),
        "max_e": round(max_e, 4),
        "n_non_overlap": n_non_overlap,
        "n_losses": n_losses,
        "e_status": status,
    }


def hedge_meta_series(
    pred_matrix: np.ndarray,
    y: np.ndarray,
    c: np.ndarray,
    *,
    horizon: int = 3,
    eta: float = 0.25,
) -> np.ndarray:
    """Strictly causal online Hedge ensemble over column predictions `pred_matrix` (n, k).

    At day `t`, emits the weighted combination using weights updated only from
    closed past windows ending on or before `t - horizon` (zero future leakage).
    """
    mat = np.asarray(pred_matrix, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    c_arr = _clip_prob(c)
    if mat.ndim != 2 or mat.shape[0] != len(y_arr) or mat.shape[1] == 0:
        return c_arr.copy()

    n, k = mat.shape
    step = max(int(horizon), 1)
    out = c_arr.copy()
    log_w = np.zeros(k, dtype=float)
    lr = float(max(eta, 1e-4))
    probs = np.where(np.isfinite(mat), _clip_prob(mat), c_arr[:, None])

    for t in range(n):
        done = t - step
        if done >= 0 and np.isfinite(y_arr[done]):
            p_done = probs[done]
            yt = 1.0 if y_arr[done] > 0.5 else 0.0
            loss = -(yt * np.log(p_done) + (1.0 - yt) * np.log(1.0 - p_done))
            c_done = float(c_arr[done])
            base_loss = -(yt * math.log(c_done) + (1.0 - yt) * math.log(1.0 - c_done))
            # Update relative to climatology loss so uninformative columns decay gently.
            log_w -= lr * np.clip(loss - base_loss, -5.0, 5.0)
            log_w -= float(np.max(log_w))

        w = np.exp(np.clip(log_w, -30.0, 0.0))
        valid_t = np.isfinite(mat[t])
        w_eff = np.where(valid_t, w, 0.0)
        total = float(w_eff.sum())
        if total > 1e-12:
            out[t] = float(np.clip(np.dot(w_eff / total, probs[t]), 1e-6, 1.0 - 1e-6))
    return out


def ebh_adjust(e_values: Sequence[float], *, alpha: float = 0.05) -> list[dict[str, Any]]:
    """Apply Wang & Ramdas (2022) e-BH FDR control across simultaneous strategies.

    For `n` hypotheses sorted descending by E-value, finds the largest `k` with
    `e_(k) >= n / (alpha * k)` and flags indices `<= k` as `ebh_discovery=True`.
    Also returns the Bonferroni-style multiple-testing-adjusted `e_adj = e / n`.
    """
    n = len(e_values)
    if n == 0:
        return []
    a = float(np.clip(alpha, 1e-4, 0.5))
    vals = [float(v) if v is not None and math.isfinite(float(v)) else 1.0 for v in e_values]
    order = sorted(range(n), key=lambda idx: vals[idx], reverse=True)
    k_star = 0
    for rank_idx, orig_idx in enumerate(order, start=1):
        threshold = n / (a * rank_idx)
        if vals[orig_idx] >= threshold:
            k_star = rank_idx
    discoveries = set(order[:k_star])
    return [
        {
            "e_adj": round(vals[idx] / n, 4),
            "ebh_discovery": idx in discoveries,
        }
        for idx in range(n)
    ]
