"""Fixed pre-registered multi-region GRACE scoring; retrospective research only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = '2010-01-01'
ISSUE_START = '2010-01-01'
ISSUE_END = '2016-05-31'
LAG_DAYS = 60
MAX_AGE_DAYS = 45
HORIZON_DAYS = 90
SCALE_KM = 1200
ALERT_PERCENTILE = 90.0


def horizontal_energy(tensor) -> float:
    """sqrt(Ttt^2 + Tpp^2 + 2*Ttp^2): the rotation-invariant horizontal Hessian norm."""
    t = np.asarray(tensor, dtype=float)
    if t.shape == (2, 2):
        xx, pp, tp = t[0, 0], t[1, 1], t[0, 1]
    elif t.shape == (3,):
        xx, pp, tp = t[0], t[1], t[2]
    else:
        raise ValueError('Pass a 2x2 horizontal tensor or (tt,pp,tp)')
    return float(np.sqrt(xx*xx + pp*pp + 2.0*tp*tp))


def trailing_anomaly(months: pd.DatetimeIndex, values: np.ndarray, window: int = 12,
                     minimum: int = 10) -> np.ndarray:
    """Subtract the mean of the trailing calendar months; never uses future data."""
    s = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(months))
    mean = s.rolling(window, min_periods=minimum).mean()
    return (s-mean).to_numpy()


def nuisance_design(months: pd.DatetimeIndex) -> np.ndarray:
    days = np.asarray((months-pd.Timestamp('2003-01-01', tz='UTC')).total_seconds())/86400.0
    columns = [np.ones(len(months)), days/365.25]
    for period in (365.25, 182.625, 161.0):
        columns.extend([np.sin(2*np.pi*days/period), np.cos(2*np.pi*days/period)])
    return np.column_stack(columns)


def fit_nuisance(months: pd.DatetimeIndex, values: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Return residual per column using only fit_mask rows."""
    design = nuisance_design(months)
    if fit_mask.sum() < 24 or np.linalg.matrix_rank(design[fit_mask]) < design.shape[1]:
        raise ValueError('Insufficient nuisance support')
    coefficients = np.linalg.lstsq(design[fit_mask], values[fit_mask], rcond=None)[0]
    return values-design@coefficients


def censor_mask(months: pd.DatetimeIndex, event_dates, before_days: int, after_days: int) -> np.ndarray:
    """True where a bucket falls within the censoring window of any event."""
    blocked = np.zeros(len(months), dtype=bool)
    stamps = [pd.Timestamp(stamp) for stamp in event_dates]
    if not stamps:
        return blocked
    for stamp in stamps:
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize('UTC')
        delta = np.asarray((months-stamp)/pd.Timedelta(days=1), dtype=float)
        blocked |= (delta >= -before_days) & (delta <= after_days)
    return blocked


def threshold_and_score(train_scores: np.ndarray, eval_scores: np.ndarray) -> dict:
    finite = train_scores[np.isfinite(train_scores)]
    if finite.size < 24:
        raise ValueError('Insufficient training scores')
    threshold = float(np.percentile(finite, ALERT_PERCENTILE))
    return dict(threshold=threshold, train_rate=float((finite > threshold).mean()),
                alert=(np.asarray(eval_scores) > threshold))


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC with ties averaged; NaN when a class is absent."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if labels.all() or (~labels).all():
        return float('nan')
    order = scores.argsort()
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores)+1, dtype=float)
    frame = pd.Series(ranks).groupby(pd.Series(scores)).transform('mean').to_numpy()
    positive = labels.sum()
    negative = (~labels).sum()
    return float((frame[labels].sum()-positive*(positive+1)/2)/(positive*negative))


def stratified_permutation_p(values: np.ndarray, labels: np.ndarray, strata: np.ndarray,
                             observed: float, draws: int = 2000, seed: int = 0) -> dict:
    """One-sided p for AUROC by shuffling labels only within each region."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=bool)
    strata = np.asarray(strata)
    null = np.empty(draws)
    for i in range(draws):
        shuffled = labels.copy()
        for name in np.unique(strata):
            index = np.flatnonzero(strata == name)
            shuffled[index] = rng.permutation(labels[index])
        null[i] = roc_auc(values, shuffled)
    finite = null[np.isfinite(null)]
    return dict(p=float((1+np.sum(finite >= observed))/(1+finite.size)),
                null_mean=float(finite.mean()), draws=int(finite.size))


def exact_binomial_ci(successes: int, trials: int, alpha: float = 0.05) -> list:
    """Clopper-Pearson interval without scipy."""
    from math import comb
    def tail(k, n, p):
        return sum(comb(n, i)*p**i*(1-p)**(n-i) for i in range(k, n+1))
    def bisect(fn, lo, hi):
        for _ in range(200):
            mid = (lo+hi)/2
            lo, hi = (mid, hi) if fn(mid) < alpha/2 else (lo, mid)
        return (lo+hi)/2
    lower = 0.0 if successes == 0 else bisect(lambda p: 1-tail(successes, trials, p), 0.0, 1.0)
    upper = 1.0 if successes == trials else bisect(lambda p: tail(successes+1, trials, p), 0.0, 1.0)
    return [float(lower), float(upper)]


def brier(probability, outcome) -> float:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(outcome, dtype=float)
    return float(np.mean((p-y)**2))


def matched_rate_reference(alerts: np.ndarray, outcomes: np.ndarray) -> dict:
    """Constant forecast at the alert rate: separates discrimination from alarm frequency."""
    rate = float(np.mean(alerts))
    return dict(rate=rate, brier=brier(np.full(len(alerts), rate), outcomes))
