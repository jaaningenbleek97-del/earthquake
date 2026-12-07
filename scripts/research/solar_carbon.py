"""Isolated, predeclared solar-flux / southward-Bz direction-aware retest.

This is a *bounded repair*, not another variant sweep.  It exists because the
shared refutation harness (`scripts/research/causal_refute.py`) scores a signed
physical driver with ``roc_auc_score(y, x)`` and then labels every AUROC < 0.5
as ``refuted: inverted``.  For a driver whose hypothesis is intrinsically signed
-- southward IMF Bz is negative, low F10.7 is low -- that rule confuses the
predeclared physical direction with a sign bug.  Here the direction is encoded
in the score before scoring:

    southward_bz_7d  = -(7-day trailing mean of IMF Bz)   higher = more southward
    low_flux_27d     = -(27-day trailing mean of F10.7)   higher = lower flux

Both hypotheses therefore predict a POSITIVE coefficient and AUROC > 0.5.
A negative coefficient or AUROC < 0.5 is a directional refutation and is
reported as such; it is never called a survivor and never silently "inverted".

Protocol (frozen before any score is computed, see protocol.json):
  * frozen answer key: data/eval/strategy_tape_2008_v2 (label_version 2,
    causal first/mainshock decluster, 30-day primary and 7-day secondary);
  * fit era 1990-01-01 .. 2008-12-31 with a horizon-length purge before the
    2009-01-01 holdout; the holdout is scored once and never used to fit,
    select or recalibrate anything;
  * strict non-overlap: issue days inside each era are at least one horizon
    apart, and no label window crosses the era/holdout boundary;
  * one fixed driver transform per hypothesis (no threshold, streak, lag or
    window scan);
  * day availability: OMNI rows become usable only at observed_at + 3 days,
    and a missing reading is never bridged from more than one extra day;
  * fair matched baseline: train-fitted calendar harmonics (annual +
    semiannual) in a logistic offset; paired Brier / log scores, calibration
    slope and intercept, block-bootstrap CI, and a block permutation p-value;
  * controls: a slow-level baseline (365-day flux mean / 27-day Bz mean), a
    same-season 365-day-shifted driver placebo, and a constant train-rate
    baseline.

Nothing here writes issued probabilities, cards, models, the ledger or any
frozen artifact.  Output is a new append-only directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# --- frozen protocol constants -------------------------------------------
LOW_FLUX_WINDOW = 27  # one solar rotation
BZ_WINDOW = 7         # one week, matching the existing bz_south_7d family
LOW_FLUX_MIN_PERIODS = 19
BZ_MIN_PERIODS = 5

FIT_START = "1990-01-01"
FIT_END = "2008-12-31"
HOLD_START = "2009-01-01"

PRIMARY_HORIZON = 30
SECONDARY_HORIZON = 7
HORIZONS = (PRIMARY_HORIZON, SECONDARY_HORIZON)

OMNI_LATENCY_DAYS = 3   # eqpred/ingest/omni.py LATENCY
MAX_STALE_DAYS = 1      # one extra day, never a 7-day ffill bridge

MIN_FIT = 150
MIN_EVAL = 80
MIN_POSITIVES = 10
ALPHA = 0.05
N_PERM = 1000
N_BOOT = 2000
BOOT_ALPHA = 0.05
BOOT_SEED = 7
PERM_SEED = 11
SHIFT_DAYS = 365

DRIVERS = {
    "low_flux_27d": {
        "column": "low_flux_27d",
        "slow_column": "low_flux_slow",
        "raw_column": "f107_27d",
        "expected_direction": "higher score (lower 27-day F10.7) -> higher hazard",
        "expected_sign": 1,
        "definition": "minus the 27-day trailing mean of daily OMNI F10.7; "
                      "only values available at issue day (3-day latency, <=1 stale day)",
    },
    "southward_bz_7d": {
        "column": "southward_bz_7d",
        "slow_column": "southward_bz_slow",
        "raw_column": "bz_7d",
        "expected_direction": "higher score (more negative 7-day mean Bz) -> higher hazard",
        "expected_sign": 1,
        "definition": "minus the 7-day trailing mean of daily OMNI IMF Bz (GSM); "
                      "only values available at issue day (3-day latency, <=1 stale day)",
    },
}

TAPE_NAME = "strategy_tape_2008_v2"
REGIONS = ("global", "hikurangi", "alpine", "kermadec")


# --- small numeric helpers ------------------------------------------------

def trailing_mean(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Causal trailing mean on an observed-day index; no future values."""
    s = pd.Series(series, dtype=float).sort_index()
    return s.rolling(int(window), min_periods=int(min_periods)).mean()


def asof_available(
    table: pd.DataFrame,
    days: pd.DatetimeIndex,
    value_col: str,
    latency_days: int = OMNI_LATENCY_DAYS,
    max_stale_days: int = MAX_STALE_DAYS,
) -> pd.Series:
    """Point-in-time value: the latest row available at the issue day.

    A row observed on O is available on O + latency_days.  If the freshest row
    is older than latency_days + max_stale_days the day is missing, so a gap
    cannot be silently bridged by a long forward fill.
    """
    days = pd.DatetimeIndex(days)
    work = table[["observed_at", value_col]].copy()
    work["observed_at"] = pd.to_datetime(work["observed_at"], utc=True)
    work = work.dropna(subset=["observed_at"])
    work["available_at"] = work["observed_at"] + pd.Timedelta(days=int(latency_days))
    work = work.drop_duplicates("available_at", keep="last").sort_values("available_at")
    left = pd.DataFrame({"issue_time": days}).sort_values("issue_time")
    merged = pd.merge_asof(
        left,
        work.rename(columns={"available_at": "issue_time"}),
        on="issue_time",
        direction="backward",
    )
    age_days = (merged["issue_time"] - merged["observed_at"]).dt.days - int(latency_days)
    bad = merged["observed_at"].isna() | (age_days > int(max_stale_days))
    out = pd.Series(
        merged[value_col].to_numpy(dtype=float),
        index=pd.DatetimeIndex(merged["issue_time"]),
    )
    out.loc[bad.to_numpy()] = np.nan
    return out.reindex(days)


def southward_score(bz: np.ndarray) -> np.ndarray:
    """Higher score = more southward (more negative) Bz."""
    arr = np.asarray(bz, dtype=float)
    return -arr


def low_flux_score(f107: np.ndarray) -> np.ndarray:
    """Higher score = lower solar flux."""
    arr = np.asarray(f107, dtype=float)
    return -arr


def build_panel(raw: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Availability-respecting daily driver panel on the frozen tape calendar."""
    work = raw.copy()
    work["observed_at"] = pd.to_datetime(work["observed_at"], utc=True)
    work = work.dropna(subset=["observed_at"]).sort_values("observed_at")
    work = work.drop_duplicates("observed_at", keep="last")
    work["f107"] = pd.to_numeric(work["f107"], errors="coerce")
    work["imf_bz_nt"] = pd.to_numeric(work["imf_bz_nt"], errors="coerce")

    f107_27 = trailing_mean(work.set_index("observed_at")["f107"], LOW_FLUX_WINDOW, LOW_FLUX_MIN_PERIODS)
    bz_7 = trailing_mean(work.set_index("observed_at")["imf_bz_nt"], BZ_WINDOW, BZ_MIN_PERIODS)
    f107_365 = trailing_mean(work.set_index("observed_at")["f107"], 365, 300)
    bz_27 = trailing_mean(work.set_index("observed_at")["imf_bz_nt"], 27, 19)

    def attach(smoothed: pd.Series, name: str) -> pd.Series:
        frame = pd.DataFrame({
            "observed_at": pd.DatetimeIndex(smoothed.index),
            name: smoothed.to_numpy(dtype=float),
        })
        return asof_available(frame, days, name)

    panel = pd.DataFrame(index=pd.DatetimeIndex(days))
    panel.index.name = "issue_day"
    panel["f107_27d"] = attach(f107_27, "f107_27d")
    panel["bz_7d"] = attach(bz_7, "bz_7d")
    panel["f107_365d"] = attach(f107_365, "f107_365d")
    panel["bz_27d"] = attach(bz_27, "bz_27d")

    panel["low_flux_27d"] = low_flux_score(panel["f107_27d"].to_numpy(dtype=float))
    panel["southward_bz_7d"] = southward_score(panel["bz_7d"].to_numpy(dtype=float))
    panel["low_flux_slow"] = low_flux_score(panel["f107_365d"].to_numpy(dtype=float))
    panel["southward_bz_slow"] = southward_score(panel["bz_27d"].to_numpy(dtype=float))
    panel["shift_low_flux_27d"] = panel["low_flux_27d"].shift(SHIFT_DAYS)
    panel["shift_southward_bz_7d"] = panel["southward_bz_7d"].shift(SHIFT_DAYS)
    return panel


def nonoverlap_indices(
    days: pd.DatetimeIndex,
    mask: np.ndarray,
    horizon: int,
    last_closed_day: pd.Timestamp,
) -> np.ndarray:
    """Issue days one horizon apart whose label window closes by last_closed_day."""
    days = pd.DatetimeIndex(days)
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    keep: list[int] = []
    previous: pd.Timestamp | None = None
    for i in idx:
        if days[i] + pd.Timedelta(days=int(horizon)) > last_closed_day:
            break
        if previous is None or (days[i] - previous) >= pd.Timedelta(days=int(horizon)):
            keep.append(int(i))
            previous = days[i]
    return np.asarray(keep, dtype=int)


def era_indices(
    days: pd.DatetimeIndex,
    horizon: int,
    last_closed_day: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit and holdout issue indices, purged at both boundaries, strict non-overlap."""
    days = pd.DatetimeIndex(days)
    hold_start = pd.Timestamp(HOLD_START, tz="UTC")
    closed = days + pd.Timedelta(days=int(horizon)) <= last_closed_day
    fit_mask = (
        closed
        & (days >= pd.Timestamp(FIT_START, tz="UTC"))
        & (days + pd.Timedelta(days=int(horizon)) <= hold_start)
    )
    hold_mask = closed & (days >= hold_start)
    fit_idx = nonoverlap_indices(days, fit_mask, horizon, hold_start)
    hold_idx = nonoverlap_indices(days, hold_mask, horizon, last_closed_day)
    return fit_idx, hold_idx


def calendar_design(days: pd.DatetimeIndex, harmonics: tuple[int, ...] = (1, 2)) -> np.ndarray:
    """Intercept plus annual harmonics; the fair seasonal baseline."""
    days = pd.DatetimeIndex(days)
    doy = days.dayofyear.to_numpy(dtype=float)
    cols = [np.ones(len(days))]
    for k in harmonics:
        theta = 2.0 * np.pi * k * doy / 365.25
        cols.extend([np.sin(theta), np.cos(theta)])
    return np.column_stack(cols)


def _fit_plain_logistic(design: np.ndarray, y: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(np.asarray(design, dtype=float), np.asarray(y, dtype=int))
    return model


def fit_offset_logistic(z: np.ndarray, y: np.ndarray, baseline: np.ndarray, l2: float = 1.0) -> dict:
    """L2 logistic correction to a fixed baseline log-odds, train-only scaling."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    ok = np.isfinite(z) & np.isfinite(y) & np.isfinite(baseline)
    z, y, baseline = z[ok], y[ok], baseline[ok]
    if z.size == 0 or len(np.unique(y)) != 2:
        raise ValueError("fit_offset_logistic needs finite rows and both outcome classes")
    mean = float(np.mean(z))
    scale = float(np.std(z))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    xs = (z - mean) / scale
    design = np.column_stack([np.ones(z.size), xs])
    offset = logit(np.clip(baseline, 1e-6, 1.0 - 1e-6))
    penalty = np.array([0.0, float(l2)])

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = offset + design @ beta
        loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(penalty * beta ** 2))
        gradient = design.T @ (expit(eta) - y) + penalty * beta
        return loss, gradient

    fitted = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not fitted.success:
        raise RuntimeError("logistic offset fit failed: " + str(fitted.message))
    return {"mean": mean, "scale": scale, "beta": fitted.x}


def predict_offset(fitted: dict, z: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    xs = (z - fitted["mean"]) / fitted["scale"]
    design = np.column_stack([np.ones(z.size), xs])
    offset = logit(np.clip(baseline, 1e-6, 1.0 - 1e-6))
    return expit(offset + design @ fitted["beta"])


def paired_scores(y: np.ndarray, prob: np.ndarray, baseline: np.ndarray) -> dict:
    """Proper scores and calibration for a paired candidate/baseline comparison."""
    y, prob, baseline = (np.asarray(a, dtype=float) for a in (y, prob, baseline))
    ok = np.isfinite(y) & np.isfinite(prob) & np.isfinite(baseline)
    y, p, b = y[ok], prob[ok], baseline[ok]
    if y.size == 0:
        return {"n": 0}
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    b = np.clip(b, 1e-6, 1.0 - 1e-6)
    candidate_brier = float(np.mean((p - y) ** 2))
    baseline_brier = float(np.mean((b - y) ** 2))
    candidate_log = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    baseline_log = float(-np.mean(y * np.log(b) + (1.0 - y) * np.log(1.0 - b)))
    gain = y * np.log(p / b) + (1.0 - y) * np.log((1.0 - p) / (1.0 - b))
    intercept = slope = None
    if len(np.unique(y)) == 2:
        model = _fit_plain_logistic(logit(p).reshape(-1, 1), y)
        intercept = float(model.intercept_[0])
        slope = float(model.coef_[0, 0])
    return {
        "n": int(y.size),
        "positives": int(y.sum()),
        "brier": candidate_brier,
        "baseline_brier": baseline_brier,
        "brier_skill": 1.0 - candidate_brier / baseline_brier if baseline_brier > 0 else None,
        "log_loss": candidate_log,
        "baseline_log_loss": baseline_log,
        "mean_log_gain": float(np.mean(gain)),
        "mean_probability": float(np.mean(p)),
        "observed_frequency": float(np.mean(y)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def skill_score(brier: float, reference_brier: float) -> float | None:
    """1 - Brier/reference; the fraction of reference Brier removed."""
    if reference_brier is None or not np.isfinite(reference_brier) or reference_brier <= 0:
        return None
    return 1.0 - float(brier) / float(reference_brier)


def block_bootstrap_mean_ci(
    values: np.ndarray,
    block: int,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = BOOT_ALPHA,
) -> dict:
    """Moving-block bootstrap CI for a mean of serially dependent per-day values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    n = x.size
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        pieces = [np.take(x, np.arange(s, s + block), mode="wrap") for s in starts]
        draw = np.concatenate(pieces)[:n]
        means[i] = float(np.mean(draw))
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"mean": float(np.mean(x)), "lo": float(lo), "hi": float(hi), "n": int(n)}


def block_permutation_p(
    y: np.ndarray,
    prob: np.ndarray,
    baseline: np.ndarray,
    block: int,
    n_perm: int = N_PERM,
    seed: int = PERM_SEED,
) -> dict:
    """One-sided block-permutation p for Brier improvement over the baseline.

    Labels are permuted in contiguous blocks, preserving short-range (clustered)
    dependence while breaking the driver/outcome alignment.  Positive gains only.
    """
    y, prob, baseline = (np.asarray(a, dtype=float) for a in (y, prob, baseline))
    ok = np.isfinite(y) & np.isfinite(prob) & np.isfinite(baseline)
    y, p, b = y[ok], np.clip(prob[ok], 1e-6, 1 - 1e-6), np.clip(baseline[ok], 1e-6, 1 - 1e-6)
    n = y.size
    if n == 0:
        return {"p_value": None, "observed_gain": None, "n": 0}
    observed = float(np.mean((b - y) ** 2) - np.mean((p - y) ** 2))
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    pad = n_blocks * block - n
    ypad = np.concatenate([y, y[:pad]]) if pad else y.copy()
    blocks = ypad.reshape(n_blocks, block)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        shuffled = blocks[rng.permutation(n_blocks)].reshape(-1)[:n]
        gain = float(np.mean((b - shuffled) ** 2) - np.mean((p - shuffled) ** 2))
        if gain >= observed:
            hits += 1
    return {"p_value": (1.0 + hits) / (1.0 + n_perm), "observed_gain": observed, "n": int(n)}


def direction_verdict(
    train_coef: float | None,
    holdout_auroc: float | None,
    perm_p: float | None,
    brier_gain: float | None,
    n: int,
    positives: int,
) -> dict:
    """Predeclared direction-aware gate.

    The hypothesis direction is positive.  AUROC < 0.5 or a non-positive fitted
    coefficient is a directional refutation, never a survivor.  Low power is
    reported as insufficient power, not as evidence for or against.
    """
    direction_ok = bool(
        train_coef is not None
        and np.isfinite(train_coef)
        and train_coef > 0
        and holdout_auroc is not None
        and np.isfinite(holdout_auroc)
        and holdout_auroc > 0.5
    )
    if n < MIN_EVAL or positives < MIN_POSITIVES:
        status = "insufficient_power"
    elif not direction_ok:
        status = "refuted_direction"
    elif (
        perm_p is not None
        and np.isfinite(perm_p)
        and perm_p <= ALPHA
        and brier_gain is not None
        and np.isfinite(brier_gain)
        and brier_gain > 0
    ):
        status = "supported"
    else:
        status = "no_evidence"
    return {"status": status, "direction_ok": direction_ok}


def auroc(y: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s)
    if int(ok.sum()) < 20:
        return None
    yy = y[ok].astype(int)
    if not (0 < yy.sum() < yy.size):
        return None
    return float(roc_auc_score(yy, s[ok]))


def holm_adjust(pvalues: list[float | None]) -> list[float | None]:
    indexed = [(i, float(p)) for i, p in enumerate(pvalues) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvalues)
    if not indexed:
        return out
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    running = 0.0
    for rank, (i, p) in enumerate(indexed):
        adjusted = min(1.0, p * (m - rank))
        running = max(running, adjusted)
        out[i] = running
    return out


# --- runner ---------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _latest_omni(root: Path) -> Path:
    folder = root / "data" / "raw" / "nasa.omni"
    files = sorted(folder.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no OMNI parquet under {folder}")
    return files[-1]


def _protocol(root: Path, out_dir: Path) -> dict:
    tape = root / "data" / "eval" / TAPE_NAME
    omni = _latest_omni(root)
    script = Path(__file__).resolve()
    return {
        "protocol": "solar_carbon.v1",
        "predeclared_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
        "status": "predeclared before scoring",
        "repairs": [
            "causal_refute.py treats AUROC < 0.5 as refuted:inverted even when the "
            "hypothesis is intrinsically signed; this harness encodes the direction "
            "in the driver and tests a positive coefficient only",
            "existing Bz sweeps were correlation screens without calibration or proper scores",
        ],
        "hypotheses": {
            name: {
                "expected_direction": spec["expected_direction"],
                "expected_sign": spec["expected_sign"],
                "definition": spec["definition"],
            }
            for name, spec in DRIVERS.items()
        },
        "windows": {
            "low_flux_days": LOW_FLUX_WINDOW,
            "southward_bz_days": BZ_WINDOW,
            "slow_flux_days": 365,
            "slow_bz_days": 27,
            "shift_days": SHIFT_DAYS,
        },
        "answer_key": {
            "tape": TAPE_NAME,
            "label_version": 2,
            "label_family": "causal first/mainshock decluster (v2)",
            "horizons_days": list(HORIZONS),
            "primary_horizon_days": PRIMARY_HORIZON,
            "regions": {r: None for r in REGIONS},
        },
        "split": {
            "fit_start": FIT_START,
            "fit_end": FIT_END,
            "holdout_start": HOLD_START,
            "purge_days": "one horizon at each boundary; fit label windows close before holdout",
            "holdout_use": "scored once; no fit, selection or recalibration on holdout",
        },
        "sampling": {
            "rule": "strict non-overlap: consecutive issue days at least one horizon apart",
            "drop_windows_crossing_boundary": True,
        },
        "availability": {
            "source": "OMNI daily, observed_at + 3 day latency",
            "max_stale_days": MAX_STALE_DAYS,
            "rule": "missing reading stays missing; no 7-day ffill bridge",
        },
        "baselines": {
            "constant": "train-era hit rate",
            "calendar": "intercept + annual + semiannual harmonics, fitted on fit era",
            "slow_level": "calendar + 365-day flux mean (flux) or 27-day Bz mean (Bz)",
            "shifted_placebo": "same driver shifted 365 days (same season, no event alignment)",
        },
        "scores": {
            "proper": ["Brier", "log loss", "Brier skill vs calendar"],
            "paired": "candidate vs identical-row calendar baseline",
            "uncertainty": f"moving-block bootstrap ({N_BOOT} draws) and one-sided "
                           f"block permutation ({N_PERM} draws, 90-calendar-day blocks)",
            "calibration": "holdout logistic intercept and slope of y on logit(p)",
            "direction_gate": "positive train coefficient AND holdout AUROC > 0.5; "
                              "Holm over the primary family; low power reported separately",
        },
        "multiplicity": {
            "family": "2 drivers x 4 regions x 2 horizons = 16 trials",
            "primary_family": "2 drivers x 4 regions x 30-day = 8 trials",
            "method": "Holm-Bonferroni within each horizon family",
        },
        "inputs": {
            "omni_raw": str(omni.relative_to(root)),
            "omni_sha256": _sha256(omni),
            "tape_npz_sha256": _sha256(tape / "tape.npz"),
            "tape_meta_sha256": _sha256(tape / "meta.json"),
            "script_sha256": _sha256(script),
        },
        "outputs": {"directory": str(out_dir)},
    }


def _arm_scores(y: np.ndarray, prob: np.ndarray, baseline: np.ndarray, block: int) -> dict:
    scores = paired_scores(y, prob, baseline)
    scores["perm"] = block_permutation_p(y, prob, baseline, block=block)
    scores["gain_ci"] = block_bootstrap_mean_ci(
        (baseline - y) ** 2 - (prob - y) ** 2, block=block
    )
    return scores


def run(root: Path, out_dir: Path) -> dict:
    if (out_dir / "results.json").exists():
        raise SystemExit(f"refusing to overwrite append-only output: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol = _protocol(root, out_dir)
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    from eqpred.eval.strategy_desk import load_tape
    from eqpred.ingest.run import latest_raw
    from eqpred.stamp import parse_utc

    tape = load_tape(root, name=TAPE_NAME)
    if tape is None:
        raise SystemExit(f"frozen tape missing: {TAPE_NAME}")
    meta = tape["meta"]
    if int(meta.get("label_version", 1)) != 2:
        raise SystemExit("refusing to run: tape is not label version 2")
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    last_closed_day = days[-1]
    protocol["answer_key"]["regions"] = meta["horizons"][str(PRIMARY_HORIZON)]["mags"]
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    raw = latest_raw("nasa.omni", root)
    panel = build_panel(raw, days)
    panel_out = panel.copy()
    panel_out.index.name = "issue_day"
    panel_out.reset_index().to_csv(out_dir / "driver_panel.csv", index=False)

    trials: list[dict] = []
    for horizon in HORIZONS:
        fit_idx, hold_idx = era_indices(days, horizon, last_closed_day)
        block = max(1, 90 // horizon)

        for region in REGIONS:
            y_all = np.asarray(tape["npz"][f"{horizon}_{region}_y"], dtype=float)
            if y_all.size != len(days):
                raise SystemExit(f"tape length mismatch for {horizon}_{region}")
            mags = meta["horizons"][str(horizon)]["mags"]
            mag = float(mags[region])

            y_fit_all = y_all[fit_idx]
            y_hold_all = y_all[hold_idx]
            cal_fit = calendar_design(days[fit_idx])
            cal_hold = calendar_design(days[hold_idx])
            baseline_model = _fit_plain_logistic(cal_fit, y_fit_all)
            base_fit = baseline_model.predict_proba(cal_fit)[:, 1]
            base_hold = baseline_model.predict_proba(cal_hold)[:, 1]
            constant = float(np.mean(y_fit_all))

            for name, spec in DRIVERS.items():
                fast = panel[spec["column"]].to_numpy(dtype=float)
                slow = panel[spec["slow_column"]].to_numpy(dtype=float)
                raw_signed = panel[spec["raw_column"]].to_numpy(dtype=float)
                shifted = panel["shift_" + spec["column"]].to_numpy(dtype=float)

                x_fit = fast[fit_idx]
                x_hold = fast[hold_idx]
                s_fit = slow[fit_idx]
                s_hold = slow[hold_idx]
                sh_fit = shifted[fit_idx]
                sh_hold = shifted[hold_idx]

                fit_ok = np.isfinite(x_fit) & np.isfinite(y_fit_all) & np.isfinite(base_fit)
                hold_ok = np.isfinite(x_hold) & np.isfinite(y_hold_all) & np.isfinite(base_hold)

                trial = {
                    "driver": name,
                    "region": region,
                    "magnitude_min": mag,
                    "horizon_days": horizon,
                    "label_version": 2,
                    "fit_era": f"{FIT_START}..{FIT_END}",
                    "holdout_start": HOLD_START,
                    "n_fit_available": int(fit_idx.size),
                    "n_fit": int(fit_ok.sum()),
                    "n_fit_pos": int(np.nansum(y_fit_all[fit_ok])),
                    "n_eval_available": int(hold_idx.size),
                    "n_eval": int(hold_ok.sum()),
                    "n_eval_pos": int(np.nansum(y_hold_all[hold_ok])),
                    "coverage_fit": float(fit_ok.mean()) if fit_idx.size else None,
                    "coverage_eval": float(hold_ok.mean()) if hold_idx.size else None,
                    "expected_sign": spec["expected_sign"],
                    "expected_direction": spec["expected_direction"],
                }

                # Directional strength and descriptive association.
                trial["driver_auroc"] = auroc(y_hold_all[hold_ok], x_hold[hold_ok])
                trial["auc_margin"] = (
                    None if trial["driver_auroc"] is None else trial["driver_auroc"] - 0.5
                )
                trial["raw_signed_auroc"] = auroc(
                    y_hold_all[hold_ok], raw_signed[hold_idx][hold_ok]
                )
                if int(hold_ok.sum()) >= 20 and np.isfinite(x_hold[hold_ok]).all():
                    rho, pval = spearmanr(x_hold[hold_ok], y_hold_all[hold_ok])
                    trial["spearman_rho"] = float(rho)
                    trial["spearman_p"] = float(pval)
                else:
                    trial["spearman_rho"] = None
                    trial["spearman_p"] = None

                # Constant train-rate baseline, same eval rows.
                const_scores = _arm_scores(
                    y_hold_all[hold_ok],
                    np.full(int(hold_ok.sum()), constant),
                    base_hold[hold_ok],
                    block,
                )
                trial["constant_rate"] = constant
                trial["constant_brier"] = const_scores["brier"]
                calendar_brier = float(
                    np.mean((base_hold[hold_ok] - y_hold_all[hold_ok]) ** 2)
                )
                trial["calendar_brier"] = calendar_brier
                trial["calendar_skill_vs_constant"] = skill_score(
                    calendar_brier, const_scores["brier"]
                )

                # Candidate vs calendar baseline, fair identical rows.
                if (
                    int(fit_ok.sum()) >= MIN_FIT
                    and len(np.unique(y_fit_all[fit_ok])) == 2
                    and int(hold_ok.sum()) > 0
                ):
                    fitted = fit_offset_logistic(
                        x_fit[fit_ok], y_fit_all[fit_ok], base_fit[fit_ok]
                    )
                    p_hold = predict_offset(fitted, x_hold[hold_ok], base_hold[hold_ok])
                    cand = _arm_scores(
                        y_hold_all[hold_ok], p_hold, base_hold[hold_ok], block
                    )
                    trial.update({
                        "train_coef": float(fitted["beta"][1]),
                        "train_intercept": float(fitted["beta"][0]),
                        "model_auroc": auroc(y_hold_all[hold_ok], p_hold),
                        "brier": cand["brier"],
                        "baseline_brier": cand["baseline_brier"],
                        "brier_skill": cand["brier_skill"],
                        "brier_gain": cand["perm"]["observed_gain"],
                        "gain_ci_lo": cand["gain_ci"]["lo"],
                        "gain_ci_hi": cand["gain_ci"]["hi"],
                        "log_loss": cand["log_loss"],
                        "baseline_log_loss": cand["baseline_log_loss"],
                        "mean_log_gain": cand["mean_log_gain"],
                        "mean_probability": cand["mean_probability"],
                        "observed_frequency": cand["observed_frequency"],
                        "calibration_intercept": cand["calibration_intercept"],
                        "calibration_slope": cand["calibration_slope"],
                        "perm_p": cand["perm"]["p_value"],
                    })
                else:
                    trial.update({k: None for k in (
                        "train_coef", "train_intercept", "model_auroc", "brier",
                        "baseline_brier", "brier_skill", "brier_gain", "gain_ci_lo",
                        "gain_ci_hi", "log_loss", "baseline_log_loss", "mean_log_gain",
                        "mean_probability", "observed_frequency", "calibration_intercept",
                        "calibration_slope", "perm_p",
                    )})

                # Slow-level matched baseline and candidate over it.
                slow_ok_fit = fit_ok & np.isfinite(s_fit)
                slow_ok_hold = hold_ok & np.isfinite(s_hold)
                if int(slow_ok_fit.sum()) >= MIN_FIT and len(np.unique(y_fit_all[slow_ok_fit])) == 2:
                    slow_model = _fit_plain_logistic(
                        np.column_stack([cal_fit[slow_ok_fit], s_fit[slow_ok_fit]]),
                        y_fit_all[slow_ok_fit],
                    )
                    slow_fit_p = slow_model.predict_proba(
                        np.column_stack([cal_fit[slow_ok_fit], s_fit[slow_ok_fit]])
                    )[:, 1]
                    slow_hold_p = slow_model.predict_proba(
                        np.column_stack([cal_hold[slow_ok_hold], s_hold[slow_ok_hold]])
                    )[:, 1]
                    pale = _arm_scores(
                        y_hold_all[slow_ok_hold],
                        slow_hold_p,
                        base_hold[slow_ok_hold],
                        block,
                    )
                    trial["slow_vs_calendar_brier_skill"] = pale["brier_skill"]
                    trial["slow_vs_calendar_perm_p"] = pale["perm"]["p_value"]
                    trial["slow_level_correlation"] = float(
                        np.corrcoef(x_fit[slow_ok_fit], s_fit[slow_ok_fit])[0, 1]
                    )
                    if int(slow_ok_fit.sum()) >= MIN_FIT:
                        fitted_slow = fit_offset_logistic(
                            x_fit[slow_ok_fit], y_fit_all[slow_ok_fit], slow_fit_p
                        )
                        p_hold_slow = predict_offset(
                            fitted_slow, x_hold[slow_ok_hold], slow_hold_p
                        )
                        over = _arm_scores(
                            y_hold_all[slow_ok_hold], p_hold_slow, slow_hold_p, block
                        )
                        trial["brier_skill_vs_slow"] = over["brier_skill"]
                        trial["brier_gain_vs_slow"] = over["perm"]["observed_gain"]
                        trial["perm_p_vs_slow"] = over["perm"]["p_value"]
                        trial["train_coef_vs_slow"] = float(fitted_slow["beta"][1])
                    else:
                        trial.update({k: None for k in (
                            "brier_skill_vs_slow", "brier_gain_vs_slow",
                            "perm_p_vs_slow", "train_coef_vs_slow",
                        )})
                else:
                    trial.update({k: None for k in (
                        "slow_vs_calendar_brier_skill", "slow_vs_calendar_perm_p",
                        "slow_level_correlation", "brier_skill_vs_slow",
                        "brier_gain_vs_slow", "perm_p_vs_slow", "train_coef_vs_slow",
                    )})

                # Same-season 365-day-shifted placebo.
                sh_ok_fit = fit_ok & np.isfinite(sh_fit)
                sh_ok_hold = hold_ok & np.isfinite(sh_hold)
                if (
                    int(sh_ok_fit.sum()) >= MIN_FIT
                    and len(np.unique(y_fit_all[sh_ok_fit])) == 2
                    and int(sh_ok_hold.sum()) >= MIN_EVAL
                ):
                    sh_model = fit_offset_logistic(
                        sh_fit[sh_ok_fit], y_fit_all[sh_ok_fit], base_fit[sh_ok_fit]
                    )
                    sh_p = predict_offset(sh_model, sh_hold[sh_ok_hold], base_hold[sh_ok_hold])
                    placebo = _arm_scores(
                        y_hold_all[sh_ok_hold], sh_p, base_hold[sh_ok_hold], block
                    )
                    trial["shift_brier_skill"] = placebo["brier_skill"]
                    trial["shift_perm_p"] = placebo["perm"]["p_value"]
                    trial["shift_train_coef"] = float(sh_model["beta"][1])
                    trial["shift_n_eval"] = int(sh_ok_hold.sum())
                else:
                    trial["shift_brier_skill"] = None
                    trial["shift_perm_p"] = None
                    trial["shift_train_coef"] = None
                    trial["shift_n_eval"] = 0

                verdict = direction_verdict(
                    trial.get("train_coef"),
                    trial.get("driver_auroc"),
                    trial.get("perm_p"),
                    trial.get("brier_gain"),
                    trial.get("n_eval", 0),
                    trial.get("n_eval_pos", 0),
                )
                trial.update(verdict)
                if trial["status"] == "insufficient_power":
                    reasons = []
                    if trial["n_eval"] < MIN_EVAL:
                        reasons.append(f"n_eval<{MIN_EVAL}")
                    if trial["n_eval_pos"] < MIN_POSITIVES:
                        reasons.append(f"positives<{MIN_POSITIVES}")
                    if trial["n_fit"] < MIN_FIT:
                        reasons.append(f"n_fit<{MIN_FIT}")
                    trial["insufficient_reason"] = ",".join(reasons) or "coverage"
                else:
                    trial["insufficient_reason"] = None
                trials.append(trial)

    # Holm within each horizon family.
    for horizon in HORIZONS:
        block_rows = [t for t in trials if t["horizon_days"] == horizon]
        adjusted = holm_adjust([t.get("perm_p") for t in block_rows])
        for row, q in zip(block_rows, adjusted, strict=True):
            row["perm_p_holm"] = q
            row["status_holm"] = (
                "supported"
                if row["status"] == "supported" and q is not None and q <= ALPHA
                else ("no_evidence" if row["status"] == "supported" else row["status"])
            )

    frame = pd.DataFrame(trials)
    frame.to_csv(out_dir / "trials.csv", index=False)

    primary = [t for t in trials if t["horizon_days"] == PRIMARY_HORIZON]
    supported = [t for t in primary if t["status_holm"] == "supported"]
    raw_supported = [t for t in primary if t["status"] == "supported"]
    by_status: dict[str, int] = {}
    by_status_holm: dict[str, int] = {}
    for t in trials:
        key = f"{t['horizon_days']}d:{t['status']}"
        by_status[key] = by_status.get(key, 0) + 1
        key_holm = f"{t['horizon_days']}d:{t['status_holm']}"
        by_status_holm[key_holm] = by_status_holm.get(key_holm, 0) + 1

    results = {
        "protocol": "solar_carbon.v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "writes_issued_p": False,
        "label_version": 2,
        "tape": TAPE_NAME,
        "primary_horizon_days": PRIMARY_HORIZON,
        "n_trials": len(trials),
        "n_primary_trials": len(primary),
        "n_primary_supported_raw": len(raw_supported),
        "n_primary_supported_holm": len(supported),
        "supported_primary": [
            {k: t[k] for k in (
                "driver", "region", "horizon_days", "brier_skill", "perm_p",
                "perm_p_holm", "driver_auroc", "model_auroc", "calibration_slope",
                "n_eval", "n_eval_pos",
            )}
            for t in supported
        ],
        "status_counts_raw": by_status,
        "status_counts_holm": by_status_holm,
        "trials": trials,
        "notes": [
            "Direction is predeclared: both scores are positive-up. AUROC < 0.5 or a "
            "negative fitted coefficient is a directional refutation, not an inverted survivor.",
            "The 30-day family is primary; the 7-day family is a declared secondary "
            "short-horizon check and is not pooled with it.",
            "Strict non-overlap: one issue day per horizon within each era.",
            "Holdout 2009+ was not used to fit, select or recalibrate anything.",
            "Bz southward is seasonally modulated (Russell-McPherron); the calendar "
            "baseline and the 365-day-shifted placebo exist to absorb that.",
            "A null does not prove the absence of an effect; it bounds what this "
            "smooth weekly/monthly level can add over a seasonal baseline.",
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "solar_carbon.v1 — direction-aware solar flux / southward Bz retest",
        f"tape={TAPE_NAME} label_version=2 horizons={HORIZONS}",
        f"fit {FIT_START}..{FIT_END}  holdout {HOLD_START}+  strict non-overlap",
        f"trials={len(trials)}  primary={len(primary)}  primary_supported_holm={len(supported)}",
        "",
        f"{'driver':18s} {'region':10s} {'h':>3s} {'n':>4s} {'pos':>4s} "
        f"{'auc':>6s} {'skill':>7s} {'perm_p':>7s} {'holm':>6s} {'coef':>7s}  status",
    ]
    for t in sorted(trials, key=lambda r: (r["horizon_days"], r["driver"], r["region"])):
        def fmt(v, spec="{:.3f}"):
            return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else spec.format(v)
        lines.append(
            f"{t['driver']:18s} {t['region']:10s} {t['horizon_days']:3d} "
            f"{t['n_eval']:4d} {t['n_eval_pos']:4d} {fmt(t.get('driver_auroc')):>6s} "
            f"{fmt(t.get('brier_skill'), '{:+.4f}'):>7s} {fmt(t.get('perm_p'), '{:.4f}'):>7s} "
            f"{fmt(t.get('perm_p_holm'), '{:.4f}'):>6s} {fmt(t.get('train_coef'), '{:+.3f}'):>7s}  "
            f"{t['status_holm']}"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    (out_dir / "execution.log").write_text(text, encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "src"))
    run(root, args.out.resolve())


if __name__ == "__main__":
    main()
