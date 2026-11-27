"""Adaptive / detrended surprise baselining for the idea-2 world model.

Neon's probe found raw world-model surprise drifts across solar cycles, so a
static val-calibrated threshold fires on ~40% of test days and does not cleanly
discriminate upcoming mainshocks. This script converts raw surprise into
drift-invariant signals and re-runs the SAME discrimination (AUROC + Fisher/RR/OR)
to test whether LOCAL (adaptive) or DETRENDED surprise does better.

Approaches (all strictly causal — past data only, evaluated on test split only):
  - raw:        surprise_mahal as-is (the Neon baseline)
  - adaptive_z: (s - trailing_median_180d) / (1.4826 * trailing_MAD_180d)
                -> local, drift-invariant anomaly score
  - residual:   s - slow causal EMA (halflife 730d)  -> removes multi-year
                solar-cycle drift, keeps sub-annual anomaly
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import world_model_train as wmt  # noqa: E402


def causal_ema_1d(x: np.ndarray, halflife: float) -> np.ndarray:
    """NaN-safe strictly causal EMA over a 1-D series (carry-forward on NaN)."""
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    out = np.full_like(x, np.nan, dtype=np.float64)
    cur = np.nan
    for t in range(len(x)):
        v = x[t]
        if np.isfinite(v):
            cur = v if not np.isfinite(cur) else alpha * v + (1.0 - alpha) * cur
            out[t] = cur
        else:
            out[t] = cur
    return out


def trailing_median_mad(x: np.ndarray, lookback: int, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal trailing median + robust MAD using only strictly-past values."""
    T = len(x)
    med = np.full(T, np.nan, dtype=np.float64)
    mad = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        w = x[max(0, t - lookback):t]
        w = w[np.isfinite(w)]
        if w.size >= min_obs:
            m = float(np.median(w))
            med[t] = m
            mad[t] = 1.4826 * float(np.median(np.abs(w - m)))
    return med, mad


def adaptive_signals(s: np.ndarray, *, halflife: float = 730.0, lookback: int = 180, min_obs: int = 60) -> dict[str, np.ndarray]:
    trend = causal_ema_1d(s, halflife)
    residual = s - trend
    med, mad = trailing_median_mad(s, lookback, min_obs)
    az = (s - med) / np.where(np.isfinite(mad) & (mad > 1e-8), mad, 1.0)
    return {"trend": trend, "residual": residual, "adaptive_z": az}


def probe_signal(data: dict, signal: np.ndarray, label: str) -> list[dict]:
    """AUROC + top-decile alert (Fisher/RR/OR) for a signal vs target mainshocks on test only."""
    from eqpred.catalog import load_comcat
    from eqpred.eval.decluster import LABEL_V2, fresh_hits
    from eqpred.eval.mainshock import ISSUED_TARGETS
    from eqpred.regions import REGIONS
    from eqpred.stamp import parse_utc

    quakes = load_comcat()
    obs_times = parse_utc(quakes["observed_at"]).dropna()
    catalog_end = obs_times.max()
    days = data["days"]
    test_mask = data["test_mask"]

    rows: list[dict] = []
    for region_id, mag in ISSUED_TARGETS:
        for horizon in (3, 7, 30):
            hits = fresh_hits(quakes, REGIONS[region_id], mag, days, horizon, label_version=LABEL_V2)
            closed = np.asarray((days + pd.Timedelta(days=int(horizon))) <= catalog_end)
            ev_mask = test_mask & closed & np.isfinite(signal)
            if int(ev_mask.sum()) < 30:
                continue
            y = hits[ev_mask].astype(int)
            sv = signal[ev_mask]
            auroc = float(roc_auc_score(y, sv)) if (0 < y.sum() < y.size) else None
            # top-decile alert (comparable alert rate to Neon's q90)
            thr = float(np.quantile(sv, 0.90))
            hi = sv >= thr
            lo = ~hi
            if int(hi.sum()) < 5 or int(lo.sum()) < 5:
                rows.append({"region": region_id, "mag": float(mag), "horizon": horizon, "auroc": auroc, "alert_rate": None})
                continue
            a = int((hi & (y == 1)).sum())
            b = int((hi & (y == 0)).sum())
            c = int((lo & (y == 1)).sum())
            d = int((lo & (y == 0)).sum())
            rate_hi = a / (a + b)
            rate_lo = c / (c + d)
            rr = (rate_hi / rate_lo) if rate_lo > 0 else None
            corr = 0.5 if min(a, b, c, d) == 0 else 0.0
            or_val = ((a + corr) * (d + corr)) / ((b + corr) * (c + corr))
            _, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            rows.append({
                "region": region_id,
                "mag": float(mag),
                "horizon": horizon,
                "auroc": None if auroc is None else round(auroc, 4),
                "alert_rate": round(float(hi.mean()), 3),
                "rr": None if rr is None else round(rr, 3),
                "or": round(float(or_val), 3),
                "fisher_p": round(float(pval), 5),
            })
    return rows


def main() -> None:
    root = Path("data/features/wave1_daily.parquet")
    data = wmt.load_and_prepare(root)
    persist, ridge = wmt.compute_baselines(data, window=wmt.DEFAULT_WINDOW)
    wm_pred, _meta = wmt.fit_predict_joint_state(
        data, ridge, window=wmt.DEFAULT_WINDOW, checkpoint_dir=Path("data/eval/research/world_model_ckpts")
    )
    surprise = wmt.surprise_series(data["Z_raw"], wm_pred, data["M"], data["val_mask"], wmt.DEFAULT_WINDOW)
    s = surprise["surprise_mahal"]

    sig = adaptive_signals(s)

    out: dict = {"note": "adaptive/detrended surprise vs mainshocks (test split only)", "signals": {}}
    for key in ("raw", "adaptive_z", "residual"):
        arr = s if key == "raw" else sig[key]
        rows = probe_signal(data, arr, key)
        out["signals"][key] = rows

    # print comparison: AUROC (raw vs adaptive_z vs residual)
    targets = {}
    for row in out["signals"]["raw"]:
        targets[(row["region"], row["mag"], row["horizon"])] = row["auroc"]
    print("=== AUROC comparison: raw vs adaptive_z vs residual (test 2017+) ===")
    print(f"{'region':10s} {'mag':>4s} {'h':>2s}  {'raw':>7s} {'adpt_z':>7s} {'resid':>7s}")
    for (region, mag, horizon), raw_auc in sorted(targets.items()):
        az_auc = next((r["auroc"] for r in out["signals"]["adaptive_z"] if (r["region"], r["mag"], r["horizon"]) == (region, mag, horizon)), None)
        res_auc = next((r["auroc"] for r in out["signals"]["residual"] if (r["region"], r["mag"], r["horizon"]) == (region, mag, horizon)), None)
        print(f"{region:10s} {mag:>4.0f} {horizon:>2d}  {str(raw_auc):>7s} {str(az_auc):>7s} {str(res_auc):>7s}")

    # headline: global M7+ 30d top-decile alert stats
    print("\n=== global M7+ 30d top-decile alert (RR / OR / Fisher p) ===")
    for key in ("raw", "adaptive_z", "residual"):
        r = next((r for r in out["signals"][key] if r["region"] == "global" and r["horizon"] == 30), None)
        if r:
            print(f"  {key:11s} AUROC={r['auroc']}  RR={r['rr']}  OR={r['or']}  p={r['fisher_p']}")

    Path("data/eval/research/adaptive_surprise_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("\nwrote data/eval/research/adaptive_surprise_results.json")


if __name__ == "__main__":
    main()
