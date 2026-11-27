"""Deep microquake catalog — Stage 0: small-quake rate vs the refutation battery.

Tests whether *low-magnitude* seismicity rate (below the region's mainshock floor)
carries first/mainshock skill, using the catalog's own low-magnitude tail, gated
correctly by available_at (no future leakage — unlike the removed n_geonet_m3_7d).

Spec: docs/deep-catalog.md. Diagnostic only. Output:
data/eval/research/small_quake_rate.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_refute import refute_edge
from eqpred.catalog import load_comcat
from eqpred.eval.idea_bench import TAPE_FOR_LABEL, TARGET, load_tape
from eqpred.regions import REGIONS, in_bbox

HORIZON = 30
W = 30  # lookback days for the rate
BANDS = ((3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 7.0))
OUT = Path("data/eval/research/small_quake_rate.json")


def _daily_rate(days: pd.DatetimeIndex, obs: pd.Series, avail: pd.Series) -> np.ndarray:
    """Count of events with observed_at in (T-W, T] AND available_at <= T, per day T."""
    t0 = days[0]
    obs_days = ((obs - t0) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    avail_days = ((avail - t0) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    starts = np.maximum(avail_days, obs_days)          # first day the event counts
    ends = obs_days + W                                  # last day (exclusive)
    n = len(days)
    diff = np.zeros(n + 1, dtype=float)
    s = np.clip(np.floor(starts).astype(int), 0, n)
    e = np.clip(np.floor(ends).astype(int), 0, n)
    np.add.at(diff, s, 1.0)
    np.add.at(diff, e, -1.0)
    return np.cumsum(diff)[:n]


def main() -> None:
    quakes = load_comcat()
    quakes["observed_at"] = pd.to_datetime(quakes["observed_at"], utc=True)
    quakes["available_at"] = pd.to_datetime(quakes["available_at"], utc=True)
    quakes["magnitude"] = pd.to_numeric(quakes["magnitude"], errors="coerce")

    tape2 = load_tape(None, name=TAPE_FOR_LABEL[2])
    tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
    if tape2 is None:
        raise SystemExit("v2 tape not built")
    meta = tape2["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    p2, p1 = tape2["npz"], (tape1["npz"] if tape1 else None)

    results: dict = {"note": "small-quake rate (as-of gated) vs refutation battery",
                     "regions": {}}
    for rid, region in REGIONS.items():
        if rid not in TARGET:
            continue
        floor = TARGET[rid]
        sub = quakes.loc[in_bbox(quakes, region)].copy()
        y30 = np.asarray(p2[f"{HORIZON}_{rid}_y"], dtype=float)
        y_v1 = np.asarray(p1[f"{HORIZON}_{rid}_y"], dtype=float) if p1 is not None else None
        reg: dict = {"floor": floor, "bands": {}}
        print(f"\n=== {rid} (floor M{floor:g}) ===")
        for lo, hi in BANDS:
            if hi > floor + 0.01:   # only bands strictly below the mainshock floor
                continue
            band = sub[(sub["magnitude"] >= lo) & (sub["magnitude"] < hi)]
            if band.empty:
                continue
            rate = _daily_rate(days, band["observed_at"], band["available_at"])
            res = refute_edge(rate, days, y30, y_v1)
            reg["bands"][f"M{lo:g}-{hi:g}"] = {
                "n_events": int(len(band)),
                "verdict": res["verdict"],
                "refuted_by": res["refuted_by"],
                "auroc_dev_v2": res["auroc_dev_v2"],
                "auroc_later_v2": res["auroc_later_v2"],
                "detail": res["detail"],
            }
            print(f"  M{lo:g}-{hi:g}  n={len(band):6d}  {res['verdict']:9s} "
                  f"auroc={res['auroc_dev_v2']}  by={','.join(res['refuted_by']) or '-'}")
        results["regions"][rid] = reg

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
