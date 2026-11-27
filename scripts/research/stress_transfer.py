"""Static stress transfer — Stage 0: recent stress-loading proxy (1/r^3 moment density).

Deterministic mechanics (no fitted parameters): recent nearby seismic moment weighted
by 1/r^3 — the dominant static-stress decay term — as a proxy for Coulomb stress
loading on each NZ receiver fault. Distinct from tidal Coulomb (coulomb.py) and from
box-summed Benioff strain (crust_physics.py): it weights every event by distance.

Spec: docs/stress-transfer.md. Diagnostic only. Output:
data/eval/research/stress_transfer.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_refute import refute_edge
from eqpred.catalog import load_comcat
from eqpred.eval.idea_bench import TAPE_FOR_LABEL, load_tape
from eqpred.regions import REGIONS, region_centroid_lat, region_centroid_lon

HORIZON = 30
W = 90               # recent window (days) — the loading signal is the increment
REC_DEPTH = 15.0     # km, representative seismogenic depth
MAX_R_KM = 2000.0    # only events within this distance contribute
OUT = Path("data/eval/research/stress_transfer.json")
NZ = ("hikurangi", "alpine", "kermadec")


def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    r_km = 6371.0
    dlat = np.radians(np.asarray(lat2) - lat1)
    dlon = np.radians(np.asarray(lon2) - lon1)
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(np.asarray(lat2))) * np.sin(dlon / 2.0) ** 2)
    return 2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _m0(mag: np.ndarray) -> np.ndarray:
    """Seismic moment (N·m) from magnitude (Hanks & Kanamori)."""
    return 10.0 ** (1.5 * mag + 9.1)


def _stress_proxy(days: pd.DatetimeIndex, ev: pd.DataFrame, w: np.ndarray) -> np.ndarray:
    """Weighted interval-add: each event's weight lands on days [max(avail,obs), obs+W)."""
    t0 = days[0]
    obs_days = ((ev["observed_at"] - t0) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    avail_days = ((ev["available_at"] - t0) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    starts = np.maximum(avail_days, obs_days)
    ends = obs_days + W
    n = len(days)
    diff = np.zeros(n + 1, dtype=float)
    s = np.clip(np.floor(starts).astype(int), 0, n)
    e = np.clip(np.floor(ends).astype(int), 0, n)
    np.add.at(diff, s, w)
    np.add.at(diff, e, -w)
    cum = np.cumsum(diff)[:n]
    return np.log10(1.0 + cum)


def main() -> None:
    quakes = load_comcat()
    quakes["observed_at"] = pd.to_datetime(quakes["observed_at"], utc=True)
    quakes["available_at"] = pd.to_datetime(quakes["available_at"], utc=True)
    quakes["magnitude"] = pd.to_numeric(quakes["magnitude"], errors="coerce")
    quakes["depth_km"] = pd.to_numeric(quakes["depth_km"], errors="coerce").fillna(10.0)
    quakes = quakes.loc[quakes["magnitude"].notna()].copy()

    tape2 = load_tape(None, name=TAPE_FOR_LABEL[2])
    tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
    if tape2 is None:
        raise SystemExit("v2 tape not built")
    meta = tape2["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    p2, p1 = tape2["npz"], (tape1["npz"] if tape1 else None)

    results: dict = {"note": "recent stress-loading proxy (sum M0/r^3, 90d, as-of gated)",
                     "regions": {}}
    for rid in NZ:
        region = REGIONS[rid]
        rlat = float(region_centroid_lat(region))
        rlon = float(region_centroid_lon(region))
        d = _haversine_km(rlat, rlon, quakes["lat"].to_numpy(), quakes["lon"].to_numpy())
        near = quakes.loc[d <= MAX_R_KM].copy()
        d_near = d[d <= MAX_R_KM]
        r = np.sqrt(d_near ** 2 + (near["depth_km"].to_numpy() - REC_DEPTH) ** 2)
        w = _m0(near["magnitude"].to_numpy()) / (r ** 3)   # N·m / km³

        proxy = _stress_proxy(days, near, w)
        y30 = np.asarray(p2[f"{HORIZON}_{rid}_y"], dtype=float)
        y_v1 = np.asarray(p1[f"{HORIZON}_{rid}_y"], dtype=float) if p1 is not None else None
        res = refute_edge(proxy, days, y30, y_v1)
        results["regions"][rid] = {
            "receiver": [rlat, rlon],
            "n_events_near": int(len(near)),
            "verdict": res["verdict"],
            "refuted_by": res["refuted_by"],
            "auroc_dev_v2": res["auroc_dev_v2"],
            "auroc_later_v2": res["auroc_later_v2"],
            "detail": res["detail"],
        }
        print(f"{rid:10s} n_near={len(near):6d}  {res['verdict']:9s} "
              f"auroc={res['auroc_dev_v2']}  by={','.join(res['refuted_by']) or '-'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
