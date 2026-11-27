"""Catalog review-latency audit (idea #2).

At issue time T, how many recent events (observed_at in (T-30d, T]) was the system
NOT yet able to know were >= floor? Uses the existing as-of model: first report /
delay, plus version-history magnitude-threshold crossing.

Spec: docs/catalog-latency-audit.md. Diagnostic only; modifies nothing frozen.
Output: data/eval/research/catalog_latency.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eqpred.catalog import event_available_as, load_comcat, load_comcat_versions
from eqpred.eval.idea_bench import EARLY_END, TARGET
from eqpred.regions import REGIONS, in_bbox

OUT = Path("data/eval/research/catalog_latency.json")
BANDS = ((5.0, 6.0), (6.0, 7.0), (7.0, 10.0))
LOOKBACK = pd.Timedelta(days=30)


def main() -> None:
    quakes = load_comcat()
    versions = load_comcat_versions()
    quakes["observed_at"] = pd.to_datetime(quakes["observed_at"], utc=True)
    quakes["magnitude"] = pd.to_numeric(quakes["magnitude"], errors="coerce")
    print(f"catalog: {len(quakes)} events  versions: {len(versions)} rows")

    end = quakes["observed_at"].max() - pd.Timedelta(days=60)
    Ts = pd.date_range(EARLY_END, end, freq="30D", tz="UTC")

    results: dict = {"note": "review-latency gap: recent floor+ events unknown at issue time T",
                     "regions": {}}

    for rid, region in REGIONS.items():
        if rid not in TARGET:
            continue
        floor = TARGET[rid]
        sub = quakes.loc[in_bbox(quakes, region) & (quakes["magnitude"] >= floor)].copy()
        # precise availability: first time this event was known as >= floor
        sub["avail"] = event_available_as(sub, floor, versions)
        reg: dict = {"floor": floor, "n_events": int(len(sub)), "bands": {}}
        for lo, hi in BANDS:
            band = sub[(sub["magnitude"] >= lo) & (sub["magnitude"] < hi)]
            if band.empty:
                continue
            missed, totals = [], []
            for T in Ts:
                recent = band[(band["observed_at"] > T - LOOKBACK) & (band["observed_at"] <= T)]
                if recent.empty:
                    continue
                m = int((recent["avail"] > T).sum())
                totals.append(len(recent))
                missed.append(m / len(recent))
            if totals:
                reg["bands"][f"M{lo:g}-{hi:g}"] = {
                    "n_events": int(len(band)),
                    "mean_recent_per_T": round(float(np.mean(totals)), 2),
                    "mean_missed_frac": round(float(np.mean(missed)), 4),
                    "max_missed_frac": round(float(np.max(missed)), 4),
                    "n_T": int(len(totals)),
                }
        results["regions"][rid] = reg
        print(f"{rid:10s} M>={floor:g} n={reg['n_events']} "
              f"bands={ {k: v['mean_missed_frac'] for k, v in reg['bands'].items()} }")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
