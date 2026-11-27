"""Idea 3 — metacognitive superforecaster: protocol + harness (local, no LLM yet).

Generates strictly point-in-time briefings (data available at issue date T only)
for a set of issue dates, plus the climatology baseline and ground truth, so an
LLM forecaster can issue probabilities and be scored on the SAME frozen answer
keys as everything else (fresh.v2, 30-day windows).

A briefing contains, for issue date T:
  - climatology (usual rate) per target region,
  - a recent-catalog summary computed causally from observed_at <= T,
  - a driver snapshot (solar/geomagnetic/tidal/catalog) at T with a 90-day trend.

Scoring: Brier score vs the climatology baseline. A forecaster beats the baseline
iff its Brier skill score > 0. No calibrated-probability claims; pilot only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eqpred.eval.idea_bench import LABELS, TAPE_FOR_LABEL, load_tape  # noqa: E402
from eqpred.catalog import load_comcat  # noqa: E402
from eqpred.stamp import parse_utc  # noqa: E402

TARGETS = {"global": 7.0, "hikurangi": 5.0, "alpine": 5.0, "kermadec": 6.0}
HORIZON = 30
DRIVER_COLS = ["sunspot_number", "kp", "imf_bz_nt", "tidal_strain", "n_m7_30d", "days_since_m7"]


def _build(issue_dates: list[pd.Timestamp]) -> dict:
    tape = load_tape(None, name=TAPE_FOR_LABEL[2])
    meta = tape["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    packed = tape["npz"]
    info = meta["horizons"][str(HORIZON)]

    quakes = load_comcat()
    qdf = pd.DataFrame({
        "obs": quakes["observed_at"],
        "avail": quakes["available_at"],
        "mag": pd.to_numeric(quakes["magnitude"], errors="coerce"),
    }).dropna(subset=["obs", "avail"])

    wm = pd.read_parquet("data/features/wave1_daily.parquet")
    wm["issue_time"] = pd.to_datetime(wm["issue_time"], utc=True)
    wm = wm.set_index("issue_time")

    briefings = []
    for T in issue_dates:
        idx = int(days.get_indexer([T], method="nearest")[0])
        T_ts = pd.Timestamp(T)

        targets = {}
        for place, mag in TARGETS.items():
            usual = float(packed[f"{HORIZON}_{place}_c"][idx])
            truth = int(packed[f"{HORIZON}_{place}_y"][idx])
            targets[place] = {"climatology": round(usual, 4), "truth": truth, "mag": mag}

        # recent catalog (causal: available_at <= T)
        known = qdf[qdf["avail"] <= T_ts]
        recent = known[known["obs"] > (T_ts - pd.Timedelta(days=365))]
        global_m6_365 = int((recent["mag"] >= 6.0).sum())
        m7 = known[known["mag"] >= 7.0]
        days_since_m7 = None if m7.empty else int((T_ts - m7["obs"].max()) / pd.Timedelta(days=1))

        # driver snapshot at T + 90-day trend
        drivers = {}
        for c in DRIVER_COLS:
            if c in wm.columns:
                series = wm[c]
                row = series.reindex([T_ts])
                val = None if bool(row.isna().all()) else float(row.iloc[0])
                trend = None
                win = series.loc[(series.index > T_ts - pd.Timedelta(days=90)) & (series.index <= T_ts)]
                if win.notna().sum() >= 20:
                    trend = round(float(win.iloc[-1] - win.iloc[0]), 4)
                drivers[c] = {"value": None if val is None or not np.isfinite(val) else round(val, 4), "trend_90d": trend}

        briefings.append({
            "date": str(T.date()),
            "targets": targets,
            "global_m6_365d": global_m6_365,
            "days_since_global_m7": days_since_m7,
            "drivers": drivers,
        })

    # baseline Brier (climatology)
    base_brier = 0.0
    n = 0
    for b in briefings:
        for place, t in b["targets"].items():
            base_brier += (t["climatology"] - t["truth"]) ** 2
            n += 1
    base_brier /= max(n, 1)

    return {"horizon_days": HORIZON, "answer_key": "fresh.v2", "n_issue_dates": len(briefings),
            "baseline_brier": round(base_brier, 5), "briefings": briefings}


def render_text(b: dict) -> str:
    lines = [f"Issue date: {b['date']}", f"Target: first/mainshock within {HORIZON} days (fresh.v2).",
             f"Global M6+ in last 365 days: {b['global_m6_365d']}.", f"Days since last global M7+: {b['days_since_global_m7']}."]
    for place, t in b["targets"].items():
        lines.append(f"  {place} (M{t['mag']:.0f}+): climatology {t['climatology']*100:.1f}%")
    lines.append("Driver snapshot (value / 90-day change):")
    for c, d in b["drivers"].items():
        lines.append(f"  {c}: {d['value']} (d90 {d['trend_90d']})")
    return "\n".join(lines)


def score(predictions: dict[str, dict[str, float]], briefings: list[dict]) -> dict:
    """predictions: {date: {place: p}}. Returns Brier + skill score vs climatology."""
    brier = 0.0
    base = 0.0
    n = 0
    for b in briefings:
        ps = predictions.get(b["date"])
        if ps is None:
            continue
        for place, t in b["targets"].items():
            p = ps.get(place)
            if p is None:
                continue
            brier += (p - t["truth"]) ** 2
            base += (t["climatology"] - t["truth"]) ** 2
            n += 1
    if n == 0:
        return {"error": "no scored cells"}
    brier /= n
    base /= n
    skill = 1.0 - brier / base if base > 0 else 0.0
    return {"n_cells": n, "brier": round(brier, 5), "baseline_brier": round(base, 5), "skill_score": round(skill, 4)}


def main() -> None:
    issue_dates = pd.date_range("2017-02-01", periods=12, freq="300D", tz="UTC")
    out = _build([pd.Timestamp(d) for d in issue_dates])
    Path("data/eval/research/superforecaster_briefings.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"=== superforecaster pilot: {out['n_issue_dates']} issue dates, {HORIZON}d, fresh.v2 ===")
    print(f"baseline (climatology) Brier: {out['baseline_brier']}")
    print("\nSample briefings (first 3):")
    for b in out["briefings"][:3]:
        print("----")
        print(render_text(b))
    print("\nwrote data/eval/research/superforecaster_briefings.json")


if __name__ == "__main__":
    main()
