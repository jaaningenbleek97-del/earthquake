"""Stage B — refute the InSAR LOS time-series (idea #6) on a 2015+ split.

The standing `refute_edge` battery uses develop<=2008 / later>=2009, but Sentinel-1
InSAR only exists 2015+, so this runs the *same four tests* (AUROC, detrend,
sign-stability, phase-surrogate, aftershock v1-vs-v2) on a custom train/holdout split
inside the InSAR era. Reuses causal_refute's test primitives.

Diagnostic only. Output: data/eval/research/insar_stage_b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_refute import _auroc, _detrend, phase_randomize  # noqa: E402
from eqpred.eval.idea_bench import TAPE_FOR_LABEL, load_tape  # noqa: E402

HORIZON = 30
TRAIN_FRAC = 0.6
FRAME_TO_REGION = {"hikurangi": "hikurangi", "bop": "hikurangi", "hawkes": "hikurangi",
                   "alpine": "alpine"}
OUT = Path("data/eval/research/insar_stage_b.json")


def refute_window(x: np.ndarray, days: pd.DatetimeIndex, y_v2: np.ndarray,
                  y_v1: np.ndarray | None) -> dict:
    """refute_edge's four tests, with the split = first TRAIN_FRAC of the InSAR era."""
    n = len(days)
    split = int(n * TRAIN_FRAC)
    train = np.arange(n) < split
    hold = ~train
    t = np.arange(n, dtype=float)

    auroc_train = _auroc(x[train], y_v2[train])
    auroc_hold = _auroc(x[hold], y_v2[hold])

    fails: list[str] = []
    detail: dict = {"n_days": n, "split_day": str(days[split].date()),
                    "auroc_train": None if auroc_train is None else round(auroc_train, 4),
                    "auroc_holdout": None if auroc_hold is None else round(auroc_hold, 4)}

    # T1 detrend
    x_res = _detrend(x, t, train)
    raw_eff = abs((auroc_train or 0.5) - 0.5)
    res_eff = abs((_auroc(x_res[train], y_v2[train]) or 0.5) - 0.5)
    if raw_eff > 0.02 and res_eff < 0.5 * raw_eff:
        fails.append("detrend")

    # T2 sign-stability (train halves)
    mid = int(split // 2)
    h1 = train & (np.arange(n) < mid)
    h2 = train & (np.arange(n) >= mid)
    a1 = _auroc(x[h1], y_v2[h1])
    a2 = _auroc(x[h2], y_v2[h2])
    detail["auroc_half1"] = None if a1 is None else round(a1, 4)
    detail["auroc_half2"] = None if a2 is None else round(a2, 4)
    if a1 is not None and a2 is not None and (a1 - 0.5) * (a2 - 0.5) < 0 \
            and abs(a1 - 0.5) > 0.02 and abs(a2 - 0.5) > 0.02:
        fails.append("sign_flip")

    # T3 aftershock (v1 vs v2)
    if y_v1 is not None:
        auroc_train_v1 = _auroc(x[train], y_v1[train])
        detail["auroc_train_v1"] = None if auroc_train_v1 is None else round(auroc_train_v1, 4)
        if auroc_train_v1 is not None and auroc_train is not None:
            if abs(auroc_train_v1 - 0.5) > 0.02 and abs(auroc_train - 0.5) < 0.02:
                fails.append("aftershock_only")

    # T4 surrogate
    rng = np.random.default_rng(0)
    obs_eff = abs((auroc_train or 0.5) - 0.5)
    if obs_eff > 0.02:
        surr_effs = []
        for _ in range(200):
            xs = phase_randomize(x, rng)
            s = _auroc(xs[train], y_v2[train])
            if s is not None:
                surr_effs.append(abs(s - 0.5))
        if surr_effs:
            p = float((1 + sum(1 for s in surr_effs if s >= obs_eff)) / (1 + len(surr_effs)))
            detail["surrogate_p"] = round(p, 4)
            if p > 0.05:
                fails.append("surrogate")

    if auroc_train is None or abs(auroc_train - 0.5) <= 0.02:
        verdict, fails = "refuted", (fails or ["null"])
    elif auroc_train < 0.5:
        verdict, fails = "refuted", fails + ["inverted"]
    elif fails:
        verdict = "refuted"
    else:
        verdict = "SURVIVED"
    return {"verdict": verdict, "refuted_by": fails, "detail": detail,
            "auroc_train": None if auroc_train is None else round(auroc_train, 4),
            "auroc_holdout": None if auroc_hold is None else round(auroc_hold, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="inverted", choices=["chain", "inverted"],
                    help="chain=frame-average chain, inverted=small-baseline inversion")
    ap.add_argument("--feature", default=None, help="spatial feature (std_mm|grad_mm); "
                    "reads insar_los_pattern_{slug}_{feature}.csv")
    args = ap.parse_args()
    if args.feature:
        tag = "pattern_"
        out_path = Path(f"data/eval/research/insar_stage_b_pattern_{args.feature}.json")
    else:
        tag = "" if args.source == "chain" else "inverted_"
        out_path = Path(f"data/eval/research/insar_stage_b_{args.source}.json")

    tape2 = load_tape(None, name=TAPE_FOR_LABEL[2])
    tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
    meta = tape2["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    p2 = tape2["npz"]; p1 = tape1["npz"] if tape1 else None

    note = (f"InSAR LOS pattern {args.feature} vs v2 mainshock label, 2015+ split"
            if args.feature
            else f"InSAR LOS {args.source} vs v2 mainshock label, 2015+ split")
    results: dict = {"note": note, "frames": {}}
    for slug, region in FRAME_TO_REGION.items():
        if args.feature:
            csv = Path(f"data/eval/research/insar_los_pattern_{slug}_{args.feature}.csv")
        else:
            csv = Path(f"data/eval/research/insar_los_{tag}{slug}.csv")
        if not csv.exists():
            results["frames"][slug] = {"missing": True}
            print(f"{slug}: no CSV yet")
            continue
        los = pd.read_csv(csv, parse_dates=["epoch"])
        if los.empty or len(los) < 12:
            results["frames"][slug] = {"note": "too few epochs"}
            print(f"{slug}: too few epochs ({len(los)})")
            continue
        # forward-fill LOS onto the daily tape, then clip to the InSAR era
        los = los.sort_values("epoch")
        ff = pd.Series(los["los_mm"].to_numpy(), index=los["epoch"].dt.tz_convert("UTC"))
        x_full = ff.reindex(days, method="ffill")
        ok = x_full.notna()
        if ok.sum() < 60:
            results["frames"][slug] = {"note": "insufficient overlap with tape"}
            continue
        x = x_full[ok].to_numpy(dtype=float)
        d_sub = days[ok]
        y30 = np.asarray(p2[f"{HORIZON}_{region}_y"], dtype=float)[ok.to_numpy()]
        y_v1 = np.asarray(p1[f"{HORIZON}_{region}_y"], dtype=float)[ok.to_numpy()] if p1 is not None else None

        res = refute_window(x, d_sub, y30, y_v1)
        res["n_epochs"] = int(len(los))
        res["date_range"] = [str(d_sub[0].date()), str(d_sub[-1].date())]
        results["frames"][slug] = res
        print(f"{slug:10s} -> {region:10s} n={res['n_epochs']:4d} {res['verdict']:9s} "
              f"train_auroc={res['auroc_train']} hold={res['auroc_holdout']} "
              f"by={','.join(res['refuted_by']) or '-'}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
