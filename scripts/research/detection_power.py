"""Detection-Power Oracle (idea: injection-recovery).

Question: does the refutation battery have the power to DETECT a real precursor at
all — and at what amplitude? If it refutes everything, including a planted signal,
then "refuted" is not evidence against a precursor.

Method: inject a known synthetic precursor aligned to the tested v2 30-day label,
run the exact standing `refute_edge` battery, and sweep amplitude A (in units of the
carrier's std). The DETECTION FLOOR is the lowest A at which the battery recovers
(verdict SURVIVED). A matched random-time null must be refuted at every amplitude,
else the battery false-positives and the result is void.

Spec: docs/detection-power-oracle.md. This is a diagnostic, not a forecast; it
builds no real precursor feature and modifies nothing frozen. Output:
data/eval/research/detection_power.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_refute import refute_edge  # noqa: E402
from eqpred.eval.idea_bench import EARLY_END, TAPE_FOR_LABEL, load_tape  # noqa: E402

HORIZON = 30
PLACES = ("global", "hikurangi", "alpine", "kermadec")
LEADS = (3, 7, 14)          # note: L=30 usually exits the 30-day label window
WIDTHS = (3, 7)             # FWHM in days
AMP_GRID = (0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0)   # multiples of carrier sigma
LATER_START = pd.Timestamp("2009-01-01", tz="UTC")
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
OUT = Path("data/eval/research/detection_power.json")


def _event_days_from_label(y30: np.ndarray) -> np.ndarray:
    """Approximate quake days: ends of contiguous y30==1 runs.

    30-day windows overlap heavily in busy regions, so a run-end is the *last* quake
    in a cluster, not every quake — documented approximation. It never falls outside
    the y30==1 window, so an injected bump here is always inside the tested label.
    """
    y = np.asarray(y30).astype(int)
    ends = np.where((y[:-1] == 1) & (y[1:] == 0))[0]
    return ends.astype(float)


def _gaussian_sum(n: int, centres: np.ndarray, amp: float, width: float) -> np.ndarray:
    s = np.zeros(n, dtype=float)
    if len(centres) == 0:
        return s
    sigma = max(width * FWHM_TO_SIGMA, 0.25)
    half = int(np.ceil(4 * sigma))
    for c in centres:
        c = float(c)
        lo = max(0, int(np.floor(c)) - half)
        hi = min(n, int(np.floor(c)) + half + 1)
        if hi <= lo:
            continue
        idx = np.arange(lo, hi, dtype=float)
        s[lo:hi] += amp * np.exp(-0.5 * ((idx - c) / sigma) ** 2)
    return s


def _inject_full(y30: np.ndarray, amp: float) -> np.ndarray:
    """Ceiling: signal present (amp) on every y30==1 day."""
    return amp * np.asarray(y30, dtype=float)


def _inject_null_full(y30: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    """Same number of 'on' days as y30==1, placed at uniformly random days."""
    n = len(y30)
    k = int(np.asarray(y30).sum())
    s = np.zeros(n)
    if k and k < n:
        s[rng.choice(n, size=k, replace=False)] = amp
    return s


def _standardise(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    mu = float(np.nanmean(x[ok]))
    sd = float(np.nanstd(x[ok])) or 1.0
    out = (x - mu) / sd
    return np.where(np.isfinite(out), out, 0.0)


def _carriers(days: pd.DatetimeIndex, primary_col: str, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    car = {"white_noise": rng.standard_normal(len(days))}
    try:
        df = pd.read_parquet("data/features/wave1_daily.parquet")
        df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)
        if primary_col in df.columns:
            col = pd.to_numeric(df.set_index("issue_time")[primary_col], errors="coerce")
            real = col.reindex(days).to_numpy(dtype=float)
            car[f"real_{primary_col}"] = _standardise(real)
    except Exception as e:  # noqa: BLE001
        print(f"  (carrier {primary_col} unavailable: {e})")
    return car


def _floor(curve: list[dict]) -> float | None:
    """Lowest amplitude whose verdict is SURVIVED."""
    surv = [c["amp"] for c in curve if c["verdict"] == "SURVIVED"]
    return min(surv) if surv else None


def run(smoke: bool = False) -> dict:
    amp_grid = (0.1, 1.0, 5.0) if smoke else AMP_GRID
    leads = (7, 14) if smoke else LEADS
    widths = (7,) if smoke else WIDTHS
    places = ("global",) if smoke else PLACES

    tape2 = load_tape(None, name=TAPE_FOR_LABEL[2])
    tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
    if tape2 is None:
        raise SystemExit("v2 tape not built")
    meta = tape2["meta"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    packed2, packed1 = tape2["npz"], (tape1["npz"] if tape1 else None)

    results: dict = {"note": __doc__.strip().splitlines()[0], "smoke": smoke,
                     "amp_grid": amp_grid, "leads": leads, "widths": widths,
                     "regions": {}}

    for place in places:
        y30 = np.asarray(packed2[f"{HORIZON}_{place}_y"], dtype=float)
        y_v1 = np.asarray(packed1[f"{HORIZON}_{place}_y"], dtype=float) if packed1 is not None else None
        events = _event_days_from_label(y30)
        carriers = _carriers(days, "tidal_strain", seed=1000 + PLACES.index(place))
        rng_global = np.random.default_rng(2000 + PLACES.index(place))
        print(f"\n=== {place}: y30 mean={y30.mean():.3f} events≈{len(events)} carriers={list(carriers)} ===")

        reg: dict = {"y30_mean": round(float(y30.mean()), 4),
                     "approx_events": int(len(events)), "carriers": {}}

        for cname, carrier in carriers.items():
            cres: dict = {"full_amp_curve": [], "full_null_curve": [],
                          "lead_by_leadwidth": {}, "lead_null_curve": []}

            # --- ceiling: full injection + null ---
            for amp in amp_grid:
                v = refute_edge(carrier + _inject_full(y30, amp), days, y30, y_v1)
                cres["full_amp_curve"].append({"amp": amp, "verdict": v["verdict"],
                                                "auroc": v["auroc_dev_v2"], "by": v["refuted_by"]})
                nv = refute_edge(carrier + _inject_null_full(y30, amp, rng_global), days, y30, y_v1)
                cres["full_null_curve"].append({"amp": amp, "verdict": nv["verdict"],
                                                "auroc": nv["auroc_dev_v2"], "by": nv["refuted_by"]})

            # --- lead-time refinement (approximate event days) ---
            for lead in leads:
                for width in widths:
                    key = f"L{lead}_W{width}"
                    curve, nullcurve = [], []
                    for amp in amp_grid:
                        ev_centres = events - lead
                        x = carrier + _gaussian_sum(len(days), ev_centres, amp, width)
                        v = refute_edge(x, days, y30, y_v1)
                        curve.append({"amp": amp, "verdict": v["verdict"],
                                      "auroc": v["auroc_dev_v2"], "by": v["refuted_by"]})
                        # null: same count of bumps, uniformly random positions
                        n = len(days)
                        lo, hi = 30, n - 30
                        rnd = rng_global.choice(np.arange(lo, hi), size=len(events), replace=False) if len(events) else np.array([])
                        xn = carrier + _gaussian_sum(n, rnd, amp, width)
                        nv = refute_edge(xn, days, y30, y_v1)
                        nullcurve.append({"amp": amp, "verdict": nv["verdict"],
                                          "auroc": nv["auroc_dev_v2"], "by": nv["refuted_by"]})
                    cres["lead_by_leadwidth"][key] = {"curve": curve, "null_curve": nullcurve,
                                                      "floor": _floor(curve),
                                                      "null_floor": _floor(nullcurve)}

            cres["full_floor"] = _floor(cres["full_amp_curve"])
            cres["full_null_floor"] = _floor(cres["full_null_curve"])
            reg["carriers"][cname] = cres
            print(f"  [{cname}] full_floor={cres['full_floor']}  full_null_floor={cres['full_null_floor']}")

        results["regions"][place] = reg

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")

    # headline summary
    print("\n=== SUMMARY (detection floor = lowest sigma multiple surviving the battery) ===")
    for place, reg in results["regions"].items():
        for cname, c in reg["carriers"].items():
            print(f"{place:10s} {cname:18s} full_floor={c['full_floor']}  "
                  f"null_floor={c['full_null_floor']}  lead_floors="
                  f"{ {k: v['floor'] for k, v in c['lead_by_leadwidth'].items()} }")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="reduced grid for a quick CPU check")
    args = ap.parse_args()
    run(smoke=args.smoke)
