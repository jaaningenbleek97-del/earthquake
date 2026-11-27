"""Idea 4 — causal-DAG refutation engine (first build).

Instead of another "does driver X predict quakes" hunt, this is a diagnostic
harness that tries to REFUTE each candidate edge  X -> mainshock  against the
frozen archives. Each edge is tested with a battery aimed at the repo's known
failure modes:

  T1 detrend     : does X->Y survive removing the slow (solar-cycle / secular)
                   trend from X?  [kills spurious trends]
  T2 sign-stable : is the sign of X->Y stable across the develop era halves?
                   [kills sign flips / era overfitting]
  T3 aftershock  : does X->Y survive the v1->v2 label tightening (first/mainshock
                   vs. any shock)?  [kills aftershock skill masquerading]
  T4 surrogate   : is X->Y stronger than phase-randomized surrogates of X (same
                   power spectrum)?  [kills autocorrelation-driven noise]

An edge SURVIVES only if it passes all four on the develop era (<=2008); the
2009+ era is reported separately as a one-shot confirmation and is NOT used to
choose anything. Refuted edges are recorded so no one re-treads them.

Post-hoc causal analysis (not an issued forecast), so it may read full history;
but the 2009+ holdout is still reported, not re-explored for selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eqpred.eval.idea_bench import EARLY_END, LABELS, PLACES, TAPE_FOR_LABEL, load_tape  # noqa: E402

LATER_START = pd.Timestamp("2009-01-01", tz="UTC")


def _auroc(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 40:
        return None
    xx, yy = x[ok], y[ok].astype(int)
    if 0 < yy.sum() < yy.size:
        return float(roc_auc_score(yy, xx))
    return None


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    f = np.fft.rfft(x - np.mean(x))
    mag = np.abs(f)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=f.shape)
    return np.fft.irfft(mag * np.exp(1j * phases), n=len(x)) + np.mean(x)


def _detrend(x: np.ndarray, t: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Residualize x against time + solar-cycle Fourier terms (fit on mask only)."""
    basis = np.column_stack([
        t, t ** 2, t ** 3,
        np.sin(2 * np.pi * t / 4015.0), np.cos(2 * np.pi * t / 4015.0),  # ~11 yr cycle
        np.sin(2 * np.pi * t / 365.25), np.cos(2 * np.pi * t / 365.25),  # annual
    ])
    ok = mask & np.isfinite(x)
    mdl = LinearRegression().fit(basis[ok], x[ok])
    return x - mdl.predict(basis)


def refute_edge(x: np.ndarray, days: pd.DatetimeIndex, y_v2: np.ndarray, y_v1: np.ndarray | None) -> dict:
    """Run the refutation battery for one driver (x) against a target."""
    develop = np.asarray((days >= EARLY_END) & (days < LATER_START))
    later = np.asarray(days >= LATER_START)
    t = np.arange(len(days), dtype=float)

    auroc_dev_v2 = _auroc(x[develop], y_v2[develop])
    auroc_later_v2 = _auroc(x[later], y_v2[later])

    fails: list[str] = []
    detail: dict = {}

    # T1 detrend
    x_res = _detrend(x, t, develop)
    raw_eff = abs((auroc_dev_v2 or 0.5) - 0.5)
    res_eff = abs((_auroc(x_res[develop], y_v2[develop]) or 0.5) - 0.5)
    detail["auroc_dev_v2"] = None if auroc_dev_v2 is None else round(auroc_dev_v2, 4)
    detail["auroc_dev_v2_detrended"] = None if res_eff == 0.0 and auroc_dev_v2 is None else round(_auroc(x_res[develop], y_v2[develop]) or 0.5, 4)
    if raw_eff > 0.02 and res_eff < 0.5 * raw_eff:
        fails.append("detrend")

    # T2 sign stability (develop halves)
    mid = days[develop][len(days[develop]) // 2]
    h1 = develop & (days < mid)
    h2 = develop & (days >= mid)
    a1 = _auroc(x[h1], y_v2[h1])
    a2 = _auroc(x[h2], y_v2[h2])
    detail["auroc_half1"] = None if a1 is None else round(a1, 4)
    detail["auroc_half2"] = None if a2 is None else round(a2, 4)
    if a1 is not None and a2 is not None and (a1 - 0.5) * (a2 - 0.5) < 0 and abs(a1 - 0.5) > 0.02 and abs(a2 - 0.5) > 0.02:
        fails.append("sign_flip")

    # T3 aftershock (v1 vs v2)
    if y_v1 is not None:
        auroc_dev_v1 = _auroc(x[develop], y_v1[develop])
        detail["auroc_dev_v1"] = None if auroc_dev_v1 is None else round(auroc_dev_v1, 4)
        if auroc_dev_v1 is not None and auroc_dev_v2 is not None:
            if abs(auroc_dev_v1 - 0.5) > 0.02 and abs(auroc_dev_v2 - 0.5) < 0.02:
                fails.append("aftershock_only")

    # T4 surrogate (phase-randomized null)
    rng = np.random.default_rng(0)
    n_perms = 200
    obs_eff = abs((auroc_dev_v2 or 0.5) - 0.5)
    if obs_eff > 0.02:
        surr_effs = []
        for _ in range(n_perms):
            xs = phase_randomize(x, rng)
            s = _auroc(xs[develop], y_v2[develop])
            if s is not None:
                surr_effs.append(abs(s - 0.5))
        if surr_effs:
            p = float((1 + sum(1 for s in surr_effs if s >= obs_eff)) / (1 + len(surr_effs)))
            detail["surrogate_p"] = round(p, 4)
            if p > 0.05:
                fails.append("surrogate")
        else:
            detail["surrogate_p"] = None

    if auroc_dev_v2 is None or abs(auroc_dev_v2 - 0.5) <= 0.02:
        verdict = "refuted"
        if not fails:
            fails.append("null")
    elif auroc_dev_v2 < 0.5:
        verdict = "refuted"
        fails.append("inverted")
    elif fails:
        verdict = "refuted"
    else:
        verdict = "SURVIVED"
    return {
        "verdict": verdict,
        "refuted_by": fails,
        "detail": detail,
        "auroc_dev_v2": None if auroc_dev_v2 is None else round(auroc_dev_v2, 4),
        "auroc_later_v2": None if auroc_later_v2 is None else round(auroc_later_v2, 4),
    }


def main() -> None:
    DRIVERS = [
        "imf_bz_nt", "imf_b_nt", "kp", "dst_nt", "f107", "sunspot_number",
        "spf_strength", "solar_wind_speed_kms", "proton_density_cm3",
        "tidal_strain", "lunar_phase_deg", "n_m7_30d", "days_since_m7",
    ]
    # target: place -> magnitude_min (use the tape's own mags where possible)
    targets = {"global": 7.0, "hikurangi": 5.0, "alpine": 5.0, "kermadec": 6.0}

    df = pd.read_parquet("data/features/wave1_daily.parquet")
    df["issue_time"] = pd.to_datetime(df["issue_time"], utc=True)

    results: dict = {}
    for version in (1, 2):
        tape = load_tape(None, name=TAPE_FOR_LABEL[version])
        if tape is None:
            continue
        meta = tape["meta"]
        days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
        packed = tape["npz"]
        horizon = 30
        info = meta["horizons"].get(str(horizon))
        if not info:
            continue

        # align drivers to tape days
        driver_frame = df.set_index("issue_time").reindex(days)

        for place, mag in targets.items():
            if place not in info["regions"]:
                continue
            y_v2 = np.asarray(packed[f"{horizon}_{place}_y"], dtype=float)
            y_v1 = None
            if version == 2:
                tape1 = load_tape(None, name=TAPE_FOR_LABEL[1])
                y_v1 = np.asarray(tape1["npz"][f"{horizon}_{place}_y"], dtype=float) if tape1 is not None else None
            for drv in DRIVERS:
                if drv not in driver_frame.columns:
                    continue
                x = pd.to_numeric(driver_frame[drv], errors="coerce").to_numpy(dtype=float)
                res = refute_edge(x, days, y_v2, y_v1)
                results[f"{drv} -> {place} M{mag:g} 30d v{version}"] = res

    # report
    print("=== causal refutation: driver -> mainshock (develop <=2008, v2 strict) ===")
    survived = [k for k, v in results.items() if v["verdict"] == "SURVIVED"]
    refuted = [k for k, v in results.items() if v["verdict"] != "SURVIVED"]
    print(f"edges={len(results)}  survived={len(survived)}  refuted={len(refuted)}")
    print(f"{'edge':42s} {'verdict':9s} {'auroc_v2':>9s} {'later_v2':>9s}  refuted_by")
    for k in sorted(results, key=lambda k: -abs((results[k]["auroc_dev_v2"] or 0.5) - 0.5)):
        v = results[k]
        print(f"{k:42s} {v['verdict']:9s} {str(v['auroc_dev_v2']):>9s} {str(v['auroc_later_v2']):>9s}  {','.join(v['refuted_by']) or '-'}")

    out = {"note": "idea 4 refutation battery: 4 tests per edge on develop <=2008; 2009+ reported only", "results": results}
    Path("data/eval/research/causal_refutation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nwrote data/eval/research/causal_refutation.json")
    if survived:
        print("\nSURVIVORS (candidates for promotion / deeper scrutiny):")
        for k in survived:
            print("  ", k)


if __name__ == "__main__":
    main()
