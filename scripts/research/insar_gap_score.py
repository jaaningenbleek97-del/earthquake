"""Matched repaired-vs-original InSAR gap score (research only).

Compares the existing `insar_los_pattern_{slug}_{feature}.csv` (original network)
against `..._gappatched.csv` (repaired network) at identical issue dates, under the
same frozen v2 first/mainshock label and the same pre-declared probability rule.
Protocol: docs/insar-gap-score.md, written to protocol.json before any score is
computed. Nothing frozen is modified; no data is downloaded.

Output: data/eval/research/insar_gap_score_v1/{protocol.json,results.json,rows.csv,
scores.csv,hashes.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "eval" / "research"
OUT = CACHE / "insar_gap_score_v1"

LANES = ("alpine", "hikurangi")
LANE_REGION = {"alpine": "alpine", "hikurangi": "hikurangi"}
DIAGNOSTIC_ONLY = ("hawkes",)
FEATURES = ("std_mm", "grad_mm")

CONFIG = {
    "protocol": "insar_gap_score_v1",
    "label_tape": "strategy_tape_2008_v2",
    "label_version": 2,
    "horizon_days": 30,
    "mag_floors": {"alpine": 5.0, "hikurangi": 5.0},
    "lag_days": 30,
    "lag_sensitivity_days": [14, 60],
    "issue_stride_days": 7,
    "min_history_rows": 40,
    "min_history_events": 6,
    "ridge": 1e-3,
    "z_clip": 3.0,
    "eta_clip": 6.0,
    "logloss_eps": 1e-6,
    "fresh_age_days": 45,
    "block_weeks": 5,
    "bootstrap_reps": 2000,
    "bootstrap_seed": 0,
}


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_epoch_series(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["epoch"] = pd.to_datetime(df["epoch"], utc=True)
    df = df.rename(columns={"los_mm": "value"})
    df = df[["epoch", "value"]].sort_values("epoch").reset_index(drop=True)
    return df


def epoch_means_from_pairs(frames, feature: str) -> pd.Series:
    """Recompute per-epoch means from pair rows, keyed by the pair's RIGHT endpoint."""
    parts = []
    for frame in frames:
        d = frame[["pair", feature]].copy()
        d["epoch"] = pd.to_datetime(d["pair"].str.split("_").str[1], format="%Y%m%d", utc=True)
        parts.append(d[["epoch", feature]])
    allp = pd.concat(parts, ignore_index=True)
    allp = allp[np.isfinite(allp[feature])]
    if allp.empty:
        return pd.Series(dtype=float)
    return allp.groupby("epoch")[feature].mean().sort_index()


def verify_right_endpoint(series: pd.DataFrame, pair_frames, feature: str) -> dict:
    recomputed = epoch_means_from_pairs(pair_frames, feature)
    aligned = recomputed.reindex(series["epoch"])
    diff = (series["value"].to_numpy(float) - aligned.to_numpy(float))
    bad = ~np.isclose(series["value"].to_numpy(float), aligned.to_numpy(float),
                      rtol=0.0, atol=1e-9, equal_nan=True)
    finite = diff[np.isfinite(diff)]
    return {
        "ok": bool(not bad.any()),
        "n_epochs": int(len(series)),
        "n_pairs": int(sum(len(f) for f in pair_frames)),
        "max_abs_diff": float(np.max(np.abs(finite))) if finite.size else None,
        "n_mismatch": int(bad.sum()),
        "bad_epochs": [str(pd.Timestamp(e).date()) for e in series["epoch"].to_numpy()[bad][:5]],
    }


def asof_value(series: pd.DataFrame, issue: pd.Timestamp, lag_days: int) -> dict | None:
    """Newest epoch that could have been published by `issue`, or None."""
    cut = issue - pd.Timedelta(days=int(lag_days))
    ok = series[(series["epoch"] <= cut) & np.isfinite(series["value"])]
    if ok.empty:
        return None
    row = ok.iloc[-1]
    return {
        "epoch": row["epoch"],
        "value": float(row["value"]),
        "age_days": int((issue - row["epoch"]).days),
    }


def build_issue_dates(orig: pd.DataFrame, patched: pd.DataFrame, lag_days: int,
                      stride_days: int, end: pd.Timestamp) -> list[pd.Timestamp]:
    first = max(orig["epoch"].min(), patched["epoch"].min()) + pd.Timedelta(days=int(lag_days))
    last_epoch = max(orig["epoch"].max(), patched["epoch"].max())
    last = min(last_epoch + pd.Timedelta(days=int(lag_days)), end)
    if first > last:
        return []
    grid = pd.date_range(first.normalize(), last.normalize(), freq="D", tz="UTC")
    out = []
    for day in grid[::int(stride_days)]:
        if asof_value(orig, day, lag_days) is None:
            continue
        if asof_value(patched, day, lag_days) is None:
            continue
        out.append(day)
    return out


def build_lane_rows(days, orig: pd.DataFrame, patched: pd.DataFrame, y, lag_days: int) -> pd.DataFrame:
    rows = []
    for day, label in zip(days, np.asarray(y, dtype=float)):
        ao = asof_value(orig, day, lag_days)
        ap = asof_value(patched, day, lag_days)
        if ao is None or ap is None:
            continue
        rows.append({
            "issue": day, "y": float(label),
            "x_orig": ao["value"], "epoch_orig": ao["epoch"], "age_orig": ao["age_days"],
            "x_patched": ap["value"], "epoch_patched": ap["epoch"], "age_patched": ap["age_days"],
        })
    return pd.DataFrame(rows)


def fit_logistic(z: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """IRLS logistic with a weak ridge on the slope (intercept unpenalised)."""
    x = np.column_stack([np.ones(len(z)), np.asarray(z, float)])
    y = np.asarray(y, float)
    beta = np.zeros(2)
    pen = np.array([0.0, float(ridge)])
    for _ in range(100):
        eta = np.clip(x @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        grad = x.T @ (p - y) + pen * beta
        hess = x.T @ (x * w[:, None]) + np.diag(pen)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def expanding_probs(x, y, issues, horizon_days: int = 30, min_rows: int = 40,
                    min_events: int = 6, ridge: float = 1e-3,
                    z_clip: float = 3.0, eta_clip: float = 6.0) -> np.ndarray:
    """Expanding single-predictor logistic; only closed-label earlier rows inform row i."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    issues = pd.DatetimeIndex(issues)
    n = len(x)
    probs = np.full(n, np.nan)
    for i in range(n):
        closed = np.asarray(issues + pd.Timedelta(days=int(horizon_days)) <= issues[i])
        closed[i:] = False
        hist = closed & np.isfinite(x) & np.isfinite(y)
        xh, yh = x[hist], y[hist]
        if len(xh) < min_rows or yh.sum() < min_events or (len(yh) - yh.sum()) < min_events:
            continue
        mu = float(xh.mean())
        sd = float(xh.std(ddof=0))
        if not np.isfinite(sd) or sd < 1e-12 or not np.isfinite(x[i]):
            continue
        beta = fit_logistic((xh - mu) / sd, yh, ridge)
        zi = float(np.clip((x[i] - mu) / sd, -z_clip, z_clip))
        eta = float(np.clip(beta[0] + beta[1] * zi, -eta_clip, eta_clip))
        probs[i] = float(1.0 / (1.0 + np.exp(-eta)))
    return probs


def brier(p, y, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def logloss(p, y, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def block_bootstrap_ci(delta, block: int = 5, reps: int = 2000, seed: int = 0):
    d = np.asarray(delta, float)
    n = len(d)
    n_blocks = int(np.ceil(n / block))
    blocks = [d[i * block:(i + 1) * block] for i in range(n_blocks)]
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for r in range(reps):
        pick = rng.integers(0, n_blocks, n_blocks)
        means[r] = np.concatenate([blocks[j] for j in pick]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def count_positive_runs(y) -> int:
    y = np.asarray(y, float)
    return int(np.sum((y > 0.5) & np.r_[True, y[:-1] <= 0.5]))


def score_rows(rows: pd.DataFrame, p_col: str, y_col: str, eps: float = 1e-6) -> dict:
    ok = np.isfinite(rows[p_col].to_numpy(float)) & np.isfinite(rows[y_col].to_numpy(float))
    df = rows.loc[ok]
    if df.empty:
        return {"n_rows": 0, "positives": 0, "positive_runs": 0,
                "brier": None, "logloss": None, "mean_p": None}
    p = df[p_col].to_numpy(float)
    y = df[y_col].to_numpy(float)
    return {
        "n_rows": int(len(df)),
        "positives": int(y.sum()),
        "positive_runs": count_positive_runs(y),
        "brier": brier(p, y, eps),
        "logloss": logloss(p, y, eps),
        "mean_p": float(p.mean()),
        "base_rate": float(y.mean()),
    }


# ------------------------------------------------------------------------------ run
def _load_inputs(lane: str, feature: str, arm: str):
    """Series + pair frames for one (lane, feature, arm)."""
    suffix = "_gappatched" if arm == "patched" else ""
    series = load_epoch_series(CACHE / f"insar_los_pattern_{lane}_{feature}{suffix}.csv")
    frames = [pd.read_csv(CACHE / f"insar_pat_{lane}.csv")]
    if arm == "patched":
        frames.append(pd.read_csv(CACHE / f"insar_pat_{lane}_gappatch.csv"))
    return series, frames


def _terms(rows: pd.DataFrame, eps: float) -> pd.DataFrame:
    y = rows["y"].to_numpy(float)
    out = rows.copy()
    for arm, col in (("orig", "p_orig"), ("patched", "p_patched"), ("base", "p_base")):
        p = np.clip(rows[col].to_numpy(float), eps, 1 - eps)
        out[f"ll_{arm}"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        out[f"br_{arm}"] = (p - y) ** 2
    return out


def _score_block(rows: pd.DataFrame, cfg: dict) -> dict:
    eps = cfg["logloss_eps"]
    scored = rows[np.isfinite(rows[["p_orig", "p_patched", "p_base"]].to_numpy(float)).all(axis=1)].copy()
    scored = _terms(scored, eps)
    out = {
        "rows": {
            "n_rows": int(len(scored)),
            "positives": int(scored["y"].sum()) if len(scored) else 0,
            "positive_runs": count_positive_runs(scored["y"]) if len(scored) else 0,
            "first_issue": str(scored["issue"].iloc[0].date()) if len(scored) else None,
            "last_issue": str(scored["issue"].iloc[-1].date()) if len(scored) else None,
            "base_rate": float(scored["y"].mean()) if len(scored) else None,
            "mean_age_original": float(scored["age_orig"].mean()) if len(scored) else None,
            "mean_age_patched": float(scored["age_patched"].mean()) if len(scored) else None,
        },
        "scores": {},
        "deltas": {},
    }
    for arm in ("orig", "patched", "base"):
        out["scores"][arm] = {
            "brier": float(scored[f"br_{arm}"].mean()) if len(scored) else None,
            "logloss": float(scored[f"ll_{arm}"].mean()) if len(scored) else None,
        }
    if len(scored) >= 10:
        for a, b in (("patched", "orig"), ("patched", "base"), ("orig", "base")):
            for metric, col in (("brier", "br"), ("logloss", "ll")):
                d = (scored[f"{col}_{a}"] - scored[f"{col}_{b}"])
                lo, hi = block_bootstrap_ci(d.to_numpy(float), block=cfg["block_weeks"],
                                            reps=cfg["bootstrap_reps"],
                                            seed=cfg["bootstrap_seed"])
                out["deltas"][f"{a}_minus_{b}_{metric}"] = {
                    "mean": float(d.mean()), "ci95": [lo, hi], "n": int(len(d)),
                }
    return out, scored


def _support(series: pd.DataFrame, frames, feature: str, common_epochs) -> dict:
    vals = series.set_index("epoch")["value"]
    common = vals.reindex(pd.DatetimeIndex(common_epochs)).dropna()
    return {
        "n_epochs": int(len(series)),
        "n_pairs": int(sum(len(f) for f in frames)),
        "n_pairs_finite": int(sum(np.isfinite(f[feature]).sum() for f in frames)),
        "first_epoch": str(series["epoch"].min().date()),
        "last_epoch": str(series["epoch"].max().date()),
        "n_common_epochs": int(len(common)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(CONFIG)

    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, load_tape

    tape = load_tape(None, name=TAPE_FOR_LABEL[2])
    if tape is None:
        raise SystemExit("frozen v2 tape is missing; cannot score")
    meta = tape["meta"]
    if int(meta.get("label_version", 0)) != cfg["label_version"]:
        raise SystemExit(f"tape label_version={meta.get('label_version')} != {cfg['label_version']}")
    packed = tape["npz"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")

    # per-region label/catalog lookups
    label_series = {}
    for lane, region in LANE_REGION.items():
        label_series[lane] = (
            np.asarray(packed[f"{cfg['horizon_days']}_{region}_y"], dtype=float),
            np.asarray(packed[f"{cfg['horizon_days']}_{region}_c"], dtype=float),
        )

    def make_lookup(lane):
        y_all, c_all = label_series[lane]

        def lookup(dates, col="y"):
            idx = days.get_indexer(pd.DatetimeIndex(dates))
            if (idx < 0).any():
                raise SystemExit("issue date outside the frozen tape")
            return (y_all if col == "y" else c_all)[idx]
        return lookup

    # ---- build everything that the protocol needs to describe (no scores yet) ----
    support: dict = {}
    timelines: dict = {}
    series_cache: dict = {}
    verification: dict = {}
    for lane in LANES + DIAGNOSTIC_ONLY:
        support[lane] = {}
        verification[lane] = {}
        for feature in FEATURES:
            frames = {}
            ser = {}
            for arm in ("original", "patched"):
                s, f = _load_inputs(lane, feature, arm)
                ser[arm] = s
                frames[arm] = f
                verification[lane].setdefault(feature, {})[arm] = verify_right_endpoint(s, f, feature)
            common = sorted(set(ser["original"]["epoch"]) & set(ser["patched"]["epoch"]))
            support[lane][feature] = {
                "original": _support(ser["original"], frames["original"], feature, common),
                "patched": _support(ser["patched"], frames["patched"], feature, common),
                "n_changed_common_epochs": int((~np.isclose(
                    ser["original"].set_index("epoch")["value"].reindex(pd.DatetimeIndex(common)).to_numpy(float),
                    ser["patched"].set_index("epoch")["value"].reindex(pd.DatetimeIndex(common)).to_numpy(float),
                    rtol=0, atol=1e-12, equal_nan=True)).sum()) if common else 0,
                "right_endpoint_ok": bool(verification[lane][feature]["original"]["ok"]
                                          and verification[lane][feature]["patched"]["ok"]),
            }
            series_cache[(lane, feature)] = ser
            if lane in LANES:
                timelines.setdefault(lane, {})[feature] = build_issue_dates(
                    ser["original"], ser["patched"], lag_days=cfg["lag_days"],
                    stride_days=cfg["issue_stride_days"],
                    end=pd.Timestamp("2100-01-01", tz="UTC"))

    # one shared issue timeline per lane: the intersection across features
    shared_dates: dict = {}
    for lane in LANES:
        lists = [set(timelines[lane][f]) for f in FEATURES]
        shared_dates[lane] = sorted(set.intersection(*lists)) if lists else []

    input_files = []
    for lane in LANES + DIAGNOSTIC_ONLY:
        for feature in FEATURES:
            input_files.append(CACHE / f"insar_los_pattern_{lane}_{feature}.csv")
            input_files.append(CACHE / f"insar_los_pattern_{lane}_{feature}_gappatched.csv")
        input_files.append(CACHE / f"insar_pat_{lane}.csv")
        if (CACHE / f"insar_pat_{lane}_gappatch.csv").exists():
            input_files.append(CACHE / f"insar_pat_{lane}_gappatch.csv")
    tape_dir = ROOT / "data" / "eval" / TAPE_FOR_LABEL[2]
    input_files += [tape_dir / "tape.npz", tape_dir / "meta.json"]

    protocol = {
        "protocol": cfg["protocol"],
        "status": "post-hoc retrospective research score; not prospective, not a warning",
        "question": "does the gap-repaired InSAR pair network add mainshock information "
                    "over the original network at identical issue dates?",
        "config": cfg,
        "lanes": list(LANES),
        "diagnostic_only": list(DIAGNOSTIC_ONLY),
        "lane_region": LANE_REGION,
        "labels": {
            "tape": TAPE_FOR_LABEL[2],
            "label_version": int(meta["label_version"]),
            "built_at": meta.get("built_at"),
            "fit_hash": meta.get("fit_hash"),
            "label": f"{cfg['horizon_days']}_{{region}}_y (frozen v2 fresh/first-mainshock hits)",
            "baseline": f"{cfg['horizon_days']}_{{region}}_c (frozen point-in-time catalog climatology)",
            "region_boxes": "frozen REGIONS: alpine_fault, hikurangi; mag floors "
                            f"{cfg['mag_floors']}; window [T, T+{cfg['horizon_days']}d)",
            "hawkes_bay": "no frozen regional label; not scored (frame footprint mostly inside "
                          "the Hikurangi box, but the box is far larger than the frame)",
        },
        "issue_dates": "shared per lane across arms and features; weekly stride from the first "
                       "date where both arms have a usable as-of value; ends at "
                       "max(last epoch of either arm) + lag",
        "join": "newest epoch with epoch + lag <= T; no interpolation; right endpoint of every "
                "contributing pair verified by recomputing the epoch mean from the pair caches",
        "lag_days": cfg["lag_days"],
        "probability_rule": "expanding single-predictor logistic on the as-of feature value, "
                            "history = earlier rows with closed 30-day labels, history-only "
                            "standardisation, z clipped +/-3, ridge 1e-3, eta clipped +/-6; "
                            "row dropped unless both arms are ready (>=40 rows, >=6 positives)",
        "inference": "moving-block bootstrap (5 weekly rows, 2000 reps, seed 0), 95% percentile; "
                     "negative delta = patched better; no multiplicity correction",
        "secondary": ["both-fresh subset (ages <= 45 d)",
                      f"lag sensitivity {cfg['lag_sensitivity_days']}",
                      "non-overlapping every 5th row"],
        "declared_limits": [
            "retrospective and post-hoc; two frames, four primary cells, overlapping labels",
            "30-day lag is an assumed publication delay, not a product vintage",
            "spatial std/gradient is atmosphere-sensitive; invariant only to a constant reference offset",
            "the standing label window includes an event exactly at T",
            "a Brier/logloss win is not a validated earthquake warning",
        ],
        "support": support,
        "shared_issue_dates": {lane: {
            "n": len(shared_dates[lane]),
            "first": str(shared_dates[lane][0].date()) if shared_dates[lane] else None,
            "last": str(shared_dates[lane][-1].date()) if shared_dates[lane] else None,
        } for lane in LANES},
        "inputs": [{"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p),
                    "bytes": p.stat().st_size} for p in input_files],
        "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)),
                   "sha256": sha256_file(Path(__file__).resolve())},
    }
    # protocol is sealed before any score is computed
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    protocol_sha = sha256_file(out_dir / "protocol.json")
    print(f"protocol sealed: {protocol_sha}")

    # ---- score ----
    primary: dict = {}
    prediction_frames = []
    lane_row_keys: dict = {}
    for lane in LANES:
        primary[lane] = {}
        lane_row_keys[lane] = {}
        lookup = make_lookup(lane)
        for feature in FEATURES:
            ser = series_cache[(lane, feature)]
            dates = shared_dates[lane]
            rows = build_lane_rows(dates, ser["original"], ser["patched"],
                                   lookup(dates), lag_days=cfg["lag_days"])
            if rows.empty:
                primary[lane][feature] = {"rows": {"n_rows": 0}, "scores": {}, "deltas": {}}
                continue
            lane_row_keys[lane][feature] = rows[["issue", "y"]].reset_index(drop=True)
            for arm in ("orig", "patched"):
                rows[f"p_{arm}"] = expanding_probs(
                    rows[f"x_{arm}"].to_numpy(float), rows["y"].to_numpy(float), rows["issue"],
                    horizon_days=cfg["horizon_days"], min_rows=cfg["min_history_rows"],
                    min_events=cfg["min_history_events"], ridge=cfg["ridge"],
                    z_clip=cfg["z_clip"], eta_clip=cfg["eta_clip"])
            rows["p_base"] = lookup(rows["issue"], col="c")
            block, scored = _score_block(rows, cfg)
            block["pre_calibration_rows"] = int(len(rows))
            primary[lane][feature] = block

            part = scored.copy()
            part["lane"] = lane
            part["feature"] = feature
            prediction_frames.append(part)

            print(f"{lane:9s} {feature:8s} n={block['rows']['n_rows']:4d} "
                  f"pos={block['rows']['positives']:3d} "
                  f"brier orig={block['scores']['orig']['brier']:.5f} "
                  f"pat={block['scores']['patched']['brier']:.5f} "
                  f"base={block['scores']['base']['brier']:.5f} "
                  f"d_ll={block['deltas'].get('patched_minus_orig_logloss', {}).get('mean'):+.5f}")

    all_scored = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()

    row_identity = {}
    for lane in LANES:
        keys = list(lane_row_keys.get(lane, {}).values())
        same = bool(len(keys) > 1 and all(k.equals(keys[0]) for k in keys[1:]))
        row_identity[lane] = {
            "features_share_identical_issue_and_label_rows": same,
            "n_issue_dates": int(len(keys[0])) if keys else 0,
            "n_label_positive_dates": int(keys[0]["y"].sum()) if keys else 0,
        }

    # declared secondaries on the primary lag
    def subset_report(mask_fn, name):
        out = {}
        for lane in LANES:
            out[lane] = {}
            for feature in FEATURES:
                s = all_scored[(all_scored["lane"] == lane) & (all_scored["feature"] == feature)]
                sub = s[mask_fn(s)]
                out[lane][feature] = _score_block(sub, cfg)[0]
        return out

    fresh = subset_report(lambda s: (s["age_orig"] <= cfg["fresh_age_days"])
                          & (s["age_patched"] <= cfg["fresh_age_days"]), "fresh")
    nonoverlap = subset_report(lambda s: (np.arange(len(s)) % 5) == 0, "nonoverlap")

    # lag sensitivity: same rule re-applied per lag
    lag_sensitivity = {}
    for lag in cfg["lag_sensitivity_days"]:
        lag_sensitivity[str(lag)] = {}
        for lane in LANES:
            lag_sensitivity[str(lag)][lane] = {}
            lookup = make_lookup(lane)
            for feature in FEATURES:
                ser = series_cache[(lane, feature)]
                dates = build_issue_dates(ser["original"], ser["patched"], lag_days=lag,
                                          stride_days=cfg["issue_stride_days"],
                                          end=pd.Timestamp("2100-01-01", tz="UTC"))
                rows = build_lane_rows(dates, ser["original"], ser["patched"],
                                       lookup(dates), lag_days=lag)
                if rows.empty:
                    lag_sensitivity[str(lag)][lane][feature] = {"rows": {"n_rows": 0}}
                    continue
                for arm in ("orig", "patched"):
                    rows[f"p_{arm}"] = expanding_probs(
                        rows[f"x_{arm}"].to_numpy(float), rows["y"].to_numpy(float), rows["issue"],
                        horizon_days=cfg["horizon_days"], min_rows=cfg["min_history_rows"],
                        min_events=cfg["min_history_events"], ridge=cfg["ridge"],
                        z_clip=cfg["z_clip"], eta_clip=cfg["eta_clip"])
                rows["p_base"] = lookup(rows["issue"], col="c")
                lag_sensitivity[str(lag)][lane][feature] = _score_block(rows, cfg)[0]

    results = {
        "protocol": cfg["protocol"],
        "protocol_sha256": protocol_sha,
        "status": "post-hoc retrospective research score; experimental, not a warning",
        "labels": protocol["labels"],
        "checks": {"row_identity": row_identity},
        "verification": verification,
        "support": support,
        "primary": primary,
        "fresh_subset": fresh,
        "non_overlapping_subset": nonoverlap,
        "lag_sensitivity": lag_sensitivity,
        "diagnostics": {
            "hawkes": {
                "note": "no frozen regional v2 label exists for Hawke's Bay; the frame "
                        "footprint (173.87-177.63E, -40.33 to -37.23S) sits mostly inside the "
                        "Hikurangi box, but that box is much larger than the frame, so a "
                        "Hikurangi-box score would not be a Hawke's Bay test. Not scored.",
                "support": support.get("hawkes"),
                "right_endpoint": verification.get("hawkes"),
            },
        },
    }

    rows_out = all_scored.copy()
    cols = ["lane", "feature", "issue", "y", "x_orig", "epoch_orig", "age_orig",
            "x_patched", "epoch_patched", "age_patched", "p_orig", "p_patched", "p_base",
            "ll_orig", "ll_patched", "ll_base", "br_orig", "br_patched", "br_base"]
    rows_out = rows_out[cols]
    rows_out.to_csv(out_dir / "rows.csv", index=False)

    score_rows = []
    for lane in LANES:
        for feature in FEATURES:
            b = primary[lane][feature]
            for arm in ("orig", "patched", "base"):
                score_rows.append({
                    "lane": lane, "feature": feature, "arm": arm,
                    "n_rows": b["rows"]["n_rows"], "positives": b["rows"]["positives"],
                    "brier": b["scores"][arm]["brier"], "logloss": b["scores"][arm]["logloss"],
                })
    pd.DataFrame(score_rows).to_csv(out_dir / "scores.csv", index=False)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    hashes = {
        "protocol.json": sha256_file(out_dir / "protocol.json"),
        "results.json": sha256_file(out_dir / "results.json"),
        "rows.csv": sha256_file(out_dir / "rows.csv"),
        "scores.csv": sha256_file(out_dir / "scores.csv"),
        "script": sha256_file(Path(__file__).resolve()),
    }
    (out_dir / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
