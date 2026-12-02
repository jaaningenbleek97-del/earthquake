"""InSAR Stage C-0 — cheap deterministic spatial-location probe (research only).

Pre-registered probe run on the locally cached LiCSAR unwrapped GeoTIFFs for the
alpine and hikurangi frames. It does NOT reuse the already-scored scalar chain
(`los_mm`), the frame-average spatial pattern (`std_mm`, `grad_mm`) or the
small-baseline inversion. The only per-pair quantities read from a raster are the
along-frame row/column of the peak |finite LOS| and the finite-pixel fraction.

Per-epoch predictor: the spatial dispersion (km) of those peak locations across all
usable pairs whose RIGHT endpoint is that epoch. A persistent localised deformation
source should keep the peaks together across independent interferograms; an
atmosphere-/unwrapping-dominated pair should scatter them. Low dispersion therefore
means "localised", high means "incoherent". The logistic calibration is
direction-free, so the sign is learned from history, never assumed.

Scoring: weekly issues, frozen v2 first/mainshock labels, 30-day horizon, mag 5.0,
alpine + hikurangi boxes, catalog climatology baseline on identical rows, blocked
uncertainty. Hawke's Bay is NOT scored (no frozen regional label).

Nothing frozen is modified; no data is downloaded; no live table is written.
Protocol: docs/insar-spatial-c0.md. Artifacts:
data/eval/research/insar_spatial_c0_v1/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "eval" / "research"
RAW = CACHE / "insar_raw"
OUT = CACHE / "insar_spatial_c0_v1"

PROTOCOL = "insar_spatial_c0_v1"
PRIMARY_FEATURE = "peak_disp_km"
SECONDARY_FEATURES = ("peak_conc", "peak_row_km", "peak_col_km")
LANES = ("alpine", "hikurangi")
DIAGNOSTIC_ONLY = ("hawkes",)
# Same frames as insar_stage_a.FRAMES (track, frame); hard-coded here so the probe
# never depends on a network-facing module.
FRAMES = {
    "alpine": ("52", "052A_13183_181613"),
    "hikurangi": ("175", "175D_12845_111312"),
    "hawkes": ("81", "081A_12881_141414"),   # inventory diagnostive only; never scored
}

MIN_FINITE_PIXELS = 200        # a peak from fewer usable pixels is not a location
MIN_PAIRS_PER_EPOCH = 4        # spatial statistic needs redundancy
PEAK_CONC_RADIUS_KM = 25.0     # ~fault-zone scale; frame widths are 370-500 km
DEG_KM = 111.32

CONFIG = {
    "protocol": PROTOCOL,
    "label_tape": "strategy_tape_2008_v2",
    "label_version": 2,
    "horizon_days": 30,
    "mag_floors": {"alpine": 5.0, "hikurangi": 5.0},
    "lag_days": 30,
    "lag_sensitivity_days": [14, 60],
    "issue_stride_days": 7,
    "min_finite_pixels": MIN_FINITE_PIXELS,
    "min_pairs_per_epoch": MIN_PAIRS_PER_EPOCH,
    "peak_conc_radius_km": PEAK_CONC_RADIUS_KM,
    "min_history_rows": 40,
    "min_history_events": 6,
    "ridge": 1e-3,
    "z_clip": 3.0,
    "eta_clip": 6.0,
    "logloss_eps": 1e-6,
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


def peak_location(unw: np.ndarray, min_pixels: int = MIN_FINITE_PIXELS) -> dict | None:
    """Row/column of the peak |finite LOS| plus finite/usable coverage.

    A pixel is usable when it is finite and non-zero (zero is the product fill and
    cannot carry phase). A pair below `min_pixels` usable pixels is returned as None
    — "no usable phase" — rather than emitting a location from noise.
    """
    if unw.ndim != 2:
        raise ValueError("peak_location requires a 2-D unwrapped-phase image")
    absu = np.abs(unw)
    # an infinite sentinel must not win the peak; it is not finite phase
    if np.isinf(absu).any():
        absu[np.isinf(absu)] = np.nan
    n_finite = int(np.count_nonzero(np.isfinite(absu)))
    n_usable = int(np.count_nonzero(absu > 0.0))
    if n_usable < int(min_pixels):
        return None
    idx = int(np.nanargmax(absu))
    row, col = np.unravel_index(idx, absu.shape)
    n_rows, n_cols = int(unw.shape[0]), int(unw.shape[1])
    return {
        "row": int(row),
        "col": int(col),
        "peak_abs": float(absu[row, col]),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_finite": n_finite,
        "finite_frac": n_finite / float(n_rows * n_cols),
        "n_usable": n_usable,
        "usable_frac": n_usable / float(n_rows * n_cols),
    }


def pixel_km(n_rows: int, n_cols: int, scale_y_deg: float, scale_x_deg: float,
             top_lat_deg: float) -> tuple[float, float]:
    """Approximate km per row and per column at the frame's latitude centre."""
    lat_mid = float(top_lat_deg) - 0.5 * int(n_rows) * float(scale_y_deg)
    ky = float(scale_y_deg) * DEG_KM
    kx = float(scale_x_deg) * DEG_KM * math.cos(math.radians(lat_mid))
    return ky, kx


def read_pair(path: Path) -> dict:
    """Read one cached GeoTIFF and return its peak-location record.

    Returns `{"error": ...}` instead of raising so one bad file cannot kill the run.
    """
    try:
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            tags = {tag.name: tag.value for tag in page.tags.values()}
            unw = page.asarray()
    except Exception as exc:  # noqa: BLE001 — a corrupt pair is a skipped pair
        return {"error": f"read_error:{type(exc).__name__}"}

    scale = tags.get("ModelPixelScaleTag")
    tie = tags.get("ModelTiepointTag")
    if not scale or not tie or len(scale) < 2 or len(tie) < 5:
        return {"error": "no_georef"}
    rec = peak_location(unw)
    if rec is None:
        return {"error": "no_usable_phase"}
    ky, kx = pixel_km(rec["n_rows"], rec["n_cols"], float(scale[0]), float(scale[1]),
                      float(tie[4]))
    rec["px_km_y"] = ky
    rec["px_km_x"] = kx
    return rec


def epoch_stats(pairs: pd.DataFrame, min_pairs: int = MIN_PAIRS_PER_EPOCH,
                radius_km: float = PEAK_CONC_RADIUS_KM) -> pd.DataFrame:
    """Per (slug, epoch=right endpoint) spatial statistics of the peak locations."""
    rows: list[dict] = []
    if pairs.empty:
        return pd.DataFrame(columns=["slug", "epoch", "n_pairs", PRIMARY_FEATURE,
                                     "peak_conc", "peak_row_km", "peak_col_km"])
    for (slug, epoch), g in pairs.groupby(["slug", "epoch"], sort=True):
        if len(g) < int(min_pairs):
            continue
        y = (g["row"].to_numpy(float) + 0.5) * g["px_km_y"].to_numpy(float)
        x = (g["col"].to_numpy(float) + 0.5) * g["px_km_x"].to_numpy(float)
        y0, x0 = float(np.median(y)), float(np.median(x))
        d = np.hypot(y - y0, x - x0)
        pair_d = np.hypot(y[:, None] - y[None, :], x[:, None] - x[None, :])
        rows.append({
            "slug": slug,
            "epoch": pd.Timestamp(epoch),
            "n_pairs": int(len(g)),
            PRIMARY_FEATURE: float(np.median(d)),
            "peak_conc": float((pair_d <= float(radius_km)).mean(axis=1).max()),
            "peak_row_km": y0,
            "peak_col_km": x0,
        })
    out = pd.DataFrame(rows, columns=["slug", "epoch", "n_pairs", PRIMARY_FEATURE,
                                      "peak_conc", "peak_row_km", "peak_col_km"])
    return out.sort_values(["slug", "epoch"]).reset_index(drop=True)


# --------------------------------------------------------------------------- join
def asof_value(series: pd.DataFrame, issue: pd.Timestamp, lag_days: int) -> dict | None:
    """Newest epoch that could already be published at `issue` (epoch + lag <= T)."""
    cut = pd.Timestamp(issue) - pd.Timedelta(days=int(lag_days))
    ok = series[(series["epoch"] <= cut) & np.isfinite(series["value"].to_numpy(float))]
    if ok.empty:
        return None
    row = ok.iloc[-1]
    return {
        "epoch": pd.Timestamp(row["epoch"]),
        "value": float(row["value"]),
        "age_days": int((pd.Timestamp(issue) - pd.Timestamp(row["epoch"])).days),
    }


def build_issue_dates(series: pd.DataFrame, lag_days: int, stride_days: int,
                      end: pd.Timestamp) -> list[pd.Timestamp]:
    """Weekly grid from first epoch + lag to min(last epoch + lag, end)."""
    s = series[np.isfinite(series["value"].to_numpy(float))]
    if s.empty:
        return []
    first = s["epoch"].min() + pd.Timedelta(days=int(lag_days))
    last = min(s["epoch"].max() + pd.Timedelta(days=int(lag_days)), pd.Timestamp(end))
    if first > last:
        return []
    grid = pd.date_range(first.normalize(), last.normalize(), freq="D", tz="UTC")
    return [d for d in grid[::int(stride_days)] if asof_value(s, d, lag_days) is not None]


def build_lane_rows(dates, series: pd.DataFrame, y_values, lag_days: int) -> pd.DataFrame:
    rows = []
    for day, label in zip(dates, np.asarray(y_values, dtype=float)):
        got = asof_value(series, day, lag_days)
        if got is None:
            continue
        rows.append({
            "issue": pd.Timestamp(day),
            "y": float(label),
            "x": got["value"],
            "epoch": got["epoch"],
            "age_days": got["age_days"],
        })
    return pd.DataFrame(rows, columns=["issue", "y", "x", "epoch", "age_days"])


# --------------------------------------------------------------------------- calibration
def fit_logistic(z: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """IRLS logistic with a weak ridge on the slope (intercept unpenalised).

    Copied verbatim from scripts/research/insar_gap_score.py so this probe uses the
    standing calibration rule, not a new one.
    """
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
    """Expanding single-predictor logistic; only closed earlier labels inform row i."""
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


def auroc(score, y) -> float | None:
    """Rank AUROC (descriptive only; direction is not flipped)."""
    score = np.asarray(score, float)
    y = np.asarray(y, float)
    pos, neg = y > 0.5, y <= 0.5
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(score).rank(method="average").to_numpy(float)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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


def score_rows(rows: pd.DataFrame, eps: float = 1e-6) -> dict:
    """Score only rows where model, baseline and label are all finite."""
    ok = np.isfinite(rows[["p_model", "p_base", "y"]].to_numpy(float)).all(axis=1)
    df = rows.loc[ok]
    if df.empty:
        return {"n_rows": 0, "positives": 0, "positive_runs": 0,
                "brier_model": None, "logloss_model": None,
                "brier_base": None, "logloss_base": None,
                "mean_p_model": None, "mean_p_base": None, "base_rate": None,
                "auroc_model": None}
    p, b, y = (df["p_model"].to_numpy(float), df["p_base"].to_numpy(float),
               df["y"].to_numpy(float))
    return {
        "n_rows": int(len(df)),
        "positives": int(y.sum()),
        "positive_runs": count_positive_runs(y),
        "brier_model": brier(p, y, eps),
        "logloss_model": logloss(p, y, eps),
        "brier_base": brier(b, y, eps),
        "logloss_base": logloss(b, y, eps),
        "mean_p_model": float(p.mean()),
        "mean_p_base": float(b.mean()),
        "base_rate": float(y.mean()),
        "auroc_model": auroc(p, y),
    }


def evaluate(series: pd.DataFrame, feature: str, dates, y_lookup, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Forward-join one feature onto the issue grid, calibrate and score it."""
    s = series[["epoch", feature]].rename(columns={feature: "value"})
    rows = build_lane_rows(dates, s, y_lookup(dates), lag_days=cfg["lag_days"])
    if rows.empty:
        return {"rows": 0}, rows
    rows["p_model"] = expanding_probs(
        rows["x"].to_numpy(float), rows["y"].to_numpy(float), rows["issue"],
        horizon_days=cfg["horizon_days"], min_rows=cfg["min_history_rows"],
        min_events=cfg["min_history_events"], ridge=cfg["ridge"],
        z_clip=cfg["z_clip"], eta_clip=cfg["eta_clip"])
    rows["p_base"] = y_lookup(rows["issue"], col="c")
    summary = score_rows(rows, eps=cfg["logloss_eps"])
    summary["pre_calibration_rows"] = int(len(rows))
    ok = np.isfinite(rows[["p_model", "p_base", "y"]].to_numpy(float)).all(axis=1)
    scored = rows.loc[ok]
    if len(scored) >= 10:
        for metric, col in (("brier", "br"), ("logloss", "ll")):
            if col == "br":
                d = (scored["p_model"] - scored["y"]) ** 2 - (scored["p_base"] - scored["y"]) ** 2
            else:
                pm = np.clip(scored["p_model"].to_numpy(float), cfg["logloss_eps"],
                             1 - cfg["logloss_eps"])
                pb = np.clip(scored["p_base"].to_numpy(float), cfg["logloss_eps"],
                             1 - cfg["logloss_eps"])
                yy = scored["y"].to_numpy(float)
                d = (-(yy * np.log(pm) + (1 - yy) * np.log(1 - pm))
                     + (yy * np.log(pb) + (1 - yy) * np.log(1 - pb)))
            lo, hi = block_bootstrap_ci(np.asarray(d, float), block=cfg["block_weeks"],
                                        reps=cfg["bootstrap_reps"],
                                        seed=cfg["bootstrap_seed"])
            summary[f"delta_{metric}_model_minus_base"] = {
                "mean": float(np.mean(d)), "ci95": [lo, hi], "n": int(len(scored))}
    return summary, rows


# --------------------------------------------------------------------------- extraction
def pair_id(path: Path) -> str:
    return path.name.split(".")[0]


PAIR_COLUMNS = ["slug", "track", "frame", "pair", "d1", "d2", "epoch", "row", "col",
                "peak_abs", "n_rows", "n_cols", "n_finite", "finite_frac", "n_usable",
                "usable_frac", "px_km_y", "px_km_x"]


def load_pairs(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=PAIR_COLUMNS)
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS)
    df["epoch"] = pd.to_datetime(df["epoch"], utc=True)
    df = df.drop_duplicates(subset=["slug", "pair"]).reset_index(drop=True)
    return df


def cache_inventory(track: str, frame: str) -> dict:
    files = sorted(RAW.joinpath(track, frame).glob("*.geo.unw.tif"))
    sizes = [p.stat().st_size for p in files]
    manifest = "\n".join(f"{p.name}:{p.stat().st_size}" for p in files)
    sample = {}
    for p in (files[:1] + files[-1:]):
        try:
            with tifffile.TiffFile(p) as tf:
                page = tf.pages[0]
                tags = {t.name: t.value for t in page.tags.values()}
                sample[p.name] = {
                    "shape": [int(page.shape[0]), int(page.shape[1])],
                    "pixel_scale_deg": list(map(float, tags.get("ModelPixelScaleTag", [])[:2]))
                    if tags.get("ModelPixelScaleTag") else None,
                    "tiepoint": list(map(float, tags.get("ModelTiepointTag", [])[:6]))
                    if tags.get("ModelTiepointTag") else None,
                }
        except Exception as exc:  # noqa: BLE001
            sample[p.name] = {"error": type(exc).__name__}
    return {
        "n_files": len(files),
        "total_bytes": int(sum(sizes)),
        "first_pair": pair_id(files[0]) if files else None,
        "last_pair": pair_id(files[-1]) if files else None,
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "sample_tags": sample,
    }


def extract_lane(lane: str, workers: int, out_dir: Path,
                 max_pairs: int | None = None) -> dict:
    track, frame = FRAMES[lane]
    files = sorted(RAW.joinpath(track, frame).glob("*.geo.unw.tif"))
    cache = out_dir / "pairs.csv"
    existing = load_pairs(cache)
    done = set(existing.loc[existing["slug"] == lane, "pair"])
    todo = [p for p in files if pair_id(p) not in done]
    if max_pairs:
        todo = todo[:int(max_pairs)]
    print(f"=== extract {lane}: {len(files)} cached rasters, {len(done)} done, "
          f"{len(todo)} to read ===", flush=True)

    skipped_path = out_dir / f"skipped_{lane}.csv"
    skipped: list[dict] = []
    batch: list[dict] = []
    t0 = time.time()

    def _one(path: Path) -> tuple[str, dict]:
        return pair_id(path), read_pair(path)

    def flush() -> None:
        nonlocal batch
        if not batch:
            return
        pd.DataFrame(batch).to_csv(cache, mode="a", header=not cache.exists(), index=False)
        batch = []

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {ex.submit(_one, p): p for p in todo}
            for i, fut in enumerate(as_completed(futs), start=1):
                pid, rec = fut.result()
                d1, d2 = pid.split("_")
                if "error" in rec:
                    skipped.append({"slug": lane, "pair": pid, "reason": rec["error"]})
                else:
                    batch.append({
                        "slug": lane, "track": track, "frame": frame, "pair": pid,
                        "d1": d1, "d2": d2,
                        "epoch": pd.Timestamp(d2, tz="UTC").date().isoformat(),
                        **rec,
                    })
                if len(batch) >= 25:
                    flush()
                if i % 25 == 0 or i == len(todo):
                    flush()
                    rate = i / max(time.time() - t0, 1e-9)
                    print(f"  [{i}/{len(todo)}] {rate:.1f} pairs/s "
                          f"({time.time() - t0:.0f}s)", flush=True)
    flush()
    if skipped:
        sk = pd.DataFrame(skipped)
        if skipped_path.exists():
            sk = pd.concat([pd.read_csv(skipped_path), sk], ignore_index=True)
            sk = sk.drop_duplicates(subset=["slug", "pair"], keep="last")
        sk.to_csv(skipped_path, index=False)

    have = load_pairs(cache)
    have = have[have["slug"] == lane]
    n_skip = 0
    if skipped_path.exists():
        sk_all = pd.read_csv(skipped_path)
        n_skip = int((sk_all["slug"] == lane).sum())
    print(f"  {lane}: usable {len(have)}/{len(files)} cached pairs, {n_skip} skipped",
          flush=True)
    return {"lane": lane, "cached": len(files), "usable": int(len(have)),
            "skipped": n_skip}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers-alpine", type=int, default=1,
                    help="alpine rasters are 8378x8874 (~300 MB decoded); keep low")
    ap.add_argument("--workers-hikurangi", type=int, default=2)
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="smoke-test cap per lane (default: all cached pairs)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(CONFIG)
    started = pd.Timestamp.now(tz="UTC")

    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.eval.strategy_desk import TAPE_FOR_LABEL, load_tape

    tape = load_tape(None, name=TAPE_FOR_LABEL[2])
    if tape is None:
        raise SystemExit("frozen v2 tape is missing; cannot score")
    meta = tape["meta"]
    if int(meta.get("label_version", 0)) != cfg["label_version"]:
        raise SystemExit(f"tape label_version={meta.get('label_version')} "
                         f"!= {cfg['label_version']}")
    packed = tape["npz"]
    days = pd.date_range(meta["start"], periods=int(meta["days"]), freq="D", tz="UTC")
    catalog_end = pd.Timestamp(days[-1])

    # ---- pre-registration: everything below is sealed before a raster is read ----
    inventory = {lane: cache_inventory(*FRAMES[lane]) for lane in LANES + DIAGNOSTIC_ONLY}
    protocol = {
        "protocol": PROTOCOL,
        "status": ("retrospective research probe; previously explored modality "
                   "(InSAR scalar chain, small-baseline inversion, std_mm/grad_mm "
                   "pattern and gap repair are all scored nulls); this peak-location "
                   "summary is new but the family is not; not prospective, not a warning"),
        "question": ("does the spatial location of the peak |finite LOS| in cached "
                     "LiCSAR interferograms carry 30-day first/mainshock information "
                     "beyond frozen catalog climatology?"),
        "config": cfg,
        "lanes": list(LANES),
        "diagnostic_only": list(DIAGNOSTIC_ONLY),
        "frames": {k: {"track": v[0], "frame": v[1]} for k, v in FRAMES.items()},
        "extraction": {
            "per_pair": ["row", "col", "peak_abs (radians, raw file units)"],
            "coverage": ["n_finite", "finite_frac", "n_usable", "usable_frac"],
            "peak_rule": "argmax |unw| over finite pixels; finite = isfinite; "
                         "usable = finite and non-zero",
            "skip_rule": f"pair dropped as no usable phase when usable pixels < "
                         f"{MIN_FINITE_PIXELS}",
            "km_rule": "row/col -> km from the GeoTIFF ModelPixelScaleTag and "
                       "ModelTiepointTag at the frame latitude centre",
            "forbidden_features": ["los_mm frame mean", "std_mm", "grad_mm"],
        },
        "epoch_statistic": {
            "epoch": "pair RIGHT endpoint d2, as in the standing InSAR pattern series",
            "min_pairs": MIN_PAIRS_PER_EPOCH,
            "primary": PRIMARY_FEATURE,
            "primary_rule": "median over pairs of distance (km) from that pair's peak "
                            "location to the epoch's coordinate-wise median peak",
            "secondaries": {
                "peak_conc": f"max fraction of peaks within {PEAK_CONC_RADIUS_KM} km of "
                             "one common peak",
                "peak_row_km": "median along-frame row in km",
                "peak_col_km": "median along-frame column in km",
            },
        },
        "join": "newest epoch with epoch + lag <= T; no interpolation; forward-filled; "
                "age reported per row",
        "lag_days": cfg["lag_days"],
        "issue_dates": "weekly stride from first primary epoch + lag to "
                       "min(last primary epoch + lag, catalog_end - horizon)",
        "labels": {
            "tape": TAPE_FOR_LABEL[2],
            "label_version": int(meta["label_version"]),
            "built_at": meta.get("built_at"),
            "fit_hash": meta.get("fit_hash"),
            "catalog_end": str(catalog_end.date()),
            "label": "30_{region}_y frozen v2 fresh/first-mainshock hits, mag >= 5.0, "
                     "window [T, T+30d)",
            "baseline": "30_{region}_c frozen point-in-time 5-year catalog climatology",
            "hawkes_bay": "no frozen regional label; not scored",
        },
        "probability_rule": "expanding single-predictor logistic, history only rows whose "
                            "30-day label closed by T, history-only standardisation, z "
                            "clipped +/-3, ridge 1e-3, eta clipped +/-6; ready at >=40 "
                            "history rows with >=6 positives and >=6 negatives",
        "inference": "moving-block bootstrap (5 weekly rows, 2000 reps, seed 0), 95% "
                     "percentile, on the per-row model - baseline difference",
        "secondary_analyses": ["peak_conc", "peak_row_km", "peak_col_km",
                               "lag 14 and 60 days", "every 5th row (non-overlapping)"],
        "declared_limits": [
            "retrospective; two frames; overlapping 30-day labels; small event counts",
            "peak |LOS| is sensitive to unwrapping outliers and to per-file reference "
            "offsets in the pre-2020 products, so the location itself is noisy",
            "the 30-day lag is an assumed publication delay, not a measured product vintage",
            "the 30-day label includes an event exactly at T (standing convention)",
            "multiplicity: three secondary features, two lags and a subset are reported "
            "descriptively, not as independent evidence",
            "a Brier/logloss win is not a validated earthquake warning",
        ],
        "cache_inventory": inventory,
        "tape_sha256": sha256_file(ROOT / "data" / "eval" / TAPE_FOR_LABEL[2] / "tape.npz"),
        "script_sha256": sha256_file(Path(__file__).resolve()),
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    protocol_sha = sha256_file(out_dir / "protocol.json")
    print(f"protocol sealed: {protocol_sha}", flush=True)

    # ---- feature extraction (local cache only; no downloads) ----
    extraction = {}
    for lane, workers in (("alpine", args.workers_alpine),
                          ("hikurangi", args.workers_hikurangi)):
        extraction[lane] = extract_lane(lane, workers, out_dir, args.max_pairs)

    pairs = load_pairs(out_dir / "pairs.csv")
    pairs = pairs[pairs["slug"].isin(LANES)].copy()
    pairs = pairs.sort_values(["slug", "pair"]).reset_index(drop=True)
    if pairs.empty:
        raise SystemExit("no usable pairs; nothing to score")
    pairs.to_csv(out_dir / "pairs.csv", index=False)

    epochs = epoch_stats(pairs)
    epochs.to_csv(out_dir / "epochs.csv", index=False)
    print(f"epochs with a value: "
          f"{ {k: int((epochs['slug'] == k).sum()) for k in LANES} }", flush=True)

    # ---- label lookups ----
    label_series = {lane: (np.asarray(packed[f"{cfg['horizon_days']}_{lane}_y"], float),
                           np.asarray(packed[f"{cfg['horizon_days']}_{lane}_c"], float))
                    for lane in LANES}

    def make_lookup(lane):
        y_all, c_all = label_series[lane]

        def lookup(dates, col="y"):
            idx = days.get_indexer(pd.DatetimeIndex(dates))
            if (idx < 0).any():
                raise SystemExit("issue date outside the frozen tape")
            return (y_all if col == "y" else c_all)[idx]
        return lookup

    horizon = int(cfg["horizon_days"])
    label_end = catalog_end - pd.Timedelta(days=horizon)

    primary: dict = {}
    prediction_frames = []
    for lane in LANES:
        ser = epochs[epochs["slug"] == lane][["epoch", PRIMARY_FEATURE]]
        ser = ser.rename(columns={PRIMARY_FEATURE: "value"}).sort_values("epoch")
        dates = build_issue_dates(ser, lag_days=cfg["lag_days"],
                                  stride_days=cfg["issue_stride_days"], end=label_end)
        summary, rows = evaluate(ser, "value", dates, make_lookup(lane), cfg)
        primary[lane] = summary
        if not rows.empty:
            part = rows.copy()
            part["lane"] = lane
            prediction_frames.append(part)
            summary["support"] = {
                "n_pairs": int((pairs["slug"] == lane).sum()),
                "n_epochs": int(len(ser)),
                "first_epoch": str(ser["epoch"].min().date()),
                "last_epoch": str(ser["epoch"].max().date()),
                "mean_age_days": float(rows["age_days"].mean()),
                "max_age_days": int(rows["age_days"].max()),
                "first_issue": str(rows["issue"].min().date()),
                "last_issue": str(rows["issue"].max().date()),
            }
        print(f"{lane:9s} primary n={summary.get('n_rows')} "
              f"pos={summary.get('positives')} "
              f"brier model={summary.get('brier_model')} base={summary.get('brier_base')} "
              f"auroc={summary.get('auroc_model')}", flush=True)

    # ---- pre-declared secondaries (descriptive) ----
    secondaries: dict = {}
    for lane in LANES:
        secondaries[lane] = {}
        ep = epochs[epochs["slug"] == lane]
        prim = ep[["epoch", PRIMARY_FEATURE]].rename(columns={PRIMARY_FEATURE: "value"})
        prim = prim.sort_values("epoch")
        for feature in SECONDARY_FEATURES:
            ser = ep[["epoch", feature]].sort_values("epoch")
            dates = build_issue_dates(prim, lag_days=cfg["lag_days"],
                                      stride_days=cfg["issue_stride_days"], end=label_end)
            secondaries[lane][feature] = evaluate(ser, feature, dates,
                                                  make_lookup(lane), cfg)[0]
        for lag in cfg["lag_sensitivity_days"]:
            dates = build_issue_dates(prim, lag_days=lag,
                                      stride_days=cfg["issue_stride_days"], end=label_end)
            secondaries[lane][f"lag_{lag}"] = evaluate(prim, "value", dates,
                                                        make_lookup(lane),
                                                        {**cfg, "lag_days": lag})[0]
        # non-overlapping: every 5th scored row of the primary cell
        rows = [f for f in prediction_frames if f["lane"].eq(lane).all()]
        if rows:
            r = rows[0]
            ok = np.isfinite(r[["p_model", "p_base", "y"]].to_numpy(float)).all(axis=1)
            sub = r.loc[ok].iloc[::5]
            s = score_rows(sub)
            secondaries[lane]["non_overlapping_5th"] = s

    # ---- checks ----
    checks = {}
    bad_epoch = int((pairs["pair"].str.split("_").str[1] !=
                     pairs["epoch"].dt.strftime("%Y%m%d")).sum())
    checks["right_endpoint"] = {"ok": bool(bad_epoch == 0), "n_mismatch": bad_epoch}
    if prediction_frames:
        allrows = pd.concat(prediction_frames, ignore_index=True)
        lag_ok = bool(((allrows["issue"] - allrows["epoch"]).dt.days >= cfg["lag_days"]).all())
        checks["forward_join_lag"] = {"ok": lag_ok, "lag_days": cfg["lag_days"],
                                      "min_age_days": int((allrows["issue"] -
                                                           allrows["epoch"]).dt.days.min())}
        model_ok = np.isfinite(allrows["p_model"].to_numpy(float))
        checks["baseline_rows_identical"] = bool(
            model_ok.any() and np.isfinite(allrows.loc[model_ok, "p_base"].to_numpy(float)).all())
        scored_rows = allrows.loc[model_ok & np.isfinite(allrows["p_base"].to_numpy(float))].copy()
        rows_out = scored_rows[["lane", "issue", "y", "x", "epoch", "age_days",
                                "p_model", "p_base"]].copy()
        eps = cfg["logloss_eps"]
        for arm in ("model", "base"):
            p = np.clip(rows_out[f"p_{arm}"].to_numpy(float), eps, 1 - eps)
            y = rows_out["y"].to_numpy(float)
            rows_out[f"ll_{arm}"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            rows_out[f"br_{arm}"] = (p - y) ** 2
        rows_out.to_csv(out_dir / "rows.csv", index=False)
        allrows = rows_out
    else:
        allrows = pd.DataFrame()
        checks["forward_join_lag"] = {"ok": False}
        checks["baseline_rows_identical"] = False

    # ---- results ----
    results = {
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "status": "retrospective research probe; experimental, not a warning",
        "labels": protocol["labels"],
        "checks": checks,
        "extraction": extraction,
        "support": {k: primary[k].get("support") for k in LANES},
        "primary": primary,
        "secondaries": secondaries,
        "diagnostics": {
            "hawkes": "no frozen regional v2 label; not scored (frame footprint sits "
                      "mostly inside the Hikurangi box, which is far larger than the frame)",
            "cache_inventory": inventory.get("hawkes"),
        },
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "pandas": pd.__version__, "tifffile": tifffile.__version__},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    score_rows_out = []
    for lane in LANES:
        cells = {"primary": primary[lane], **secondaries[lane]}
        for cell, s in cells.items():
            for arm in ("model", "base"):
                score_rows_out.append({
                    "lane": lane, "cell": cell, "arm": arm,
                    "n_rows": s.get("n_rows"), "positives": s.get("positives"),
                    "brier": s.get(f"brier_{arm}"), "logloss": s.get(f"logloss_{arm}"),
                })
    pd.DataFrame(score_rows_out).to_csv(out_dir / "scores.csv", index=False)

    hashes = {name: sha256_file(out_dir / name) for name in
              ("protocol.json", "results.json", "rows.csv", "scores.csv",
               "pairs.csv", "epochs.csv")}
    hashes["script"] = sha256_file(Path(__file__).resolve())
    (out_dir / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("wrote", out_dir)
    for lane in LANES:
        p = primary[lane]
        print(f"  {lane}: n={p.get('n_rows')} pos={p.get('positives')} "
              f"Brier {p.get('brier_model')} vs {p.get('brier_base')} "
              f"delta_ll {p.get('delta_logloss_model_minus_base', {}).get('mean')}")


if __name__ == "__main__":
    main()
