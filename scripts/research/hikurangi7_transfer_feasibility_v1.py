"""Hikurangi-7 transfer feasibility audit (v1).

Read-only, local-only feasibility audit for a Japan / Chile / NZ
leave-one-region transfer study against the fixed Hikurangi M5+ / 7-day
first-mainshock target.

This script does NOT fit a model, score a forecast, issue a card, or touch a
schedule, recipe, model or ledger. It counts what the local catalogues can
support, defines the comparable classes, and applies a pre-registered GO/NO-GO
gate. All inputs are local parquet/json files.

Run:
    .venv/Scripts/python.exe scripts/research/hikurangi7_transfer_feasibility_v1.py --emit-protocol
    .venv/Scripts/python.exe scripts/research/hikurangi7_transfer_feasibility_v1.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eqpred.catalog import load_comcat, load_comcat_versions
from eqpred.eval.decluster import decluster_causal_v2, haversine_km
from eqpred.ingest.run import latest_raw_path
from eqpred.regions import REGIONS, in_bbox
from eqpred.stamp import parse_utc

VERSION = "hikurangi7-transfer-feasibility-v1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_transfer_feasibility_v1"

# Fixed target, from docs/hikurangi7-phase0.md and docs/hikurangi7-label-v1.md.
TARGET = {
    "region": "hikurangi",
    "bbox": {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0},
    "magnitude": 5.0,
    "horizon_days": 7,
    "label": "LABEL_V2",
    "closure": "window_end + 24 h <= queried_through",
}
ERAS = ((1964, 1975), (1976, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026))
ERA_LABELS = tuple(f"{a}-{b}" for a, b in ERAS)
COMPARABLE_FROM = "1990-01-01"
DEPTH_CAP_KM = 70.0
THRUST_RAKE = (45.0, 135.0)
GCMT_MAX_S = 180.0
GCMT_MAX_KM = 150.0
MOMENT_TYPES = frozenset({"mww", "mwr", "mwc", "mwb", "mw", "mwp"})

# Phase-0 published power reference. Quoted, not recomputed.
PHASE0 = {
    "windows": 1926,
    "positives": 135,
    "rate": 0.0701,
    "episodes": 129,
    "mainshocks": 142,
    "mainshocks_per_year": 3.85,
    "mde_rr_q10": 2.81,
    "power_rr2_q10": 0.381,
    "years_for_80pct_q02_rr_le3": ">100",
    "path": "docs/hikurangi7-phase0.md",
}

DECISION_GATE = {
    "power": {
        "rule": "Hikurangi score region reaches >=80% power at RR<=2.0, q=0.10",
        "reference": "phase-0 already fails this at RR=2.0 (power 0.381)",
        "transfer_can_change": False,
        "why": "training size in Japan/Chile does not add Hikurangi positives",
    },
    "class_size": {
        "rule": ">=100 comparable shallow-megathrust first/mainshocks in Hikurangi over the common era",
        "why": "a 7-day label with <100 positives cannot improve on the fixed target's power",
    },
    "common_era": {
        "rule": ">=20 common years after each region's coverage break",
    },
    "availability": {
        "rule": "first-report times certified for M5+ (or a declared closure lag with retained receipts)",
    },
    "novelty": {
        "rule": "not already covered by an existing transfer run at the same region/horizon/label",
    },
}


# --------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def era_of(year: int) -> str | None:
    for a, b in ERAS:
        if a <= int(year) <= b:
            return f"{a}-{b}"
    return None


def spherical_rect_area_km2(region: dict) -> float:
    r = 6371.0088
    dlon = math.radians(float(region["max_lon"]) - float(region["min_lon"]))
    return r * r * dlon * (
        math.sin(math.radians(float(region["max_lat"])))
        - math.sin(math.radians(float(region["min_lat"])))
    )


def thrust_mask(rake: pd.Series | np.ndarray) -> pd.Series:
    values = pd.to_numeric(pd.Series(rake), errors="coerce")
    return values.between(THRUST_RAKE[0], THRUST_RAKE[1])


def is_moment_type(value: object) -> bool:
    return str(value).strip().lower() in MOMENT_TYPES


def _time_ns(values: pd.Series) -> np.ndarray:
    return parse_utc(values).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def attach_gcmt(
    events: pd.DataFrame,
    gcmt: pd.DataFrame,
    max_s: float = GCMT_MAX_S,
    max_km: float = GCMT_MAX_KM,
) -> pd.DataFrame:
    """Attach nearest GCMT mechanism within a time/distance gate.

    Deterministic: ties break on the earlier GCMT origin, then on the smaller
    distance. Returns columns gcmt_match, gcmt_rake, gcmt_mw, gcmt_km.
    """
    out = events.copy().reset_index(drop=True)
    out["gcmt_match"] = False
    out["gcmt_rake"] = np.nan
    out["gcmt_mw"] = np.nan
    out["gcmt_km"] = np.nan
    if out.empty or gcmt.empty:
        return out

    g = gcmt.copy().reset_index(drop=True)
    g["observed_at"] = parse_utc(g["observed_at"])
    g = g.sort_values(["observed_at", "cmt_id"]).reset_index(drop=True)
    gt = _time_ns(g["observed_at"])
    glon = pd.to_numeric(g["lon"], errors="coerce").to_numpy(dtype=float)
    glat = pd.to_numeric(g["lat"], errors="coerce").to_numpy(dtype=float)
    grake = pd.to_numeric(g["rake"], errors="coerce").to_numpy(dtype=float)
    gmw = pd.to_numeric(g["mw"], errors="coerce").to_numpy(dtype=float)

    ev_t = _time_ns(out["observed_at"])
    ev_lon = pd.to_numeric(out["lon"], errors="coerce").to_numpy(dtype=float)
    ev_lat = pd.to_numeric(out["lat"], errors="coerce").to_numpy(dtype=float)
    half = np.timedelta64(int(round(max_s * 1_000_000_000)), "ns")

    for i in range(len(out)):
        if not np.isfinite(ev_lon[i]) or not np.isfinite(ev_lat[i]):
            continue
        lo = int(np.searchsorted(gt, ev_t[i] - half, side="left"))
        hi = int(np.searchsorted(gt, ev_t[i] + half, side="right"))
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        dt = np.abs((gt[idx] - ev_t[i]) / np.timedelta64(1, "s"))
        dist = haversine_km(ev_lon[i], ev_lat[i], glon[idx], glat[idx])
        ok = (dt <= max_s) & (dist <= max_km) & np.isfinite(grake[idx])
        if not ok.any():
            continue
        cand = idx[ok]
        cand_dist = dist[ok]
        j = cand[int(np.argmin(cand_dist))]
        out.loc[i, "gcmt_match"] = True
        out.loc[i, "gcmt_rake"] = float(grake[j])
        out.loc[i, "gcmt_mw"] = float(gmw[j])
        out.loc[i, "gcmt_km"] = float(np.min(cand_dist))
    return out


def weekly_stats(
    events: pd.DataFrame,
    frontier: pd.Timestamp,
    start: str = COMPARABLE_FROM,
    horizon_days: int = 7,
    closure_lag_days: int = 1,
) -> dict[str, Any]:
    """Non-overlapping 7-day issue windows and their hit rate.

    Mirrors phase-0: one issue every 7 days, window [T, T+7d), and a window is
    graded only when end + closure_lag <= frontier.
    """
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    end_ts = pd.Timestamp(frontier)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    days = pd.date_range(start_ts, end_ts, freq=f"{horizon_days}D")
    days = days[days + pd.Timedelta(days=horizon_days + closure_lag_days) <= end_ts]
    if len(days) == 0:
        return {"windows": 0, "positives": 0, "rate": None, "episodes": 0}
    times = _time_ns(events["observed_at"]) if len(events) else np.array([], dtype="datetime64[ns]")
    hits = []
    for d in days:
        t0 = np.datetime64(d.tz_convert("UTC").tz_localize(None).to_datetime64())
        t1 = t0 + np.timedelta64(horizon_days, "D")
        left = int(np.searchsorted(times, t0, side="left"))
        right = int(np.searchsorted(times, t1, side="left"))
        hits.append(right > left)
    hits = np.asarray(hits, dtype=bool)
    episodes = 0
    prev = False
    for h in hits:
        if h and not prev:
            episodes += 1
        prev = bool(h)
    return {
        "windows": int(len(days)),
        "positives": int(hits.sum()),
        "rate": float(hits.mean()),
        "episodes": int(episodes),
    }


def magnitude_diagnostics(box_all: pd.DataFrame) -> dict[str, Any]:
    """Floor-limited completeness diagnostics on a region/era frame."""
    mag = pd.to_numeric(box_all["magnitude"], errors="coerce").dropna()
    n45 = int((mag >= 4.5).sum())
    n50 = int((mag >= 5.0).sum())
    if mag.empty:
        return {"n45": 0, "n50": 0, "ratio_50_45": None, "mode_mag": None, "b_mle": None}
    bins = np.round(mag.to_numpy(dtype=float) * 10.0) / 10.0
    vals, counts = np.unique(bins, return_counts=True)
    mode = float(vals[int(np.argmax(counts))])
    b = None
    if n45 >= 20:
        above = bins[bins >= mode]
        mean_mag = float(above.mean()) if above.size else float(bins.mean())
        denom = mean_mag - (mode - 0.05)
        if denom > 0:
            b = float(math.log10(math.e) / denom)
    return {
        "n45": n45,
        "n50": n50,
        "ratio_50_45": (float(n50) / n45) if n45 else None,
        "mode_mag": mode,
        "b_mle": b,
    }


def first_usable_year(comcat: pd.DataFrame, region: dict, floor: float = 5.0, min_count: int = 10) -> int | None:
    sub = comcat.loc[in_bbox(comcat, region)]
    sub = sub.loc[pd.to_numeric(sub["magnitude"], errors="coerce") >= floor]
    if sub.empty:
        return None
    counts = sub["observed_at"].dt.year.value_counts().sort_index()
    for year, count in counts.items():
        if int(count) >= min_count:
            return int(year)
    return None


# ------------------------------------------------------------------- load data
def _frame_provenance(name: str, path: Path, frame: pd.DataFrame, time_col: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "source": name,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
    }
    if not frame.empty and time_col in frame.columns:
        times = parse_utc(frame[time_col])
        rec["time_column"] = time_col
        rec["time_min"] = times.min().isoformat()
        rec["time_max"] = times.max().isoformat()
    return rec


def load_local(root: Path) -> dict[str, Any]:
    comcat_path = latest_raw_path("usgs.comcat", root)
    comcat_raw = pd.read_parquet(comcat_path)
    comcat = load_comcat(root)
    versions = load_comcat_versions(root)

    gcmt_path = latest_raw_path("gcmt.cmt", root)
    gcmt = pd.read_parquet(gcmt_path)
    gcmt["observed_at"] = parse_utc(gcmt["observed_at"])
    gcmt["available_at"] = parse_utc(gcmt["available_at"])
    gcmt["mw"] = pd.to_numeric(gcmt["mw"], errors="coerce")
    gcmt["magnitude"] = gcmt["mw"]
    gcmt["rake"] = pd.to_numeric(gcmt["rake"], errors="coerce")
    gcmt["depth_km"] = pd.to_numeric(gcmt["depth_km"], errors="coerce")

    geonet_path = latest_raw_path("geonet.fdsn", root)
    geonet = pd.read_parquet(geonet_path)
    geonet["observed_at"] = parse_utc(geonet["observed_at"])

    geonet_cmt_path = latest_raw_path("geonet.cmt", root)
    geonet_cmt = pd.read_parquet(geonet_cmt_path)
    geonet_cmt["observed_at"] = parse_utc(geonet_cmt["observed_at"])
    geonet_cmt["available_at"] = parse_utc(geonet_cmt["available_at"])

    japan_path = latest_raw_path("fdsn.japan", root)
    japan = pd.read_parquet(japan_path)
    japan["observed_at"] = parse_utc(japan["observed_at"])

    chile_path = latest_raw_path("fdsn.chile", root)
    chile = pd.read_parquet(chile_path)
    chile["observed_at"] = parse_utc(chile["observed_at"])

    feat_path = root / "data" / "features" / "global_daily.parquet"
    feat_cols = [
        "issue_time",
        "n_fdsn_japan_m45_7d",
        "n_fdsn_chile_m45_7d",
        "b_fresh_japan_90d",
        "b_fresh_chile_90d",
        "cmt_japan_n90",
    ]
    feat = pd.read_parquet(feat_path, columns=feat_cols)
    feat["issue_time"] = parse_utc(feat["issue_time"])

    return {
        "comcat": comcat,
        "comcat_raw": comcat_raw,
        "comcat_path": comcat_path,
        "versions": versions,
        "gcmt": gcmt,
        "gcmt_path": gcmt_path,
        "geonet": geonet,
        "geonet_path": geonet_path,
        "geonet_cmt": geonet_cmt,
        "geonet_cmt_path": geonet_cmt_path,
        "japan": japan,
        "japan_path": japan_path,
        "chile": chile,
        "chile_path": chile_path,
        "feat": feat,
        "feat_path": feat_path,
    }


# ------------------------------------------------------------- region counting
def region_class_frames(comcat: pd.DataFrame, gcmt: pd.DataFrame, rid: str, floor: float) -> dict[str, pd.DataFrame]:
    pool = comcat.loc[pd.to_numeric(comcat["magnitude"], errors="coerce") >= floor].copy()
    box = pool.loc[in_bbox(pool, REGIONS[rid])].copy()
    shallow = box.loc[pd.to_numeric(box["depth_km"], errors="coerce") <= DEPTH_CAP_KM].copy()
    shallow = attach_gcmt(shallow, gcmt)
    thrust = shallow.loc[thrust_mask(shallow["gcmt_rake"])].copy()
    mains_all = decluster_causal_v2(box, pool, 200.0, 10.0)
    mains_shallow = decluster_causal_v2(shallow, pool, 200.0, 10.0)
    mains_thrust = decluster_causal_v2(thrust, pool, 200.0, 10.0)
    return {
        "box": box,
        "shallow": shallow,
        "thrust": thrust,
        "mains_all": mains_all,
        "mains_shallow": mains_shallow,
        "mains_thrust": mains_thrust,
    }


def _era_slice(frame: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    year = parse_utc(frame["observed_at"]).dt.year
    return frame.loc[(year >= a) & (year <= b)]


def region_era_rows(comcat: pd.DataFrame, gcmt: pd.DataFrame, rid: str) -> list[dict[str, Any]]:
    frames5 = region_class_frames(comcat, gcmt, rid, 5.0)
    frames6 = region_class_frames(comcat, gcmt, rid, 6.0)
    box_all = comcat.loc[in_bbox(comcat, REGIONS[rid])].copy()
    rows: list[dict[str, Any]] = []
    for a, b in ERAS:
        era = f"{a}-{b}"
        b45 = _era_slice(box_all, a, b)
        diag = magnitude_diagnostics(b45)
        m5 = _era_slice(frames5["box"], a, b)
        s5 = _era_slice(frames5["shallow"], a, b)
        t5 = _era_slice(frames5["thrust"], a, b)
        mm5 = _era_slice(frames5["mains_all"], a, b)
        ms5 = _era_slice(frames5["mains_shallow"], a, b)
        mt5 = _era_slice(frames5["mains_thrust"], a, b)
        m6 = _era_slice(frames6["box"], a, b)
        ms6 = _era_slice(frames6["mains_shallow"], a, b)
        mt6 = _era_slice(frames6["mains_thrust"], a, b)
        types = m5["magnitude_type"].map(is_moment_type) if not m5.empty else pd.Series(dtype=bool)
        rows.append(
            {
                "region": rid,
                "era": era,
                "rows_m45": len(b45),
                "m5_all": len(m5),
                "m5_shallow70": len(s5),
                "m5_thrust": len(t5),
                "m5_mains_all": len(mm5),
                "m5_mains_shallow70": len(ms5),
                "m5_mains_thrust": len(mt5),
                "m6_all": len(m6),
                "m6_mains_shallow70": len(ms6),
                "m6_mains_thrust": len(mt6),
                "m5_moment_share": float(types.mean()) if len(types) else None,
                "n45": diag["n45"],
                "n50": diag["n50"],
                "ratio_50_45": diag["ratio_50_45"],
                "maxc_mode": diag["mode_mag"],
                "b_mle": diag["b_mle"],
            }
        )
    return rows


def region_summary(comcat: pd.DataFrame, gcmt: pd.DataFrame, rid: str, frontier: pd.Timestamp) -> dict[str, Any]:
    """1990+ weekly label rates for the fixed and comparable classes."""
    frames5 = region_class_frames(comcat, gcmt, rid, 5.0)
    frames6 = region_class_frames(comcat, gcmt, rid, 6.0)
    cut = pd.Timestamp(COMPARABLE_FROM, tz="UTC")
    out: dict[str, Any] = {}
    for key, label in (
        ("mains_all", "c1_box_all"),
        ("mains_shallow", "c2_shallow70"),
        ("mains_thrust", "c3_shallow_thrust"),
    ):
        events = frames5[key]
        events = events.loc[parse_utc(events["observed_at"]) >= cut]
        out[label] = weekly_stats(events, frontier)
        out[label]["events_1990plus"] = int(len(events))
    for key, label in (
        ("mains_shallow", "c2_shallow70_m6"),
        ("mains_thrust", "c3_shallow_thrust_m6"),
    ):
        events = frames6[key]
        events = events.loc[parse_utc(events["observed_at"]) >= cut]
        out[label] = weekly_stats(events, frontier)
        out[label]["events_1990plus"] = int(len(events))
    out["c1_box_all"]["events_total"] = int(len(frames5["mains_all"]))
    out["c2_shallow70"]["events_total"] = int(len(frames5["mains_shallow"]))
    out["c3_shallow_thrust"]["events_total"] = int(len(frames5["mains_thrust"]))
    return out


def gcmt_rows(gcmt: pd.DataFrame, rid: str, frontier: pd.Timestamp) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for floor in (5.0, 5.5, 6.0):
        pool_all = gcmt.loc[pd.to_numeric(gcmt["mw"], errors="coerce") >= floor].copy()
        pool = pool_all.loc[pd.to_numeric(pool_all["depth_km"], errors="coerce") <= DEPTH_CAP_KM].copy()
        box = pool.loc[in_bbox(pool, REGIONS[rid])].copy()
        thrust = box.loc[thrust_mask(box["rake"])].copy()
        mains = decluster_causal_v2(thrust, pool_all, 200.0, 10.0)
        mains90 = mains.loc[parse_utc(mains["observed_at"]) >= pd.Timestamp(COMPARABLE_FROM, tz="UTC")]
        stats = weekly_stats(mains90, frontier)
        for a, b in ERAS:
            raw = _era_slice(box, a, b)
            th = _era_slice(thrust, a, b)
            mn = _era_slice(mains, a, b)
            rows.append(
                {
                    "region": rid,
                    "era": f"{a}-{b}",
                    "mw_floor": floor,
                    "shallow": len(raw),
                    "shallow_thrust_raw": len(th),
                    "shallow_thrust_mains": len(mn),
                }
            )
        rows.append(
            {
                "region": rid,
                "era": "1990-2026",
                "mw_floor": floor,
                "shallow": None,
                "shallow_thrust_raw": None,
                "shallow_thrust_mains": len(mains90),
                "weekly_positives": stats["positives"],
                "weekly_rate": stats["rate"],
                "weekly_episodes": stats["episodes"],
            }
        )
    return rows


# --------------------------------------------------------------- availability
def _lag_hours(frame: pd.DataFrame) -> pd.Series:
    return (
        parse_utc(frame["available_at"]) - parse_utc(frame["observed_at"])
    ).dt.total_seconds() / 3600.0


def availability_audit(data: dict[str, Any]) -> dict[str, Any]:
    comcat = data["comcat"]
    raw = data["comcat_raw"]
    versions = data["versions"]
    gcmt = data["gcmt"]
    geonet = data["geonet"]

    out: dict[str, Any] = {}
    vids = set(versions["event_id"].astype(str)) if not versions.empty else set()
    per_region: dict[str, Any] = {}
    for rid in ("hikurangi", "japan", "chile"):
        sub = comcat.loc[in_bbox(comcat, REGIONS[rid])].copy()
        m5 = sub.loc[pd.to_numeric(sub["magnitude"], errors="coerce") >= 5.0].copy()
        lag = _lag_hours(m5)
        per_region[rid] = {
            "m5_events": int(len(m5)),
            "with_any_version_record": int(len(set(m5["event_id"].astype(str)) & vids)),
            "version_share": (len(set(m5["event_id"].astype(str)) & vids) / len(m5)) if len(m5) else None,
            "model_lag_hours_median": float(lag.median()) if len(lag) else None,
            "model_lag_hours_p90": float(lag.quantile(0.90)) if len(lag) else None,
            "model_lag_gt24h_share": float((lag > 24).mean()) if len(lag) else None,
        }
    out["comcat_region_model_lag"] = per_region

    raw_lag = _lag_hours(raw)
    raw_mag = pd.to_numeric(raw["magnitude"], errors="coerce")
    bins = [(4.5, 5.0), (5.0, 5.5), (5.5, 6.0), (6.0, 7.0), (7.0, 7.5), (7.5, 10.0)]
    out["comcat_raw_lag_by_mag"] = {
        f"{lo}-{hi}": {
            "n": int(((raw_mag >= lo) & (raw_mag < hi)).sum()),
            "median_hours": float(raw_lag[(raw_mag >= lo) & (raw_mag < hi)].median()),
            "p90_hours": float(raw_lag[(raw_mag >= lo) & (raw_mag < hi)].quantile(0.90)),
        }
        for lo, hi in bins
    }

    gcmt_lag_days = (parse_utc(gcmt["available_at"]) - parse_utc(gcmt["observed_at"])).dt.total_seconds() / 86400.0
    out["gcmt"] = {
        "rows": int(len(gcmt)),
        "lag_days_median": float(gcmt_lag_days.median()),
        "lag_days_p90": float(gcmt_lag_days.quantile(0.90)),
        "lag_days_max": float(gcmt_lag_days.max()),
        "availability_note": "GCMT publication stamps are month-start in this store, not product release times",
    }

    glag = _lag_hours(geonet)
    gmag = pd.to_numeric(geonet["magnitude"], errors="coerce")
    out["geonet_model_lag_by_mag"] = {
        f"{lo}-{hi}": {
            "n": int(((gmag >= lo) & (gmag < hi)).sum()),
            "median_hours": float(glag[(gmag >= lo) & (gmag < hi)].median()),
        }
        for lo, hi in [(3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 7.0), (7.0, 9.0)]
    }

    feat = data["feat"]
    pre = feat.loc[feat["issue_time"] < pd.Timestamp("2016-01-01", tz="UTC")]
    post = feat.loc[feat["issue_time"] >= pd.Timestamp("2016-01-01", tz="UTC")]
    out["feature_store"] = {
        "rows": int(len(feat)),
        "range": [feat["issue_time"].min().isoformat(), feat["issue_time"].max().isoformat()],
        "n_fdsn_japan_m45_7d_pre2016_nonzero": int((pre["n_fdsn_japan_m45_7d"] != 0).sum()),
        "n_fdsn_japan_m45_7d_pre2016_rows": int(len(pre)),
        "n_fdsn_chile_m45_7d_pre2016_nonzero": int((pre["n_fdsn_chile_m45_7d"] != 0).sum()),
        "n_fdsn_chile_m45_7d_pre2016_rows": int(len(pre)),
        "n_fdsn_japan_m45_7d_post2016_median": float(post["n_fdsn_japan_m45_7d"].median()),
        "b_fresh_japan_90d_pre2000_nonnull": int(feat.loc[feat["issue_time"] < pd.Timestamp("2000-01-01", tz="UTC"), "b_fresh_japan_90d"].notna().sum()),
        "cmt_japan_n90_pre1976_nonzero": int((feat.loc[feat["issue_time"] < pd.Timestamp("1976-01-01", tz="UTC"), "cmt_japan_n90"] != 0).sum()),
        "zero_fill_trap": "n_fdsn_japan/chile_m45_7d are exactly 0 before 2016, not missing",
    }
    return out


def geonet_cmt_audit(geonet_cmt: pd.DataFrame, geonet: pd.DataFrame, frontier: pd.Timestamp) -> dict[str, Any]:
    """Best-case local mechanism cross-check: GeoNet CMT joined to FDSN depth."""
    cmt = geonet_cmt.copy()
    depth = geonet[["event_id", "depth_km"]].drop_duplicates("event_id")
    cmt = cmt.merge(depth, on="event_id", how="left")
    cmt["lon"] = pd.to_numeric(cmt["lon"], errors="coerce")
    cmt.loc[cmt["lon"] < 0, "lon"] = cmt.loc[cmt["lon"] < 0, "lon"] + 360.0
    cmt["magnitude"] = pd.to_numeric(cmt["mw"], errors="coerce")
    cmt["rake"] = pd.to_numeric(cmt["rake"], errors="coerce")
    box = cmt.loc[in_bbox(cmt, REGIONS["hikurangi"])].copy()
    out: dict[str, Any] = {
        "rows": int(len(cmt)),
        "rows_with_depth": int(cmt["depth_km"].notna().sum()),
        "in_box": int(len(box)),
        "range": [parse_utc(cmt["observed_at"]).min().isoformat(), parse_utc(cmt["observed_at"]).max().isoformat()],
        "depth_note": "depth joined from geonet.fdsn by event_id; 21 CMT rows have no FDSN depth",
    }
    for floor in (5.0, 5.5, 6.0):
        shallow = box.loc[
            (pd.to_numeric(box["mw"], errors="coerce") >= floor)
            & (pd.to_numeric(box["depth_km"], errors="coerce") <= DEPTH_CAP_KM)
        ].copy()
        thrust = shallow.loc[thrust_mask(shallow["rake"])].copy()
        pool = box.loc[pd.to_numeric(box["mw"], errors="coerce") >= floor].copy()
        mains = decluster_causal_v2(thrust, pool, 200.0, 10.0)
        mains90 = mains.loc[parse_utc(mains["observed_at"]) >= pd.Timestamp(COMPARABLE_FROM, tz="UTC")]
        out[f"mw{floor:g}"] = {
            "shallow": int(len(shallow)),
            "shallow_thrust_raw": int(len(thrust)),
            "shallow_thrust_mains": int(len(mains)),
            "shallow_thrust_mains_1990plus": int(len(mains90)),
            "weekly_positives": int(weekly_stats(mains90, frontier)["positives"]),
            "weekly_rate": weekly_stats(mains90, frontier)["rate"],
        }
    return out


# -------------------------------------------------------------------- novelty
def novelty_audit(root: Path) -> dict[str, Any]:
    transfer_py = (root / "src" / "eqpred" / "eval" / "transfer.py").read_text(encoding="utf-8")
    widenet_py = (root / "src" / "eqpred" / "eval" / "widenet.py").read_text(encoding="utf-8")
    mainshock_py = (root / "src" / "eqpred" / "eval" / "mainshock.py").read_text(encoding="utf-8")
    roadmap = (root / "docs" / "roadmap.md").read_text(encoding="utf-8")
    research = (root / "docs" / "research.md").read_text(encoding="utf-8")
    horizon_py = (root / "src" / "eqpred" / "eval" / "horizon.py").read_text(encoding="utf-8")
    horizon_match = re.search(r"HORIZON_DAYS\s*=\s*(\d+)", horizon_py)
    transfer_horizon = int(horizon_match.group(1)) if horizon_match else None

    transfer_json_path = root / "data" / "eval" / "transfer.json"
    transfer_json = json.loads(transfer_json_path.read_text(encoding="utf-8")) if transfer_json_path.exists() else {}
    widenet_path = root / "data" / "eval" / "widenet.json"
    widenet_json = json.loads(widenet_path.read_text(encoding="utf-8")) if widenet_path.exists() else {}

    rank_path = root / "src" / "eqpred" / "eval" / "strategy_rank.json"
    rank = json.loads(rank_path.read_text(encoding="utf-8"))
    strategy_names = [str(r.get("strategy", "")) for r in rank.get("ranked", [])]

    sys.path.insert(0, str(root / "src"))
    from eqpred.eval.idea_bench import IDEAS  # local import, no fit

    pairs_match = re.search(r"PAIRS\s*=\s*\((.*?)\)\s*(?:\n|$)", transfer_py, re.S)
    pairs_text = pairs_match.group(0).strip() if pairs_match else ""
    has_hikurangi_pair = "hikurangi" in pairs_text.lower()

    research_transfer_lines = []
    for line in research.splitlines():
        if "transfer" not in line.lower():
            continue
        if line.startswith("- **"):
            title = line.split("**")[1] if "**" in line else line[:120]
            research_transfer_lines.append(title[:160])
        elif len(research_transfer_lines) < 8:
            research_transfer_lines.append(line.strip()[:160])

    return {
        "registry_counts": {
            "ranked_strategies": len(rank.get("ranked", [])),
            "runnable_ideas": len(IDEAS),
            "transfer_named_strategy": sum("transfer" in n.lower() for n in strategy_names),
            "transfer_named_idea": sum("transfer" in str(t[0]).lower() for t in IDEAS),
        },
        "implemented_transfer": {
            "path": "data/eval/transfer.json",
            "exists": bool(transfer_json),
            "pairs": transfer_json.get("pairs", []),
            "n_pairs": transfer_json.get("n_pairs"),
            "n_beats_etas": transfer_json.get("n_beats_etas"),
            "mean_brier": transfer_json.get("mean_brier"),
            "mean_etas_brier": transfer_json.get("mean_etas_brier"),
            "train_end": transfer_json.get("train_end"),
            "holdout_start": transfer_json.get("holdout_start"),
            "script_pairs": pairs_text.replace("\n", " ").strip(),
            "script_has_hikurangi_pair": bool(has_hikurangi_pair),
            "script_uses_window_hits": "_window_hits" in transfer_py,
            "script_horizon": transfer_horizon,
            "script_magnitude": 6.0,
            "script_note": "Japan<->Chile only; 30-day; M6.0; raw window hits (no v2 decluster); residual-over-ETAS tree on unconventional drivers",
        },
        "m5_7d_precedent": {
            "path": "data/eval/widenet.json",
            "exists": bool(widenet_json),
            "horizon_days": widenet_json.get("horizon_days"),
            "magnitude_min": widenet_json.get("magnitude_min"),
            "boxes": widenet_json.get("boxes"),
            "holdout_hit_rate": widenet_json.get("hit_rate"),
            "information_gain": widenet_json.get("information_gain"),
            "time_in_alarm": widenet_json.get("time_in_alarm"),
            "note": "Japan+Chile union, prior-window persistence foil; not a transfer model",
        },
        "feature_precedent": {
            "name": "transfer_japan_chile_m5",
            "present_in_mainshock": "transfer_japan_chile_m5" in mainshock_py,
            "what": "prior 7-day Japan/Chile M5+ union used as a feature; no cross-region model",
        },
        "docs": {
            "roadmap_13_present": "13. **Transfer test**" in roadmap,
            "roadmap_13_text": "Train on Japan / Chile, issue on NZ (or the reverse).",
            "research_transfer_lines": research_transfer_lines,
            "lab_transfer_is_different": "lab-to-field acoustic transfer" in research.lower(),
        },
        "coverage_verdict": {
            "covered": [
                "Japan<->Chile 30-day M6 raw-window transfer (data/eval/transfer.json)",
                "Japan+Chile M5+ 7-day union persistence foil (data/eval/widenet.json)",
                "prior-window Japan/Chile M5+ as a feature in fresh-shock scoring",
            ],
            "not_covered": [
                "Japan/Chile -> Hikurangi (or Hikurangi -> Japan/Chile) transfer",
                "M5+ / 7-day / v2 first-mainshock transfer",
                "shallow-megathrust (depth + mechanism) definition across regions",
                "leave-one-region-out across three regions",
                "matched-area segment boxes rather than country-sized boxes",
            ],
            "verdict": "partially covered; the Hikurangi leg and the M5+/7d/first-mainshock/shallow-megathrust design are genuinely untested",
        },
    }


# ---------------------------------------------------------------- comparability
def comparability_audit(comcat: pd.DataFrame, gcmt: pd.DataFrame, frontier: pd.Timestamp) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rid in ("hikurangi", "japan", "chile"):
        region = REGIONS[rid]
        box_all = comcat.loc[in_bbox(comcat, region)].copy()
        box_all = box_all.loc[pd.to_numeric(box_all["magnitude"], errors="coerce") >= 4.5]
        m5 = box_all.loc[pd.to_numeric(box_all["magnitude"], errors="coerce") >= 5.0]
        m5_90 = m5.loc[parse_utc(m5["observed_at"]) >= pd.Timestamp(COMPARABLE_FROM, tz="UTC")]
        area = spherical_rect_area_km2(region)
        year_counts = m5_90["observed_at"].dt.year.value_counts().sort_index()
        years_ge10 = int((year_counts >= 10).sum())
        median_m5_year = float(year_counts.median()) if len(year_counts) else None
        types = m5.loc[parse_utc(m5["observed_at"]) >= pd.Timestamp("2020-01-01", tz="UTC"), "magnitude_type"]
        moment_share = float(types.map(is_moment_type).mean()) if len(types) else None
        frames = region_class_frames(comcat, gcmt, rid, 5.0)
        mains = frames["mains_all"]
        mains90 = mains.loc[parse_utc(mains["observed_at"]) >= pd.Timestamp(COMPARABLE_FROM, tz="UTC")]
        stats = weekly_stats(mains90, frontier)
        shallow = frames["shallow"]
        deep_share = float((pd.to_numeric(m5_90["depth_km"], errors="coerce") > DEPTH_CAP_KM).mean()) if len(m5_90) else None
        out[rid] = {
            "area_km2": round(area, 1),
            "area_ratio_vs_hikurangi": None,
            "m45_all": int(len(box_all)),
            "m5_all": int(len(m5)),
            "m5_1990plus": int(len(m5_90)),
            "m5_per_mkm2_1990plus": float(len(m5_90) / (area / 1e6)),
            "years_1990plus": int(len(year_counts)),
            "years_1990plus_ge10_m5": years_ge10,
            "median_m5_per_year_1990plus": median_m5_year,
            "first_year_ge10_m5": first_usable_year(comcat, region),
            "deep_gt70_share_m5_1990plus": deep_share,
            "moment_share_2020plus": moment_share,
            "weekly_c1_windows": stats["windows"],
            "weekly_c1_positives": stats["positives"],
            "weekly_c1_rate": stats["rate"],
            "weekly_c1_episodes": stats["episodes"],
            "shallow_m5": int(len(shallow)),
        }
    hk_area = out["hikurangi"]["area_km2"]
    for rid in out:
        out[rid]["area_ratio_vs_hikurangi"] = round(out[rid]["area_km2"] / hk_area, 2)
    hk = out["hikurangi"]
    out["matched_area_note"] = {
        "hikurangi_area_km2": hk_area,
        "equivalent_hikurangi_area_boxes": {
            rid: round(out[rid]["area_km2"] / hk_area, 2) for rid in ("japan", "chile")
        },
        "expected_m5_1990plus_in_one_matched_box": {
            rid: round(out[rid]["m5_per_mkm2_1990plus"] * (hk_area / 1e6), 1)
            for rid in ("hikurangi", "japan", "chile")
        },
        "note": "country boxes are ~10x Hikurangi area; matched-area segments would equalise label prevalence, but there is only one Hikurangi segment and the defined target/box changes",
    }
    return out


# ---------------------------------------------------------------------- report
def build_protocol() -> dict[str, Any]:
    return {
        "id": VERSION,
        "declared_at": utc_now(),
        "status": "pre-registered feasibility audit; no model fit and no outcome score",
        "target": TARGET,
        "eras": [f"{a}-{b}" for a, b in ERAS],
        "comparable_from": COMPARABLE_FROM,
        "classes": {
            "C1_box_all": "M5.0+, all depths, v2 causal first/mainshock (the fixed target)",
            "C2_shallow70": "M5.0+, depth <= 70 km, v2 first/mainshock",
            "C3_shallow_thrust": "C2 with GCMT rake 45-135 (nearest within 150 km / 180 s)",
            "C4_gcmt_mw": "GCMT Mw floor, depth <= 70 km, rake 45-135, v2 first/mainshock",
        },
        "decision_gate": DECISION_GATE,
        "inputs": [
            "data/raw/usgs.comcat/<latest>.parquet",
            "data/raw/usgs.comcat.versions/<latest>.parquet",
            "data/raw/gcmt.cmt/<latest>.parquet",
            "data/raw/geonet.fdsn/<latest>.parquet",
            "data/raw/fdsn.japan/<latest>.parquet",
            "data/raw/fdsn.chile/<latest>.parquet",
            "data/features/global_daily.parquet",
            "data/eval/transfer.json",
            "data/eval/widenet.json",
            "src/eqpred/eval/strategy_rank.json",
            "src/eqpred/eval/idea_bench.py",
        ],
        "constraints": {
            "network": False,
            "downloads": "none",
            "model_fit": False,
            "forecast_score": False,
            "frozen_artifacts_touched": False,
            "branch_or_schedule_changes": False,
        },
    }


def write_protocol(out_dir: Path, protocol: dict[str, Any]) -> str:
    path = out_dir / "protocol.json"
    text = json.dumps(protocol, indent=2, sort_keys=True)
    digest = sha256_text(text)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_digest = sha256_text(json.dumps(existing, indent=2, sort_keys=True))
        if existing_digest != digest:
            raise SystemExit("refusing to overwrite a different protocol at " + str(path))
        return existing_digest
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return digest


def run(out_dir: Path, protocol_digest: str) -> dict[str, Any]:
    started = utc_now()
    data = load_local(ROOT)
    comcat = data["comcat"]
    gcmt = data["gcmt"]
    frontier = parse_utc(pd.Series([comcat["observed_at"].max()])).iloc[0]

    inventory = [
        _frame_provenance("usgs.comcat", data["comcat_path"], data["comcat_raw"], "observed_at"),
        _frame_provenance("usgs.comcat.versions", latest_raw_path("usgs.comcat.versions", ROOT), data["versions"], "version_at"),
        _frame_provenance("gcmt.cmt", data["gcmt_path"], gcmt, "observed_at"),
        _frame_provenance("geonet.fdsn", data["geonet_path"], data["geonet"], "observed_at"),
        _frame_provenance("geonet.cmt", data["geonet_cmt_path"], data["geonet_cmt"], "observed_at"),
        _frame_provenance("fdsn.japan", data["japan_path"], data["japan"], "observed_at"),
        _frame_provenance("fdsn.chile", data["chile_path"], data["chile"], "observed_at"),
    ]

    # fdsn slices vs global ComCat: independent or a subset?
    overlap: dict[str, Any] = {}
    for src, rid, frame in (
        ("fdsn.japan", "japan", data["japan"]),
        ("fdsn.chile", "chile", data["chile"]),
    ):
        sub = comcat.loc[in_bbox(comcat, REGIONS[rid])]
        sub = sub.loc[
            (parse_utc(sub["observed_at"]) >= parse_utc(frame["observed_at"]).min())
            & (parse_utc(sub["observed_at"]) <= parse_utc(frame["observed_at"]).max())
        ]
        ids_f = set(frame["event_id"].astype(str))
        ids_c = set(sub["event_id"].astype(str))
        overlap[src] = {
            "rows": int(len(frame)),
            "comcat_same_window_rows": int(len(sub)),
            "shared_ids": int(len(ids_f & ids_c)),
            "fdsn_only": int(len(ids_f - ids_c)),
            "comcat_only": int(len(ids_c - ids_f)),
            "is_subset_of_comcat": len(ids_f - ids_c) == 0,
        }

    region_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for rid in ("hikurangi", "japan", "chile"):
        region_rows.extend(region_era_rows(comcat, gcmt, rid))
        summaries[rid] = region_summary(comcat, gcmt, rid, frontier)

    g_rows: list[dict[str, Any]] = []
    for rid in ("hikurangi", "japan", "chile"):
        g_rows.extend(gcmt_rows(gcmt, rid, frontier))

    availability = availability_audit(data)
    novelty = novelty_audit(ROOT)
    comparability = comparability_audit(comcat, gcmt, frontier)
    geonet_cmt = geonet_cmt_audit(data["geonet_cmt"], data["geonet"], frontier)

    # Fixed-target verification against phase-0 published numbers.
    hk_frames = region_class_frames(comcat, gcmt, "hikurangi", 5.0)
    hk_mains90 = hk_frames["mains_all"].loc[
        parse_utc(hk_frames["mains_all"]["observed_at"]) >= pd.Timestamp(COMPARABLE_FROM, tz="UTC")
    ]
    hk_stats = weekly_stats(hk_mains90, frontier)
    phase0_check = {
        "windows": hk_stats["windows"],
        "positives": hk_stats["positives"],
        "episodes": hk_stats["episodes"],
        "mainshocks": int(len(hk_mains90)),
        "matches_phase0": (
            hk_stats["windows"] == PHASE0["windows"]
            and hk_stats["positives"] == PHASE0["positives"]
            and hk_stats["episodes"] == PHASE0["episodes"]
            and len(hk_mains90) == PHASE0["mainshocks"]
        ),
        "phase0": PHASE0,
    }

    # Gate evaluation.
    hk_sum = summaries["hikurangi"]
    c3_hk_1990plus = hk_sum["c3_shallow_thrust"]["positives"]
    c1_hk_1990plus = hk_sum["c1_box_all"]["positives"]
    c3_share = (c3_hk_1990plus / c1_hk_1990plus) if c1_hk_1990plus else None
    gate = {
        "power": {
            "pass": False,
            "observed": f"phase-0: {PHASE0['positives']}/{PHASE0['windows']} positives, MDE RR {PHASE0['mde_rr_q10']} at q=0.10, power {PHASE0['power_rr2_q10']} at RR=2.0",
            "reason": "a Hikurangi-scored transfer test has the same score region and the same 135 positives; Japan/Chile training adds no Hikurangi positives",
        },
        "class_size": {
            "pass": bool(c3_hk_1990plus >= 100),
            "observed": f"C3 shallow-thrust 1990+ positives={c3_hk_1990plus}, C1 fixed-target positives={c1_hk_1990plus}, share={c3_share:.3f}" if c3_share is not None else "n/a",
            "reason": "a class with a small fraction of the fixed target's positives cannot be better powered than the fixed target",
        },
        "common_era": {
            "pass": True,
            "observed": f"1990-2026 = 37 years; Hikurangi has {comparability['hikurangi']['years_1990plus_ge10_m5']}/37 years with >=10 M5+ and a median {comparability['hikurangi']['median_m5_per_year_1990plus']:.1f} M5+/year",
        },
        "availability": {
            "pass": True,
            "status": "conditional",
            "observed": "M5+ first-report times are modelled, not archival (ComCat raw 48 h; load_comcat 24 h; version share 6-19%); the phase-0 end+24 h closure rule is the declared workaround and applies equally to all three regions",
            "caveat": "no M5 revision archive, so a live card cannot certify that it knew a late M5 at issue time",
        },
        "novelty": {
            "pass": True,
            "observed": "Japan<->Chile 30d/M6 raw-window transfer exists; the Hikurangi leg and M5+/7d/v2/shallow-thrust design are untested",
        },
    }
    go = all(v.get("pass") for v in gate.values())

    result = {
        "id": VERSION,
        "run_started": started,
        "run_finished": utc_now(),
        "protocol_sha256": protocol_digest,
        "git_head": _git_head(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "frontier": frontier.isoformat(),
        "inventory": inventory,
        "fdsn_overlap": overlap,
        "region_era_counts": region_rows,
        "region_summaries": summaries,
        "gcmt_counts": g_rows,
        "geonet_cmt": geonet_cmt,
        "availability": availability,
        "comparability": comparability,
        "novelty": novelty,
        "phase0_check": phase0_check,
        "gate": gate,
        "verdict": {
            "go": bool(go),
            "label": "GO" if go else "NO-GO",
            "blockers": [k for k, v in gate.items() if not v.get("pass")],
            "headline": (
                "NO-GO for a powered Japan/Chile/NZ transfer study of the fixed "
                "Hikurangi M5+/7d first-mainshock target. Feasible only as a narrow "
                "Japan<->Chile mechanism-transfer diagnostic at M6+/long horizon, or "
                "after changing the target to a matched-area/Mw/megathrust class."
            ),
        },
    }

    run_dir = out_dir / "runs" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{_git_short()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    _write_csv(run_dir / "region_era_counts.csv", region_rows)
    _write_csv(run_dir / "gcmt_counts.csv", g_rows)
    _write_csv(run_dir / "inventory.csv", inventory)

    (run_dir / "execution.log").write_text(
        "\n".join(
            [
                f"run_started={started}",
                f"run_finished={result['run_finished']}",
                f"protocol_sha256={protocol_digest}",
                f"frontier={result['frontier']}",
                f"phase0_match={phase0_check['matches_phase0']}",
                f"verdict={result['verdict']['label']}",
                "no model fit; no forecast score; no network",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    checksums = {}
    for path in sorted(run_dir.glob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    (run_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    index = out_dir / "index.jsonl"
    with index.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run": str(run_dir.relative_to(ROOT)).replace("\\", "/"), "verdict": result["verdict"]["label"], "at": result["run_finished"]}) + "\n")
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _git_head() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _git_short() -> str:
    head = _git_head()
    return head[:8] if head != "unknown" else "nogit"


def verify_run(out_dir: Path) -> int:
    runs = sorted((out_dir / "runs").glob("*/results.json"))
    if not runs:
        print("no run to verify")
        return 1
    run_path = runs[-1]
    result = json.loads(run_path.read_text(encoding="utf-8"))
    hk = result["region_summaries"]["hikurangi"]
    jp = result["region_summaries"]["japan"]
    cl = result["region_summaries"]["chile"]
    g = result["gcmt_counts"]
    def gcmt(region: str, floor: float) -> int:
        row = next(
            r for r in g
            if r["region"] == region and r["mw_floor"] == floor and r["era"] == "1990-2026"
        )
        return int(row["shallow_thrust_mains"])
    checks = [
        ("phase0 reproduction", bool(result["phase0_check"]["matches_phase0"]), result["phase0_check"]["positives"]),
        ("Hikurangi C1 positives", hk["c1_box_all"]["positives"] == 135, hk["c1_box_all"]["positives"]),
        ("Hikurangi C2 positives", hk["c2_shallow70"]["positives"] == 84, hk["c2_shallow70"]["positives"]),
        ("Hikurangi C3 positives", hk["c3_shallow_thrust"]["positives"] == 14, hk["c3_shallow_thrust"]["positives"]),
        ("Hikurangi C3 M6 positives", hk["c3_shallow_thrust_m6"]["positives"] == 0, hk["c3_shallow_thrust_m6"]["positives"]),
        ("Japan C1 positives", jp["c1_box_all"]["positives"] == 808, jp["c1_box_all"]["positives"]),
        ("Chile C1 positives", cl["c1_box_all"]["positives"] == 940, cl["c1_box_all"]["positives"]),
        ("GCMT Hikurangi Mw5 mains", gcmt("hikurangi", 5.0) == 12, gcmt("hikurangi", 5.0)),
        ("GCMT Hikurangi Mw6 mains", gcmt("hikurangi", 6.0) == 0, gcmt("hikurangi", 6.0)),
        ("gate blockers", result["verdict"]["blockers"] == ["power", "class_size"], result["verdict"]["blockers"]),
        ("verdict", result["verdict"]["label"] == "NO-GO", result["verdict"]["label"]),
    ]
    lines = [f"run={run_path}", "no model fit; no forecast score"]
    ok_all = True
    for name, ok, got in checks:
        ok_all = ok_all and bool(ok)
        lines.append(f"{'PASS' if ok else 'FAIL'} {name}: {got}")
    lines.append(f"OVERALL={'PASS' if ok_all else 'FAIL'}")
    (out_dir / "verification.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok_all else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-protocol", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if not (args.emit_protocol or args.run or args.verify):
        ap.error("choose --emit-protocol, --run or --verify")
    if args.emit_protocol:
        digest = write_protocol(args.out, build_protocol())
        print("protocol_sha256=" + digest)
    if args.run:
        protocol_path = args.out / "protocol.json"
        if not protocol_path.exists():
            raise SystemExit("missing protocol; run --emit-protocol first")
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        digest = sha256_text(json.dumps(existing, indent=2, sort_keys=True))
        result = run(args.out, digest)
        print(json.dumps(result["verdict"], indent=2))
        print("run_dir=" + str((args.out / "runs").resolve()))
    if args.verify:
        raise SystemExit(verify_run(args.out))


if __name__ == "__main__":
    main()
