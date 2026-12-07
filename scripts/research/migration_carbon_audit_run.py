"""Runner for the read-only migration Carbon audit.

Stages, in order: declare protocol -> coverage audit -> trap reproduction ->
matched 3/7-day v2 replay (only if the pre-declared support gate passes).

Research only. No issued card, model, ledger or schedule is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "migration_carbon_audit_20261203"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from eqpred.catalog import load_comcat  # noqa: E402
from eqpred.eval.decluster import LABEL_V2, fresh_hits  # noqa: E402
from eqpred.eval.strategies import _window_hits  # noqa: E402
from eqpred.features.migration import (  # noqa: E402
    CLUSTER_DAYS,
    CLUSTER_KM,
    GEONET_MAG,
    LOOKBACK_DAYS,
    MAX_DEPTH_KM,
    MIN_EVENTS,
    _prepare_catalog,
    active_cluster,
    measure_cluster,
)
from eqpred.models.predict import BOX_MAG  # noqa: E402
from eqpred.regions import REGIONS, in_bbox  # noqa: E402
from eqpred.ingest.run import try_latest_raw  # noqa: E402

from migration_carbon_audit import (  # noqa: E402
    PROTOCOL_VERSION,
    _haversine_km,
    asof_events,
    block_bootstrap_ci,
    brier,
    connected_components,
    logloss,
    score_rows,
    selector_clusters,
    sha256_file,
)

VERSION = PROTOCOL_VERSION
OUT.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "protocol": VERSION,
    "source": "geonet.fdsn",
    "primary_boxes": ["hikurangi", "alpine"],
    "secondary_box": "kermadec",
    "lookback_days": int(LOOKBACK_DAYS),
    "cluster_km": float(CLUSTER_KM),
    "cluster_days": float(CLUSTER_DAYS),
    "min_events": int(MIN_EVENTS),
    "max_depth_km": float(MAX_DEPTH_KM),
    "geonet_mag_floor": float(GEONET_MAG),
    "label": "v2 first/mainshock (causal Uhrhammer cross-box decluster)",
    "label_source": "usgs.comcat final bulletin",
    "label_version": int(LABEL_V2),
    "grid_start": "2016-01-01",
    "grid_end": "2026-11-15",
    "train_end": "2018-12-31",
    "eval_start": "2019-01-01",
    "horizons_days": [3, 7],
    "features": ["active", "log1p_n", "along_clip", "box_alpine"],
    "along_scale_km": 50.0,
    "along_clip": 3.0,
    "logistic_C": 0.1,
    "logistic_max_iter": 1000,
    "prob_clip": [1e-4, 0.5],
    "baseline": "per-box train-era v2 base rate on identical issue rows",
    "availability": "events with available_at <= issue; GeoNet available_at = origin + magnitude reporting delay (no GeoNet revision feed)",
    "no_fallback": "GeoNet-only box catalogs; never substitute ComCat when a GeoNet window is empty",
    "nonoverlap": "issue stride equals horizon, so [T,T+H) windows do not overlap",
    "chronology": "walk-forward; refit at each Jan 1 on issues whose label window closed before Jan 1",
    "bootstrap": {"reps": 2000, "seed": 20260812, "block_issues": {"3": 30, "7": 13}},
    "support_gate": {"min_eval_hits": 25, "min_eval_rows": 300},
    "primary_era": {"start": "2016-01-01", "end": "2026-11-15"},
    "informational_era": {
        "start": "1964-01-01",
        "end": "2015-12-31",
        "reason": "GeoNet rows for these years first appear in a snapshot fetched 2026-10-19; "
                  "no preserved snapshot proves point-in-time presence before that fetch",
    },
}


def config_hash() -> str:
    payload = json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------
def declare_protocol() -> dict:
    stamp = datetime.now(timezone.utc).isoformat()
    payload = {
        "protocol": VERSION,
        "declared_utc": stamp,
        "config": CONFIG,
        "config_sha256": config_hash(),
        "score_run": False,
        "rule": "No result file is written by --score unless this protocol exists with a matching config hash.",
    }
    (OUT / "protocol.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        f"# Migration Carbon audit protocol ({VERSION})",
        "",
        f"Declared: {stamp}",
        f"Config SHA-256: `{payload['config_sha256']}`",
        "",
        "## Questions",
        "1. Which GeoNet FDSN bytes were actually available to the historical NZ sequence results,",
        "   and which eras can the preserved snapshots prove?",
        "2. Does the latest-event cluster seed (`active_cluster`) suppress real sequences,",
        "   and does a fixed outcome-blind selector change the 3/7-day v2 score?",
        "",
        "## Fixed decisions (declared before any score)",
        f"- Boxes: {', '.join(CONFIG['primary_boxes'])} (GeoNet only; no ComCat fallback).",
        f"- Grid: {CONFIG['grid_start']} to {CONFIG['grid_end']}, stride = horizon "
        f"({', '.join(str(h) for h in CONFIG['horizons_days'])} days), so label windows do not overlap.",
        f"- Labels: {CONFIG['label']} from the {CONFIG['label_source']}; magnitude floors "
        f"{ {b: BOX_MAG[b] for b in CONFIG['primary_boxes']} }.",
        "- Availability: only events with `available_at <= issue`. GeoNet availability is the app's",
        "  locked origin + magnitude reporting delay; GeoNet has no revision feed, so this is an",
        "  assumption, not a verified first-report time.",
        f"- Train: issues on or before {CONFIG['train_end']} with closed labels. "
        f"Walk-forward eval from {CONFIG['eval_start']}, refit each Jan 1 on earlier closed issues only.",
        "- Arms: old selector (component containing the newest row) vs fixed selector",
        "  (newest single-linkage component with at least 4 events). Both are outcome-blind.",
        "- Features per arm: active, log1p(n), clip(along_km_d/50, -3, 3), box indicator.",
        "- Model: L2 logistic (C=0.1) with identical fit procedure for both arms; probabilities",
        "  clipped to [1e-4, 0.5]. If train has one class, that arm falls back to the train base rate.",
        f"- Baseline: {CONFIG['baseline']}.",
        "- Scores: Brier and log loss, paired deltas, 95% block-bootstrap intervals "
        f"({CONFIG['bootstrap']['reps']} reps, seed {CONFIG['bootstrap']['seed']}, "
        "13 weekly / 30 three-daily issue blocks).",
        f"- Support gate: at least {CONFIG['support_gate']['min_eval_hits']} v2 hits and "
        f"{CONFIG['support_gate']['min_eval_rows']} eval rows pooled. If it fails, write a blocker,",
        "  not a skill score.",
        "- Early era (1964-2015) is coverage-informational only: it cannot enter the primary score",
        "  because no preserved snapshot proves those rows existed before the 2026 fetch.",
        "",
        "## Known limits",
        "- GeoNet history is a final catalog without revision timestamps; availability is reconstructed.",
        "- ComCat supplies the labels, so a GeoNet event absent from ComCat cannot be a hit.",
        "- Positive counts are small; the replay is descriptive, not a calibrated warning.",
    ]
    (OUT / "PROTOCOL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def require_protocol() -> dict:
    path = OUT / "protocol.json"
    if not path.exists():
        raise SystemExit("refusing to score: protocol.json is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("config_sha256") != config_hash():
        raise SystemExit("refusing to score: protocol config hash does not match the current CONFIG")
    return payload


# ---------------------------------------------------------------------------
# Coverage audit
# ---------------------------------------------------------------------------
def _snapshot_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(
        path,
        columns=["observed_at", "available_at", "ingest_run_id", "event_id", "magnitude", "depth_km", "lon", "lat"],
    )


def _file_stamp(path: Path) -> datetime:
    return datetime.strptime(path.name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def snapshot_lineage() -> pd.DataFrame:
    rows = []
    for path in sorted((ROOT / "data" / "raw" / "geonet.fdsn").glob("*.parquet")):
        df = _snapshot_frame(path)
        obs = pd.to_datetime(df["observed_at"], utc=True, errors="coerce")
        av = pd.to_datetime(df["available_at"], utc=True, errors="coerce")
        rows.append({
            "file": path.name,
            "file_stamp_utc": _file_stamp(path).isoformat(),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "rows": int(len(df)),
            "ingest_runs": int(df["ingest_run_id"].nunique()),
            "min_observed": obs.min().isoformat() if obs.notna().any() else None,
            "max_observed": obs.max().isoformat() if obs.notna().any() else None,
            "min_available": av.min().isoformat() if av.notna().any() else None,
            "max_available": av.max().isoformat() if av.notna().any() else None,
            "n_1964_2015": int((obs < pd.Timestamp("2016-01-01", tz="UTC")).sum()),
            "n_2016_2025": int(((obs >= pd.Timestamp("2016-01-01", tz="UTC")) & (obs < pd.Timestamp("2026-01-01", tz="UTC"))).sum()),
            "n_2026": int((obs >= pd.Timestamp("2026-01-01", tz="UTC")).sum()),
        })
    return pd.DataFrame(rows)


def _era(ts: pd.Series) -> pd.Series:
    return pd.cut(ts.dt.year, bins=[1963, 1989, 2015, 2026], labels=["1964-1989", "1990-2015", "2016-2026"])


def _box_counts(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["observed_at"] = pd.to_datetime(work["observed_at"], utc=True, errors="coerce")
    work["magnitude"] = pd.to_numeric(work["magnitude"], errors="coerce")
    work["era"] = _era(work["observed_at"])
    out = []
    for rid in CONFIG["primary_boxes"]:
        local = work.loc[in_bbox(work, REGIONS[rid])]
        for era in ("1964-1989", "1990-2015", "2016-2026"):
            part = local.loc[local["era"] == era]
            if part.empty:
                out.append({"box": rid, "era": era, "n": 0, "n_m35": 0, "n_m45": 0,
                            "n_shallow_m35": 0, "median_mag": None, "max_mag": None,
                            "first": None, "last": None})
                continue
            out.append({
                "box": rid, "era": era, "n": int(len(part)),
                "n_m35": int((part["magnitude"] >= 3.5).sum()),
                "n_m45": int((part["magnitude"] >= 4.5).sum()),
                "n_shallow_m35": int(((part["magnitude"] >= 3.5) &
                                      (pd.to_numeric(part["depth_km"], errors="coerce") <= CONFIG["max_depth_km"])).sum()),
                "median_mag": float(part["magnitude"].median()),
                "max_mag": float(part["magnitude"].max()),
                "first": part["observed_at"].min().isoformat(),
                "last": part["observed_at"].max().isoformat(),
            })
    return pd.DataFrame(out)


def _match_rate(geo: pd.DataFrame, com: pd.DataFrame, window_seconds: int = 120, km: float = 100.0) -> dict:
    g = geo.loc[np.isfinite(geo["magnitude"]) & (geo["magnitude"] >= 4.5)].copy()
    c = com.loc[np.isfinite(com["magnitude"]) & (com["magnitude"] >= 4.5)].copy()
    if g.empty or c.empty:
        return {"geonet_events": int(len(g)), "comcat_events": int(len(c)), "matched_geonet": 0,
                "matched_comcat": 0, "geonet_match_fraction": None, "comcat_match_fraction": None}
    gt = pd.to_datetime(g["observed_at"], utc=True).to_numpy(dtype="datetime64[ns]")
    ct = pd.to_datetime(c["observed_at"], utc=True).to_numpy(dtype="datetime64[ns]")
    order = np.argsort(ct)
    ct_sorted = ct[order]
    clon = pd.to_numeric(c["lon"], errors="coerce").to_numpy(dtype=float)[order]
    clat = pd.to_numeric(c["lat"], errors="coerce").to_numpy(dtype=float)[order]
    glon = pd.to_numeric(g["lon"], errors="coerce").to_numpy(dtype=float)
    glat = pd.to_numeric(g["lat"], errors="coerce").to_numpy(dtype=float)
    win = np.timedelta64(int(window_seconds), "s")
    geo_hit = np.zeros(len(g), dtype=bool)
    com_hit = np.zeros(len(c), dtype=bool)
    for i in range(len(g)):
        lo = int(np.searchsorted(ct_sorted, gt[i] - win, side="left"))
        hi = int(np.searchsorted(ct_sorted, gt[i] + win, side="right"))
        if hi <= lo:
            continue
        dist = _haversine_km(glon[i], glat[i], clon[lo:hi], clat[lo:hi])
        if np.any(dist <= km):
            geo_hit[i] = True
            j = lo + int(np.argmin(np.where(dist <= km, dist, np.inf)))
            com_hit[order[j]] = True
    return {
        "geonet_events": int(len(g)), "comcat_events": int(len(c)),
        "matched_geonet": int(geo_hit.sum()), "matched_comcat": int(com_hit.sum()),
        "geonet_match_fraction": float(geo_hit.mean()) if len(g) else None,
        "comcat_match_fraction": float(com_hit.mean()) if len(c) else None,
    }


def _cache_lineage() -> dict:
    cache_path = ROOT / "data" / "eval" / "sequence_hunt_frame.parquet"
    out: dict = {"cache": "data/eval/sequence_hunt_frame.parquet", "exists": cache_path.exists()}
    if not cache_path.exists():
        return out
    cache = pd.read_parquet(cache_path)
    issue = pd.to_datetime(cache["issue_time"], utc=True)
    pre = issue < pd.Timestamp("2016-01-01", tz="UTC")
    out["cache_mtime_utc"] = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc).isoformat()
    out["cache_rows"] = int(len(cache))
    out["cache_first_issue"] = issue.min().isoformat()
    out["cache_last_issue"] = issue.max().isoformat()
    for box in CONFIG["primary_boxes"]:
        col = f"seq_n_{box}"
        if col in cache:
            values = pd.to_numeric(cache[col], errors="coerce").fillna(0)
            out[f"{col}_pre2016_nonzero_rows"] = int(((values > 0) & pre).sum())
            out[f"{col}_2016plus_nonzero_rows"] = int(((values > 0) & ~pre).sum())
    if "n_geonet_m3_7d" in cache:
        values = pd.to_numeric(cache["n_geonet_m3_7d"], errors="coerce").fillna(0)
        out["n_geonet_m3_7d_pre2016_nonzero_rows"] = int(((values > 0) & pre).sum())
        out["n_geonet_m3_7d_2016plus_nonzero_rows"] = int(((values > 0) & ~pre).sum())
    return out


def _artifact_lineage(lineage: pd.DataFrame) -> list[dict]:
    artifacts = [
        ("data/eval/hunt_sequence.json", "scanned_at"),
        ("data/eval/foreshock.json", "scanned_at"),
        ("data/eval/sequence_hunt_frame.parquet", "mtime"),
    ]
    out = []
    stamps = pd.to_datetime(lineage["file_stamp_utc"], utc=True)
    for rel, how in artifacts:
        path = ROOT / rel
        if not path.exists():
            continue
        if how == "mtime":
            built = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        else:
            built_ts = pd.Timestamp(json.loads(path.read_text(encoding="utf-8")).get("scanned_at"))
            built = built_ts.tz_convert("UTC").to_pydatetime() if built_ts.tzinfo else built_ts.tz_localize("UTC").to_pydatetime()
        prior = lineage.loc[stamps <= pd.Timestamp(built)]
        snap = prior.iloc[-1] if len(prior) else None
        out.append({
            "artifact": rel,
            "built_utc": built.isoformat(),
            "newest_snapshot_before_build": None if snap is None else snap["file"],
            "snapshot_min_observed": None if snap is None else snap["min_observed"],
            "snapshot_n_1964_2015": None if snap is None else int(snap["n_1964_2015"]),
            "snapshot_n_2016_2025": None if snap is None else int(snap["n_2016_2025"]),
        })
    return out


def run_coverage() -> dict:
    lineage = snapshot_lineage()
    lineage.to_csv(OUT / "snapshot_lineage.csv", index=False)
    latest = _snapshot_frame(ROOT / "data" / "raw" / "geonet.fdsn" / str(lineage.iloc[-1]["file"]))
    latest["observed_at"] = pd.to_datetime(latest["observed_at"], utc=True)
    latest["magnitude"] = pd.to_numeric(latest["magnitude"], errors="coerce")
    by_era = _box_counts(latest)
    by_era.to_csv(OUT / "coverage_by_era.csv", index=False)

    yearly_rows = []
    latest["year"] = latest["observed_at"].dt.year
    for rid in CONFIG["primary_boxes"]:
        local = latest.loc[in_bbox(latest, REGIONS[rid])]
        for year, part in local.groupby("year"):
            yearly_rows.append({"box": rid, "year": int(year),
                                "n_m35": int((part["magnitude"] >= 3.5).sum()),
                                "n_m45": int((part["magnitude"] >= 4.5).sum()),
                                "n_shallow_m35": int(((part["magnitude"] >= 3.5) &
                                                      (pd.to_numeric(part["depth_km"], errors="coerce") <= CONFIG["max_depth_km"])).sum()),
                                "max_mag": float(part["magnitude"].max()) if part["magnitude"].notna().any() else None})
    pd.DataFrame(yearly_rows).to_csv(OUT / "coverage_by_year.csv", index=False)

    comcat = load_comcat(ROOT)
    comcat["observed_at"] = pd.to_datetime(comcat["observed_at"], utc=True)
    matches = {}
    for rid in CONFIG["primary_boxes"]:
        geo = latest.loc[in_bbox(latest, REGIONS[rid])]
        com = comcat.loc[in_bbox(comcat, REGIONS[rid])]
        for era in ("1964-1989", "1990-2015", "2016-2026"):
            g = geo.loc[_era(geo["observed_at"]) == era]
            c = com.loc[_era(com["observed_at"]) == era]
            matches[f"{rid}|{era}"] = _match_rate(g, c)

    artifacts = _artifact_lineage(lineage)
    cache = _cache_lineage()
    full_mask = pd.to_datetime(lineage["min_observed"], utc=True).dt.year < 2000
    first_full = lineage.loc[full_mask].iloc[0]

    first = _snapshot_frame(ROOT / "data" / "raw" / "geonet.fdsn" / str(lineage.iloc[0]["file"]))
    first["observed_at"] = pd.to_datetime(first["observed_at"], utc=True)
    lo2016 = pd.Timestamp("2016-01-01", tz="UTC")
    hi2026 = pd.Timestamp("2026-01-01", tz="UTC")
    latest_2016 = latest.loc[(latest["observed_at"] >= lo2016) & (latest["observed_at"] < hi2026)]
    first_2016 = first.loc[(first["observed_at"] >= lo2016) & (first["observed_at"] < hi2026)]
    merged = first_2016[["event_id", "magnitude"]].merge(
        latest_2016[["event_id", "magnitude"]], on="event_id", how="outer",
        suffixes=("_first", "_latest"), indicator=True)
    common = merged.loc[merged["_merge"] == "both"]
    mag_delta = (pd.to_numeric(common["magnitude_latest"], errors="coerce")
                 - pd.to_numeric(common["magnitude_first"], errors="coerce"))
    stability = {
        "first_snapshot": str(lineage.iloc[0]["file"]),
        "latest_snapshot": str(lineage.iloc[-1]["file"]),
        "first_2016_2025_rows": int(len(first_2016)),
        "latest_2016_2025_rows": int(len(latest_2016)),
        "common_event_ids": int(len(common)),
        "only_in_first": int((merged["_merge"] == "left_only").sum()),
        "only_in_latest": int((merged["_merge"] == "right_only").sum()),
        "magnitude_changed_rows": int((mag_delta.abs() > 1e-9).sum()),
        "max_abs_magnitude_change": float(mag_delta.abs().max()) if mag_delta.notna().any() else None,
    }

    payload = {
        "protocol": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_count": int(len(lineage)),
        "snapshot_first": lineage.iloc[0].to_dict(),
        "snapshot_latest": lineage.iloc[-1].to_dict(),
        "snapshots_with_1964_rows": int((lineage["n_1964_2015"] > 0).sum()),
        "snapshots_2016_only": int((lineage["n_1964_2015"] == 0).sum()),
        "first_full_history_snapshot": first_full.to_dict(),
        "coverage_by_era": by_era.to_dict(orient="records"),
        "geonet_comcat_match": matches,
        "snapshot_stability": stability,
        "artifact_lineage": artifacts,
        "sequence_cache_lineage": cache,
        "findings": [
            "The first five preserved GeoNet snapshots (2026-09-05..2026-09-21) contain only 2016+ origins.",
            "Full 1964+ GeoNet rows first appear in the 2026-10-19 snapshot; %d of %d snapshots carry them."
            % (int((lineage["n_1964_2015"] > 0).sum()), len(lineage)),
            "hunt_sequence.json (2026-09-17) and foreshock.json (2026-09-21) predate any preserved pre-2016 GeoNet rows.",
            "Present-day parquet files prove current GeoNet content, not inputs available to the September runs.",
        ],
    }
    (OUT / "coverage_audit.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Catalogs and rows
# ---------------------------------------------------------------------------
def geonet_catalogs() -> dict[str, pd.DataFrame]:
    raw = try_latest_raw("geonet.fdsn", ROOT)
    prepared = _prepare_catalog(raw, CONFIG["geonet_mag_floor"])
    out = {}
    for rid in CONFIG["primary_boxes"]:
        out[rid] = prepared.loc[in_bbox(prepared, REGIONS[rid])].copy() if len(prepared) else pd.DataFrame()
    return out


def build_rows(horizon: int, catalogs: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per (issue, box) with both selectors' features and the v2 label."""
    cats = catalogs if catalogs is not None else geonet_catalogs()
    comcat = load_comcat(ROOT)
    comcat["observed_at"] = pd.to_datetime(comcat["observed_at"], utc=True)
    days = pd.date_range(CONFIG["grid_start"], CONFIG["grid_end"], freq=f"{int(horizon)}D", tz="UTC")
    rows = []
    for rid in CONFIG["primary_boxes"]:
        catalog = cats.get(rid, pd.DataFrame())
        y = fresh_hits(comcat, REGIONS[rid], BOX_MAG[rid], days, int(horizon), label_version=LABEL_V2)
        raw = _window_hits(comcat, REGIONS[rid], BOX_MAG[rid], days, int(horizon))
        for day, hit, raw_hit in zip(days, y, raw):
            window = asof_events(catalog, day)
            parts = connected_components(window)
            old_cluster, fixed_cluster = selector_clusters(parts, len(window))
            o = _features(old_cluster, rid)
            f = _features(fixed_cluster, rid)
            rows.append({
                "issue": day,
                "box": rid,
                "horizon": int(horizon),
                "y": int(bool(hit)),
                "raw_hit": int(bool(raw_hit)),
                "window_n": int(len(window)),
                "old_active": o["active"], "old_n": o["n"], "old_along": o["along"],
                "old_updip": o["updip"], "old_swarm": o["swarm"],
                "fixed_active": f["active"], "fixed_n": f["n"], "fixed_along": f["along"],
                "fixed_updip": f["updip"], "fixed_swarm": f["swarm"],
                "trap_row": int(o["active"] == 0 and f["active"] == 1),
                "largest_component": int(max((len(p) for p in parts), default=0)),
            })
    return pd.DataFrame(rows)


def _features(cluster: pd.DataFrame, rid: str) -> dict:
    if cluster is None or len(cluster) < CONFIG["min_events"]:
        return {"active": 0, "n": int(0 if cluster is None else len(cluster)), "along": 0.0, "updip": 0.0, "swarm": 0.0}
    measured = measure_cluster(cluster, rid)
    return {
        "active": 1,
        "n": int(len(cluster)),
        "along": float(measured["along_km_d"]) if np.isfinite(measured["along_km_d"]) else 0.0,
        "updip": float(measured["updip_km_d"]) if np.isfinite(measured["updip_km_d"]) else 0.0,
        "swarm": float(measured["swarm"]) if np.isfinite(measured["swarm"]) else 0.0,
    }


# ---------------------------------------------------------------------------
# Trap reproduction
# ---------------------------------------------------------------------------
def _trap_synthetic() -> list[dict]:
    def ev(day, lon, lat, mag=4.0, eid=None):
        return {"observed_at": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day),
                "available_at": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=day),
                "lon": lon, "lat": lat, "depth_km": 20.0, "magnitude": mag,
                "event_id": eid or f"e{day}"}

    swarm = [ev(0, 178.0, -39.5), ev(0.5, 178.05, -39.45), ev(1.0, 178.10, -39.40), ev(1.5, 178.15, -39.35)]
    stray = ev(2.0, 172.0, -44.0, mag=5.8, eid="stray")
    frame = pd.DataFrame(swarm + [stray])
    parts = connected_components(frame)
    old, fixed = selector_clusters(parts, len(frame))
    raw_old = active_cluster(frame)
    return [{
        "case": "isolated newest event hides a 4-event sequence",
        "window_events": int(len(frame)),
        "old_raw_n": int(len(raw_old)),
        "old_n": int(len(old)),
        "fixed_n": int(len(fixed)),
        "old_active": bool(len(old) >= CONFIG["min_events"]),
        "fixed_active": bool(len(fixed) >= CONFIG["min_events"]),
        "fixed_excludes_stray": bool("stray" not in set(fixed.get("event_id", []))),
    }]


def run_trap(rows_by_horizon: dict[int, pd.DataFrame] | None = None) -> dict:
    if rows_by_horizon is None:
        rows_by_horizon = {}
        for h in CONFIG["horizons_days"]:
            cached = OUT / f"rows_{h}d.csv"
            if cached.exists():
                frame = pd.read_csv(cached)
                frame["issue"] = pd.to_datetime(frame["issue"], utc=True)
                rows_by_horizon[h] = frame
            else:
                rows_by_horizon[h] = build_rows(h)
    real = []
    for h, rows in rows_by_horizon.items():
        for rid in CONFIG["primary_boxes"]:
            part = rows.loc[rows["box"] == rid]
            trap = part.loc[part["trap_row"] == 1]
            real.append({
                "box": rid, "horizon": int(h), "rows": int(len(part)),
                "positives": int(part["y"].sum()),
                "old_active_rows": int((part["old_active"] == 1).sum()),
                "fixed_active_rows": int((part["fixed_active"] == 1).sum()),
                "trap_rows": int(len(trap)),
                "trap_positives": int(trap["y"].sum()),
                "trap_base_rate": float(trap["y"].mean()) if len(trap) else None,
                "all_base_rate": float(part["y"].mean()) if len(part) else None,
                "rows_with_largest_component_ge100": int((part["largest_component"] >= 100).sum()),
                "largest_component_max": int(part["largest_component"].max()),
                "old_cluster_max": int(part["old_n"].max()),
                "fixed_cluster_max": int(part["fixed_n"].max()),
            })
    daily = pd.read_parquet(ROOT / "data" / "features" / "global_daily.parquet", columns=[
        "issue_time", "mig_along_hikurangi", "mig_updip_hikurangi", "mig_n_hikurangi",
        "mig_along_alpine", "mig_updip_alpine", "mig_n_alpine",
    ])
    pathology = {}
    for rid in CONFIG["primary_boxes"]:
        along = pd.to_numeric(daily[f"mig_along_{rid}"], errors="coerce")
        updip = pd.to_numeric(daily[f"mig_updip_{rid}"], errors="coerce")
        count = pd.to_numeric(daily[f"mig_n_{rid}"], errors="coerce")
        pathology[rid] = {
            "max_abs_along_km_d": float(along.abs().max(skipna=True)),
            "max_abs_updip_km_d": float(updip.abs().max(skipna=True)),
            "rows_abs_along_gt_100": int((along.abs() > 100).sum()),
            "max_cluster_n": int(count.max(skipna=True)),
            "source": "data/features/global_daily.parquet (current, built 2026-12-02)",
        }
    payload = {
        "protocol": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic": _trap_synthetic(),
        "real_grid": real,
        "existing_feature_pathology": pathology,
        "note": "Trap = old selector inactive while the fixed selector finds an admissible component on the same window.",
    }
    (OUT / "trap_reproduction.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    for h, rows in rows_by_horizon.items():
        rows.to_csv(OUT / f"rows_{h}d.csv", index=False)
    return payload


# ---------------------------------------------------------------------------
# Lineage divergence: intended GeoNet vs the ComCat fallback actually cached
# ---------------------------------------------------------------------------
def run_lineage_divergence() -> dict:
    """Compare the preserved sequence cache with the two possible catalog sources."""
    from scipy.stats import spearmanr

    from eqpred.eval.decluster import fresh_hits
    from eqpred.eval.honest import era_masks, week_mask
    from eqpred.features.migration import load_migration_catalogs
    from eqpred.features.sequence import catalogs_from_quakes, sequence_frame

    cache_path = ROOT / "data" / "eval" / "sequence_hunt_frame.parquet"
    cache = pd.read_parquet(cache_path)
    issue = pd.to_datetime(cache["issue_time"], utc=True)
    cat = load_comcat(ROOT)
    cat["observed_at"] = pd.to_datetime(cat["observed_at"], utc=True)
    closed = (issue + pd.Timedelta(days=int(CONFIG["horizons_days"][-1])) <= cat["observed_at"].max()).to_numpy()
    # Reconstruct the historical hunt's 30-day era masks.
    discover, confirm, _replay, cut = era_masks(pd.DatetimeIndex(issue), closed, "2018-12-31", "2019-01-01")
    discover = week_mask(discover)
    confirm = week_mask(confirm)
    mask = np.logical_or(discover, confirm)
    days = pd.DatetimeIndex(issue)[mask]

    comcat_cats = catalogs_from_quakes(cat)
    geonet_cats = load_migration_catalogs(ROOT)
    seq_comcat = sequence_frame(pd.Series(days), catalogs=comcat_cats)
    seq_geonet = sequence_frame(pd.Series(days), catalogs=geonet_cats)

    out = {
        "protocol": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "era_cut": str(cut),
        "discover_rows": int(discover.sum()),
        "confirm_rows": int(confirm.sum()),
        "compared_rows": int(mask.sum()),
        "catalog_sizes": {"comcat": {k: int(len(v)) for k, v in comcat_cats.items()},
                          "geonet": {k: int(len(v)) for k, v in geonet_cats.items()}},
        "cache_equals_comcat_exact": {},
        "by_box_era": [],
    }
    for box in CONFIG["primary_boxes"]:
        values = {}
        for name, seq in (("comcat", seq_comcat), ("geonet", seq_geonet)):
            values[name] = pd.to_numeric(seq[f"seq_n_{box}"], errors="coerce").to_numpy()
        cached = pd.to_numeric(cache.loc[mask, f"seq_n_{box}"], errors="coerce").to_numpy()
        out["cache_equals_comcat_exact"][box] = bool(np.array_equal(cached, values["comcat"]))
        for era, era_mask in (("discover", discover[mask]), ("confirm", confirm[mask])):
            y = fresh_hits(cat, REGIONS[box], BOX_MAG[box], issue, 30).astype(float)[mask][era_mask]
            cvals = cached[era_mask]
            gvals = values["geonet"][era_mask]
            ok = np.logical_and(np.isfinite(cvals), np.isfinite(gvals))
            rho_c = spearmanr(cvals[ok], y[ok]).statistic if len(np.unique(cvals[ok])) > 1 else None
            rho_g = spearmanr(gvals[ok], y[ok]).statistic if len(np.unique(gvals[ok])) > 1 else None
            out["by_box_era"].append({
                "box": box, "era": era, "rows": int(era_mask.sum()),
                "nonzero_cache_comcat": int((cvals > 0).sum()),
                "nonzero_geonet": int((gvals > 0).sum()),
                "disagree_rows": int(np.sum(np.logical_and(ok, cvals != gvals))),
                "max_abs_diff": float(np.max(np.abs(gvals - cvals))),
                "rho_cache_comcat": None if rho_c is None else float(rho_c),
                "rho_geonet": None if rho_g is None else float(rho_g),
            })

    # Sharp single-date reproduction: root=None takes the ComCat branch.
    from eqpred.eval.foreshock import catalog_foreshock_frame

    probe = pd.Series([pd.Timestamp("2003-09-03", tz="UTC")])
    try:
        with_root = catalog_foreshock_frame(cat, probe, None, ROOT)["seq_n_alpine"].iloc[0]
        without_root = catalog_foreshock_frame(cat, probe, None, None)["seq_n_alpine"].iloc[0]
        with_root = float(with_root) if np.isfinite(float(with_root)) else None
        without_root = float(without_root) if np.isfinite(float(without_root)) else None
    except Exception as exc:  # pragma: no cover - diagnostic only
        with_root = without_root = f"error: {exc}"
    out["single_date_probe"] = {
        "date": "2003-09-03", "root_checkout": with_root, "root_none": without_root,
        "interpretation": "root=None makes load_sequence_catalogs use catalogs_from_quakes (ComCat); "
                          "root=checkout uses GeoNet. The preserved cache equals the root=None branch.",
    }

    hist = json.loads((ROOT / "data" / "eval" / "hunt_sequence.json").read_text(encoding="utf-8"))
    confirmed = hist.get("confirmed") or []
    seq_features = [t for t in confirmed if str(t.get("driver", "")).startswith("seq_")]
    by_lag: dict[str, list] = {}
    for t in seq_features:
        by_lag.setdefault(str(t.get("lag_days")), []).append(float(t.get("confirm_rho")))
    out["historical_hunt_sequence"] = {
        "scanned_at": hist.get("scanned_at"),
        "n_confirmed": int(hist.get("n_confirmed") or 0),
        "n_confirmed_sequence": int(hist.get("n_confirmed_sequence") or 0),
        "confirmed_regions": sorted({t.get("region") for t in confirmed}),
        "confirmed_sequence_features": [t.get("driver") for t in seq_features],
        "confirmed_sequence_regions": sorted({t.get("region") for t in seq_features}),
        "confirm_rho_range_within_lag": {lag: float(max(v) - min(v)) for lag, v in sorted(by_lag.items())},
        "note": "All confirmed sequence rows are Alpine. Within each lag the five count variants are "
                "near-duplicates (rho range <= 6e-4), one collinear signal repeated across lags, not independent precursors.",
    }
    (OUT / "lineage_divergence.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Matched replay
# ---------------------------------------------------------------------------
def _design(rows: pd.DataFrame, prefix: str) -> pd.DataFrame:
    x = pd.DataFrame(index=rows.index)
    x["active"] = rows[f"{prefix}_active"].astype(float)
    x["log1p_n"] = np.log1p(rows[f"{prefix}_n"].astype(float))
    x["along_clip"] = np.clip(rows[f"{prefix}_along"].astype(float) / CONFIG["along_scale_km"],
                              -CONFIG["along_clip"], CONFIG["along_clip"])
    x["box_alpine"] = (rows["box"] == "alpine").astype(float)
    return x[CONFIG["features"]]


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, prefix: str) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    y = train["y"].to_numpy(dtype=float)
    if len(train) < 20 or len(np.unique(y)) < 2:
        return np.full(len(test), float(np.clip(y.mean() if len(y) else 0.0,
                                                CONFIG["prob_clip"][0], CONFIG["prob_clip"][1])))
    model = LogisticRegression(C=CONFIG["logistic_C"], solver="lbfgs",
                               max_iter=CONFIG["logistic_max_iter"])
    model.fit(_design(train, prefix).to_numpy(dtype=float), y.astype(int))
    p = model.predict_proba(_design(test, prefix).to_numpy(dtype=float))[:, 1]
    return np.clip(p, CONFIG["prob_clip"][0], CONFIG["prob_clip"][1])


def _walk_forward(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = rows.sort_values(["issue", "box"]).reset_index(drop=True)
    rows["p_old"] = np.nan
    rows["p_fixed"] = np.nan
    rows["p_base"] = np.nan
    refits: dict[str, dict] = {}
    for year in range(int(CONFIG["eval_start"][:4]), int(CONFIG["grid_end"][:4]) + 1):
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
        train = rows.loc[(rows["issue"] < start) &
                         (rows["issue"] + pd.Timedelta(days=int(rows["horizon"].iloc[0])) <= start)]
        test_mask = (rows["issue"] >= start) & (rows["issue"] < end)
        test = rows.loc[test_mask]
        if len(test) == 0:
            continue
        if len(train) == 0:
            continue
        refits[str(year)] = {"train_rows": int(len(train)), "train_positives": int(train["y"].sum()),
                             "test_rows": int(len(test)), "test_positives": int(test["y"].sum())}
        for prefix, col in (("old", "p_old"), ("fixed", "p_fixed")):
            p = _fit_predict(train, test, prefix)
            rows.loc[test.index, col] = p
        for rid in CONFIG["primary_boxes"]:
            box_mask = test["box"] == rid
            train_box = train.loc[train["box"] == rid]
            rate = float(train_box["y"].mean()) if len(train_box) else float(train["y"].mean())
            rows.loc[test.index[box_mask], "p_base"] = float(np.clip(rate, CONFIG["prob_clip"][0], CONFIG["prob_clip"][1]))
    return rows, refits


def run_score(horizon: int, rows: pd.DataFrame | None = None) -> dict:
    require_protocol()
    if rows is None:
        cached = OUT / f"rows_{horizon}d.csv"
        if cached.exists():
            rows = pd.read_csv(cached)
            rows["issue"] = pd.to_datetime(rows["issue"], utc=True)
        else:
            rows = build_rows(horizon)
    scored, refits = _walk_forward(rows)
    eval_rows = scored.loc[scored["issue"] >= pd.Timestamp(CONFIG["eval_start"], tz="UTC")].copy()
    eval_rows = eval_rows.loc[eval_rows[["p_old", "p_fixed", "p_base"]].notna().all(axis=1)]
    gate = CONFIG["support_gate"]
    support = {
        "eval_rows": int(len(eval_rows)),
        "eval_positives": int(eval_rows["y"].sum()) if len(eval_rows) else 0,
        "min_eval_rows": int(gate["min_eval_rows"]),
        "min_eval_hits": int(gate["min_eval_hits"]),
    }
    support["passed"] = bool(support["eval_rows"] >= gate["min_eval_rows"]
                             and support["eval_positives"] >= gate["min_eval_hits"])
    payload = {
        "protocol": VERSION,
        "horizon_days": int(horizon),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "support": support,
        "config_sha256": config_hash(),
    }
    if not support["passed"]:
        payload["status"] = "blocked_insufficient_support"
        payload["blocker"] = (
            f"Only {support['eval_rows']} eval rows / {support['eval_positives']} v2 positives; "
            f"the declared gate needs {gate['min_eval_rows']} rows / {gate['min_eval_hits']} positives. "
            "No skill score is reported."
        )
        (OUT / f"replay_{horizon}d.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    scores = {}
    for arm, col in (("old", "p_old"), ("fixed", "p_fixed"), ("base", "p_base")):
        scores[arm] = score_rows(eval_rows, col, "y")
    eps = 1e-6
    eval_rows["br_old"] = (eval_rows["p_old"] - eval_rows["y"]) ** 2
    eval_rows["br_fixed"] = (eval_rows["p_fixed"] - eval_rows["y"]) ** 2
    eval_rows["br_base"] = (eval_rows["p_base"] - eval_rows["y"]) ** 2
    eval_rows["ll_old"] = -(eval_rows["y"] * np.log(eval_rows["p_old"].clip(eps, 1 - eps))
                            + (1 - eval_rows["y"]) * np.log((1 - eval_rows["p_old"]).clip(eps, 1 - eps)))
    eval_rows["ll_fixed"] = -(eval_rows["y"] * np.log(eval_rows["p_fixed"].clip(eps, 1 - eps))
                              + (1 - eval_rows["y"]) * np.log((1 - eval_rows["p_fixed"]).clip(eps, 1 - eps)))
    eval_rows["ll_base"] = -(eval_rows["y"] * np.log(eval_rows["p_base"].clip(eps, 1 - eps))
                             + (1 - eval_rows["y"]) * np.log((1 - eval_rows["p_base"]).clip(eps, 1 - eps)))

    block = int(CONFIG["bootstrap"]["block_issues"][str(horizon)]) * len(CONFIG["primary_boxes"])
    deltas = {}
    for a, b in (("fixed", "old"), ("fixed", "base"), ("old", "base")):
        for metric, col in (("brier", "br"), ("logloss", "ll")):
            d = (eval_rows[f"{col}_{a}"] - eval_rows[f"{col}_{b}"]).to_numpy(dtype=float)
            lo, hi = block_bootstrap_ci(d, block=block, reps=CONFIG["bootstrap"]["reps"],
                                        seed=CONFIG["bootstrap"]["seed"])
            deltas[f"{a}_minus_{b}_{metric}"] = {
                "mean": float(np.mean(d)), "ci95": [lo, hi], "n": int(len(d)),
                "improves": bool(np.mean(d) < 0),
            }

    by_box = []
    for rid in CONFIG["primary_boxes"]:
        part = eval_rows.loc[eval_rows["box"] == rid]
        by_box.append({
            "box": rid, "rows": int(len(part)), "positives": int(part["y"].sum()),
            "old": score_rows(part, "p_old", "y"),
            "fixed": score_rows(part, "p_fixed", "y"),
            "base": score_rows(part, "p_base", "y"),
        })

    trap = eval_rows.loc[eval_rows["trap_row"] == 1]
    activation = []
    for rid in CONFIG["primary_boxes"]:
        part = eval_rows.loc[eval_rows["box"] == rid]
        for arm in ("old", "fixed"):
            on = part.loc[part[f"{arm}_active"] == 1]
            activation.append({
                "box": rid, "arm": arm, "active_rows": int(len(on)),
                "active_hits": int(on["y"].sum()),
                "active_hit_rate": float(on["y"].mean()) if len(on) else None,
                "inactive_rows": int((part[f"{arm}_active"] == 0).sum()),
                "inactive_hits": int(part.loc[part[f"{arm}_active"] == 0, "y"].sum()),
            })

    payload.update({
        "status": "scored",
        "eval_first": str(eval_rows["issue"].min().date()),
        "eval_last": str(eval_rows["issue"].max().date()),
        "scores": scores,
        "deltas": deltas,
        "by_box": by_box,
        "activation": activation,
        "trap_rows": int(len(trap)),
        "trap_positives": int(trap["y"].sum()),
        "trap_hit_rate": float(trap["y"].mean()) if len(trap) else None,
        "refits": refits,
        "train_rows_used_last_refit": refits[sorted(refits)[-1]] if refits else None,
        "note": "Positive deltas mean the first arm has the higher score (worse). Negative improves. "
                "Descriptive research replay; not a calibrated warning.",
    })
    eval_rows.to_csv(OUT / f"eval_rows_{horizon}d.csv", index=False)
    (OUT / f"replay_{horizon}d.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def write_hashes() -> dict:
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    payload = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files}
    (OUT / "hashes.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declare-protocol", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--lineage", action="store_true")
    parser.add_argument("--trap", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.declare_protocol or args.all:
        print(json.dumps(declare_protocol(), indent=2))
    if args.coverage or args.all:
        payload = run_coverage()
        print(json.dumps({k: payload[k] for k in ("snapshot_count", "snapshots_with_1964_rows",
                                                 "snapshots_2016_only", "sequence_cache_lineage")}, indent=2))
    if args.lineage or args.all:
        payload = run_lineage_divergence()
        print(json.dumps({k: payload[k] for k in ("cache_equals_comcat_exact", "single_date_probe",
                                                 "historical_hunt_sequence")}, indent=2))
    if args.trap or args.all:
        payload = run_trap()
        print(json.dumps(payload["real_grid"], indent=2))
    if args.score or args.all:
        for horizon in CONFIG["horizons_days"]:
            payload = run_score(horizon)
            print(json.dumps({k: payload.get(k) for k in ("horizon_days", "status", "support",
                                                          "scores", "deltas")}, indent=2))
    write_hashes()


if __name__ == "__main__":
    main()
