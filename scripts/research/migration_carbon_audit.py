"""Read-only Carbon audit: GeoNet lineage and active-cluster selection.

Two questions, in this order:

1. Input lineage. Which GeoNet FDSN bytes existed in this checkout when the
   historical NZ sequence results were written, and what eras can the preserved
   snapshots actually prove?
2. Cluster selection. `active_cluster()` grows one single-linkage cluster from
   the newest visible event. If the newest row is an isolated quake, a real
   4+ event sequence in the same 14-day window is invisible. Reproduce that,
   compare a fixed outcome-blind selector, and run a matched 3/7-day v2 replay
   only if the support gate passes.

Research only. No issued card, model, ledger or schedule is touched.
"""

from __future__ import annotations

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

from eqpred.features.migration import (  # noqa: E402
    CLUSTER_DAYS,
    CLUSTER_KM,
    LOOKBACK_DAYS,
    MIN_EVENTS,
    _haversine_km,
    active_cluster,
    measure_cluster,
)
from eqpred.stamp import parse_utc  # noqa: E402

PROTOCOL_VERSION = "migration_carbon_audit_20261203"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Cluster selectors
# ---------------------------------------------------------------------------
def _prepared(events: pd.DataFrame) -> pd.DataFrame:
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=["observed_at", "available_at", "lon", "lat", "depth_km", "magnitude", "event_id"])
    work = events.copy()
    work["observed_at"] = parse_utc(work["observed_at"])
    if "available_at" in work.columns:
        work["available_at"] = parse_utc(work["available_at"])
    for col in ("lon", "lat", "depth_km", "magnitude"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    if "event_id" not in work.columns:
        work["event_id"] = [f"row{i}" for i in range(len(work))]
    return work.sort_values("observed_at").reset_index(drop=True)


def connected_components(
    events: pd.DataFrame,
    *,
    space_km: float = CLUSTER_KM,
    time_days: float = CLUSTER_DAYS,
) -> list[pd.DataFrame]:
    """All single-linkage components in the visible window, largest first.

    Uses a KD-tree for spatial candidate pairs and scipy's C union-find so a
    dense aftershock window (hundreds to thousands of rows) stays tractable.
    Candidate pairs are re-checked with the same haversine used elsewhere.
    """
    work = _prepared(events)
    n = len(work)
    if n == 0:
        return []
    if n == 1:
        return [work]
    t = work["observed_at"].to_numpy(dtype="datetime64[ns]")
    lon = work["lon"].to_numpy(dtype=float)
    lat = work["lat"].to_numpy(dtype=float)
    lat0 = np.radians(float(np.nanmean(lat)))
    x = (np.mod(lon + 180.0, 360.0) - 180.0) * 111.32 * np.cos(lat0)
    y = lat * 111.32
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cs_components
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([x, y]))
    pairs = tree.query_pairs(r=space_km * 1.2, output_type="ndarray")
    if len(pairs):
        a = pairs[:, 0].astype(int)
        b = pairs[:, 1].astype(int)
        dt = np.abs(t[a] - t[b]) / np.timedelta64(1, "D")
        close_time = dt <= time_days
        a, b = a[close_time], b[close_time]
        if len(a):
            dist = _haversine_km(lon[a], lat[a], lon[b], lat[b])
            keep = dist <= space_km
            a, b = a[keep], b[keep]
        if len(a):
            adjacency = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
            _n_comp, labels = cs_components(adjacency, directed=False)
        else:
            labels = np.arange(n)
    else:
        labels = np.arange(n)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(int(labels[i]), []).append(i)
    parts = [work.iloc[idx] for idx in groups.values()]
    return sorted(parts, key=len, reverse=True)


def newest_supported_cluster(
    events: pd.DataFrame,
    *,
    min_events: int = MIN_EVENTS,
    space_km: float = CLUSTER_KM,
    time_days: float = CLUSTER_DAYS,
) -> pd.DataFrame:
    """Fixed, outcome-blind selector: newest seed that yields an admissible cluster.

    Walk events newest to oldest. Return the first single-linkage component with
    at least `min_events` events. A stray newest event is skipped rather than
    collapsing the sequence to one row.
    """
    work = _prepared(events)
    n = len(work)
    if n < min_events:
        return work.iloc[0:0].copy()
    parts = connected_components(work, space_km=space_km, time_days=time_days)
    newest = np.full(n, -1, dtype=int)
    for part in parts:
        idx = part.index.to_numpy(dtype=int)
        newest[idx] = idx.max()
    for seed in range(n - 1, -1, -1):
        for part in parts:
            if part.index.to_numpy(dtype=int).max() == seed and len(part) >= min_events:
                return part
    return work.iloc[0:0].copy()


def asof_events(
    catalog: pd.DataFrame,
    issue,
    *,
    lookback_days: int = LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Events a morning at `issue` could see: reported by then, inside the lookback."""
    if catalog is None or len(catalog) == 0:
        return pd.DataFrame()
    work = _prepared(catalog)
    stamp = pd.Timestamp(issue)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    stamp = stamp.tz_convert("UTC")
    lo = stamp - pd.Timedelta(days=lookback_days)
    keep = (
        (work["available_at"] <= stamp)
        & (work["observed_at"] >= lo)
        & (work["observed_at"] <= stamp)
    )
    return work.loc[keep].sort_values("observed_at").reset_index(drop=True)


def migrate_features(
    catalog: pd.DataFrame,
    region_id: str,
    issue,
    *,
    selector: str = "old",
) -> dict:
    """Cluster features at `issue` under one selector. No catalog fallback."""
    window = asof_events(catalog, issue)
    if selector == "old":
        cluster = active_cluster(window) if len(window) else window
    elif selector == "fixed":
        cluster = newest_supported_cluster(window, min_events=MIN_EVENTS) if len(window) else window
    else:
        raise ValueError(f"unknown selector: {selector}")
    if len(cluster) < MIN_EVENTS:
        return {"active": 0, "n": int(len(cluster)), "along": 0.0, "updip": 0.0, "swarm": 0.0}
    measured = measure_cluster(cluster, region_id)
    along = measured["along_km_d"]
    updip = measured["updip_km_d"]
    swarm = measured["swarm"]
    return {
        "active": 1,
        "n": int(len(cluster)),
        "along": float(along) if np.isfinite(along) else 0.0,
        "updip": float(updip) if np.isfinite(updip) else 0.0,
        "swarm": float(swarm) if np.isfinite(swarm) else 0.0,
    }


def selector_clusters(
    components: list[pd.DataFrame],
    n_events: int,
    *,
    min_events: int = MIN_EVENTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Old and fixed clusters from one component pass.

    Old = the component containing the newest row (identical to growing
    `active_cluster` from that row). Fixed = newest component with at least
    `min_events` events. Both are empty frames when nothing qualifies.
    """
    empty = pd.DataFrame()
    if not components or n_events <= 0:
        return empty, empty
    old = next((p for p in components if int(np.max(p.index.to_numpy())) == n_events - 1), empty)
    candidates = [p for p in components if len(p) >= min_events]
    fixed = max(candidates, key=lambda p: int(np.max(p.index.to_numpy())), default=empty)
    if len(old) < min_events:
        old = empty
    return old, fixed


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------
def brier(probabilities, outcomes) -> float:
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def logloss(probabilities, outcomes, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(probabilities, dtype=float), eps, 1.0 - eps)
    y = np.asarray(outcomes, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def block_bootstrap_ci(delta, block: int = 13, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(delta, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    block = max(int(block), 1)
    n_blocks = int(np.ceil(n / block))
    chunks = [d[i * block:(i + 1) * block] for i in range(n_blocks)]
    rng = np.random.default_rng(seed)
    means = np.empty(int(reps), dtype=float)
    for r in range(int(reps)):
        pick = rng.integers(0, n_blocks, n_blocks)
        means[r] = np.concatenate([chunks[j] for j in pick]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def count_positive_runs(outcomes) -> int:
    y = np.asarray(outcomes, dtype=float)
    return int(np.sum((y > 0.5) & np.r_[True, y[:-1] <= 0.5]))


def score_rows(rows: pd.DataFrame, p_col: str, y_col: str, eps: float = 1e-6) -> dict:
    ok = np.isfinite(rows[p_col].to_numpy(dtype=float)) & np.isfinite(rows[y_col].to_numpy(dtype=float))
    frame = rows.loc[ok]
    if frame.empty:
        return {"n_rows": 0, "positives": 0, "positive_runs": 0, "brier": None, "logloss": None,
                "mean_p": None, "base_rate": None}
    p = frame[p_col].to_numpy(dtype=float)
    y = frame[y_col].to_numpy(dtype=float)
    return {
        "n_rows": int(len(frame)),
        "positives": int(y.sum()),
        "positive_runs": count_positive_runs(y),
        "brier": brier(p, y),
        "logloss": logloss(p, y, eps=eps),
        "mean_p": float(p.mean()),
        "base_rate": float(y.mean()),
        "first_issue": str(pd.Timestamp(frame["issue"].iloc[0]).date()) if "issue" in frame else None,
        "last_issue": str(pd.Timestamp(frame["issue"].iloc[-1]).date()) if "issue" in frame else None,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
