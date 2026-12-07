#!/usr/bin/env python
"""Hikurangi-7 label adjudication (v1) — event-by-event GeoNet vs ComCat.

Research only. No predictor, no card, no schedule, no ledger write. The target is
unchanged: ComCat primary, M5.0+, 7-day windows, label v2. This audit asks *why*
the two catalogues disagree near M5, event by event, and reports label sensitivity
separately from the target.

Run:
    .venv/Scripts/python.exe scripts/research/hikurangi7_label_adjudication.py --emit-protocol
    .venv/Scripts/python.exe scripts/research/hikurangi7_label_adjudication.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "eval" / "research" / "hikurangi7_label_v1"
PROTOCOL = OUT / "protocol.json"

AUDIT_VERSION = "hikurangi7-label-v1"
PRIMARY_CATALOG = "usgs.comcat"
MAGNITUDE_FLOOR = 5.0
HORIZON_DAYS = 7
CADENCE_DAYS = 7
MODERN_START = "2012-01-01"
DECLARED_PARENT_START = "1964-01-01"

BOX = {"min_lon": 174.6, "max_lon": 179.9, "min_lat": -42.4, "max_lat": -37.0}
REGION = {"kind": "bbox", "name": "hikurangi", **BOX}

BUFFER_DEG = 1.0

# tier name -> (max |dt| seconds, max epicentral km)
TIERS = {"A": (60.0, 50.0), "B": (180.0, 100.0), "C": (900.0, 200.0)}
TIER_ORDER = {"A": 0, "B": 1, "C": 2}
AMBIGUITY_MARGIN = 0.25

DEDUP_DT_S = 60.0
DEDUP_KM = 30.0

NEAR_M5_LO, NEAR_M5_HI = 4.7, 5.3
MOMENT_TYPES = {"mw", "mww", "mwc", "mwb", "mwr"}

REPORT_LAG_HOURS = 24.0


# --------------------------------------------------------------------- geometry
def haversine_km(lon0, lat0, lon, lat):
    """Great-circle distance in km between a point and arrays of points."""
    r = 6371.0
    lon0r, lat0r = np.radians(lon0), np.radians(lat0)
    lonr, latr = np.radians(np.asarray(lon, dtype=float)), np.radians(np.asarray(lat, dtype=float))
    dlon = np.mod(lonr - lon0r + np.pi, 2 * np.pi) - np.pi
    dlat = latr - lat0r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat0r) * np.cos(latr) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.clip(np.sqrt(a), 0, 1))


def in_box(df: pd.DataFrame, buffer_deg: float = 0.0) -> np.ndarray:
    """Box test with antimeridian-safe longitudes.

    GeoNet stores longitudes east of 180 as negative (-179.9 == 180.1). A plain
    numeric comparison silently drops those rows from the buffer, which turns a
    boundary straddle into a phantom catalogue absence.
    """
    lon = (((df["lon"].to_numpy(float) - BOX["min_lon"] + 180.0) % 360.0) - 180.0) + BOX["min_lon"]
    return (
        (lon >= BOX["min_lon"] - buffer_deg)
        & (lon <= BOX["max_lon"] + buffer_deg)
        & (df["lat"].to_numpy(float) >= BOX["min_lat"] - buffer_deg)
        & (df["lat"].to_numpy(float) <= BOX["max_lat"] + buffer_deg)
    )


# -------------------------------------------------------------------- deduplic
def dedup_components(df: pd.DataFrame, dt_s: float = DEDUP_DT_S, km: float = DEDUP_KM) -> np.ndarray:
    """Connected components of same-catalogue near-coincident rows.

    Two rows of the *same* catalogue within `dt_s` seconds and `km` km are treated as
    candidate duplicate solutions of one earthquake. Returns an int component label
    per row (-1 for none). Deliberately magnitude-blind: the dedup decision must not
    depend on the M5 outcome being studied.
    """
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    t = pd.to_datetime(df["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    lon = df["lon"].to_numpy(float)
    lat = df["lat"].to_numpy(float)
    order = np.argsort(t, kind="stable")
    ts = t[order]
    for pos, i in enumerate(order):
        hi = int(np.searchsorted(ts, t[i] + int(dt_s), side="right"))
        for j in order[pos + 1:hi]:
            if abs(int(t[j]) - int(t[i])) > dt_s:
                continue
            if haversine_km(lon[i], lat[i], np.array([lon[j]]), np.array([lat[j]]))[0] <= km:
                union(int(i), int(j))

    labels = np.full(n, -1, dtype=int)
    mapping = {}
    for i in range(n):
        r = find(i)
        if r not in mapping:
            mapping[r] = len(mapping)
        labels[i] = mapping[r]
    sizes = np.bincount(labels)
    labels[sizes[labels] == 1] = -1
    return labels


def dedup_apply(df: pd.DataFrame, policy: str = "keep_max_magnitude") -> tuple[pd.DataFrame, dict]:
    """Return one row per duplicate component under `policy`."""
    if df.empty:
        return df.copy(), {"rows": 0, "rows_after": 0, "components": 0, "removed": 0, "policy": policy}
    d = df.reset_index(drop=True)
    comp = dedup_components(d)
    keep = np.ones(len(d), dtype=bool)
    for c in np.unique(comp[comp >= 0]):
        idx = np.flatnonzero(comp == c)
        if policy == "keep_max_magnitude":
            j = idx[np.argmax(d["magnitude"].to_numpy(float)[idx])]
        elif policy == "keep_min_magnitude":
            j = idx[np.argmin(d["magnitude"].to_numpy(float)[idx])]
        elif policy == "keep_first_id":
            j = idx[int(np.argmin(pd.to_datetime(d["observed_at"].iloc[idx], utc=True).to_numpy()))]
        else:
            raise ValueError(policy)
        keep[idx] = False
        keep[j] = True
    out = d.loc[keep].copy()
    out["dup_component"] = comp[keep]
    stats = {
        "rows": int(len(d)),
        "rows_after": int(len(out)),
        "components": int(len(np.unique(comp[comp >= 0]))),
        "removed": int((~keep).sum()),
        "policy": policy,
    }
    return out, stats


# ----------------------------------------------------------------- association
def associate(a: pd.DataFrame, b: pd.DataFrame, tiers: dict = TIERS,
              ambiguous_margin: float = AMBIGUITY_MARGIN) -> pd.DataFrame:
    """One-to-one greedy association of `a` rows to `b` rows over tiered gates.

    Every candidate pair is scored `cost = dt/dt_max + dist/dist_max` inside the
    tightest tier it satisfies; pairs are assigned in (tier, cost) order. A pair is
    flagged ambiguous when another candidate pair involving either member exists at
    the same tier within `ambiguous_margin` of its cost.
    """
    cols = ["i", "j", "tier", "dt_s", "dist_km", "cost", "ambiguous"]
    if a.empty or b.empty:
        return pd.DataFrame(columns=cols)
    at = pd.to_datetime(a["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    bt = pd.to_datetime(b["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    alon, alat = a["lon"].to_numpy(float), a["lat"].to_numpy(float)
    blon, blat = b["lon"].to_numpy(float), b["lat"].to_numpy(float)
    b_order = np.argsort(bt, kind="stable")
    bt_sorted = bt[b_order]

    widest = max(v[0] for v in tiers.values())
    cands = []
    for i in range(len(a)):
        lo = int(np.searchsorted(bt_sorted, at[i] - int(widest), side="left"))
        hi = int(np.searchsorted(bt_sorted, at[i] + int(widest), side="right"))
        if hi <= lo:
            continue
        js = b_order[lo:hi]
        dt = np.abs(bt[js] - at[i]).astype(float)
        dist = haversine_km(alon[i], alat[i], blon[js], blat[js])
        for name, (dt_max, km_max) in sorted(tiers.items(), key=lambda kv: TIER_ORDER[kv[0]]):
            ok = (dt <= dt_max) & (dist <= km_max)
            for k in np.flatnonzero(ok):
                cands.append((TIER_ORDER[name], dt[k] / dt_max + dist[k] / km_max, name,
                              i, int(js[k]), float(dt[k]), float(dist[k])))
    if not cands:
        return pd.DataFrame(columns=cols)

    # keep the tightest tier candidate per (i, j)
    best = {}
    for c in cands:
        key = (c[3], c[4])
        if key not in best or (c[0], c[1]) < (best[key][0], best[key][1]):
            best[key] = c
    ordered = sorted(best.values(), key=lambda c: (c[0], c[1], c[3], c[4]))

    used_a, used_b = {}, {}
    rows = []
    for tier_rank, cost, tier_name, i, j, dt, dist in ordered:
        if i in used_a or j in used_b:
            continue
        used_a[i], used_b[j] = j, i
        rows.append({"i": i, "j": j, "tier": tier_name, "dt_s": dt,
                     "dist_km": dist, "cost": cost})
    pairs = pd.DataFrame(rows, columns=cols[:-1])

    # ambiguity: a competitor pair at the same tier within the cost margin
    flags = []
    for _, r in pairs.iterrows():
        alt = [c for c in best.values()
               if c[0] == TIER_ORDER[r["tier"]]
               and (c[3] == r["i"] or c[4] == r["j"])
               and c[1] <= r["cost"] + ambiguous_margin
               and not (c[3] == r["i"] and c[4] == r["j"])]
        flags.append(bool(alt))
    pairs["ambiguous"] = flags
    return pairs


def suppressed_counterparts(a, b, pairs, tiers=TIERS) -> pd.DataFrame:
    """Members with at least one in-gate candidate that lost the one-to-one race."""
    uid = set(zip(pairs["i"], pairs["j"]))
    at = pd.to_datetime(a["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    bt = pd.to_datetime(b["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    widest = max(v[0] for v in tiers.values())
    km_max = max(v[1] for v in tiers.values())
    b_order = np.argsort(bt)
    bt_sorted = bt[b_order]
    rows = []
    for i in range(len(a)):
        if i in set(pairs["i"]):
            continue
        lo = int(np.searchsorted(bt_sorted, at[i] - int(widest)))
        hi = int(np.searchsorted(bt_sorted, at[i] + int(widest), side="right"))
        if hi <= lo:
            continue
        js = b_order[lo:hi]
        d = haversine_km(a["lon"].iloc[i], a["lat"].iloc[i], b["lon"].to_numpy(float)[js],
                         b["lat"].to_numpy(float)[js])
        ok = (np.abs(bt[js] - at[i]) <= widest) & (d <= km_max)
        if ok.any():
            j = int(js[np.flatnonzero(ok)[int(np.argmin(d[ok]))]])
            rows.append({"i": i, "j": j, "dt_s": float(abs(bt[j] - at[i])), "dist_km": float(d.min())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ magnitude
def mag_offset_stats(pairs: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """ComCat minus GeoNet magnitude offset by ComCat magnitude type."""
    if pairs.empty:
        return pd.DataFrame()
    rec = []
    for _, r in pairs.iterrows():
        rec.append({
            "type": str(a["magnitude_type"].iloc[int(r["i"])]).lower(),
            "comcat": float(a["magnitude"].iloc[int(r["i"])]),
            "geonet": float(b["magnitude"].iloc[int(r["j"])]),
            "delta": float(a["magnitude"].iloc[int(r["i"])] - b["magnitude"].iloc[int(r["j"])]),
            "tier": r["tier"],
        })
    d = pd.DataFrame(rec)
    rows = []
    for typ, g in d.groupby("type"):
        if len(g) == 0:
            continue
        rows.append({
            "comcat_type": typ,
            "n": int(len(g)),
            "median_delta": float(g["delta"].median()),
            "p05_delta": float(g["delta"].quantile(0.05)),
            "p95_delta": float(g["delta"].quantile(0.95)),
            "iqr_delta": float(g["delta"].quantile(0.75) - g["delta"].quantile(0.25)),
            "n_abs_gt_0p3": int((g["delta"].abs() > 0.3).sum()),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def robust_spread(values) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "mad": float(np.median(np.abs(v - np.median(v)))),
        "p05": float(np.percentile(v, 5)),
        "p95": float(np.percentile(v, 95)),
    }


# ----------------------------------------------------------------------- label
def mainshocks(frame: pd.DataFrame, mag: float = MAGNITUDE_FLOOR,
               prehistory_start: str | None = None) -> pd.DataFrame:
    """v2 causal mainshocks inside the box, with the catalogue's own rows as parents."""
    sys.path.insert(0, str(ROOT / "src"))
    from eqpred.eval.decluster import decluster_causal_v2

    m = pd.to_numeric(frame["magnitude"], errors="coerce").to_numpy(float) >= mag
    pool = frame.loc[m].copy()
    if prehistory_start is not None:
        lo = pd.Timestamp(prehistory_start, tz="UTC")
        pool = pool.loc[pd.to_datetime(pool["observed_at"], utc=True) >= lo]
    work = pool.loc[in_box(pool)]
    if work.empty:
        return pool.iloc[0:0].assign(group_id=pd.Series(dtype=object))
    mains = decluster_causal_v2(work, pool).copy()
    return mains


def window_hits_from_mains(mains: pd.DataFrame, starts: pd.DatetimeIndex,
                           horizon_days: int = HORIZON_DAYS, groups: str = "group_id") -> np.ndarray:
    if mains.empty:
        return np.zeros(len(starts), dtype=bool)
    t = np.sort(pd.to_datetime(mains["observed_at"], utc=True).to_numpy(dtype="datetime64[ns]"))
    t0 = starts.to_numpy(dtype="datetime64[ns]")
    t1 = t0 + np.timedelta64(int(horizon_days), "D")
    left = np.searchsorted(t, t0, side="left")
    right = np.searchsorted(t, t1, side="left")
    return (right - left) > 0


def window_groups(mains: pd.DataFrame, start, horizon_days: int = HORIZON_DAYS) -> list[str]:
    if mains.empty:
        return []
    t = pd.to_datetime(mains["observed_at"], utc=True)
    lo = pd.Timestamp(start)
    hi = lo + pd.Timedelta(days=horizon_days)
    sel = mains.loc[(t >= lo) & (t < hi)]
    return sorted(set(sel["group_id"].astype(str)))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


# -------------------------------------------------------------------- groups
def assign_groups(c: pd.DataFrame, g: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """One group id per physical earthquake across the two catalogues."""
    n_c, n_g = len(c), len(g)
    parent = list(range(n_c + n_g))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, r in pairs.iterrows():
        a, b = find(int(r["i"])), find(n_c + int(r["j"]))
        if a != b:
            parent[b] = a
    ids = {}
    out = np.empty(n_c + n_g, dtype=object)
    for i in range(n_c + n_g):
        root = find(i)
        if root not in ids:
            ids[root] = f"G{len(ids) + 1:05d}"
        out[i] = ids[root]
    return pd.Series(out[:n_c], index=c.index), pd.Series(out[n_c:], index=g.index)


def group_table(c: pd.DataFrame, g: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per physical group with both catalogues' magnitudes and membership."""
    tab = {}
    pair_by_c = {int(r["i"]): r for _, r in pairs.iterrows()}
    pair_by_g = {int(r["j"]): r for _, r in pairs.iterrows()}

    def add(row, cat, pos):
        gid = row["group_id"]
        rec = tab.setdefault(gid, {"group_id": gid, "n_comcat": 0, "n_geonet": 0})
        rec[f"{cat}_event_id"] = str(row["event_id"])
        rec[f"{cat}_mag"] = float(row["magnitude"])
        rec[f"{cat}_type"] = str(row["magnitude_type"]).lower()
        rec[f"{cat}_time"] = pd.Timestamp(row["observed_at"])
        rec[f"{cat}_lon"] = float(row["lon"])
        rec[f"{cat}_lat"] = float(row["lat"])
        rec[f"{cat}_in_box"] = bool(
            BOX["min_lon"] <= row["lon"] <= BOX["max_lon"]
            and BOX["min_lat"] <= row["lat"] <= BOX["max_lat"])
        rec[f"n_{cat}"] += 1
        if cat == "comcat" and pos in pair_by_c:
            r = pair_by_c[pos]
            rec.update({"tier": r["tier"], "ambiguous": bool(r["ambiguous"]),
                        "dt_s": float(r["dt_s"]), "dist_km": float(r["dist_km"]),
                        "pair": True})
        if cat == "geonet" and pos in pair_by_g:
            r = pair_by_g[pos]
            rec.update({"tier": r["tier"], "ambiguous": bool(r["ambiguous"]),
                        "dt_s": float(r["dt_s"]), "dist_km": float(r["dist_km"]),
                        "pair": True})

    for pos, row in enumerate(c.to_dict("records")):
        add(row, "comcat", pos)
    for pos, row in enumerate(g.to_dict("records")):
        add(row, "geonet", pos)

    rows = []
    for rec in tab.values():
        cm = rec.get("comcat_mag")
        gm = rec.get("geonet_mag")
        cin = rec.get("comcat_in_box", False)
        gin = rec.get("geonet_in_box", False)
        if cm is None:
            state = "geonet_only"
        elif gm is None:
            state = "comcat_only"
        elif cin and gin:
            if cm >= MAGNITUDE_FLOOR and gm >= MAGNITUDE_FLOOR:
                state = "concordant_m5"
            elif cm >= MAGNITUDE_FLOOR:
                state = "comcat_ge5_geonet_lt5"
            elif gm >= MAGNITUDE_FLOOR:
                state = "geonet_ge5_comcat_lt5"
            else:
                state = "both_below_floor"
        elif cin != gin:
            state = "boundary"
        else:
            state = "buffer_only"
        rec.update({"state": state, "ambiguous": bool(rec.get("ambiguous", False)),
                    "pair": bool(rec.get("pair", False))})
        rows.append(rec)
    cols = ["group_id", "state", "comcat_event_id", "comcat_mag", "comcat_type",
            "comcat_in_box", "comcat_time", "comcat_lon", "comcat_lat",
            "geonet_event_id", "geonet_mag", "geonet_type", "geonet_in_box",
            "geonet_time", "geonet_lon", "geonet_lat", "tier", "ambiguous",
            "dt_s", "dist_km", "pair", "n_comcat", "n_geonet"]
    out = pd.DataFrame(rows)
    for col in cols:
        if col not in out.columns:
            out[col] = pd.NA
    return out[cols].sort_values("group_id").reset_index(drop=True)


def decompose_m5(tab: pd.DataFrame, catalogue: str) -> dict:
    """Split one catalogue's in-box M5+ groups by what the other catalogue says."""
    other = "geonet" if catalogue == "comcat" else "comcat"
    m = tab[f"{catalogue}_in_box"].fillna(False).astype(bool) & (
        pd.to_numeric(tab[f"{catalogue}_mag"], errors="coerce") >= MAGNITUDE_FLOOR)
    sub = tab.loc[m]
    counts = {"in_box_m5": int(len(sub)), "concordant_m5": 0,
              "magnitude_disagreement": 0, "catalogue_absence": 0,
              "counterpart_outside_box": 0, "ambiguous": 0}
    tiers = {}
    for _, r in sub.iterrows():
        if r["ambiguous"]:
            counts["ambiguous"] += 1
        tier_key = "none" if pd.isna(r["tier"]) else str(r["tier"])
        tiers[tier_key] = tiers.get(tier_key, 0) + 1
        om = r.get(f"{other}_mag")
        if pd.isna(om):
            counts["catalogue_absence"] += 1
        elif not bool(r.get(f"{other}_in_box", False)):
            counts["counterpart_outside_box"] += 1
        elif float(om) >= MAGNITUDE_FLOOR:
            counts["concordant_m5"] += 1
        else:
            counts["magnitude_disagreement"] += 1
    counts["tiers"] = tiers
    return counts


def flip_table(t_hits, g_hits, t_groups: list[list[str]], g_groups: list[list[str]],
               tab: pd.DataFrame, starts: pd.DatetimeIndex) -> pd.DataFrame:
    """Windows where two label variants disagree, with the driving group(s)."""
    t = np.asarray(t_hits, dtype=bool)
    g = np.asarray(g_hits, dtype=bool)
    idx = tab.set_index("group_id", drop=False)
    rows = []
    for i in np.flatnonzero(t != g):
        direction = "comcat_only" if t[i] else "geonet_only"
        driving = sorted(set(t_groups[i]) ^ set(g_groups[i]))
        states = [str(idx.loc[d, "state"]) if d in idx.index else "unknown" for d in driving]
        rows.append({
            "window_start": pd.Timestamp(starts[i]),
            "direction": direction,
            "driving_groups": driving,
            "driving_states": states,
        })
    return pd.DataFrame(rows, columns=["window_start", "direction", "driving_groups", "driving_states"])


# ------------------------------------------------------------------ protocol
def declaration() -> dict:
    return {
        "audit_version": AUDIT_VERSION,
        "declared_at": datetime.now(timezone.utc).isoformat(),
        "status": "frozen-before-scores",
        "purpose": "event-by-event reconciliation of GeoNet vs ComCat Hikurangi M5+ outcomes; no predictor, no feature, no schedule",
        "target_unchanged": {
            "region": "hikurangi",
            "bbox": dict(BOX),
            "magnitude_floor": MAGNITUDE_FLOOR,
            "horizon_days": HORIZON_DAYS,
            "cadence_days": CADENCE_DAYS,
            "primary_catalogue": PRIMARY_CATALOG,
            "primary_label": "v2",
        },
        "modern_era": {
            "start": MODERN_START,
            "end": "catalogue frontier",
            "why": "GeoNet FDSN scope break at 2012 declared in hikurangi7-phase0-v1; pre-2012 GeoNet is a different catalogue",
        },
        "footprint": {
            "box": dict(BOX),
            "buffer_deg": BUFFER_DEG,
            "rule": "association and candidate search run in box+buffer; label membership is decided by the box alone",
        },
        "prematch_magnitude_policy": "associate every event in both catalogues with no magnitude filter; the M5 filter is applied only after association, so a 4.8-vs-5.1 disagreement is visible as a pair rather than as a phantom-only event",
        "dedup": {
            "same_catalogue_max_dt_s": DEDUP_DT_S,
            "same_catalogue_max_km": DEDUP_KM,
            "primary_policy": "keep_max_magnitude",
            "sensitivity_policies": ["keep_first_id", "keep_min_magnitude"],
            "rule": "duplicate solutions of one earthquake are one event; magnitude-blind grouping, policy applied afterwards",
        },
        "association": {
            "tiers": {k: {"max_dt_s": v[0], "max_km": v[1]} for k, v in TIERS.items()},
            "one_to_one": True,
            "assignment": "greedy by (tier, cost); cost = dt/dt_max + dist/dist_max",
            "ambiguity_margin": AMBIGUITY_MARGIN,
            "robustness_arms_km": [50.0, 100.0, 200.0],
        },
        "grades": {
            "A": "confident same event (<=60 s, <=50 km)",
            "B": "probable same event (<=180 s, <=100 km)",
            "C": "weak candidate (<=900 s, <=200 km); never used for a concordance claim",
            "ambiguous": "a second in-gate candidate exists at the same tier within the cost margin",
            "excluded": "matched pair with both members outside the box, duplicate row, or event below the primary floor",
        },
        "magnitude_reconciliation": {
            "near_m5_band": [NEAR_M5_LO, NEAR_M5_HI],
            "statistic": "median ComCat-minus-GeoNet offset by ComCat magnitude type, with p05/p95 spread",
            "moment_types": sorted(MOMENT_TYPES),
            "rescaling_applied_to_target": False,
            "rule": "offsets are descriptive; the frozen target keeps catalogue-native magnitudes",
        },
        "exclusions": [
            "both members outside the box (buffer-only association)",
            "duplicate solution within one catalogue",
            "below the primary floor in the primary catalogue",
            "no counterpart at any tier within 200 km / 900 s (catalogue absence, not an exclusion of a real event)",
        ],
        "label_variants": {
            "T": "ComCat v2, M5.0, 7 d — the frozen target",
            "T_trunc": "T with declustering parents truncated at 2012-01-01 (prehistory ablation)",
            "G": "GeoNet v2, M5.0, 7 d, deduplicated (catalogue-primary sensitivity)",
            "G_trunc": "G with parents truncated at 2012-01-01",
            "U": "union of ComCat rows and GeoNet-only rows, catalogue-native magnitudes (sensitivity)",
            "T_mw": "T restricted to moment-magnitude ComCat events (definitional sensitivity: an Mw-only label is a different target)",
        },
        "prehistory": {
            "declared_parent_start": DECLARED_PARENT_START,
            "ablation_start": MODERN_START,
            "rule": "v2 declustering must see pre-2012 M5+ parents; a frame that starts in 2012 silently promotes aftershocks",
        },
        "maturity": {
            "reporting_lag_hours": REPORT_LAG_HOURS,
            "outcome_rule": "window graded only when window_end + 24 h <= the catalogue frontier used",
            "cross_catalogue_rule": "a cross-catalogue label claim requires both catalogues closed",
            "available_at_is_modelled": True,
            "note": "available_at is a modelled +48 h, not an observed publication time; it bounds issue-time reasoning but does not certify archive maturity",
        },
        "no_feature_used": True,
        "no_tuning_with_candidate_feature": True,
        "source_overlap_is_not_completeness": True,
        "reading_rules": [
            "R1 target unchanged: ComCat primary, M5.0, v2, 7-day, phase 0; every other label is sensitivity.",
            "R2 association is magnitude-blind and one-to-one; an M5+ only event is a catalogue absence, not proof the earthquake did not happen.",
            "R3 tier C pairs are candidates, not concordance; ambiguous pairs are reported unadjudicated.",
            "R4 magnitude offsets are descriptive; no rescaling enters the target.",
            "R5 catalogue agreement is not completeness: both catalogues can miss events the other has.",
            "R6 v2 labels are computed with parents from the declared parent start; the truncated arm quantifies the prehistory error.",
            "R7 an Mw-only label counts a different population and is reported as a definitional sensitivity, not a repair.",
            "R8 no feature, predictor, card, model, ledger or schedule is touched.",
        ],
        "strategy_sweep": False,
        "deployment": False,
    }


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def declaration_hash(decl: dict) -> str:
    body = {k: v for k, v in decl.items() if k != "declared_at"}
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def emit_protocol(force: bool = False) -> Path:
    decl = declaration()
    payload = {"status": "frozen-before-scores", "declaration": decl,
               "declaration_hash": declaration_hash(decl)}
    if PROTOCOL.exists() and not force:
        old = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        if old.get("declaration_hash") != payload["declaration_hash"]:
            raise SystemExit("protocol.json already declares a different audit; refusing to overwrite")
        print(f"protocol unchanged: {PROTOCOL}")
        return PROTOCOL
    OUT.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {PROTOCOL} hash={payload['declaration_hash']}")
    return PROTOCOL


def load_protocol() -> dict:
    if not PROTOCOL.exists():
        raise SystemExit("protocol.json missing; run --emit-protocol first")
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if declaration_hash(payload["declaration"]) != payload["declaration_hash"]:
        raise SystemExit("protocol.json declaration hash mismatch; refusing to run")
    return payload

# ------------------------------------------------------------------- plumbing
class Tee:
    def __init__(self, path: Path):
        self.path = path
        self.lines = []

    def write(self, msg: str) -> None:
        line = str(msg)
        self.lines.append(line)
        print(line)

    def close(self) -> None:
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return pd.Timestamp(x).isoformat()


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _latest(folder: Path) -> Path:
    files = sorted(folder.glob("*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no parquet in {folder}")
    return files[-1]


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for col in ("observed_at", "available_at", "version_at"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, format="mixed")
    return df


def weekly_starts(first: pd.Timestamp, last: pd.Timestamp, phase: int = 0) -> pd.DatetimeIndex:
    start = pd.Timestamp(first) + pd.Timedelta(days=int(phase))
    end = pd.Timestamp(last)
    if end < start:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(start, end, freq=f"{CADENCE_DAYS}D", tz="UTC")


def closed_mask(starts: pd.DatetimeIndex, frontier: pd.Timestamp,
                horizon_days: int = HORIZON_DAYS) -> np.ndarray:
    return (starts + pd.Timedelta(days=horizon_days) + pd.Timedelta(hours=REPORT_LAG_HOURS)) <= pd.Timestamp(frontier)


def count_episodes(hits) -> int:
    h = np.asarray(hits, dtype=bool)
    if h.size == 0:
        return 0
    return int(np.sum(h & ~np.r_[False, h[:-1]]))


def attach_group_ids(full: pd.DataFrame, pool: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = full.copy()
    mapping = dict(zip(pool["event_id"].astype(str), pool["group_id"].astype(str)))
    ids = out["event_id"].astype(str).map(mapping)
    out["group_id"] = ids.where(ids.notna(), prefix + "|" + out["event_id"].astype(str))
    out["_in_box"] = in_box(out)
    return out


def nearest_partner(time, lon, lat, other: pd.DataFrame, max_km: float = 300.0,
                    max_days: float = 1.0) -> dict:
    if other.empty:
        return {"nearest_km": None, "nearest_dt_s": None, "nearest_mag": None, "nearest_id": None}
    o = other
    t = pd.to_datetime(o["observed_at"], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    tt = int(pd.Timestamp(time).timestamp())
    m = np.abs(t - tt) <= int(max_days * 86400)
    if not m.any():
        return {"nearest_km": None, "nearest_dt_s": None, "nearest_mag": None, "nearest_id": None}
    idx = np.flatnonzero(m)
    d = haversine_km(lon, lat, o["lon"].to_numpy(float)[idx], o["lat"].to_numpy(float)[idx])
    ok = d <= max_km
    if not ok.any():
        return {"nearest_km": None, "nearest_dt_s": None, "nearest_mag": None, "nearest_id": None}
    j = idx[np.flatnonzero(ok)[int(np.argmin(d[ok]))]]
    return {"nearest_km": float(haversine_km(lon, lat, np.array([o["lon"].iloc[int(j)]]),
                                             np.array([o["lat"].iloc[int(j)]]))[0]),
            "nearest_dt_s": float(abs(t[int(j)] - tt)),
            "nearest_mag": float(o["magnitude"].iloc[int(j)]),
            "nearest_id": str(o["event_id"].iloc[int(j)])}


# ----------------------------------------------------------------------- run
def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    sha = None
    try:
        import subprocess
        sha = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT,
                                      text=True).strip()
    except Exception:
        sha = "nogit"
    run_dir = OUT / "runs" / f"{started.strftime('%Y%m%dT%H%M%SZ')}-{sha}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log = Tee(run_dir / "execution.log")
    try:
        log.write(f"[{started.isoformat()}] {AUDIT_VERSION} run")
        protocol = load_protocol()
        log.write(f"protocol hash {protocol['declaration_hash']}")

        comcat_path = _latest(ROOT / "data" / "raw" / "usgs.comcat")
        geonet_path = _latest(ROOT / "data" / "raw" / "geonet.fdsn")
        versions_path = _latest(ROOT / "data" / "raw" / "usgs.comcat.versions")
        state = json.loads((ROOT / "data" / "raw" / "usgs.comcat" / "pull_state.json").read_text())
        comcat = _read(comcat_path)
        geonet = _read(geonet_path)
        versions = _read(versions_path)
        comcat_frontier = pd.Timestamp(state["queried_through"])
        geonet_frontier = pd.Timestamp(geonet["observed_at"].max())
        log.write(f"comcat frontier {iso(comcat_frontier)} rows {len(comcat)}; "
                  f"geonet last event {iso(geonet_frontier)} rows {len(geonet)}")

        # ---- dedup (catalogue-wide, magnitude-blind)
        comcat_ded, c_ded_stats = dedup_apply(comcat, "keep_max_magnitude")
        geonet_ded, g_ded_stats = dedup_apply(geonet, "keep_max_magnitude")
        log.write(f"dedup comcat {c_ded_stats['rows']}->{c_ded_stats['rows_after']} "
                  f"({c_ded_stats['components']} components); geonet {g_ded_stats['rows']}->"
                  f"{g_ded_stats['rows_after']} ({g_ded_stats['components']} components)")

        # ---- buffered modern pools, associated before any magnitude filter
        modern = pd.Timestamp(MODERN_START, tz="UTC")
        lo = modern - pd.Timedelta(days=3)
        c_pool = comcat_ded.loc[(in_box(comcat_ded, BUFFER_DEG)) &
                                (comcat_ded["observed_at"] >= lo)].reset_index(drop=True)
        g_pool = geonet_ded.loc[(in_box(geonet_ded, BUFFER_DEG)) &
                                (geonet_ded["observed_at"] >= lo)].reset_index(drop=True)
        pairs = associate(c_pool, g_pool)
        c_pool["group_id"], g_pool["group_id"] = assign_groups(c_pool, g_pool, pairs)
        tab = group_table(c_pool, g_pool, pairs)
        supp_c = suppressed_counterparts(c_pool, g_pool, pairs)
        supp_g = suppressed_counterparts(g_pool, c_pool, pairs)
        supp_map = {"comcat": {}, "geonet": {}}
        for _, r in supp_c.iterrows():
            supp_map["comcat"][str(c_pool["event_id"].iloc[int(r["i"])])] = {
                "id": str(g_pool["event_id"].iloc[int(r["j"])]), "dt_s": float(r["dt_s"]),
                "dist_km": float(r["dist_km"]), "mag": float(g_pool["magnitude"].iloc[int(r["j"])])}
        for _, r in supp_g.iterrows():
            supp_map["geonet"][str(g_pool["event_id"].iloc[int(r["i"])])] = {
                "id": str(c_pool["event_id"].iloc[int(r["j"])]), "dt_s": float(r["dt_s"]),
                "dist_km": float(r["dist_km"]), "mag": float(c_pool["magnitude"].iloc[int(r["j"])])}
        log.write(f"pools comcat {len(c_pool)} geonet {len(g_pool)}; pairs {len(pairs)} "
                  f"(A {int((pairs['tier']=='A').sum())}, B {int((pairs['tier']=='B').sum())}, "
                  f"C {int((pairs['tier']=='C').sum())}); groups {len(tab)}")

        # ---- robustness: looser/tighter gates (declared arms)
        gate_arms = {}
        for km in (50.0, 100.0, 200.0):
            arms = {"A": (60.0, km), "B": (180.0, km * 2), "C": (900.0, km * 4)}
            p2 = associate(c_pool.drop(columns=["group_id"]), g_pool.drop(columns=["group_id"]), tiers=arms)
            gate_arms[f"{int(km)}km"] = {"pairs": int(len(p2)),
                                         "tierA": int((p2["tier"] == "A").sum()) if len(p2) else 0}

        # ---- label frames (whole catalogue; parents from the declared start)
        comcat_f = attach_group_ids(comcat_ded, c_pool, "C")
        geonet_f = attach_group_ids(geonet_ded, g_pool, "N")
        matched_groups = set(g_pool["group_id"])
        g_extra = geonet_f.loc[~geonet_f["group_id"].isin(matched_groups)]
        union_f = pd.concat([comcat_f, g_extra], ignore_index=True)
        moment_mask = comcat_f["magnitude_type"].astype(str).str.lower().isin(MOMENT_TYPES)
        log.write(f"union frame {len(union_f)} rows (comcat {len(comcat_f)} + geonet-only {len(g_extra)})")

        coverage_end = min(comcat_frontier, geonet_frontier)
        starts = weekly_starts(modern, coverage_end, 0)
        closed_c = closed_mask(starts, comcat_frontier)
        closed_g = closed_mask(starts, geonet_frontier)
        closed_both = closed_c & closed_g
        log.write(f"windows {len(starts)}; closed comcat {int(closed_c.sum())} geonet "
                  f"{int(closed_g.sum())} both {int(closed_both.sum())}; "
                  f"last start {starts[-1].date()}")

        variants = {
            "T": (comcat_f, DECLARED_PARENT_START),
            "T_trunc": (comcat_f, MODERN_START),
            "G": (geonet_f, DECLARED_PARENT_START),
            "G_trunc": (geonet_f, MODERN_START),
            "U": (union_f, DECLARED_PARENT_START),
            "T_mw": (comcat_f.loc[moment_mask], DECLARED_PARENT_START),
        }
        label = {}
        for name, (frame, parent_start) in variants.items():
            mains = mainshocks(frame, prehistory_start=parent_start)
            modern_mains = mains.loc[pd.to_datetime(mains["observed_at"], utc=True) >= modern]
            hits = window_hits_from_mains(mains, starts)
            label[name] = {
                "mains_total": int(len(mains)),
                "mains_modern": int(len(modern_mains)),
                "mains": mains,
                "hits": hits,
                "groups": [window_groups(mains, s) for s in starts],
            }
            log.write(f"label {name}: mains {len(mains)} modern {len(modern_mains)} "
                      f"hits {int(hits.sum())}/{len(starts)}")

        # ---- rate table on the strict intersection of closed windows
        rates = {}
        for name in variants:
            h = label[name]["hits"][closed_both]
            n, k = int(len(h)), int(h.sum())
            rates[name] = {"n": n, "k": k, "rate": (k / n) if n else None,
                           "wilson": wilson_interval(k, n) if n else None,
                           "episodes": count_episodes(h)}
        # phase spread for the two catalogue labels
        phase_spread = {}
        for name in ("T", "G", "U"):
            rows = []
            for ph in range(7):
                st = weekly_starts(modern, coverage_end, ph)
                m = closed_mask(st, coverage_end)
                h = window_hits_from_mains(label[name]["mains"], st)[m]
                rows.append({"phase": ph, "n": int(len(h)), "k": int(h.sum()),
                             "rate": float(h.mean()) if len(h) else None})
            phase_spread[name] = rows

        # ---- prehistory ablation
        prehist = {}
        for cat, full_name, trunc_name in (("comcat", "T", "T_trunc"), ("geonet", "G", "G_trunc")):
            fm = label[full_name]["mains"]
            tm = label[trunc_name]["mains"]
            fset = set(fm.loc[pd.to_datetime(fm["observed_at"], utc=True) >= modern, "event_id"].astype(str))
            tset = set(tm.loc[pd.to_datetime(tm["observed_at"], utc=True) >= modern, "event_id"].astype(str))
            removed = sorted(fset - tset)   # aftershocks once the pre-2012 parent is visible
            added = sorted(tset - fset)
            prehist[cat] = {"full": len(fset), "truncated": len(tset),
                            "removed_by_prehistory": len(removed),
                            "added_by_prehistory": len(added),
                            "examples": removed[:10]}

        # ---- magnitude reconciliation
        pairs_ab = pairs.loc[pairs["tier"].isin(["A", "B"])].reset_index(drop=True)
        offsets = mag_offset_stats(pairs_ab, c_pool, g_pool)
        delta_all = robust_spread([float(c_pool["magnitude"].iloc[int(r["i"])] -
                                        float(g_pool["magnitude"].iloc[int(r["j"])]))
                                   for _, r in pairs_ab.iterrows()])
        band_rows = []
        for _, r in pairs_ab.iterrows():
            cm = float(c_pool["magnitude"].iloc[int(r["i"])])
            gm = float(g_pool["magnitude"].iloc[int(r["j"])])
            if NEAR_M5_LO <= cm <= NEAR_M5_HI or NEAR_M5_LO <= gm <= NEAR_M5_HI:
                band_rows.append({"comcat_id": str(c_pool["event_id"].iloc[int(r["i"])]),
                                  "geonet_id": str(g_pool["event_id"].iloc[int(r["j"])]),
                                  "comcat_mag": cm, "comcat_type": str(c_pool["magnitude_type"].iloc[int(r["i"])]).lower(),
                                  "geonet_mag": gm, "delta": cm - gm, "tier": r["tier"],
                                  "comcat_ge5": cm >= MAGNITUDE_FLOOR,
                                  "geonet_ge5": gm >= MAGNITUDE_FLOOR,
                                  "crosses_floor": (cm >= MAGNITUDE_FLOOR) != (gm >= MAGNITUDE_FLOOR)})
        band = pd.DataFrame(band_rows)
        type_offset = {r["comcat_type"]: float(r["median_delta"]) for _, r in offsets.iterrows()}
        if not band.empty:
            band["type_offset"] = band["comcat_type"].map(type_offset).fillna(0.0).astype(float)
            band["geonet_rescaled"] = band["geonet_mag"] + band["type_offset"]
            band["delta_minus_offset"] = band["delta"] - band["type_offset"]
            band["crosses_after_rescale"] = ((band["comcat_mag"] >= MAGNITUDE_FLOOR)
                                             != (band["geonet_rescaled"] >= MAGNITUDE_FLOOR))
            band["offset_explains_crossing"] = (band["crosses_floor"]
                                                & ~band["crosses_after_rescale"])
        band_summary = {
            "n_pairs_in_band": int(len(band)),
            "n_crossing": int(band["crosses_floor"].sum()) if len(band) else 0,
            "n_comcat_ge5_geonet_lt5": int(((band["comcat_ge5"]) & (~band["geonet_ge5"])).sum()) if len(band) else 0,
            "n_geonet_ge5_comcat_lt5": int(((band["geonet_ge5"]) & (~band["comcat_ge5"])).sum()) if len(band) else 0,
            "n_both_ge5": int((band["comcat_ge5"] & band["geonet_ge5"]).sum()) if len(band) else 0,
            "n_abs_delta_gt_0p3": int((band["delta"].abs() > 0.3).sum()) if len(band) else 0,
            "n_offset_explains_crossing": int(band["offset_explains_crossing"].sum()) if len(band) else 0,
            "n_crossings_after_rescale": int(band["crosses_after_rescale"].sum()) if len(band) else 0,
            "delta_summary": robust_spread(band["delta"]) if len(band) else {"n": 0},
        }

        # ---- M5 decomposition in both directions
        dec_c = decompose_m5(tab, "comcat")
        dec_g = decompose_m5(tab, "geonet")
        state_counts = tab["state"].value_counts().to_dict()

        # ---- flips between the target and the alternatives
        flips = {}
        for alt in ("G", "U", "T_mw"):
            ft = flip_table(label["T"]["hits"][closed_both], label[alt]["hits"][closed_both],
                            [g for g, ok in zip(label["T"]["groups"], closed_both) if ok],
                            [g for g, ok in zip(label[alt]["groups"], closed_both) if ok],
                            tab, starts[closed_both])
            flips[alt] = ft
        flip_summary = {}
        for alt, ft in flips.items():
            if ft.empty:
                flip_summary[alt] = {"n": 0}
                continue
            causes = {}
            for _, r in ft.iterrows():
                key = r["direction"] + ":" + (",".join(r["driving_states"]) or "unknown")
                causes[key] = causes.get(key, 0) + 1
            flip_summary[alt] = {
                "n": int(len(ft)),
                "comcat_only": int((ft["direction"] == "comcat_only").sum()),
                "geonet_only": int((ft["direction"] == "geonet_only").sum()),
                "causes": causes,
            }

        # ---- exclusions ledger (M5+ line crossings, absences, boundary)
        ledger = []
        for _, r in tab.iterrows():
            for cat, other in (("comcat", "geonet"), ("geonet", "comcat")):
                mag = r.get(f"{cat}_mag")
                if pd.isna(mag) or float(mag) < MAGNITUDE_FLOOR or not bool(r.get(f"{cat}_in_box", False)):
                    continue
                om = r.get(f"{other}_mag")
                if not pd.isna(om) and bool(r.get(f"{other}_in_box", False)) and float(om) >= MAGNITUDE_FLOOR:
                    continue  # concordant
                row = {
                    "catalogue": cat,
                    "event_id": r.get(f"{cat}_event_id"),
                    "time": r.get(f"{cat}_time"),
                    "mag": float(mag),
                    "mag_type": r.get(f"{cat}_type"),
                    "state": r["state"],
                    "tier": r.get("tier"),
                    "ambiguous": bool(r.get("ambiguous", False)),
                    "other_id": r.get(f"{other}_event_id"),
                    "other_mag": (float(om) if not pd.isna(om) else None),
                    "other_in_box": bool(r.get(f"{other}_in_box", False)) if not pd.isna(om) else None,
                    "dt_s": r.get("dt_s"),
                    "dist_km": r.get("dist_km"),
                }
                sup = supp_map[cat].get(str(row["event_id"]))
                row["suppressed_candidate_id"] = sup["id"] if sup else None
                row["suppressed_dt_s"] = sup["dt_s"] if sup else None
                row["suppressed_km"] = sup["dist_km"] if sup else None
                row["suppressed_mag"] = sup["mag"] if sup else None
                if pd.isna(om) or not bool(r.get(f"{other}_in_box", False)):
                    near = nearest_partner(row["time"], float(r.get(f"{cat}_lon")), float(r.get(f"{cat}_lat")),
                                           g_pool if other == "geonet" else c_pool)
                    row.update(near)
                ledger.append(row)
        ledger_df = pd.DataFrame(ledger)

        absence_split = {}
        for cat in ("comcat", "geonet"):
            sub = ledger_df.loc[(ledger_df["catalogue"] == cat) & (ledger_df["state"] == f"{cat}_only")]
            absence_split[cat] = {
                "n": int(len(sub)),
                "no_candidate": int(sub["suppressed_candidate_id"].isna().sum()),
                "candidate_consumed": int(sub["suppressed_candidate_id"].notna().sum()),
            }

        pair_view = pd.DataFrame([{
            "comcat_id": str(c_pool["event_id"].iloc[int(r["i"])]),
            "geonet_id": str(g_pool["event_id"].iloc[int(r["j"])]),
            "comcat_mag": float(c_pool["magnitude"].iloc[int(r["i"])]),
            "geonet_mag": float(g_pool["magnitude"].iloc[int(r["j"])]),
            "dist_km": float(r["dist_km"]), "dt_s": float(r["dt_s"]),
            "tier": r["tier"], "ambiguous": bool(r["ambiguous"]),
        } for _, r in pairs.iterrows()])
        both_m5 = pair_view.loc[(pair_view["comcat_mag"] >= MAGNITUDE_FLOOR)
                                & (pair_view["geonet_mag"] >= MAGNITUDE_FLOOR)]
        unadjudicated = {
            "ambiguous_pairs": pair_view.loc[pair_view["ambiguous"], ["comcat_id", "geonet_id", "dist_km", "dt_s"]].to_dict("records"),
            "tier_c_pairs": pair_view.loc[pair_view["tier"] == "C", ["comcat_id", "geonet_id", "comcat_mag", "geonet_mag", "dist_km", "dt_s"]].to_dict("records"),
            "m5_pairs_gt_50km": both_m5.loc[both_m5["dist_km"] > 50.0, ["comcat_id", "geonet_id", "comcat_mag", "geonet_mag", "dist_km", "dt_s", "tier"]].to_dict("records"),
            "absence_candidate_consumed": int(sum(v["candidate_consumed"] for v in absence_split.values())),
        }

        # ---- duplicate audit detail (M5 relevant)
        dup_detail = []
        for cat, frame, ded in (("comcat", comcat, comcat_ded), ("geonet", geonet, geonet_ded)):
            comp = dedup_components(frame)
            rows_ = []
            for c in np.unique(comp[comp >= 0]):
                idx = np.flatnonzero(comp == c)
                mags = frame["magnitude"].to_numpy(float)[idx]
                if mags.max() < NEAR_M5_LO:
                    continue
                rows_.append({"catalogue": cat, "n_rows": int(len(idx)),
                              "max_mag": float(mags.max()), "min_mag": float(mags.min()),
                              "ids": [str(frame["event_id"].iloc[int(i)]) for i in idx],
                              "times": [iso(frame["observed_at"].iloc[int(i)]) for i in idx],
                              "max_dt_s": float((pd.to_datetime(frame["observed_at"].iloc[idx], utc=True)
                                                 .max() - pd.to_datetime(frame["observed_at"].iloc[idx], utc=True)
                                                 .min()).total_seconds())})
            dup_detail.extend(rows_)

        # ---- maturity
        lag_stats = {}
        for cat, frame in (("comcat", comcat), ("geonet", geonet)):
            x = frame.loc[in_box(frame) & (frame["observed_at"] >= modern) & (frame["magnitude"] >= MAGNITUDE_FLOOR)]
            lag = (x["available_at"] - x["observed_at"]).dt.total_seconds() / 3600.0
            lag_stats[cat] = {"n_m5_in_box": int(len(x)),
                              "median_lag_h": float(lag.median()) if len(x) else None,
                              "frac_gt_24h": float((lag > 24).mean()) if len(x) else None,
                              "frac_gt_48h": float((lag > 48).mean()) if len(x) else None,
                              "max_lag_h": float(lag.max()) if len(x) else None}
        maturity = {
            "comcat_frontier": iso(comcat_frontier),
            "geonet_last_event": iso(geonet_frontier),
            "geonet_file_mtime": datetime.fromtimestamp(geonet_path.stat().st_mtime, tz=timezone.utc).isoformat(),
            "cross_frontier": iso(coverage_end),
            "windows_total": int(len(starts)),
            "windows_closed_comcat": int(closed_c.sum()),
            "windows_closed_geonet": int(closed_g.sum()),
            "windows_closed_both": int(closed_both.sum()),
            "windows_open_dropped": int((~closed_both).sum()),
            "availability_lag": lag_stats,
            "available_at_is_modelled": True,
        }

        # ---- versions (deleted / revised ComCat solutions in the modern box)
        vb = versions.loc[in_box(versions) & (versions["observed_at"] >= modern)]
        final_status = vb.sort_values("version_at").groupby("event_id")["status"].last() if len(vb) else pd.Series(dtype=object)
        versions_summary = {
            "rows": int(len(vb)),
            "events": int(vb["event_id"].nunique()) if len(vb) else 0,
            "status_rows": vb["status"].value_counts().to_dict() if len(vb) else {},
            "final_deleted_events": int((final_status == "deleted").sum()) if len(final_status) else 0,
            "n_events_with_multiple_versions": int((vb.groupby("event_id").size() > 1).sum()) if len(vb) else 0,
        }

        # ---- dedup sensitivity: label rates on the raw catalogues
        raw_c = comcat.copy()
        raw_c["group_id"] = "C|" + raw_c["event_id"].astype(str)
        raw_g = geonet.copy()
        raw_g["group_id"] = "N|" + raw_g["event_id"].astype(str)
        dedup_arms = {}
        for name, frame in (("T_raw", raw_c), ("G_raw", raw_g)):
            m = mainshocks(frame, prehistory_start=DECLARED_PARENT_START)
            h = window_hits_from_mains(m, starts)[closed_both]
            dedup_arms[name] = {
                "mains_modern": int((pd.to_datetime(m["observed_at"], utc=True) >= modern).sum()),
                "n": int(len(h)), "k": int(h.sum()),
                "rate": float(h.mean()) if len(h) else None,
            }
        dedup_removed_m5 = {}
        for cat, raw, ded in (("comcat", comcat, comcat_ded), ("geonet", geonet, geonet_ded)):
            kept = set(ded["event_id"].astype(str))
            lost = raw.loc[~raw["event_id"].astype(str).isin(kept)]
            lost = lost.loc[in_box(lost) & (lost["observed_at"] >= modern)
                            & (lost["magnitude"] >= MAGNITUDE_FLOOR)]
            dedup_removed_m5[cat] = int(len(lost))

        # ---- how far a pre-2012 parent can reach into the modern era
        sys.path.insert(0, str(ROOT / "src"))
        from eqpred.eval.decluster import uhrhammer_days
        pre = comcat_f.loc[(pd.to_datetime(comcat_f["observed_at"], utc=True) < modern)
                           & (comcat_f["magnitude"] >= MAGNITUDE_FLOOR)
                           & in_box(comcat_f, BUFFER_DEG)]
        if len(pre):
            reach = (pd.to_datetime(pre["observed_at"], utc=True)
                     + pd.to_timedelta(uhrhammer_days(pre["magnitude"].to_numpy(float)), unit="D"))
            prehistory_reach = {"n_pre2012_parents": int(len(pre)),
                                "latest_parent": iso(pd.to_datetime(pre["observed_at"], utc=True).max()),
                                "max_reach_end": iso(reach.max()),
                                "binds_into_modern": bool(reach.max() >= modern)}
        else:
            prehistory_reach = {"n_pre2012_parents": 0, "binds_into_modern": False}

        # ---- why the union does or does not add positives
        u_ids = set(label["U"]["mains"]["event_id"].astype(str))
        g_only_m5 = tab.loc[(tab["state"] == "geonet_only") & tab["geonet_in_box"].astype(bool)
                            & (pd.to_numeric(tab["geonet_mag"], errors="coerce") >= MAGNITUDE_FLOOR)]
        g_only_ids = [str(x) for x in g_only_m5["geonet_event_id"]]
        union_absorption = {
            "geonet_only_m5": int(len(g_only_ids)),
            "absorbed_as_aftershock": int(sum(1 for e in g_only_ids if e not in u_ids)),
            "promoted_as_main": int(sum(1 for e in g_only_ids if e in u_ids)),
            "ids": g_only_ids,
        }

        # ---- write artifacts
        summary = {
            "audit_version": AUDIT_VERSION,
            "declaration_hash": protocol["declaration_hash"],
            "started_utc": iso(started),
            "git_sha": sha,
            "inputs": {
                "comcat": {"path": str(comcat_path.relative_to(ROOT)), "sha256": sha256_file(comcat_path),
                           "bytes": comcat_path.stat().st_size, "rows": int(len(comcat))},
                "geonet": {"path": str(geonet_path.relative_to(ROOT)), "sha256": sha256_file(geonet_path),
                           "bytes": geonet_path.stat().st_size, "rows": int(len(geonet))},
                "versions": {"path": str(versions_path.relative_to(ROOT)), "sha256": sha256_file(versions_path),
                             "bytes": versions_path.stat().st_size, "rows": int(len(versions))},
            },
            "pools": {
                "comcat_buffered_modern": int(len(c_pool)),
                "geonet_buffered_modern": int(len(g_pool)),
                "comcat_in_box_modern": int((in_box(c_pool) & (c_pool["observed_at"] >= modern)).sum()),
                "geonet_in_box_modern": int((in_box(g_pool) & (g_pool["observed_at"] >= modern)).sum()),
                "groups": int(len(tab)),
            },
            "dedup": {"comcat": c_ded_stats, "geonet": g_ded_stats,
                      "m5_relevant_components": dup_detail},
            "association": {
                "pairs": int(len(pairs)),
                "tiers": pairs["tier"].value_counts().to_dict() if len(pairs) else {},
                "ambiguous_pairs": int(pairs["ambiguous"].sum()) if len(pairs) else 0,
                "median_dt_s": float(pairs["dt_s"].median()) if len(pairs) else None,
                "median_km": float(pairs["dist_km"].median()) if len(pairs) else None,
                "gate_arms": gate_arms,
            },
            "groups": {"states": {str(k): int(v) for k, v in state_counts.items()},
                       "boundary": int((tab["state"] == "boundary").sum()),
                       "ambiguous": int(tab["ambiguous"].sum())},
            "m5_decomposition": {"comcat": dec_c, "geonet": dec_g,
                                 "absence_split": absence_split},
            "unadjudicated": {
                "n_ambiguous_pairs": len(unadjudicated["ambiguous_pairs"]),
                "n_tier_c_pairs": len(unadjudicated["tier_c_pairs"]),
                "n_m5_pairs_gt_50km": len(unadjudicated["m5_pairs_gt_50km"]),
                "n_absence_candidate_consumed": unadjudicated["absence_candidate_consumed"],
                "details": unadjudicated,
            },
            "dedup_sensitivity": {"arms": dedup_arms, "in_box_modern_m5_removed": dedup_removed_m5},
            "prehistory_reach": prehistory_reach,
            "union_absorption": union_absorption,
            "magnitude_reconciliation": {"offsets": offsets.to_dict("records"),
                                         "overall_delta": delta_all,
                                         "near_m5": band_summary},
            "rates_closed_windows": rates,
            "phase_spread": phase_spread,
            "prehistory": prehist,
            "flips": flip_summary,
            "maturity": maturity,
            "versions": versions_summary,
            "ledger_rows": int(len(ledger_df)),
        }
        summary = jsonable(summary)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tab.to_csv(run_dir / "groups.csv", index=False)
        pairs.to_csv(run_dir / "pairs.csv", index=False)
        ledger_df.to_csv(run_dir / "exclusions.csv", index=False)
        if not band.empty:
            band.to_csv(run_dir / "near_m5_pairs.csv", index=False)
        for alt, ft in flips.items():
            ft.to_csv(run_dir / f"flips_T_vs_{alt}.csv", index=False)
        pd.DataFrame([{"window_start": s, **{k: bool(label[k]["hits"][i]) for k in variants}}
                      for i, s in enumerate(starts)]).to_csv(run_dir / "window_labels.csv", index=False)

        # ---- human summary
        md = [
            f"# Hikurangi-7 label adjudication — {AUDIT_VERSION}",
            "",
            f"run {started.isoformat()}  git {sha}  protocol {protocol['declaration_hash'][:16]}",
            "",
            "## Pools (modern = 2012-01-01 onward, box + 1.0 deg)",
            f"- ComCat rows in buffer: {len(c_pool)}; GeoNet rows: {len(g_pool)}",
            f"- pairs {len(pairs)} (tiers {summary['association']['tiers']}), ambiguous {summary['association']['ambiguous_pairs']}",
            f"- groups {len(tab)} with states {summary['groups']['states']}",
            "",
            "## M5+ decomposition",
            f"- ComCat M5+ in box: {dec_c}",
            f"- GeoNet M5+ in box: {dec_g}",
            f"- absence split: {absence_split}",
            f"- unadjudicated: ambiguous pairs {len(unadjudicated['ambiguous_pairs'])}, "
            f"tier C {len(unadjudicated['tier_c_pairs'])}, M5 pairs >50 km "
            f"{len(unadjudicated['m5_pairs_gt_50km'])}, absence with consumed candidate "
            f"{unadjudicated['absence_candidate_consumed']}",
            "",
            "## Closed-window rates (strict intersection)",
        ]
        for name, r in rates.items():
            md.append(f"- {name}: {r['k']}/{r['n']} = {r['rate']:.4f} "
                      f"[{r['wilson'][0]:.4f}, {r['wilson'][1]:.4f}], episodes {r['episodes']}")
        md += ["", "## Flips vs target"]
        for alt, f in flip_summary.items():
            md.append(f"- T vs {alt}: {f}")
        md += ["", "## Dedup sensitivity (raw catalogues, no dedup)"]
        for name, r in dedup_arms.items():
            md.append(f"- {name}: {r['k']}/{r['n']} = {r['rate']:.4f}; modern mains {r['mains_modern']}")
        md.append(f"- in-box modern M5+ removed by dedup: {dedup_removed_m5}")
        md.append(f"- union: {union_absorption}")
        md += ["", "## Prehistory ablation"]
        for cat, p in prehist.items():
            md.append(f"- {cat}: modern mains {p['full']} full vs {p['truncated']} truncated; "
                      f"{p['removed_by_prehistory']} removed by pre-2012 parents")
        md.append(f"- pre-2012 parents: {prehistory_reach}")
        md += ["", "## Magnitude offsets (ComCat minus GeoNet, tier A/B)"]
        for r in summary["magnitude_reconciliation"]["offsets"]:
            md.append(f"- {r['comcat_type']}: n={r['n']} median {r['median_delta']:+.2f} "
                      f"[{r['p05_delta']:+.2f}, {r['p95_delta']:+.2f}]")
        md += ["", f"near-M5 band: {band_summary}"]
        (run_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

        manifest = {
            "audit_version": AUDIT_VERSION,
            "started_utc": iso(started),
            "git_branch": _git_branch(),
            "git_sha": sha,
            "python": sys.version,
            "protocol": {"path": str(PROTOCOL.relative_to(ROOT)),
                         "sha256": sha256_file(PROTOCOL),
                         "declaration_hash": protocol["declaration_hash"]},
            "script": {"path": str(Path(__file__).relative_to(ROOT)),
                       "sha256": sha256_file(Path(__file__))},
            "inputs": summary["inputs"],
            "network_used": False,
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        checks = {}
        for f in sorted(run_dir.iterdir()):
            if f.name == "checksums.json":
                continue
            checks[f.name] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
        (run_dir / "checksums.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
        with (OUT / "index.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"run": run_dir.name, "started_utc": iso(started),
                                 "protocol_hash": protocol["declaration_hash"],
                                 "git_sha": sha}) + "\n")
        log.write(f"wrote {run_dir}")
        return summary
    finally:
        log.close()


def _git_branch() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit-protocol", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.emit_protocol:
        emit_protocol(force=args.force)
    if args.run:
        run()


if __name__ == "__main__":
    main()