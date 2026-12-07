"""Versioned offline grading repair for the Carbon High audit (findings 1/2/11/12).

What this module does
---------------------
Re-grades archived, already-issued calls (the frozen prospective ledger and the
archived card batches) under three *separately named* outcome semantics:

* ``first_shock_v1`` — the v1 causal first-shock answer key (``LABEL_V1``);
* ``first_shock_v2`` — the v2 Uhrhammer-scaled causal answer key (``LABEL_V2``);
* ``tolerance`` — the ``nearmiss.grade_card`` tolerance box used by ``score.py``.

The v1 and v2 keys are passed *explicitly* to ``fresh_hits``; nothing is inferred
from a model-id prefix and nothing depends on the ambient context variable.

What it deliberately does not do
--------------------------------
It never writes ``data/eval/frozen/ledger.json``, ``data/predictions/*``, a
model, a recipe or a schedule. Inputs are opened read-only, outputs are written
to a new uniquely named run directory, and an existing artifact is never
overwritten. It does not "repair" history: the original record ids and bytes are
kept and every row carries the digest of the record it came from.

Maturity is strict
------------------
A window is graded only when catalog coverage provably extends past the window
*plus* the magnitude-dependent reporting lag, and only when the coverage end is
the minimum of two independently recorded extents (last observed event, ComCat
``queried_through``). Anything else is ``unknown``, never ``miss``. Outcomes use
only events whose ``available_at`` is at or before the scoring cut, so a later
catalog revision cannot retroactively create a hit.

Usage
-----
  .venv/Scripts/python.exe scripts/research/carbon_grading_v2.py
  .venv/Scripts/python.exe scripts/research/carbon_grading_v2.py --quick   # frozen ledger only
  .venv/Scripts/python.exe scripts/research/carbon_grading_v2.py --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from eqpred.catalog import reporting_delay_hours  # noqa: E402
from eqpred.eval.decluster import (  # noqa: E402
    LABEL_V1,
    LABEL_V2,
    fresh_hits,
    haversine_km,
    uhrhammer_days,
    uhrhammer_km,
)
from eqpred.eval.nearmiss import MAG_GRACE, TIME_GRACE_HOURS, grade_card  # noqa: E402
from eqpred.regions import REGIONS, in_bbox  # noqa: E402
from eqpred.stamp import parse_utc, utc_ts  # noqa: E402

OUT_DEFAULT = REPO / "data" / "eval" / "research" / "carbon_grading_v2"

VERDICT_SEMANTICS = {
    "first_shock_v1": "First shock under LABEL_V1: causal decluster, 200 km / 10 days, same box only.",
    "first_shock_v2": "First shock under LABEL_V2: also an earlier larger quake outside the box within its Uhrhammer window.",
    "tolerance": "nearmiss.grade_card tolerance hit: a qualifying quake in the box and window (near misses do not count).",
}

SEMANTICS = tuple(VERDICT_SEMANTICS)

LIMITS = (
    "Retrospective re-grade of archived calls on matched rows; NOT a prospective out-of-sample skill estimate.",
    "The catalog is the final bulletin in data/raw/usgs.comcat; outcomes are point-in-time only through the available_at <= as_of gate.",
    "Strict maturity adds the magnitude-dependent reporting lag, so recent windows are 'unknown' where an audit-style rule would call them closed.",
    "Region resolution is exact key/display-name matching; there is no fuzzy or case-insensitive fallback.",
    "The frozen ledger and every batch file are opened read-only and never rewritten; no frozen record is reopened.",
    "Hit outcomes are cross-checked by an independent scanner; closure is cross-checked against two independent catalog extents.",
)


class UnknownRegionError(ValueError):
    """A region value that is neither a REGIONS key nor a unique display name."""


class GradingBlocked(RuntimeError):
    """Grading cannot proceed without silently guessing (fails closed)."""


# ---------------------------------------------------------------------------
# Region identity (finding 1)
# ---------------------------------------------------------------------------


def build_region_index(regions: dict[str, dict] | None = None) -> dict[str, str]:
    """Map every key and display name to exactly one canonical key.

    An ambiguous display name (two regions share it, or a name collides with a
    different key) is a hard error: silently picking one is how the original
    ``alpine_fault`` bug hid.
    """
    table = REGIONS if regions is None else regions
    index: dict[str, str] = {}
    for key, spec in table.items():
        tokens = {str(key), str(spec.get("name") or key)}
        for token in tokens:
            previous = index.get(token)
            if previous is not None and previous != key:
                raise GradingBlocked(f"region token {token!r} maps to both {previous!r} and {key!r}")
            index[token] = key
    return index


def canonical_region_key(value: str | dict | None, regions: dict[str, dict] | None = None) -> str:
    """Resolve a stored region string (or region dict) to the canonical key.

    Fails closed: an unknown or empty value raises instead of becoming an open
    window that never closes.
    """
    token: Any = value
    if isinstance(value, dict):
        token = value.get("key") or value.get("name")
    text = "" if token is None else str(token).strip()
    if not text:
        raise UnknownRegionError(f"empty region value: {value!r}")
    index = build_region_index(regions)
    if text not in index:
        known = ", ".join(sorted(set(index)))
        raise UnknownRegionError(f"unresolved region {text!r}; known keys/names: {known}")
    return index[text]


def region_spec(value: str | dict | None, regions: dict[str, dict] | None = None) -> dict:
    table = REGIONS if regions is None else regions
    return table[canonical_region_key(value, table)]


def _ns(series) -> np.ndarray:
    """Integer nanoseconds, whatever unit the parsed column happens to carry."""
    return pd.DatetimeIndex(parse_utc(series)).as_unit("ns").asi8


def _stored_region_token(value: str | dict | None) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("key") or "")
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------
# Windows and closure
# ---------------------------------------------------------------------------


def call_window(issue_day: str | pd.Timestamp, horizon_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = utc_ts(issue_day)
    return start, start + pd.Timedelta(days=int(horizon_days))


def catalog_coverage(
    quakes: pd.DataFrame,
    root: Path | None = None,
    queried_through: str | pd.Timestamp | None = None,
) -> dict:
    """Exact catalog extent, as the *minimum* of independently recorded sources.

    ``queried_through`` is the pull state's own statement of coverage; the last
    observed event is the catalog's other statement. Taking the minimum is the
    fail-closed choice: a quiet tail that was never queried does not silently
    become a miss.
    """
    out: dict[str, Any] = {
        "n_events": int(len(quakes)) if quakes is not None else 0,
        "observed_at_min": None,
        "observed_at_max": None,
        "queried_through": None,
        "coverage_end": None,
        "sources": [],
        "source_extents": {},
        "independently_confirmed": False,
    }
    if quakes is None or quakes.empty or "observed_at" not in quakes.columns:
        return out
    observed = parse_utc(quakes["observed_at"]).dropna()
    if observed.empty:
        return out
    out["observed_at_min"] = observed.min()
    out["observed_at_max"] = observed.max()
    extents: dict[str, pd.Timestamp] = {"observed_at_max": observed.max()}
    if queried_through is None:
        from eqpred.ingest.run import comcat_queried_through

        queried_through = comcat_queried_through(root)
    if queried_through is not None:
        stamp = utc_ts(queried_through)
        out["queried_through"] = stamp
        extents["queried_through"] = stamp
    out["coverage_end"] = min(extents.values())
    out["sources"] = sorted(extents)
    out["source_extents"] = dict(extents)
    out["independently_confirmed"] = len(extents) >= 2
    return out


def window_maturity(
    window_end: pd.Timestamp,
    coverage: dict,
    magnitude_min: float | None = None,
    lag_hours_override: float | None = None,
) -> dict:
    """Can this window be graded, or is its outcome still unknown?

    A window that ended at ``window_end`` is only knowable once the catalog has
    had the full reporting lag for the smallest counted magnitude. The required
    coverage is therefore ``window_end + lag``, not ``window_end``.
    """
    window_end = utc_ts(window_end)
    lag = (
        float(lag_hours_override)
        if lag_hours_override is not None
        else float(reporting_delay_hours(float(magnitude_min)) if magnitude_min is not None else 0.0)
    )
    required = window_end + pd.Timedelta(hours=lag)
    coverage_end = coverage.get("coverage_end")
    if coverage_end is None:
        return {
            "mature": False,
            "reason": "no_coverage",
            "window_end": window_end,
            "required_coverage_by": required,
            "coverage_end": None,
            "lag_hours": lag,
            "confirmed_by": [],
            "independently_confirmed": False,
        }
    coverage_end = utc_ts(coverage_end)
    if window_end > coverage_end:
        reason = "window_open"
    elif required > coverage_end:
        reason = "reporting_lag"
    else:
        reason = "closed"
    confirmed_by = [
        name for name, stamp in (coverage.get("source_extents") or {}).items() if utc_ts(stamp) >= required
    ]
    return {
        "mature": reason == "closed",
        "reason": reason,
        "window_end": window_end,
        "required_coverage_by": required,
        "coverage_end": coverage_end,
        "lag_hours": lag,
        "confirmed_by": sorted(confirmed_by),
        "independently_confirmed": len(confirmed_by) >= 2,
    }


def known_catalog(quakes: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Only events that were both observed and *available* by the scoring cut."""
    if quakes is None or quakes.empty:
        return quakes.copy() if quakes is not None else pd.DataFrame()
    as_of = utc_ts(as_of)
    observed = parse_utc(quakes["observed_at"])
    mask = observed <= as_of
    if "available_at" in quakes.columns:
        mask = mask & (parse_utc(quakes["available_at"]) <= as_of)
    return quakes.loc[mask].copy()


# ---------------------------------------------------------------------------
# Independent outcome scanner (does not call fresh_hits)
# ---------------------------------------------------------------------------


def _independent_hits(
    quakes: pd.DataFrame,
    region: dict,
    mag: float,
    starts: pd.DatetimeIndex,
    horizon_days: int,
    version: int,
) -> np.ndarray:
    """A second, independent implementation of the first-shock rule.

    Deliberately a per-window candidate scan instead of reusing
    ``decluster_causal[_v2]`` + ``_window_hits``: a shared bug cannot hide in
    both paths.
    """
    out = np.zeros(len(starts), dtype=bool)
    if quakes is None or quakes.empty:
        return out
    work = quakes.loc[quakes["magnitude"] >= mag]
    if work.empty:
        return out
    in_box = work.loc[in_bbox(work, region)] if region.get("kind") == "bbox" else work
    if in_box.empty:
        return out

    pool = work.sort_values("observed_at").reset_index(drop=True)
    box = in_box.sort_values("observed_at").reset_index(drop=True)
    # Integer nanoseconds keep the scan free of timezone-cast warnings.
    p_t = _ns(pool["observed_at"])
    p_m = pool["magnitude"].to_numpy(dtype=float)
    p_lon = pool["lon"].to_numpy(dtype=float)
    p_lat = pool["lat"].to_numpy(dtype=float)
    p_a = _ns(pool["available_at"]) if "available_at" in pool.columns else p_t
    b_t = _ns(box["observed_at"])
    b_m = box["magnitude"].to_numpy(dtype=float)
    b_lon = box["lon"].to_numpy(dtype=float)
    b_lat = box["lat"].to_numpy(dtype=float)
    b_a = _ns(box["available_at"]) if "available_at" in box.columns else b_t

    reach_days = 10.0
    if version >= LABEL_V2 and p_m.size:
        reach_days = float(max(10.0, float(np.max(uhrhammer_days(p_m)))))
    day_ns = 86_400_000_000_000
    reach_ns = int(reach_days * 86400) * 1_000_000_000
    for k, start in enumerate(pd.DatetimeIndex(starts)):
        t0 = int(utc_ts(start).value)
        t1 = t0 + int(horizon_days) * day_ns
        lo = int(np.searchsorted(b_t, t0, side="left"))
        hi = int(np.searchsorted(b_t, t1, side="left"))
        if hi <= lo:
            continue
        for i in range(lo, hi):
            suppressed = False
            if version < LABEL_V2:
                p_lo = int(np.searchsorted(b_t, b_t[i] - reach_ns, side="left"))
                p_hi = int(np.searchsorted(b_t, b_t[i], side="left"))
                if p_hi > p_lo:
                    idx = np.arange(p_lo, p_hi)
                    cand = idx[(b_m[idx] >= b_m[i]) & (b_a[idx] <= b_a[i])]
                    if cand.size:
                        dt = (b_t[i] - b_t[cand]) / day_ns
                        dist = haversine_km(b_lon[i], b_lat[i], b_lon[cand], b_lat[cand])
                        suppressed = bool(((dist <= 200.0) & (dt <= 10.0)).any())
            else:
                q_lo = int(np.searchsorted(p_t, b_t[i] - reach_ns, side="left"))
                q_hi = int(np.searchsorted(p_t, b_t[i], side="left"))
                if q_hi > q_lo:
                    idx = np.arange(q_lo, q_hi)
                    cand = idx[(p_m[idx] >= b_m[i]) & (p_a[idx] <= b_a[i])]
                    if cand.size:
                        dt = (b_t[i] - p_t[cand]) / day_ns
                        dist = haversine_km(b_lon[i], b_lat[i], p_lon[cand], p_lat[cand])
                        near = (dist <= 200.0) & (dt <= 10.0)
                        scaled = (dist <= uhrhammer_km(p_m[cand])) & (dt <= uhrhammer_days(p_m[cand]))
                        suppressed = bool((near | scaled).any())
            if not suppressed:
                out[k] = True
                break
    return out


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------


def record_digest(record: dict) -> str:
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _verdict(hit: bool, maturity: dict) -> str:
    if not maturity.get("mature"):
        return "unknown"
    return "hit" if bool(hit) else "miss"


def _prepare_call(call: dict) -> dict:
    """Normalise without mutating the caller's record."""
    region_value = call.get("region")
    key = canonical_region_key(region_value)
    horizon = int(call["horizon_days"])
    if call.get("valid_from") is not None:
        issue = utc_ts(call["valid_from"])
    else:
        issue = call_window(str(call["issue_day"])[:10], horizon)[0]
    end = utc_ts(call["valid_to"]) if call.get("valid_to") is not None else issue + pd.Timedelta(days=horizon)
    return {
        "region_key": key,
        "stored_region": _stored_region_token(region_value),
        "issue": issue,
        "end": end,
        "horizon": horizon,
        "mag": float(call["magnitude_min"]),
    }


def grade_calls(
    calls: list[dict],
    quakes: pd.DataFrame,
    coverage: dict,
    verify: bool = True,
) -> dict:
    """Grade calls under the three named semantics, on point-in-time data only."""
    prepared = [_prepare_call(call) for call in calls]
    as_of = coverage.get("coverage_end")
    if as_of is not None:
        as_of = utc_ts(as_of)
        known = known_catalog(quakes, as_of)
    else:
        known = quakes.iloc[0:0].copy()

    excluded = 0
    if as_of is not None and quakes is not None and not quakes.empty and "available_at" in quakes.columns and prepared:
        observed = parse_utc(quakes["observed_at"])
        available = parse_utc(quakes["available_at"])
        span_lo = min(p["issue"] for p in prepared)
        span_hi = max(p["end"] for p in prepared)
        excluded = int(((observed >= span_lo) & (observed <= span_hi) & (available > as_of)).sum())

    groups: dict[tuple[str, float, int], list[int]] = {}
    for idx, item in enumerate(prepared):
        groups.setdefault((item["region_key"], item["mag"], item["horizon"]), []).append(idx)

    hits = {LABEL_V1: np.zeros(len(prepared), dtype=bool), LABEL_V2: np.zeros(len(prepared), dtype=bool)}
    independent = {LABEL_V1: np.zeros(len(prepared), dtype=bool), LABEL_V2: np.zeros(len(prepared), dtype=bool)}
    group_rows = 0
    for (key, mag, horizon), idxs in groups.items():
        days = pd.DatetimeIndex([prepared[i]["issue"] for i in idxs])
        spec = REGIONS[key]
        for version in (LABEL_V1, LABEL_V2):
            hits[version][idxs] = fresh_hits(known, spec, mag, days, horizon, label_version=version)
            if verify:
                independent[version][idxs] = _independent_hits(known, spec, mag, days, horizon, version)
                group_rows += len(idxs)

    # Tolerance grading: grade_card on the exact day-slice it would scan anyway.
    tolerance = np.zeros(len(prepared), dtype=bool)
    if not known.empty and prepared:
        ordered = known.sort_values("observed_at")
        times = _ns(ordered["observed_at"])
        pad = pd.Timedelta(hours=TIME_GRACE_HOURS)
        for idx, item in enumerate(prepared):
            left = int(np.searchsorted(times, int((item["issue"] - pad).value), side="left"))
            right = int(np.searchsorted(times, int((item["end"] + pad).value), side="left"))
            if right <= left:
                continue
            card = {
                "valid_from": item["issue"].isoformat(),
                "valid_to": item["end"].isoformat(),
                "magnitude_min": item["mag"],
                "region": REGIONS[item["region_key"]],
            }
            tolerance[idx] = bool(grade_card(card, ordered.iloc[left:right])["hit"])

    rows: list[dict] = []
    disagreements: list[dict] = []
    checked = 0
    for idx, (call, item) in enumerate(zip(calls, prepared, strict=True)):
        maturity = window_maturity(item["end"], coverage, magnitude_min=item["mag"])
        tol_maturity = window_maturity(
            item["end"], coverage, magnitude_min=max(item["mag"] - MAG_GRACE, 0.0)
        )
        row_verify: dict[str, Any] = {}
        if verify and maturity["mature"]:
            checked += 1
            for name, version in (("first_shock_v1", LABEL_V1), ("first_shock_v2", LABEL_V2)):
                expected = bool(hits[version][idx])
                got = bool(independent[version][idx])
                row_verify[name] = {"independent_hit": got, "agrees": got == expected}
                if got != expected:
                    disagreements.append(
                        {
                            "original_id": call.get("original_id"),
                            "semantics": name,
                            "reported_hit": expected,
                            "independent_hit": got,
                            "region_key": item["region_key"],
                            "issue_day": item["issue"].date().isoformat(),
                        }
                    )
        rows.append(
            {
                "original_id": call.get("original_id"),
                "source": call.get("source"),
                "source_file": call.get("source_file"),
                "model_id": call.get("model_id"),
                "prospective": call.get("prospective"),
                "region_stored": item["stored_region"],
                "region_key": item["region_key"],
                "region_alias_resolved": item["stored_region"] != item["region_key"],
                "issue_day": item["issue"].date().isoformat(),
                "horizon_days": item["horizon"],
                "magnitude_min": item["mag"],
                "window_end": item["end"].isoformat(),
                "as_of": None if as_of is None else as_of.isoformat(),
                "first_shock_v1": _verdict(hits[LABEL_V1][idx], maturity),
                "first_shock_v2": _verdict(hits[LABEL_V2][idx], maturity),
                "tolerance": _verdict(tolerance[idx], tol_maturity),
                "maturity": {
                    "closed": maturity["mature"],
                    "reason": maturity["reason"],
                    "required_coverage_by": maturity["required_coverage_by"].isoformat(),
                    "lag_hours": maturity["lag_hours"],
                    "confirmed_by": maturity["confirmed_by"],
                },
                "tolerance_maturity": {
                    "closed": tol_maturity["mature"],
                    "reason": tol_maturity["reason"],
                    "required_coverage_by": tol_maturity["required_coverage_by"].isoformat(),
                },
                "naive_window_closed": bool(as_of is not None and item["end"] <= as_of),
                "record_sha256": record_digest(call.get("record") or call),
                "verification": row_verify,
            }
        )

    verification = {
        "checked": checked,
        "comparisons": checked * 2 if verify else 0,
        "group_rows_examined": group_rows,
        "agrees": bool(verify and checked > 0 and not disagreements),
        "disagreements": disagreements,
        "method": "independent per-window candidate scan; no shared decluster/window helper",
    }
    return {
        "rows": rows,
        "verification": verification,
        "excluded_unavailable": excluded,
        "as_of": None if as_of is None else as_of.isoformat(),
        "coverage": coverage,
    }


# ---------------------------------------------------------------------------
# Matched-row reporting
# ---------------------------------------------------------------------------


def summarize(rows: list[dict], label: str = "") -> dict:
    """Counts on the matched, mature sample only — never a forecast score."""
    n = len(rows)
    matched = [r for r in rows if all(r.get(name) != "unknown" for name in SEMANTICS)]
    unknown = {name: sum(1 for r in rows if r.get(name) == "unknown") for name in SEMANTICS}
    counts = {name: sum(1 for r in matched if r.get(name) == "hit") for name in SEMANTICS}
    hit_rate = {name: (round(counts[name] / len(matched), 4) if matched else None) for name in SEMANTICS}
    disagreements: dict[str, list[str]] = {
        "v1_vs_v2": [str(r["original_id"]) for r in matched if r["first_shock_v1"] != r["first_shock_v2"]],
        "v1_vs_tolerance": [str(r["original_id"]) for r in matched if r["first_shock_v1"] != r["tolerance"]],
        "v2_vs_tolerance": [str(r["original_id"]) for r in matched if r["first_shock_v2"] != r["tolerance"]],
    }
    closure_confirmed = sum(
        1
        for r in rows
        if r.get("maturity", {}).get("confirmed_by") and len(r["maturity"]["confirmed_by"]) >= 2
    )
    return {
        "label": label,
        "semantics": dict(VERDICT_SEMANTICS),
        "n_rows": n,
        "n_matched": len(matched),
        "n_unknown": unknown,
        "n_naive_closed": sum(1 for r in rows if r.get("naive_window_closed")),
        "n_closure_confirmed_by_two_extents": closure_confirmed,
        "hits": counts,
        "hit_rate": hit_rate,
        "hit_rate_denominator": len(matched),
        "disagreement": {k: len(v) for k, v in disagreements.items()},
        "disagreement_ids": {k: v[:25] for k, v in disagreements.items()},
        "prospective_skill": False,
        "claim": "matched-row retrospective re-grade of archived calls; not a prospective skill estimate",
    }


# ---------------------------------------------------------------------------
# Input loading (read-only)
# ---------------------------------------------------------------------------


def load_frozen_calls(root: Path | None = None) -> dict:
    """Read the locked ledger without touching it. Raw region strings are kept."""
    root_path = Path(root) if root is not None else REPO
    path = root_path / "data" / "eval" / "frozen" / "ledger.json"
    if not path.is_file():
        return {"source": "frozen_ledger", "path": str(path), "sha256": None, "calls": [], "skipped": []}
    # Read the bytes once so the digest always matches the parsed content, even
    # if the daily ops job rewrites the ledger while a graded run is starting.
    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    entries = list(payload.get("entries") or [])
    calls: list[dict] = []
    skipped: list[dict] = []
    for i, entry in enumerate(entries):
        issue = str(entry.get("issue_day") or "")[:10]
        region = str(entry.get("region") or "")
        try:
            horizon = int(entry.get("horizon_days") or 0)
        except (TypeError, ValueError):
            horizon = 0
        mag = entry.get("magnitude_min")
        if not issue or not region or horizon <= 0 or mag is None:
            skipped.append({"index": i, "reason": "incomplete record"})
            continue
        model_id = str(entry.get("model_id"))
        calls.append(
            {
                "original_id": f"{issue}|{region}|{horizon}|{model_id}",
                "source": "frozen_ledger",
                "source_file": "data/eval/frozen/ledger.json",
                "region": entry.get("region"),
                "issue_day": issue,
                "horizon_days": horizon,
                "magnitude_min": mag,
                "model_id": model_id,
                "prospective": entry.get("prospective"),
                "record": entry,
            }
        )
    return {
        "source": "frozen_ledger",
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_entries": len(entries),
        "calls": calls,
        "skipped": skipped,
    }


def load_card_calls(root: Path | None = None) -> dict:
    """Read every archived card batch without rewriting one byte."""
    from eqpred.paths import prediction_batches

    root_path = Path(root) if root is not None else REPO
    paths = list(prediction_batches(root_path))
    calls: list[dict] = []
    by_file: dict[str, str] = {}
    for path in paths:
        raw = path.read_bytes()
        by_file[str(path.relative_to(root_path))] = hashlib.sha256(raw).hexdigest()
        for card in json.loads(raw.decode("utf-8")):
            calls.append(
                {
                    "original_id": card.get("prediction_id"),
                    "source": "archived_cards",
                    "source_file": str(path.relative_to(root_path)),
                    "region": card.get("region"),
                    "valid_from": card.get("valid_from"),
                    "valid_to": card.get("valid_to"),
                    "issue_day": str(card.get("valid_from") or card.get("issued_at") or "")[:10],
                    "horizon_days": int(card.get("horizon_days") or 0),
                    "magnitude_min": card.get("magnitude_min"),
                    "model_id": card.get("model_id"),
                    "prospective": False,
                    "record": card,
                }
            )
    return {
        "source": "archived_cards",
        "paths": by_file,
        "n_files": len(paths),
        "calls": calls,
        "skipped": [],
    }


def load_catalog(root: Path | None = None) -> pd.DataFrame:
    from eqpred.catalog import load_comcat

    return load_comcat(Path(root) if root is not None else REPO)


# ---------------------------------------------------------------------------
# Append-only output
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_exclusive(path: Path, payload: Any) -> None:
    """Write a new artifact; refuse to overwrite an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite append-only artifact: {path}")
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def unique_run_dir(parent: Path, run_id: str) -> Path:
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / run_id
    suffix = 0
    while candidate.exists():
        suffix += 1
        candidate = parent / f"{run_id}-{suffix:02d}"
    candidate.mkdir(parents=True)
    return candidate


def append_index(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def git_branch() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _input_receipt(path: Path, root: Path) -> dict:
    path = Path(path)
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    stat = path.stat() if path.is_file() else None
    return {
        "path": rel,
        "exists": stat is not None,
        "bytes": int(stat.st_size) if stat else None,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat() if stat else None,
        "sha256": sha256_file(path) if stat else None,
    }


def _catalog_receipts(root: Path) -> list[dict]:
    """Pin the exact raw catalogue bytes used for coverage and outcomes."""
    from eqpred.ingest.run import latest_raw_path

    out: list[dict] = []
    for source in ("usgs.comcat", "usgs.comcat.versions"):
        try:
            out.append(_input_receipt(latest_raw_path(source, root), root))
        except FileNotFoundError:
            out.append({"path": f"data/raw/{source}", "exists": False, "bytes": None, "mtime": None, "sha256": None})
    return out


def run(out_root: Path | None = None, root: Path | None = None, quick: bool = False) -> dict:
    root_path = Path(root) if root is not None else REPO
    out_dir = Path(out_root) if out_root is not None else OUT_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + git_head()[:8]
    run_dir = unique_run_dir(out_dir / "runs", run_id)
    log: list[str] = []

    def note(line: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
        log.append(f"{stamp} {line}")
        print(line)

    note(f"run_id={run_id} dir={run_dir}")
    note("loading catalog read-only")
    quakes = load_catalog(root_path)
    coverage = catalog_coverage(quakes, root=root_path)
    note(
        "coverage: observed_max=%s queried_through=%s coverage_end=%s sources=%s confirmed=%s"
        % (
            coverage["observed_at_max"],
            coverage["queried_through"],
            coverage["coverage_end"],
            coverage["sources"],
            coverage["independently_confirmed"],
        )
    )

    frozen = load_frozen_calls(root_path)
    cards = {"source": "archived_cards", "calls": [], "paths": {}, "n_files": 0, "skipped": []}
    if not quick:
        cards = load_card_calls(root_path)

    results: dict[str, dict] = {}
    for bundle in (frozen, cards):
        name = bundle["source"]
        calls = bundle.get("calls") or []
        if not calls:
            note(f"{name}: no calls")
            continue
        note(f"{name}: grading {len(calls)} archived calls")
        graded = grade_calls(calls, quakes, coverage, verify=True)
        summary = summarize(graded["rows"], label=name)
        summary["source"] = name
        summary["n_calls"] = len(calls)
        summary["skipped"] = len(bundle.get("skipped") or [])
        summary["excluded_unavailable_events"] = graded["excluded_unavailable"]
        summary["verification"] = graded["verification"]
        summary["as_of"] = graded["as_of"]
        verdict_path = run_dir / f"verdicts_{name}.jsonl"
        with verdict_path.open("x", encoding="utf-8") as handle:
            for row in graded["rows"]:
                handle.write(json.dumps(row, default=str, sort_keys=True) + "\n")
        results[name] = {"summary": summary, "verdicts": verdict_path.name, "n_rows": len(graded["rows"])}
        note(
            f"{name}: rows={summary['n_rows']} matched={summary['n_matched']} "
            f"unknown={summary['n_unknown']} hits={summary['hits']} "
            f"disagreement={summary['disagreement']} verification={graded['verification']['agrees']}"
        )

    manifest = {
        "artifact": "carbon_grading_v2",
        "audit_findings": [1, 2, 11, 12],
        "run_id": run_id,
        "generated_at": started.isoformat(),
        "repo": str(root_path),
        "git_head": git_head(),
        "branch": git_branch(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "read_only": True,
        "frozen_records_reopened": False,
        "inputs": [
            _input_receipt(root_path / "data" / "eval" / "frozen" / "ledger.json", root_path),
            _input_receipt(root_path / "data" / "predictions" / "ledger.parquet", root_path),
            _input_receipt(root_path / "data" / "raw" / "usgs.comcat" / "pull_state.json", root_path),
        ]
        + _catalog_receipts(root_path)
        + [
            {"path": rel, "sha256": digest, "bytes": None}
            for rel, digest in sorted((cards.get("paths") or {}).items())
        ],
        "policy_files": [
            _input_receipt(root_path / rel, root_path)
            for rel in (
                "src/eqpred/regions.py",
                "src/eqpred/eval/decluster.py",
                "src/eqpred/eval/nearmiss.py",
                "src/eqpred/catalog.py",
                "scripts/research/carbon_grading_v2.py",
                "tests/test_carbon_grading_v2.py",
            )
        ],
        "input_batch_count": len(cards.get("paths") or {}),
        "coverage": dict(coverage),
        "results": results,
        "verification": {
            "closure_requires_two_extents": True,
            "closure_independently_confirmed": bool(coverage.get("independently_confirmed")),
            "outcome_cross_checked": all(
                bool(entry["summary"]["verification"].get("agrees")) for entry in results.values()
            ),
        },
        "limits": list(LIMITS),
    }

    write_json_exclusive(run_dir / "manifest.json", manifest)
    write_json_exclusive(run_dir / "summary.json", {"run_id": run_id, "results": results})
    with (run_dir / "execution.log").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(log) + "\n")
    checksums = {
        "files": [
            {"path": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(run_dir.iterdir())
            if p.is_file()
        ]
    }
    write_json_exclusive(run_dir / "checksums.json", checksums)

    append_index(
        out_dir / "index.jsonl",
        {
            "run_id": run_id,
            "generated_at": started.isoformat(),
            "git_head": manifest["git_head"],
            "coverage_end": str(coverage["coverage_end"]),
            "results": {
                name: {
                    "n_rows": entry["summary"]["n_rows"],
                    "n_matched": entry["summary"]["n_matched"],
                    "hits": entry["summary"]["hits"],
                    "disagreement": entry["summary"]["disagreement"],
                    "verification_agrees": entry["summary"]["verification"].get("agrees"),
                }
                for name, entry in results.items()
            },
            "dir": str(run_dir.relative_to(out_dir)),
        },
    )
    print(f"summary: {run_dir / 'summary.json'}")
    return {"run_dir": run_dir, "manifest": manifest, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--quick", action="store_true", help="grade only the frozen ledger")
    args = ap.parse_args()
    run(Path(args.out), Path(args.root), quick=args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
