"""Hikurangi-7 clock comparator v1 — occurrence label vs predictor availability.

A small, standalone, research-only comparator written after the Antigravity
review's outcome-clock finding reproduced.  It does **not** replace the Phase-0
label, the graded ledger or any saved receipt; it recomputes one 7-day Hikurangi
label under two explicitly separated clocks and reports the difference.

Clocks (documented, not inferred)
---------------------------------
* **Occurrence (label).** An event is in a window when
  ``start <= observed_at < start + 7 days`` (strict half-open, UTC midnight).
  This is what happened, independent of publication.
* **Predictor availability.** A predictor issued at ``start`` may use an event
  only when ``available_at <= start``.  This clock is reported as the
  predictor-catalogue size; it never changes the occurrence label.
* **Outcome certification (maturity).** A window is *certified closed* when the
  successful-query frontier ``queried_through >= start + 7 days + 24 h`` **and**
  a positive window has at least one in-window mainshock whose first
  availability is ``<= start + 7 days + 24 h``.  Otherwise the verdict is
  ``unknown`` (never ``miss``), with an explicit reason.  The 24 h lag is the
  documented ``catalog.REPORT_DELAY_HOURS`` value for M5.0–M5.9.
* **Report-clock comparator.** The same window membership test applied to
  ``available_at`` instead of ``observed_at`` — the ``catalog_card._as_reported``
  convention — is reported only as a cross-check, never as the label.

Fail closed
-----------
If ``queried_through`` is missing, ``available_at`` is missing, the catalogue is
empty or the frontier precedes the requested last window, every window is
returned ``unknown`` with the reason recorded and ``certificate.certified`` is
false.  No availability time is invented.

Scope limits written into every result
--------------------------------------
``available_at`` is the ingestor's first trusted ComCat version when one exists
and the magnitude-delay model otherwise.  It is not an archived publication
log; certification is therefore conditional on that model, and the versioned
share of events is reported so the reader can see how much is model-only.

Run: ``.venv/Scripts/python.exe scripts/research/hikurangi7_clock_comparator_v1.py --run``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "eval" / "research" / "hikurangi7_clock_comparator_v1"

import sys

sys.path.insert(0, str(REPO / "src"))

HORIZON_DAYS = 7
CADENCE_DAYS = 7
MAG_FLOOR = 5.0
CLOSURE_LAG_HOURS = 24.0
REGION_KEY = "hikurangi"


def as_utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp if stamp.tzinfo is not None else stamp.tz_localize("UTC")


def windows(first_day, last_day, phase: int = 0, horizon: int = HORIZON_DAYS) -> pd.DatetimeIndex:
    """Strict half-open UTC windows: starts at 00:00Z, ``[start, start+horizon)``."""
    first = as_utc(first_day).normalize()
    last = as_utc(last_day).normalize()
    start = first + pd.Timedelta(days=int(phase) % int(horizon))
    if start > last:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(start, last, freq=f"{int(horizon)}D", tz="UTC")


def in_window(times: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Strict half-open membership, inclusive start and exclusive end."""
    t = np.asarray(times, dtype="datetime64[ns]")
    return (t >= np.datetime64(start.tz_localize(None))) & (t < np.datetime64(end.tz_localize(None)))


def maturity_mask(starts: pd.DatetimeIndex, frontier, lag_hours: float = CLOSURE_LAG_HOURS,
                  horizon: int = HORIZON_DAYS) -> np.ndarray:
    """True where ``frontier >= start + horizon + lag`` (the only successful cut)."""
    if frontier is None:
        return np.zeros(len(starts), dtype=bool)
    cut = as_utc(frontier)
    ends = pd.DatetimeIndex(starts) + pd.Timedelta(days=int(horizon)) + pd.Timedelta(hours=float(lag_hours))
    return np.asarray(ends <= cut, dtype=bool)


def certify_inputs(
    catalog: pd.DataFrame | None,
    frontier,
    queried_max: pd.Timestamp | None,
    versioned_ids: set[str] | None = None,
    scope_ids: set[str] | None = None,
    availability_basis: str = (
        "first trusted ComCat version where present, otherwise origin + "
        "magnitude-dependent reporting delay (catalog.REPORT_DELAY_HOURS); "
        "not an archived publication log"
    ),
) -> dict:
    """Fail-closed certificate for the two clocks.  No invented availability."""
    reasons: list[str] = []
    if catalog is None or len(catalog) == 0:
        reasons.append("empty_catalogue")
    if frontier is None:
        reasons.append("missing_queried_through")
    if catalog is not None and len(catalog) and "available_at" not in catalog.columns:
        reasons.append("missing_available_at")
    if queried_max is not None and frontier is not None and as_utc(frontier) < as_utc(queried_max):
        reasons.append("frontier_before_last_requested_window")
    certified = not reasons
    n = int(len(scope_ids)) if scope_ids is not None else (int(len(catalog)) if catalog is not None else 0)
    versioned = int(len(scope_ids & versioned_ids)) if (scope_ids is not None and versioned_ids) else 0
    return {
        "certified": bool(certified),
        "reasons": reasons,
        "queried_through": None if frontier is None else as_utc(frontier).isoformat(),
        "n_catalogue_events": int(len(catalog)) if catalog is not None else 0,
        "n_scope_events": n,
        "n_versioned_scope_events": versioned,
        "versioned_share": round(versioned / n, 4) if n else None,
        "availability_basis": availability_basis,
        "closure_lag_hours": float(CLOSURE_LAG_HOURS),
    }


def _mainshocks(catalog: pd.DataFrame, region: dict, mag_floor: float = MAG_FLOOR) -> pd.DataFrame:
    from eqpred.eval.decluster import decluster_causal_v2
    from eqpred.regions import in_bbox

    pool = catalog.loc[pd.to_numeric(catalog["magnitude"], errors="coerce") >= mag_floor].copy()
    work = pool.loc[in_bbox(pool, region)]
    if work.empty:
        return work
    return decluster_causal_v2(work, pool, space_km=200.0, time_days=10.0)


def grade_windows(
    starts: pd.DatetimeIndex,
    events: pd.DataFrame,
    frontier,
    *,
    horizon: int = HORIZON_DAYS,
    lag_hours: float = CLOSURE_LAG_HOURS,
) -> pd.DataFrame:
    """One row per window with occurrence, availability and certificate clocks."""
    starts = pd.DatetimeIndex(starts)
    closed = maturity_mask(starts, frontier, lag_hours, horizon)
    if events is None or len(events) == 0:
        obs = np.array([], dtype="datetime64[ns]")
        avail = np.array([], dtype="datetime64[ns]")
    else:
        obs = pd.to_datetime(events["observed_at"], utc=True).dt.tz_localize(None).to_numpy()
        avail = (
            pd.to_datetime(events["available_at"], utc=True).dt.tz_localize(None).to_numpy()
            if "available_at" in events.columns
            else obs.copy()
        )
    rows = []
    for start, is_closed in zip(starts, closed):
        end = start + pd.Timedelta(days=int(horizon))
        occ_in = in_window(obs, start, end)
        rep_in = in_window(avail, start, end)
        deadline = np.datetime64((end + pd.Timedelta(hours=float(lag_hours))).tz_localize(None))
        known_hit = bool(occ_in.any() and (avail[occ_in] <= deadline).any())
        occurrence_hit = bool(occ_in.any())
        late = int((occ_in & (avail > deadline)).sum())
        if not bool(is_closed):
            verdict = "unknown"
            reason = "frontier_before_window_close"
        elif occurrence_hit and not known_hit:
            verdict = "unknown"
            reason = "late_first_availability"
        else:
            verdict = "hit" if occurrence_hit else "miss"
            reason = None
        rows.append({
            "start": start.isoformat(),
            "end": end.isoformat(),
            "closed": bool(is_closed),
            "occurrence_hit": occurrence_hit,
            "report_clock_hit": bool(rep_in.any()),
            "certified_hit": bool(occurrence_hit and known_hit),
            "verdict": verdict,
            "reason": reason,
            "in_window_events": int(occ_in.sum()),
            "late_first_availability_events": late,
            "visible_at_issue_events": int((avail <= np.datetime64(start.tz_localize(None))).sum()),
        })
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame, certificate: dict) -> dict:
    if frame.empty:
        return {"windows": 0, "certificate": certificate}
    graded = frame.loc[frame["verdict"] != "unknown"]
    idx = graded.index.to_numpy()
    occ_all = frame["occurrence_hit"].fillna(False).to_numpy(bool)
    cert_all = frame["verdict"].eq("hit").to_numpy(bool)
    report_all = frame["report_clock_hit"].fillna(False).to_numpy(bool)
    occ, cert, report = occ_all[idx], cert_all[idx], report_all[idx]
    reasons = frame.loc[frame["verdict"] == "unknown", "reason"].value_counts().to_dict()
    return {
        "windows": int(len(frame)),
        "closed_windows": int(frame["closed"].sum()),
        "graded_windows": int(len(graded)),
        "occurrence_positives": int(occ.sum()),
        "occurrence_positives_all_windows": int(occ_all.sum()),
        "certified_positives": int(cert.sum()),
        "report_clock_positives": int(report.sum()),
        "occurrence_rate_graded": round(float(occ.mean()), 4) if len(idx) else None,
        "certified_rate_graded": round(float(cert.mean()), 4) if len(idx) else None,
        "unknown": int((frame["verdict"] == "unknown").sum()),
        "unknown_reasons": {k: int(v) for k, v in reasons.items()},
        "flips_occurrence_vs_certified_graded": int((occ != cert).sum()),
        "flips_occurrence_vs_report_clock_graded": int((occ != report).sum()),
        "occurrence_hits_downgraded_to_unknown": int(
            (frame["occurrence_hit"].fillna(False).to_numpy(bool) & (frame["verdict"] == "unknown").to_numpy()).sum()
        ),
        "report_clock_only_hits_graded": int((~occ & report).sum()),
        "occurrence_only_hits_graded": int((occ & ~report).sum()),
        "net_report_minus_occurrence": int(report.sum() - occ.sum()),
        "windows_with_late_first_availability": int(
            (frame["late_first_availability_events"] > 0).sum()
        ),
        "certificate": certificate,
    }


def _latest(path: Path) -> Path | None:
    files = sorted(path.glob("*.parquet"))
    return files[-1] if files else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail_closed_frame(starts: pd.DatetimeIndex) -> pd.DataFrame:
    """All-unknown frame used when the input certificate fails.  No invented verdict."""
    return pd.DataFrame({
        "start": [s.isoformat() for s in starts],
        "end": [(s + pd.Timedelta(days=HORIZON_DAYS)).isoformat() for s in starts],
        "closed": [False] * len(starts),
        "occurrence_hit": [None] * len(starts),
        "report_clock_hit": [None] * len(starts),
        "certified_hit": [None] * len(starts),
        "verdict": ["unknown"] * len(starts),
        "reason": ["uncertified_input"] * len(starts),
        "in_window_events": [None] * len(starts),
        "late_first_availability_events": [None] * len(starts),
        "visible_at_issue_events": [None] * len(starts),
    })


def _grade_one(
    label: str,
    catalog: pd.DataFrame,
    frontier,
    queried_max,
    versioned_ids: set[str],
    region: dict,
    starts: pd.DatetimeIndex,
    availability_basis: str,
) -> dict:
    from eqpred.regions import in_bbox

    box = catalog.loc[in_bbox(catalog, region)].copy()
    box = box.loc[pd.to_numeric(box["magnitude"], errors="coerce") >= MAG_FLOOR]
    certificate = certify_inputs(
        catalog, frontier, queried_max, versioned_ids,
        scope_ids=set(box["event_id"].astype(str)),
        availability_basis=availability_basis,
    )
    if not certificate["certified"]:
        frame = fail_closed_frame(starts)
        summary = summarize(frame, certificate)
        summary["fail_closed"] = True
        summary["fail_closed_reasons"] = certificate["reasons"]
    else:
        mains = _mainshocks(box, region)
        frame = grade_windows(starts, mains, frontier)
        summary = summarize(frame, certificate)
        summary["fail_closed"] = False
        summary["v2_mainshocks_in_box"] = int(len(mains))
    return {"label": label, "summary": summary, "frame": frame}


def run(first_day: str = "2019-01-01", last_day: str | None = None) -> dict:
    from eqpred.catalog import load_comcat, load_comcat_versions
    from eqpred.regions import REGIONS

    OUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    comcat_path = _latest(REPO / "data" / "raw" / "usgs.comcat")
    versions_path = _latest(REPO / "data" / "raw" / "usgs.comcat.versions")
    if comcat_path is None:
        raise SystemExit("no usgs.comcat parquet")
    raw = pd.read_parquet(comcat_path)
    for col in ("observed_at", "available_at"):
        raw[col] = pd.to_datetime(raw[col], utc=True, format="mixed")
    raw["magnitude"] = pd.to_numeric(raw["magnitude"], errors="coerce")
    canonical = load_comcat(REPO)

    state_path = REPO / "data" / "raw" / "usgs.comcat" / "pull_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    frontier_raw = state.get("queried_through")
    frontier = as_utc(frontier_raw) if frontier_raw else None

    versioned_ids: set[str] = set()
    if versions_path is not None:
        versions = load_comcat_versions(REPO)
        if not versions.empty:
            versioned_ids = set(versions["event_id"].astype(str))

    region = REGIONS[REGION_KEY]
    requested_last = as_utc(last_day) if last_day else (
        frontier.normalize() if frontier else pd.Timestamp.now(tz="UTC").normalize()
    )
    starts = windows(first_day, requested_last)

    canonical_basis = (
        "first trusted ComCat version where present, otherwise origin + "
        "magnitude-dependent reporting delay (catalog.REPORT_DELAY_HOURS); "
        "not an archived publication log"
    )
    raw_basis = (
        "available_at column exactly as written in the raw usgs.comcat parquet "
        "(ingest-time value; may already include a first version)"
    )
    bases = {
        "canonical": _grade_one(
            "canonical (load_comcat, version-aware)", canonical, frontier,
            requested_last, versioned_ids, region, starts, canonical_basis,
        ),
        "raw_column": _grade_one(
            "raw parquet column", raw, frontier,
            requested_last, versioned_ids, region, starts, raw_basis,
        ),
    }
    for key, item in bases.items():
        filename = "windows.csv" if key == "canonical" else "windows_raw_basis.csv"
        item["frame"].to_csv(OUT / filename, index=False)

    payload = {
        "study": "hikurangi7_clock_comparator_v1",
        "generated_at": started.isoformat(),
        "read_only": True,
        "label": {
            "region": REGION_KEY,
            "magnitude_floor": MAG_FLOOR,
            "label_version": 2,
            "horizon_days": HORIZON_DAYS,
            "cadence_days": CADENCE_DAYS,
            "window_rule": "[start, start+7d) at 00:00Z, start inclusive, end exclusive",
            "occurrence_clock": "observed_at",
            "availability_clock": "available_at",
            "closure_rule": "queried_through >= end + 24h and a positive window has an in-window mainshock with available_at <= end + 24h",
        },
        "inputs": {
            "comcat": {
                "path": str(comcat_path.relative_to(REPO)),
                "bytes": int(comcat_path.stat().st_size),
                "sha256": sha256_file(comcat_path),
                "n_events": int(len(raw)),
            },
            "pull_state": {
                "path": str(state_path.relative_to(REPO)) if state_path.is_file() else None,
                "queried_through": frontier_raw,
                "sha256": sha256_file(state_path) if state_path.is_file() else None,
            },
            "versions": (
                {
                    "path": str(versions_path.relative_to(REPO)),
                    "bytes": int(versions_path.stat().st_size),
                    "sha256": sha256_file(versions_path),
                }
                if versions_path is not None
                else None
            ),
        },
        "primary_basis": "canonical",
        "bases": {k: {"label": v["label"], "summary": v["summary"]} for k, v in bases.items()},
        "scope_limits": [
            "available_at is first trusted version or the delay model, not an archived publication log",
            "the successful-query frontier is the pull_state cap, not a USGS completeness watermark",
            "the label is ComCat v2 first-mainshock; GeoNet and the union label are not scored here",
            "no history is rewritten: windows.csv is a new comparator output, not a replacement verdict",
            "two availability bases are reported because the raw column and load_comcat disagree on 18,027 of 301,630 events",
            "the canonical basis cannot fail the 24 h check by construction when availability is the same delay model as closure; the raw basis is the only independent check in this receipt",
        ],
        "runtime_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
    }
    path = OUT / "results.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload["bases"], indent=1, default=str))
    print(f"wrote {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="write the comparator receipt")
    parser.add_argument("--first-day", default="2019-01-01")
    parser.add_argument("--last-day", default=None)
    args = parser.parse_args()
    if args.run:
        run(args.first_day, args.last_day)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
