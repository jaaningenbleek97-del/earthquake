"""Separate catalog-card scoring comparator for Carbon High findings 7 and 8.

Research-only. It never calls ``run_catalog_card`` (which writes
``data/eval/catalog_card.json`` and saves forecasts). It imports the production
scoring function, reads the catalogue and feature files, and writes only its own
versioned output directory.

Two comparisons:

1. **Split-span grid IDs (finding 7).** ``legacy_grid_cells`` reproduces the
   current naming; ``grid_cells_v2`` adds the span ordinal for a date-line box.
   The same boxes are scored and the legacy duplicate-key groups are quantified.

2. **b-value floor (finding 8).** The current code fits b at ``M0=4.5`` on a
   sample already truncated at ``source_floor=max(4.5, target-2)``. For global
   M7 (floor 5.0) that biases b low and clips it at 0.6. For the three regional
   targets the floor *is* 4.5, so the fit call is algebraically identical: the
   audit's "b at floor" numbers for those regions reproduce only with an
   all-history sample, not the train-cut sample the scorer uses. That
   distinction is reported, not silently mirrored.

Usage:
  .venv/Scripts/python.exe scripts/research/carbon_catalog_v2.py
  .venv/Scripts/python.exe scripts/research/carbon_catalog_v2.py --skip-score
  .venv/Scripts/python.exe scripts/research/carbon_catalog_v2.py --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from eqpred.eval import catalog_card as cc  # noqa: E402
from eqpred.models.gr import fit_b_value  # noqa: E402
from eqpred.regions import REGIONS, lon_spans  # noqa: E402

DEFAULT_OUT = REPO / "data" / "eval" / "research" / "carbon_catalog_v2"
M0 = cc.M0
TRAIN_END = "2008-12-31"

# Values printed in docs/carbon-high-audit-v1.md (finding 8 table).
AUDIT_B_REFERENCE: dict[str, dict[str, float]] = {
    "global": {"current": 0.600, "at_floor": 1.021},
    "kermadec": {"current": 0.796, "at_floor": 0.981},
    "hikurangi": {"current": 0.975, "at_floor": 1.088},
    "alpine": {"current": 0.917, "at_floor": 1.070},
}

RESULT_FILES = (
    "b_floor_comparator.json",
    "score_comparator.json",
    "grid_id_comparator.json",
    "summary.json",
    "execution.log",
)

SCORE_FIELDS = ("b_value", "mornings", "information_gain", "gain_low", "gain_high", "said", "happened", "usual")


# ---------------------------------------------------------------------------
# Pure b-floor arithmetic
# ---------------------------------------------------------------------------


def source_floor_for(target: float, m0: float = M0) -> float:
    """The floor ``score_region`` actually filters and rates at."""
    return max(float(m0), float(target) - 2.0)


def fit_b_for_floor(magnitudes: Any, m0_current: float, fit_floor: float) -> float:
    """Fit b on ``magnitudes`` while declaring ``fit_floor`` as completeness."""
    return float(fit_b_value(np.asarray(magnitudes, dtype=float), float(fit_floor)))


def b_floor_row(
    magnitudes: Any,
    day_index: Any,
    cut: int,
    *,
    target: float,
    clock: str = "observed_at",
    m0: float = M0,
) -> dict[str, Any]:
    """Compare the b fitted today with the b fitted at the actual source floor.

    ``day_index`` and ``cut`` are the scorer's clock: only days strictly before
    ``cut`` enter the fit.  An all-history variant is reported separately so an
    audit number computed on the wrong clock can be identified instead of
    copied.
    """
    if clock not in ("observed_at", "available_at"):
        raise ValueError(f"unknown clock {clock!r}; use observed_at or available_at")
    mag = np.asarray(magnitudes, dtype=float).reshape(-1)
    days = np.asarray(day_index, dtype=float).reshape(-1)
    if mag.size != days.size:
        raise ValueError("magnitudes and day_index must have the same length")
    good = np.isfinite(mag) & np.isfinite(days)
    mag, days = mag[good], days[good]

    fit_floor = source_floor_for(target, m0)
    train_sample = mag[days < int(cut)]
    b_current = fit_b_for_floor(train_sample, m0, m0)
    b_floor = fit_b_for_floor(train_sample, m0, fit_floor)
    equal_floor = bool(abs(fit_floor - float(m0)) <= 1e-12)
    return {
        "target": float(target),
        "source_floor": float(fit_floor),
        "fit_floor": float(fit_floor),
        "m0": float(m0),
        "clock": clock,
        "cut": int(cut),
        "n_train": int(train_sample.size),
        "n_fit": int(train_sample.size),
        "n_all": int(mag.size),
        "b_current": round(float(b_current), 6),
        "b_floor": round(float(b_floor), 6),
        "b_floor_all_history": round(fit_b_for_floor(mag, m0, fit_floor), 6),
        "b_current_all_history": round(fit_b_for_floor(mag, m0, m0), 6),
        "equal_floor": equal_floor,
        "floor_changes_b": bool(equal_floor is False and abs(b_floor - b_current) > 1e-12),
        "delta_b": round(float(b_floor - b_current), 6),
    }


def equal_floor_verdict(row: dict[str, Any]) -> dict[str, Any]:
    """Judge the audit's equal-floor rows against the scorer's actual sample."""
    if row.get("equal_floor"):
        return {
            "claim_supported": False,
            "reason": (
                "the fit floor equals M0, so the two fit calls are algebraically identical; "
                "any reported b change must come from a different sample or clock"
            ),
            "same_fit_call": True,
        }
    return {
        "claim_supported": True,
        "reason": "the fit floor differs from M0, so the truncated sample biases b",
        "same_fit_call": False,
    }


# ---------------------------------------------------------------------------
# Grid IDs
# ---------------------------------------------------------------------------


def legacy_grid_cells(region: dict[str, Any]) -> list[dict[str, Any]]:
    """Pre-fix colliding cell naming reproduced for like-for-like comparison."""
    if region.get("kind") != "bbox":
        return [region]
    lat_edges = np.linspace(float(region["min_lat"]), float(region["max_lat"]), 3)
    spans = lon_spans(float(region["min_lon"]), float(region["max_lon"]))
    cells: list[dict[str, Any]] = []
    for lo, hi in spans:
        lon_edges = np.linspace(lo, hi, 3)
        for i in range(2):
            for j in range(2):
                cells.append(
                    {
                        "kind": "bbox",
                        "name": f"{region['name']}_{i}{j}",
                        "label": f"{region['label']} patch {i + 1},{j + 1}",
                        "min_lat": float(lat_edges[i]),
                        "max_lat": float(lat_edges[i + 1]),
                        "min_lon": float(lon_edges[j]),
                        "max_lon": float(lon_edges[j + 1]),
                    }
                )
    return cells


def grid_cells_v2(region: dict[str, Any]) -> list[dict[str, Any]]:
    """Four patches per longitude span, with the span ordinal in the ID.

    A date-line box has two spans; without the ordinal the east and west
    halves collide (``kermadec_00`` twice).  Single-span regions keep their
    existing names so saved joins are unaffected.
    """
    if region.get("kind") != "bbox":
        return [region]
    lat_edges = np.linspace(float(region["min_lat"]), float(region["max_lat"]), 3)
    spans = lon_spans(float(region["min_lon"]), float(region["max_lon"]))
    multi = len(spans) > 1
    tags = ("e", "w") if multi else ("",)
    cells: list[dict[str, Any]] = []
    for span_ordinal, (lo, hi) in enumerate(spans):
        lon_edges = np.linspace(lo, hi, 3)
        tag = tags[span_ordinal]
        for i in range(2):
            for j in range(2):
                cells.append(
                    {
                        "kind": "bbox",
                        "name": f"{region['name']}_{tag}{i}{j}",
                        "label": f"{region['label']} patch {i + 1},{j + 1}"
                        + (f" ({tag})" if tag else ""),
                        "min_lat": float(lat_edges[i]),
                        "max_lat": float(lat_edges[i + 1]),
                        "min_lon": float(lon_edges[j]),
                        "max_lon": float(lon_edges[j + 1]),
                        "span_ordinal": span_ordinal,
                    }
                )
    assert_unique_names(cells)
    return cells


def assert_unique_names(cells: Sequence[dict[str, Any]]) -> None:
    names = [str(cell.get("name")) for cell in cells]
    if len(names) != len(set(names)):
        dupes = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"grid cell names are not unique: {dupes}")


def legacy_key_groups(cells: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, cell in enumerate(cells):
        groups.setdefault(str(cell["name"]), []).append(idx)
    return groups


def _bbox_key(cell: dict[str, Any]) -> tuple[float, float, float, float]:
    return tuple(round(float(cell[k]), 9) for k in ("min_lat", "max_lat", "min_lon", "max_lon"))


# ---------------------------------------------------------------------------
# Scoring with only the b floor varied
# ---------------------------------------------------------------------------


@contextmanager
def patched_fit_floor(fit_floor: float) -> Iterator[None]:
    """Make ``catalog_card.score_region`` fit b at ``fit_floor``.

    ``score_region`` calls ``fit_b_value(mag[day_index < cut], M0)``.  Replacing
    the module symbol leaves the sample, cut, ETAS rate, clocks, level match and
    scoring untouched, so a before/after delta isolates the floor.
    """
    original = cc.fit_b_value

    def wrapper(magnitudes, _m0):
        return original(magnitudes, fit_floor)

    cc.fit_b_value = wrapper
    try:
        yield
    finally:
        cc.fit_b_value = original


def _score_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in SCORE_FIELDS}


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return round(float(b) - float(a), 6)


def score_pair(
    catalog: pd.DataFrame,
    days: pd.DatetimeIndex,
    region: dict[str, Any],
    target: float,
    horizon: int,
    params: Any,
    sse: np.ndarray | None,
) -> dict[str, Any]:
    before = cc.score_region(catalog, days, region, target, horizon, params, sse, TRAIN_END)
    floor = source_floor_for(target)
    with patched_fit_floor(floor):
        after = cc.score_region(catalog, days, region, target, horizon, params, sse, TRAIN_END)
    fields_before = _score_fields(before)
    fields_after = _score_fields(after)
    return {
        "region": region.get("name"),
        "label": region.get("label"),
        "target": float(target),
        "horizon_days": int(horizon),
        "source_floor": floor,
        "fit_floor_before": M0,
        "fit_floor_after": floor,
        "equal_floor": abs(floor - M0) <= 1e-12,
        "before": fields_before,
        "after": fields_after,
        "delta": {key: _delta(fields_before.get(key), fields_after.get(key)) for key in SCORE_FIELDS},
        "identical": fields_before == fields_after,
    }


# ---------------------------------------------------------------------------
# Diagnostics driver
# ---------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _env() -> dict[str, Any]:
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repo": str(REPO),
        "git_branch": _git("branch", "--show-current"),
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_short": _git("status", "--short"),
    }


def _protected_hashes() -> dict[str, str | None]:
    paths = {
        "data/eval/catalog_card.json": REPO / "data" / "eval" / "catalog_card.json",
        "data/predictions/ledger.parquet": REPO / "data" / "predictions" / "ledger.parquet",
        "data/eval/frozen/ledger.json": REPO / "data" / "eval" / "frozen" / "ledger.json",
        "src/eqpred/eval/catalog_card.py": REPO / "src" / "eqpred" / "eval" / "catalog_card.py",
    }
    return {name: (_sha(path) if path.exists() else None) for name, path in paths.items()}


def run(out: Path, *, skip_score: bool = False) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "execution.log"
    log = open(log_path, "w", encoding="utf-8")

    def say(message: str) -> None:
        print(message)
        log.write(message + "\n")
        log.flush()

    started = time.time()
    protected_before = _protected_hashes()
    try:
        say(f"carbon_catalog_v2 run {datetime.now(timezone.utc).isoformat()}")
        from eqpred.catalog import load_comcat

        catalog = cc._as_reported(load_comcat())
        days = pd.date_range(
            catalog["observed_at"].min().normalize(),
            catalog["observed_at"].max().normalize(),
            freq="D",
            tz="UTC",
        )
        cut = int(np.searchsorted(days, pd.Timestamp(TRAIN_END, tz="UTC"), side="right"))
        params = cc._params(None)
        sse = cc._sse_series(None, days)
        catalog_digest = hashlib.sha256(
            pd.util.hash_pandas_object(catalog, index=True).values.tobytes()
        ).hexdigest()
        say(f"catalog rows={len(catalog)} days={len(days)} cut={cut} sse={'yes' if sse is not None else 'no'}")
        say(f"catalog hash={catalog_digest}")

        # -- b floor audit ---------------------------------------------------
        b_rows: list[dict[str, Any]] = []
        seen: set[tuple[str, float]] = set()
        for region_id, target, _horizon in cc.HEADLINE:
            key = (region_id, float(target))
            if key in seen:
                continue
            seen.add(key)
            region = REGIONS[region_id]
            floor = source_floor_for(target)
            local = cc._in_region(catalog, region)
            local = local.loc[local["magnitude"] >= floor]
            day_index = ((local["observed_at"] - days[0]) / pd.Timedelta(days=1)).to_numpy(dtype=float)
            mag = local["magnitude"].to_numpy(dtype=float)
            row = b_floor_row(mag, day_index, cut, target=target)
            row.update({"region": region_id, "label": region.get("label")})
            verdict = equal_floor_verdict(row)
            row["equal_floor_verdict"] = verdict
            ref = AUDIT_B_REFERENCE.get(region_id)
            if ref:
                row["audit_reference"] = ref
                row["matches_audit_current"] = abs(row["b_current"] - ref["current"]) <= 5e-4
                row["matches_audit_floor_train_sample"] = abs(row["b_floor"] - ref["at_floor"]) <= 5e-4
                row["matches_audit_floor_all_history"] = abs(row["b_floor_all_history"] - ref["at_floor"]) <= 5e-4
            b_rows.append(row)
            say(
                f"b {region_id:10s} M{target:g} floor={floor:g} b_current={row['b_current']:.3f} "
                f"b_floor={row['b_floor']:.3f} b_floor_all={row['b_floor_all_history']:.3f} "
                f"equal={row['equal_floor']} audit@floor={ref['at_floor'] if ref else '-'} "
                f"matches_train={row.get('matches_audit_floor_train_sample')} "
                f"matches_all={row.get('matches_audit_floor_all_history')}"
            )

        # -- score comparator ------------------------------------------------
        score_rows: list[dict[str, Any]] = []
        if not skip_score:
            for region_id, target, horizon in cc.HEADLINE:
                t0 = time.time()
                row = score_pair(catalog, days, REGIONS[region_id], target, horizon, params, sse)
                row["region_id"] = region_id
                score_rows.append(row)
                say(
                    f"score {region_id:10s} M{target:g} {horizon}d: "
                    f"IG {row['before']['information_gain']} -> {row['after']['information_gain']} "
                    f"(delta {row['delta']['information_gain']}, {time.time() - t0:.1f}s)"
                )

        # -- grid IDs --------------------------------------------------------
        grid_report: dict[str, Any] = {}
        for region_id in ("hikurangi", "alpine", "kermadec"):
            old = legacy_grid_cells(REGIONS[region_id])
            new = grid_cells_v2(REGIONS[region_id])
            groups = legacy_key_groups(old)
            entry: dict[str, Any] = {
                "n_cells": len(new),
                "n_unique_legacy_names": len(groups),
                "n_unique_fixed_names": len({c["name"] for c in new}),
                "same_boxes": {_bbox_key(c) for c in old} == {_bbox_key(c) for c in new},
                "legacy_groups": {name: [new[i]["name"] for i in idx] for name, idx in groups.items()},
                "collision": len(groups) != len(new),
            }
            if region_id == "kermadec" and not skip_score:
                legacy_to_fixed = {name: [new[i]["name"] for i in idx] for name, idx in groups.items()}
                fixed_scores: dict[str, dict[str, Any]] = {}
                for cell in new:
                    t0 = time.time()
                    row = cc.score_region(catalog, days, cell, 4.5, 30, params, None, TRAIN_END)
                    fixed_scores[cell["name"]] = _score_fields(row)
                    say(f"grid {cell['name']:14s} IG={row.get('information_gain')} ({time.time() - t0:.1f}s)")
                entry["fixed_scores"] = fixed_scores
                pair_deltas = []
                for legacy_name, fixed_names in legacy_to_fixed.items():
                    if len(fixed_names) > 1:
                        rows = [fixed_scores[name] for name in fixed_names]
                        pair_deltas.append(
                            {
                                "legacy_name": legacy_name,
                                "fixed_names": fixed_names,
                                "max_abs_information_gain_delta": round(
                                    max(abs(rows[0][k] - rows[1][k]) for k in ("information_gain",)
                                        if rows[0][k] is not None and rows[1][k] is not None),
                                    6,
                                )
                                if all(rows[i]["information_gain"] is not None for i in range(2))
                                else None,
                                "said": [rows[0]["said"], rows[1]["said"]],
                                "happened": [rows[0]["happened"], rows[1]["happened"]],
                            }
                        )
                entry["legacy_pair_deltas"] = pair_deltas
            grid_report[region_id] = entry
            say(
                f"grid {region_id}: cells={entry['n_cells']} unique_legacy={entry['n_unique_legacy_names']} "
                f"same_boxes={entry['same_boxes']} collision={entry['collision']}"
            )

        output_protected = _protected_hashes()
        catalog_after = hashlib.sha256(
            pd.util.hash_pandas_object(catalog, index=True).values.tobytes()
        ).hexdigest()

        summary = {
            "tool": "carbon_catalog_v2",
            "findings": ["7 (split-span grid IDs)", "8 (b-value floor)"],
            "status": {
                "grid_collision_reproduced": all(
                    grid_report[r]["collision"] for r in ("kermadec",)
                ),
                "fixed_names_unique": all(
                    grid_report[r]["n_unique_fixed_names"] == grid_report[r]["n_cells"]
                    for r in ("hikurangi", "alpine", "kermadec")
                ),
                "global_b_floor_reproduced": any(
                    r["region"] == "global" and r["floor_changes_b"] for r in b_rows
                ),
                "equal_floor_audit_rows_supported": [
                    {"region": r["region"], **r["equal_floor_verdict"]}
                    for r in b_rows
                    if r["equal_floor"]
                ],
            },
            "catalog": {
                "rows": int(len(catalog)),
                "days": int(len(days)),
                "first": str(days[0]),
                "last": str(days[-1]),
                "train_end": TRAIN_END,
                "cut": cut,
                "frame_hash_before": catalog_digest,
                "frame_hash_after": catalog_after,
                "frame_unchanged": catalog_digest == catalog_after,
            },
            "protected_files": {
                "before": protected_before,
                "after": output_protected,
                "unchanged": protected_before == output_protected,
            },
            "environment": _env(),
            "runtime_seconds": round(time.time() - started, 1),
            "scope": (
                "research-only comparator; production catalog_card.py untouched; "
                "no live card, ledger, batch or model written"
            ),
        }

        (out / "b_floor_comparator.json").write_text(
            json.dumps({"rows": b_rows, "audit_reference": AUDIT_B_REFERENCE}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out / "score_comparator.json").write_text(
            json.dumps({"rows": score_rows, "skipped": skip_score}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out / "grid_id_comparator.json").write_text(
            json.dumps(grid_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        hashes = {
            "tool": _sha(Path(__file__)),
            "test": _sha(REPO / "tests" / "test_carbon_catalog_v2.py"),
            "catalog_card_json": protected_before.get("data/eval/catalog_card.json"),
            "outputs": {
                name: _sha(out / name)
                for name in (
                    "b_floor_comparator.json",
                    "score_comparator.json",
                    "grid_id_comparator.json",
                    "summary.json",
                )
            },
        }
        (out / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        say(f"frame_unchanged={summary['catalog']['frame_unchanged']} protected_unchanged={summary['protected_files']['unchanged']}")
        say(f"wrote {out}")
        say(f"EXIT={0 if summary['catalog']['frame_unchanged'] and summary['protected_files']['unchanged'] else 1}")
        return summary
    finally:
        log.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Catalog scoring comparator (grid IDs + b floor).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--skip-score", action="store_true", help="structural/b-floor checks only (fast)")
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    clash = [name for name in RESULT_FILES if (args.out / name).exists()]
    if clash and not args.allow_overwrite:
        print(f"refusing to overwrite existing result files in {args.out}: {', '.join(clash)}")
        print("choose a new --out directory (results are append-only)")
        return 3

    summary = run(args.out, skip_score=args.skip_score)
    return 0 if summary["catalog"]["frame_unchanged"] and summary["protected_files"]["unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
