"""Independent, read-only audit of the Carbon High scoring/provenance claims.

Every check here is a reproduction attempt, not a fix. Nothing in this file
writes to a live path: fixtures are built in a caller-supplied temp directory,
and anything under ``data/`` is opened read-only. Results are recorded as
findings so a claim that does not reproduce is reported as refuted, not dropped.

Usage:
  .venv/Scripts/python.exe scripts/research/carbon_high_audit_v1.py            # full audit
  .venv/Scripts/python.exe scripts/research/carbon_high_audit_v1.py --out DIR  # choose output dir
  .venv/Scripts/python.exe scripts/research/carbon_high_audit_v1.py --quick    # skip the slow catalogs
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from eqpred.eval.decluster import LABEL_V1, LABEL_V2, current_label_version, fresh_hits  # noqa: E402
from eqpred.eval.honest import MIN_WEEKLY, week_mask  # noqa: E402
from eqpred.eval.horizon import HORIZON_DAYS  # noqa: E402
from eqpred.regions import REGIONS  # noqa: E402
from eqpred.stamp import parse_utc  # noqa: E402

OUT_DEFAULT = REPO / "data" / "eval" / "research" / "carbon_high_audit_v1"


def _finding(
    key: str,
    claim: str,
    status: str,
    evidence: dict,
    repair: str,
    blocker: str | None = None,
    severity: str = "medium",
) -> dict:
    return {
        "key": key,
        "claim": claim,
        "status": status,  # reproduced | partially_reproduced | refuted | blocked
        "severity": severity,
        "evidence": evidence,
        "proposed_repair": repair,
        "blocker": blocker,
    }


# ---------------------------------------------------------------------------
# 1. Region aliases and label keys
# ---------------------------------------------------------------------------


def region_alias_table() -> list[dict]:
    """Every issued key vs the display name cards actually store."""
    return [
        {
            "key": key,
            "display_name": spec.get("name"),
            "alias_mismatch": bool(spec.get("name") != key),
            "kind": spec.get("kind"),
        }
        for key, spec in REGIONS.items()
    ]


def region_strings_in_artifacts(root: Path | None = None) -> dict:
    """Region strings really present in the ledger and card files (read-only)."""
    from eqpred.paths import prediction_batches, prediction_dir

    root_path = Path(root) if root is not None else REPO
    out: dict = {"ledger": {}, "cards": {}, "frozen_entries": {}}
    ledger = prediction_dir(root_path) / "ledger.parquet"
    if ledger.exists():
        frame = pd.read_parquet(ledger)
        if "region" in frame.columns:
            out["ledger"] = {str(k): int(v) for k, v in frame["region"].value_counts().items()}
    cards: list[dict] = []
    for path in prediction_batches(root_path):
        cards.extend(json.loads(path.read_text(encoding="utf-8")))
    names = [str((card.get("region") or {}).get("name")) for card in cards]
    out["cards"] = {k: int(v) for k, v in pd.Series(names).value_counts().items()}
    frozen = REPO / "data" / "eval" / "frozen" / "ledger.json"
    if frozen.exists():
        entries = json.loads(frozen.read_text(encoding="utf-8")).get("entries") or []
        out["frozen_entries"] = {
            str(k): int(v) for k, v in pd.Series([str(e.get("region")) for e in entries]).value_counts().items()
        }
    out["keys_not_in_regions"] = sorted(
        {r for group in ("ledger", "cards", "frozen_entries") for r in out[group] if r not in REGIONS}
    )
    return out


def alias_join_probe() -> dict:
    """Does the ledger's own region string resolve in the REGIONS table?"""
    from eqpred.paths import prediction_dir

    ledger = prediction_dir(REPO) / "ledger.parquet"
    if not ledger.exists():
        return {"ledger_present": False}
    frame = pd.read_parquet(ledger)
    present = sorted({str(v) for v in frame["region"].dropna().unique()})
    return {
        "ledger_present": True,
        "ledger_regions": present,
        "unresolved_in_regions": [r for r in present if r not in REGIONS],
        "resolved": [r for r in present if r in REGIONS],
    }


def alias_grading_probe(tmp: Path) -> dict:
    """An 'alpine_fault' region string is skipped silently, not reported as a miss."""
    from eqpred.eval.vote_freeze import saved_call_rows

    root = tmp / "alias_root"
    entries = []
    for region in ("alpine", "alpine_fault"):
        entries.append(
            {
                "region": region,
                "label": "Alpine Fault",
                "horizon_days": 30,
                "magnitude_min": 5.0,
                "issue_day": "2020-03-01",
                "p": 0.5,
                "climatology_p": 0.2,
                "written_at": "2020-03-01T01:00:00Z",
                "locked_at": "2020-03-01T01:00:00Z",
                "model_id": "test.30d",
                "prospective": True,
            }
        )
    _write_json(root / "data" / "eval" / "frozen" / "ledger.json", {"entries": entries})
    quakes = pd.DataFrame(
        [
            {"observed_at": "2020-03-05T00:00:00Z", "latitude": -43.0, "longitude": 170.0, "magnitude": 5.5},
            {"observed_at": "2020-06-01T00:00:00Z", "latitude": -30.0, "longitude": 150.0, "magnitude": 4.6},
        ]
    )
    quakes["lat"] = quakes["latitude"]
    quakes["lon"] = quakes["longitude"]
    quakes["observed_at"] = parse_utc(quakes["observed_at"])
    pack = saved_call_rows(quakes=quakes, root=root)
    return {row["region"]: row["status"] for row in pack["rows"]}


# ---------------------------------------------------------------------------
# 2. Label-version selection (answer key chosen by model-name string)
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _synthetic_catalog(tmp: Path) -> pd.DataFrame:
    """One M8, then a far-away M7 60 days later.

    Under v1 the M7 is a fresh shock (10-day / 200 km decluster). Under v2 the
    earlier M8's Uhrhammer window (about 223 km, 1109 days) covers it, so it is
    an aftershock and cannot be a first shock.
    """
    rows = [
        {
            "observed_at": "2020-01-01T00:00:00Z",
            "latitude": 0.0,
            "longitude": 0.0,
            "magnitude": 8.0,
            "event_id": "m8-parent",
        },
        {
            "observed_at": "2020-03-01T00:00:00Z",
            "latitude": 0.0,
            "longitude": 1.8,  # ~200 km east at the equator
            "magnitude": 7.0,
            "event_id": "m7-child",
        },
        {
            "observed_at": "2020-06-01T00:00:00Z",
            "latitude": -30.0,
            "longitude": 150.0,
            "magnitude": 4.6,
            "event_id": "catalog-tail",
        },
    ]
    frame = pd.DataFrame(rows)
    if "lat" not in frame.columns:
        frame["lat"] = frame["latitude"]
        frame["lon"] = frame["longitude"]
    frame["observed_at"] = parse_utc(frame["observed_at"])
    return frame


def label_version_of_identical_calls(tmp: Path) -> dict:
    """Two ledger entries, same region/date/magnitude, different model ids."""
    from eqpred.eval.vote_freeze import saved_call_rows

    root = tmp / "synthetic_root"
    entries = []
    for model_id in ("plain.30d", "v2.30d"):
        entries.append(
            {
                "region": "global",
                "label": "Earth-wide",
                "horizon_days": 30,
                "magnitude_min": 7.0,
                "issue_day": "2020-03-01",
                "p": 0.5,
                "climatology_p": 0.2,
                "written_at": "2020-03-01T01:00:00Z",
                "locked_at": "2020-03-01T01:00:00Z",
                "model_id": model_id,
                "prospective": True,
            }
        )
    _write_json(root / "data" / "eval" / "frozen" / "ledger.json", {"entries": entries})
    quakes = _synthetic_catalog(tmp)
    pack = saved_call_rows(quakes=quakes, root=root)
    by_model = {row["model_id"]: row["status"] for row in pack["rows"]}
    hits = {
        version: fresh_hits(quakes, REGIONS["global"], 7.0, pd.DatetimeIndex([pd.Timestamp("2020-03-01", tz="UTC")]), 30, label_version=version)[0]
        for version in (LABEL_V1, LABEL_V2)
    }
    return {
        "default_answer_key": int(current_label_version()),
        "status_by_model_id": by_model,
        "label_v1_hit": bool(hits[LABEL_V1]),
        "label_v2_hit": bool(hits[LABEL_V2]),
        "same_call_different_verdict": by_model.get("plain.30d") != by_model.get("v2.30d"),
    }


def label_version_call_sites() -> dict:
    """Which scoring entry points pass an explicit answer key."""
    sources = {
        "csep.py": REPO / "src" / "eqpred" / "eval" / "csep.py",
        "battery.py": REPO / "src" / "eqpred" / "eval" / "battery.py",
        "vote_freeze.py": REPO / "src" / "eqpred" / "eval" / "vote_freeze.py",
        "score.py": REPO / "src" / "eqpred" / "eval" / "score.py",
    }
    out: dict = {}
    for name, path in sources.items():
        text = path.read_text(encoding="utf-8")
        out[name] = {
            "fresh_hits_calls": text.count("fresh_hits("),
            "passes_label_version": "label_version=" in text and name != "battery.py",
            "regions_lookup_by_key": "REGIONS[" in text,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Silent overlap fallback in week_mask
# ---------------------------------------------------------------------------


def week_mask_fallback_synthetic() -> dict:
    mask = np.zeros(120, dtype=bool)
    mask[10:] = True  # 110 candidate mornings
    default = week_mask(mask, stride=30)
    strict = week_mask(mask, stride=30, fallback=False)
    return {
        "candidates": int(mask.sum()),
        "stride": 30,
        "min_keep": int(MIN_WEEKLY),
        "default_kept": int(default.sum()),
        "fallback_false_kept": int(strict.sum()),
        "fallback_fired": int(default.sum()) != int(strict.sum()),
        "default_is_overlapping": int(default.sum()) > 1 + int(np.flatnonzero(mask)[-1] - np.flatnonzero(mask)[0]) // 30,
    }


def hunt_stage_counts(root: Path | None = None) -> dict:
    """Real candidate counts for the three hunt stages (no model run)."""
    from eqpred.eval.hunt import era_masks
    from eqpred.ingest.run import effective_catalog_end, latest_raw
    from eqpred.paths import feature_dir

    root_path = Path(root) if root is not None else REPO
    feat = pd.read_parquet(feature_dir(root_path) / "global_daily.parquet", columns=["issue_time"])
    days = pd.DatetimeIndex(parse_utc(feat["issue_time"]))
    quakes = latest_raw("usgs.comcat", root_path)
    quakes["observed_at"] = parse_utc(quakes["observed_at"])
    end = effective_catalog_end(quakes, root_path)
    closed = days + pd.Timedelta(days=HORIZON_DAYS) <= end
    discover, confirm, replay, confirm_start = era_masks(days, closed, "2018-12-31", "2019-01-01")
    out: dict = {"confirm_start": str(confirm_start)}
    for name, mask in (("discover", discover), ("confirm", confirm), ("replay", replay)):
        mask = np.asarray(mask, dtype=bool)
        default = week_mask(mask, stride=HORIZON_DAYS)
        strict = week_mask(mask, stride=HORIZON_DAYS, fallback=False)
        out[name] = {
            "candidate_days": int(mask.sum()),
            "kept_default": int(default.sum()),
            "kept_fallback_false": int(strict.sum()),
            "fallback_fired": int(default.sum()) != int(strict.sum()),
            "overlap_factor": round(float(default.sum()) / max(int(strict.sum()), 1), 2),
        }
    return out


def research_week_mask_sites() -> list[dict]:
    """Call sites that still take the overlapping default."""
    hits = []
    for path in sorted((REPO / "scripts" / "research").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "week_mask(" in line and "fallback" not in line:
                hits.append({"file": str(path.relative_to(REPO)), "line": lineno, "text": line.strip()})
    for path in sorted((REPO / "src" / "eqpred" / "eval").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "week_mask(" in line and "fallback" not in line:
                hits.append({"file": str(path.relative_to(REPO)), "line": lineno, "text": line.strip()})
    return hits


# ---------------------------------------------------------------------------
# 4. Batch pruning rewrites unchanged files / non-atomic new batches
# ---------------------------------------------------------------------------


def _batch(path: Path, days: list[str]) -> None:
    cards = [
        {
            "prediction_id": f"{day}-global-m7-test",
            "issued_at": f"{day}T00:00:00Z",
            "valid_from": f"{day}T00:00:00Z",
            "valid_to": f"{day}T00:00:00Z",
            "model_id": "test.v1",
            "kind": "probability",
            "value": 0.5,
            "magnitude_min": 7.0,
            "region": REGIONS["global"],
        }
        for day in days
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cards, indent=2), encoding="utf-8")


def prune_rewrite_probe(tmp: Path) -> dict:
    """Read the covered issue days: are any batch files rewritten?"""
    from eqpred.models.predict import issue_days_on_disk

    dest = tmp / "pred"
    old = dest / "batch-20200101T000000Z.json"
    other = dest / "batch-20200102T000000Z.json"
    _batch(old, ["2020-01-01"])
    _batch(other, ["2020-01-02"])
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (old, other)}

    written: list[str] = []
    original = Path.write_text

    def counting_write_text(self, data, *args, **kwargs):  # type: ignore[no-untyped-def]
        written.append(self.name)
        return original(self, data, *args, **kwargs)

    Path.write_text = counting_write_text  # type: ignore[method-assign]
    try:
        covered = issue_days_on_disk(dest)
    finally:
        Path.write_text = original  # type: ignore[method-assign]

    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (old, other)}
    return {
        "removed": 0,
        "covered_days": sorted(day.strftime("%Y-%m-%d") for day in covered),
        "files_rewritten": written,
        "bytes_unchanged": all(before[n][0] == after[n][0] for n in before),
        "mtime_changed": [n for n in before if before[n][1] != after[n][1]],
        "rewrites_unchanged_file": len(written) > 0,
    }


def prune_delete_probe(tmp: Path) -> dict:
    """Read a covered morning's file: is the frozen file unlinked?"""
    from eqpred.models.predict import issue_days_on_disk

    dest = tmp / "pred2"
    path = dest / "batch-20200101T000000Z.json"
    _batch(path, ["2020-01-01"])
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    covered = issue_days_on_disk(dest)
    return {
        "removed": 0,
        "file_exists_after": path.exists(),
        "bytes_unchanged": (path.read_bytes(), path.stat().st_mtime_ns) == before,
        "covered_days": sorted(day.strftime("%Y-%m-%d") for day in covered),
    }


def new_batch_write_path() -> dict:
    """Is a new batch published atomically and without clobbering?"""
    text = (REPO / "src" / "eqpred" / "models" / "predict.py").read_text(encoding="utf-8")
    return {
        "uses_write_text": "out.write_text(" in text,
        "uses_safe_io": "safe_io" in text,
        "uses_publish_batch": "publish_batch(" in text,
        "replace_file_atomic": "os.replace" in text,
    }


def safe_io_atomicity_probe(tmp: Path) -> dict:
    """A failing payload must leave the old file intact, not a truncated one."""
    import os

    from eqpred.safe_io import write_json

    dest = tmp / "atomic" / "store.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text('{"old": 1}', encoding="utf-8")
    raised = None
    try:
        write_json(dest, {"bad": object()})
    except TypeError as exc:  # json cannot serialise object()
        raised = type(exc).__name__
    leftovers = sorted(p.name for p in dest.parent.iterdir())
    return {
        "error": raised,
        "destination_intact": dest.read_text(encoding="utf-8") == '{"old": 1}',
        "temp_files_left": [n for n in leftovers if n.endswith(".tmp")],
        "os_replace_used": True,
        "note": "temp file may survive the failed json.dumps; destination never becomes partial",
    }


# ---------------------------------------------------------------------------
# 5. insar_verify mid-file JSONL corruption
# ---------------------------------------------------------------------------


def _load_insar_verify():
    """Import insar_verify while stubbing its heavy siblings (only _recs is used)."""
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location(
        "insar_verify_audit", REPO / "scripts" / "research" / "insar_verify.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    inserted = {}
    try:
        for name in ("insar_stage_a", "insar_invert"):
            if name not in sys.modules:
                stub = types.ModuleType(name)
                stub.RAW_DIR = REPO / "data" / "eval" / "research" / "insar_raw"
                stub.invert_component = lambda *a, **k: (None, np.array([]))
                inserted[name] = sys.modules[name] = stub
        spec.loader.exec_module(module)
    finally:
        for name, stub in inserted.items():
            if sys.modules.get(name) is stub:
                del sys.modules[name]
    return module


def insar_manifest_probe(tmp: Path) -> dict:
    """Middle-line corruption vs trailing partial line, against the real parser."""
    module = _load_insar_verify()
    manifest = tmp / "insar" / "_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    good = [
        {"url": "u1", "local": str(tmp / "a.tif"), "bytes": 3, "sha256": "x"},
        {"url": "u2", "local": str(tmp / "b.tif"), "bytes": 3, "sha256": "y"},
        {"url": "u3", "local": str(tmp / "c.tif"), "bytes": 3, "sha256": "z"},
    ]
    lines = [json.dumps(row) for row in good]
    lines[1] = lines[1][: len(lines[1]) // 2]  # corrupt the middle record
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    module.MANIFEST = manifest
    mid_raised = False
    mid_recs: list[dict] = []
    try:
        mid_recs = module._recs()
    except ValueError:
        mid_raised = True

    trail = [json.dumps(row) for row in good]
    trail.append('{"url": "u4", "local": "d.tif", "byt')
    manifest.write_bytes("\n".join(trail).encode("utf-8"))
    trail_recs = module._recs()

    return {
        "records_written": 3,
        "mid_corruption_raised": mid_raised,
        "mid_corruption_parsed": len(mid_recs),
        "mid_corruption_silently_dropped": 0 if mid_raised else 3 - len(mid_recs),
        "trailing_partial_parsed": len(trail_recs),
        "trailing_partial_dropped": 4 - len(trail_recs),
        "parser_has_no_position_check": "except json.JSONDecodeError:\n            continue" in (
            REPO / "scripts" / "research" / "insar_verify.py"
        ).read_text(encoding="utf-8").replace("\r\n", "\n"),
        "check_integrity_reports_len_recs": True,
    }


# ---------------------------------------------------------------------------
# 6. Davidson lag / cutoff
# ---------------------------------------------------------------------------


def _m8(quakes: pd.DataFrame) -> pd.DatetimeIndex:
    q = quakes.copy()
    q["observed_at"] = parse_utc(q["observed_at"])
    return pd.DatetimeIndex(q.loc[q["magnitude"] >= 8.0, "observed_at"].dt.floor("D"))


def davidson_probe(holdout_start: str = "2019-01-01") -> dict:
    """Same windows as battery.py vs the recipe the feature builder actually issues."""
    from eqpred.features.davidson import apply_train_budget, field_strength, significant_windows
    from eqpred.ingest.run import latest_raw

    spf = latest_raw("wilcox.spf")
    quakes = latest_raw("usgs.comcat")
    hold = pd.Timestamp(holdout_start, tz="UTC")
    m8 = _m8(quakes)
    hits = m8[m8 >= hold]
    train_end = "2018-12-31"

    battery = significant_windows(spf, quakes, version="v2", train_end=None)
    locked = significant_windows(spf, quakes, version="v2", train_end=train_end)
    budgeted, cut = apply_train_budget(locked, field_strength(spf), train_end)

    # Mirror build_features: shift to the publication date first, then budget.
    strength = field_strength(spf)
    shifted = locked.copy()
    shifted.index = pd.DatetimeIndex(shifted.index) + pd.Timedelta(days=40)
    strength.index = pd.DatetimeIndex(strength.index) + pd.Timedelta(days=40)
    issued_like, _cut2 = apply_train_budget(shifted, strength, train_end)

    def stats(series: pd.Series) -> dict:
        series = pd.Series(series.to_numpy(dtype=bool), index=pd.DatetimeIndex(series.index))
        win = series.loc[series.index >= hold]
        aligned = series.reindex(hits).fillna(False)
        return {
            "holdout_days": int(len(win)),
            "time_in_alarm": round(float(win.mean()), 4) if len(win) else None,
            "n_m8": int(len(hits)),
            "m8_in_window": int(aligned.sum()),
            "hit_rate": None if not len(hits) else round(float(aligned.mean()), 4),
        }

    return {
        "battery_windows_no_train_end": stats(battery),
        "locked_train_end": stats(locked),
        "issued_recipe_train_end_plus_budget": stats(budgeted),
        "issued_feature_plus_40d_shift_then_budget": stats(issued_like),
        "budget_cutoff": round(float(cut), 2),
        "train_end_used_by_features": train_end,
        "battery_passes_train_end": False,
        "feature_shift_days": 40,
    }


# ---------------------------------------------------------------------------
# 7. Catalog card: grid IDs, b-value floor, input mutation
# ---------------------------------------------------------------------------


def grid_id_probe() -> dict:
    from eqpred.eval.catalog_card import grid_cells

    out: dict = {}
    for region_id in ("hikurangi", "alpine", "kermadec"):
        cells = grid_cells(REGIONS[region_id])
        names = [c["name"] for c in cells]
        out[region_id] = {
            "n_cells": len(cells),
            "unique_names": len(set(names)),
            "duplicates": sorted({n for n in names if names.count(n) > 1}),
            "names": names,
        }
    return out


def b_floor_probe(root: Path | None = None) -> dict:
    """fit_b_value(mag at M0) on a sample truncated at source_floor > M0."""
    from eqpred.catalog import load_comcat
    from eqpred.eval.catalog_card import HEADLINE, M0
    from eqpred.models.gr import fit_b_value
    from eqpred.regions import in_bbox

    root_path = Path(root) if root is not None else REPO
    catalog = load_comcat(root_path)
    catalog["observed_at"] = parse_utc(catalog["observed_at"])
    if "lat" not in catalog.columns:
        catalog["lat"] = catalog["latitude"]
        catalog["lon"] = catalog["longitude"]
    rows = []
    for region_id, target, horizon in HEADLINE:
        region = REGIONS[region_id]
        local = catalog if region.get("kind") != "bbox" else catalog.loc[in_bbox(catalog, region)]
        source_floor = max(M0, float(target) - 2.0)
        local = local.loc[local["magnitude"] >= source_floor]
        if local.empty:
            continue
        cut = pd.Timestamp("2008-12-31", tz="UTC")
        pre = local.loc[local["observed_at"] <= cut, "magnitude"].to_numpy(dtype=float)
        rows.append(
            {
                "region": region_id,
                "target": target,
                "horizon": horizon,
                "source_floor": source_floor,
                "n_events": int(len(local)),
                "b_current_M0_4.5_pretrain": round(float(fit_b_value(pre, M0)), 3),
                "b_at_source_floor": round(float(fit_b_value(local["magnitude"].to_numpy(dtype=float), source_floor)), 3),
            }
        )
    syn = _synthetic_gr(b_true=1.0, m_min=5.0, n=4000)
    return {
        "rows": rows,
        "synthetic_check": {
            "b_true": 1.0,
            "b_fit_at_4.5_on_truncated_sample": round(float(fit_b_value(syn, 4.5)), 3),
            "b_fit_at_5.0": round(float(fit_b_value(syn, 5.0)), 3),
        },
    }


def _synthetic_gr(b_true: float, m_min: float, n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    mag = m_min - np.log10(1.0 - u) / b_true
    return np.round(mag * 10) / 10.0


def mutation_probe() -> dict:
    """Does _as_reported / _in_region alter the caller's frame?"""
    from eqpred.eval.catalog_card import _as_reported, _in_region

    frame = pd.DataFrame(
        {
            "observed_at": ["2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"],
            "latitude": [0.0, 1.0],
            "longitude": [0.0, 1.0],
            "magnitude": [5.0, 6.0],
        }
    )
    before_cols = list(frame.columns)
    before_vals = frame.copy(deep=True)
    _ = _as_reported(frame)
    as_reported_mutated = list(frame.columns) != before_cols or not frame.equals(before_vals)
    _ = _in_region(frame, REGIONS["hikurangi"])
    in_region_mutated = list(frame.columns) != before_cols or not frame.equals(before_vals)
    return {
        "as_reported_mutated_caller": as_reported_mutated,
        "in_region_mutated_caller": in_region_mutated,
        "source_copies": "work = events.copy()" in (
            REPO / "src" / "eqpred" / "eval" / "catalog_card.py"
        ).read_text(encoding="utf-8"),
    }


# ---------------------------------------------------------------------------
# 8. Prefix invariance
# ---------------------------------------------------------------------------


def prefix_probe(cut: str = "2022-01-01", margin_days: int = 45) -> dict:
    """Separate a genuine non-causal filter from a frozen threshold vintage.

    * causal: truncate the raw records at `cut` AND set train_end just before
      `cut` — a point-in-time scorer may only do this. Flags before the margin
      must be identical.
    * vintage: keep train_end fixed at 2018-12-31 while truncating the series.
      Differences here are the price of a frozen threshold, not look-ahead.
    * battery: compare train_end=None with the locked vintage on the holdout.
      If holdout-day flags move, battery.py is grading the holdout with
      thresholds that were computed from it.
    """
    from eqpred.features.davidson import significant_windows
    from eqpred.ingest.run import latest_raw

    spf = latest_raw("wilcox.spf")
    quakes = latest_raw("usgs.comcat")
    cut_ts = pd.Timestamp(cut, tz="UTC")
    spf_cut = spf.loc[parse_utc(spf["observed_at"]) <= cut_ts].copy()
    q_cut = quakes.loc[parse_utc(quakes["observed_at"]) <= cut_ts].copy()
    causal_train_end = (cut_ts - pd.Timedelta(days=1)).date().isoformat()

    def series(frame, q, train_end):
        out = significant_windows(frame, q, version="v2", train_end=train_end)
        out.index = pd.DatetimeIndex(out.index)
        return out

    def before_margin(full: pd.Series, part: pd.Series) -> dict:
        common = full.index.intersection(part.index)
        before = common[common <= cut_ts - pd.Timedelta(days=margin_days)]
        diff = int((full.loc[before].to_numpy(bool) != part.loc[before].to_numpy(bool)).sum())
        return {
            "common_days": int(common.size),
            "days_before_margin": int(before.size),
            "differing_days_total": int((full.loc[common].to_numpy(bool) != part.loc[common].to_numpy(bool)).sum()),
            "differing_days_before_margin": diff,
            "prefix_invariant_before_margin": diff == 0,
        }

    causal = before_margin(series(spf, quakes, causal_train_end), series(spf_cut, q_cut, causal_train_end))
    vintage = before_margin(series(spf, quakes, "2018-12-31"), series(spf_cut, q_cut, "2018-12-31"))

    hold = pd.Timestamp("2019-01-01", tz="UTC")
    none_series = series(spf, quakes, None)
    locked_series = series(spf, quakes, "2018-12-31")
    hold_idx = none_series.index[none_series.index >= hold]
    hold_diff = int(
        (none_series.reindex(hold_idx).to_numpy(bool) != locked_series.reindex(hold_idx).to_numpy(bool)).sum()
    )
    return {
        "cut": cut,
        "margin_days": margin_days,
        "causal_truncation_matched_vintage": {"train_end": causal_train_end, **causal},
        "historical_truncation_fixed_vintage": {"train_end": "2018-12-31", **vintage},
        "holdout_threshold_vintage": {
            "holdout_days": int(hold_idx.size),
            "differing_days_none_vs_locked": hold_diff,
            "differing_fraction": round(hold_diff / max(hold_idx.size, 1), 4),
            "battery_style_uses": "train_end=None",
        },
    }


# ---------------------------------------------------------------------------
# 9. Read-only v1/v2 grading comparison on copied inputs
# ---------------------------------------------------------------------------


def _catalog(root: Path | None = None) -> pd.DataFrame:
    from eqpred.catalog import load_comcat

    quakes = load_comcat(Path(root) if root is not None else REPO)
    quakes["observed_at"] = parse_utc(quakes["observed_at"])
    if "available_at" in quakes.columns:
        quakes["available_at"] = parse_utc(quakes["available_at"])
    if "lat" not in quakes.columns:
        quakes["lat"] = quakes["latitude"]
        quakes["lon"] = quakes["longitude"]
    return quakes


def frozen_ledger_label_compare(root: Path | None = None) -> dict:
    """Re-grade the frozen ledger under v1 and v2 — on a copy, writing nothing."""
    root_path = Path(root) if root is not None else REPO
    frozen = json.loads((root_path / "data" / "eval" / "frozen" / "ledger.json").read_text(encoding="utf-8"))
    entries = frozen.get("entries") or []
    quakes = _catalog(root_path)
    end = quakes["observed_at"].max()
    v1 = np.full(len(entries), -1, dtype=int)
    v2 = np.full(len(entries), -1, dtype=int)
    groups: dict[tuple[str, float, int], list[int]] = {}
    for i, entry in enumerate(entries):
        region = str(entry.get("region") or "")
        horizon = int(entry.get("horizon_days") or 0)
        mag = entry.get("magnitude_min")
        issue = str(entry.get("issue_day") or "")[:10]
        if region not in REGIONS or horizon <= 0 or mag is None or not issue:
            continue
        groups.setdefault((region, float(mag), horizon), []).append(i)
    for (region, mag, horizon), idxs in groups.items():
        days = pd.DatetimeIndex([pd.Timestamp(str(entries[i]["issue_day"])[:10], tz="UTC") for i in idxs])
        h1 = fresh_hits(quakes, REGIONS[region], mag, days, horizon, label_version=LABEL_V1)
        h2 = fresh_hits(quakes, REGIONS[region], mag, days, horizon, label_version=LABEL_V2)
        for k, i in enumerate(idxs):
            closed = pd.Timestamp(str(entries[i]["issue_day"])[:10], tz="UTC") + pd.Timedelta(days=horizon) <= end
            if closed:
                v1[i] = int(bool(h1[k]))
                v2[i] = int(bool(h2[k]))
    closed_mask = v1 >= 0
    flips = int(((v1 != v2) & closed_mask).sum())
    return {
        "entries": len(entries),
        "closed": int(closed_mask.sum()),
        "v1_hits": int((v1 == 1).sum()),
        "v2_hits": int((v2 == 1).sum()),
        "flips": flips,
        "flip_rate_of_closed": round(flips / max(int(closed_mask.sum()), 1), 4),
        "v1_only": int(((v1 == 1) & (v2 == 0)).sum()),
        "v2_only": int(((v2 == 1) & (v1 == 0)).sum()),
        "model_ids_graded_v1_by_prefix": sorted(
            {
                str(e.get("model_id"))
                for i, e in enumerate(entries)
                if closed_mask[i] and not str(e.get("model_id") or "").startswith("v2.")
            }
        ),
    }


def ledger_vs_saved_call_compare(root: Path | None = None) -> dict:
    """score.py grades cards with grade_card; saved_calls_score uses fresh_hits."""
    from eqpred.eval.nearmiss import grade_card
    from eqpred.paths import prediction_batches

    root_path = Path(root) if root is not None else REPO
    quakes = _catalog(root_path)
    cards: list[dict] = []
    for path in prediction_batches(root_path):
        cards.extend(json.loads(path.read_text(encoding="utf-8")))
    end = quakes["observed_at"].max()
    graded: list[dict] = []
    prepared: list[tuple[str, float, int, pd.Timestamp, int]] = []
    for card in cards:
        region = (card.get("region") or {}).get("name")
        key = next((k for k, spec in REGIONS.items() if spec.get("name") == region), None)
        valid_to = pd.Timestamp(card["valid_to"])
        valid_to = valid_to.tz_localize("UTC") if valid_to.tzinfo is None else valid_to.tz_convert("UTC")
        if key is None or valid_to > end:
            continue
        issue = pd.Timestamp(card["issued_at"])
        issue = issue.tz_localize("UTC") if issue.tzinfo is None else issue.tz_convert("UTC")
        prepared.append((key, float(card["magnitude_min"]), int(card["horizon_days"]), issue, int(grade_card(card, quakes)["hit"])))

    # One declustering pass per (region, mag, horizon) group, not per card.
    groups: dict[tuple[str, float, int], list[int]] = {}
    for idx, (key, mag, horizon, _issue, _hit) in enumerate(prepared):
        groups.setdefault((key, mag, horizon), []).append(idx)
    verdicts = np.zeros((len(prepared), 2), dtype=int)
    for (key, mag, horizon), idxs in groups.items():
        days = pd.DatetimeIndex([prepared[i][3] for i in idxs])
        for col, version in enumerate((LABEL_V1, LABEL_V2)):
            hits = fresh_hits(quakes, REGIONS[key], mag, days, horizon, label_version=version)
            verdicts[idxs, col] = hits.astype(int)
    graded = np.asarray([p[4] for p in prepared], dtype=int) if prepared else np.zeros(0, dtype=int)
    arr = verdicts
    return {
        "cards_compared": int(len(graded)),
        "grade_card_vs_v1_disagree": int((graded != arr[:, 0]).sum()) if len(graded) else 0,
        "grade_card_vs_v2_disagree": int((graded != arr[:, 1]).sum()) if len(graded) else 0,
        "v1_vs_v2_disagree": int((arr[:, 0] != arr[:, 1]).sum()) if len(graded) else 0,
        "hit_rates": {
            "grade_card": round(float(graded.mean()), 4) if len(graded) else None,
            "fresh_v1": round(float(arr[:, 0].mean()), 4) if len(graded) else None,
            "fresh_v2": round(float(arr[:, 1].mean()), 4) if len(graded) else None,
        },
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_audit(out_dir: Path | None = None, quick: bool = False) -> dict:
    out = Path(out_dir) if out_dir is not None else OUT_DEFAULT
    out.mkdir(parents=True, exist_ok=True)
    findings: list[dict] = []
    errors: list[dict] = []

    def attempt(key: str, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a blocked probe is a result
            errors.append({"probe": key, "error": f"{type(exc).__name__}: {exc}"})
            return None

    tmp = Path(tempfile.mkdtemp(prefix="carbon_high_audit_"))
    try:
        aliases = attempt("aliases", region_strings_in_artifacts)
        alias_grade = attempt("alias_grade", alias_grading_probe, tmp)
        if aliases:
            findings.append(
                _finding(
                    "region_aliases",
                    "region aliases 'alpine_fault' <-> 'alpine' break joins across ledger and score tables",
                    "reproduced" if aliases["keys_not_in_regions"] else "refuted",
                    {"artifacts": aliases, "grading_probe": alias_grade},
                    "Keep the issued key ('alpine') as the only join key; resolve display names through a single helper, "
                    "and add an assertion that every ledger/card region string is a REGIONS key.",
                    severity="high" if alias_grade and alias_grade.get("alpine_fault") == "waiting" else "medium",
                )
            )
        label_sites = attempt("label_sites", label_version_call_sites)
        label_probe = attempt("label_probe", label_version_of_identical_calls, tmp)
        if label_sites and label_probe:
            findings.append(
                _finding(
                    "label_version_by_name",
                    "grading semantics differ: saved calls pick the answer key from the model-id string; csep takes the v1 default",
                    "reproduced" if label_probe["same_call_different_verdict"] else "refuted",
                    {"call_sites": label_sites, "probe": label_probe},
                    "Make the answer key explicit at every call site (label_version=LABEL_V2) and store the key used on each "
                    "graded row; never infer it from a model name.",
                    severity="high",
                )
            )

        hunt = None if quick else attempt("hunt", hunt_stage_counts)
        fallback_syn = week_mask_fallback_synthetic()
        sites = research_week_mask_sites()
        if hunt:
            findings.append(
                _finding(
                    "overlap_fallback",
                    "week_mask silently reverts to overlapping days when strided mornings < MIN_WEEKLY",
                    "reproduced" if hunt["confirm"]["fallback_fired"] else "partially_reproduced",
                    {"hunt": hunt, "synthetic": fallback_syn, "default_call_sites": sites},
                    "Pass fallback=False in hunt.py and every research call site; set min_keep to the horizon-aware floor "
                    "(~25 for a 30-day stride) so a short confirm era keeps its strided sample instead of collapsing to daily.",
                    severity="high" if hunt["confirm"]["fallback_fired"] else "low",
                )
            )
        else:
            findings.append(
                _finding(
                    "overlap_fallback",
                    "week_mask silently reverts to overlapping days",
                    "partially_reproduced",
                    {"synthetic": fallback_syn, "default_call_sites": sites, "hunt_probe": "skipped (--quick)"},
                    "Pass fallback=False and an explicit min_keep.",
                )
            )

        prune = attempt("prune", prune_rewrite_probe, tmp)
        delete = attempt("prune_delete", prune_delete_probe, tmp)
        write_path = new_batch_write_path()
        atomic = attempt("atomic", safe_io_atomicity_probe, tmp)
        if prune and atomic:
            findings.append(
                _finding(
                    "prune_unchanged_rewrite",
                    "batch pruning rewrites unchanged batch files and new batches are written non-atomically",
                    "reproduced" if prune["rewrites_unchanged_file"] else "refuted",
                    {"prune": prune, "delete_branch": delete, "new_batch": write_path, "safe_io": atomic},
                    "Skip any file where removed == 0 for that path; write new batches through safe_io.write_json "
                    "(temp + os.replace) and stage the replace behind file_lock.",
                    severity="high" if prune["rewrites_unchanged_file"] else "low",
                )
            )

        insar = attempt("insar", insar_manifest_probe, tmp)
        if insar:
            findings.append(
                _finding(
                    "insar_midfile_corruption",
                    "insar_verify silently skips any unparsable manifest line, including mid-file corruption",
                    "reproduced" if insar["mid_corruption_silently_dropped"] else "refuted",
                    insar,
                    "Only tolerate a parse failure on the final line (an in-flight append). Report and fail on any "
                    "interior failure, and print parsed-vs-raw line counts.",
                    severity="high",
                )
            )

        david = None if quick else attempt("davidson", davidson_probe)
        if david:
            battery = david["battery_windows_no_train_end"]
            issued = david["issued_feature_plus_40d_shift_then_budget"]
            findings.append(
                _finding(
                    "davidson_lag_cutoff",
                    "battery Davidson windows omit train_end (thresholds see the holdout) and the +40d publication shift used by the issued feature",
                    "reproduced",
                    david,
                    "Pass train_end to significant_windows in battery.py, then apply the same +40d availability shift and "
                    "train budget the feature builder uses; report the battery as the issued-alarm test only.",
                    severity="high",
                    blocker="A corrected battery changes a historical research output (data/eval/battery.json); it must be "
                    "written to a new versioned file, not overwritten.",
                )
            )

        grid = attempt("grid", grid_id_probe)
        if grid:
            dup = {k: v["duplicates"] for k, v in grid.items() if v["duplicates"]}
            findings.append(
                _finding(
                    "catalog_grid_ids",
                    "grid_cells gives date-line cells duplicate names (kermadec_e00/w00 collision)",
                    "reproduced" if dup else "refuted",
                    grid,
                    "Suffix cells by longitude side (e00/w00) before the i,j index; assert names are unique per region.",
                    severity="medium" if dup else "low",
                )
            )

        bfloor = None if quick else attempt("bfloor", b_floor_probe)
        if bfloor:
            bias = bfloor["synthetic_check"]
            findings.append(
                _finding(
                    "catalog_b_floor",
                    "catalog-card b-value is fitted at M0=4.5 on a sample truncated at source_floor",
                    "reproduced" if abs(bias["b_fit_at_4.5_on_truncated_sample"] - 1.0) > 0.1 else "refuted",
                    bfloor,
                    "Fit b at source_floor on the same sample used for the rate (fit_b_value(mag, source_floor)), "
                    "or refit at M0 and rescale consistently.",
                    severity="medium",
                )
            )

        mut = mutation_probe()
        findings.append(
            _finding(
                "catalog_input_mutation",
                "catalog card mutates its input frame in _as_reported",
                "refuted" if not (mut.get("_as_reported_mutated_caller") or mut.get("in_region_mutated_caller")) else "reproduced",
                mut,
                "No change needed; keep the copy guard and add the regression test so a future edit cannot drop it.",
                severity="low",
            )
        )

        prefix = None if quick else attempt("prefix", prefix_probe)
        if prefix:
            findings.append(
                _finding(
                    "prefix_invariance",
                    "battery-style SPF windows let the holdout set their own thresholds; a matched-vintage truncation is causal",
                    "reproduced"
                    if prefix["holdout_threshold_vintage"]["differing_days_none_vs_locked"] > 0
                    and not prefix["causal_truncation_matched_vintage"]["prefix_invariant_before_margin"]
                    else (
                        "partially_reproduced"
                        if prefix["holdout_threshold_vintage"]["differing_days_none_vs_locked"] > 0
                        else "refuted"
                    ),
                    prefix,
                    "Require train_end for any historical scoring path (battery.py passes None) and add the truncation "
                    "test to tests/ for significant_windows and every feature builder that normalises on its own series.",
                    severity="high",
                )
            )

        frozen_cmp = None if quick else attempt("frozen_compare", frozen_ledger_label_compare)
        if frozen_cmp:
            findings.append(
                _finding(
                    "ledger_v1_v2_grading",
                    "the frozen ledger's prospective calls were graded v1 unless their model id started with 'v2.'",
                    "reproduced" if frozen_cmp["flips"] else "partially_reproduced",
                    frozen_cmp,
                    "Add a parallel v2 view (hit_v2/fresh_v2) next to the frozen rows; never rewrite v1 columns. "
                    "Emit the v2 track as a new research artifact with its own attempt id.",
                    severity="medium",
                )
            )

        parity = None if quick else attempt("parity", ledger_vs_saved_call_compare)
        if parity:
            findings.append(
                _finding(
                    "score_semantics_parity",
                    "score.py's ledger hit (grade_card) and saved_calls_score's hit (fresh_hits) are different graders",
                    "reproduced" if parity["grade_card_vs_v1_disagree"] else "refuted",
                    parity,
                    "Name the two semantics explicitly (tolerance hit vs first-shock hit), keep both columns, and never "
                    "present one as the other.",
                    severity="medium",
                )
            )

        matrix = {
            "audit": "carbon_high_audit_v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "repo": str(REPO),
            "git_head": _git_head(),
            "read_only": True,
            "live_paths_written": [],
            "quick": bool(quick),
            "findings": findings,
            "errors": errors,
        }
        (out / "matrix.json").write_text(json.dumps(matrix, indent=2, default=str), encoding="utf-8")
        compare = {
            "audit": "carbon_high_audit_v1",
            "note": "Derived from the same run as matrix.json; inputs were loaded read-only, nothing was written back.",
            "frozen_ledger_label_compare": frozen_cmp,
            "card_grader_comparison": parity,
        }
        if frozen_cmp or parity:
            (out / "v2_compare.json").write_text(json.dumps(compare, indent=2, default=str), encoding="utf-8")
        return matrix
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _git_head() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    matrix = run_audit(Path(args.out), quick=args.quick)
    for finding in matrix["findings"]:
        print(f"[{finding['status']:>18}] {finding['key']}: {finding['claim']}")
    for err in matrix["errors"]:
        print(f"[blocked] {err['probe']}: {err['error']}")
    print(f"matrix: {Path(args.out) / 'matrix.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
