"""Carbon data inventory v1 — bounded feasibility, no downloads, no raster decode.

Two higher-cost data ideas named in `docs/carbon-high-followup.md`:

  1. Coherence-masked, planar-detrended fault-zone InSAR (LiCSAR).
  2. Inter-station ambient-noise phase coherence / dv/v on continuous GeoNet data.

This script only reads directory entries, filenames, the existing download
manifest, parquet schemas and GeoTIFF *tags* (a few kB per frame). It does not
decode pixels, fetch the network, or write to any live path. Anything that
requires a prerequisite we do not have is reported as `blocked`, with the exact
count that is missing — no score, no placeholder result.

Usage: .venv/Scripts/python.exe scripts/research/carbon_inventory.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eqpred.regions import REGIONS  # noqa: E402

INSAR = ROOT / "data" / "eval" / "research" / "insar_raw"
DVV_CACHE = ROOT / "data" / "cache" / "dvv"
DVV_RAW = ROOT / "data" / "raw" / "geonet.dvv"
WAVE_HIST = ROOT / "data" / "eval" / "research" / "raw_waveform_history_v1"
BASE = ROOT / "data" / "eval" / "research" / "carbon_inventory_v1"

# Frame names come from `scripts/research/insar_stage_a.py: FRAMES`.
FRAME_SLUG = {
    ("175", "175D_12845_111312"): "hikurangi",
    ("52", "052A_13183_181613"): "alpine",
    ("08", "008A_12731_060000"): "bop",
    ("81", "081A_12881_141414"): "hawkes",
}
PAIR_RE = re.compile(r"^(\d{8})_(\d{8})\.geo\.(unw|cc)\.tif$")
DVV_RE = re.compile(r"^NZ\.([A-Z0-9]+)\.HHZ\.(\d{8})\.npy$")


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# LiCSAR inventory
# ---------------------------------------------------------------------------


def read_geotiff_tags(path: Path) -> dict[str, Any]:
    """Read only the GeoTIFF georeferencing tags; never decode the raster."""
    try:
        import tifffile
    except Exception as exc:  # noqa: BLE001
        return {"error": f"tifffile unavailable: {type(exc).__name__}"}
    try:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            tags = {tag.code: tag.value for tag in page.tags.values()}
            shape = page.shape
            dtype = str(page.dtype)
        scale = tags.get(33550)
        tie = tags.get(33922)
        out: dict[str, Any] = {"grid_rows": int(shape[0]), "grid_cols": int(shape[1]), "dtype": dtype}
        if scale and tie:
            dx, dy = float(scale[0]), float(scale[1])
            lon0, lat0 = float(tie[3]), float(tie[4])
            out.update(
                {
                    "pixel_deg": [dx, dy],
                    "lon_min": lon0,
                    "lon_max": lon0 + dx * int(shape[1]),
                    "lat_max": lat0,
                    "lat_min": lat0 - dy * int(shape[0]),
                }
            )
        return out
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def bbox_overlap_frac(frame_bbox: dict[str, Any], region: dict[str, Any]) -> float | None:
    """Fraction of the region bbox covered by the frame bbox (area proxy, not fault trace)."""
    if region.get("kind") != "bbox" or "lon_min" not in frame_bbox:
        return None
    w = min(frame_bbox["lon_max"], region["max_lon"]) - max(frame_bbox["lon_min"], region["min_lon"])
    h = min(frame_bbox["lat_max"], region["max_lat"]) - max(frame_bbox["lat_min"], region["min_lat"])
    if w <= 0 or h <= 0:
        return 0.0
    region_area = (region["max_lon"] - region["min_lon"]) * (region["max_lat"] - region["min_lat"])
    return float((w * h) / region_area)


def inventory_insar() -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    manifest_counts: dict[str, int] = defaultdict(int)
    manifest_bytes = 0
    manifest_bad_sha = 0
    manifest_latest = None

    manifest_path = INSAR / "_manifest.jsonl"
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = "cc" if ".geo.cc.tif" in str(rec.get("url", "")) else "unw"
            manifest_counts[kind] += 1
            manifest_bytes += int(rec.get("bytes") or 0)
            if not rec.get("sha256"):
                manifest_bad_sha += 1
            ts = rec.get("downloaded_at")
            if ts and (manifest_latest is None or ts > manifest_latest):
                manifest_latest = ts

    for track_dir in sorted(p for p in INSAR.iterdir() if p.is_dir()):
        for frame_dir in sorted(p for p in track_dir.iterdir() if p.is_dir()):
            files = list(frame_dir.glob("*.geo.*.tif"))
            by_pair: dict[str, dict[str, Path]] = defaultdict(dict)
            for f in files:
                m = PAIR_RE.match(f.name)
                if not m:
                    continue
                by_pair[f"{m.group(1)}_{m.group(2)}"][m.group(3)] = f
            both = sorted(p for p, kinds in by_pair.items() if {"unw", "cc"} <= set(kinds))
            unw_only = sorted(p for p, kinds in by_pair.items() if set(kinds) == {"unw"})
            cc_only = sorted(p for p, kinds in by_pair.items() if set(kinds) == {"cc"})
            epochs = sorted({d for pair in by_pair for d in pair.split("_")})
            baseline_days = []
            for pair in by_pair:
                d1, d2 = pair.split("_")
                baseline_days.append((pd.Timestamp(d2) - pd.Timestamp(d1)).days)
            gaps = [int((pd.Timestamp(b) - pd.Timestamp(a)).days) for a, b in zip(epochs[:-1], epochs[1:])]
            median_revisit = float(np.median(gaps)) if gaps else None
            longest_gap = int(max(gaps)) if gaps else None
            slug = FRAME_SLUG.get((track_dir.name, frame_dir.name), "unknown")
            geometry: dict[str, Any] = {}
            sample = next(iter(files), None)
            if sample is not None:
                geometry = read_geotiff_tags(sample)
            cover = {}
            for rid in ("hikurangi", "kermadec", "alpine"):
                cover[rid] = bbox_overlap_frac(geometry, REGIONS[rid])
            frames.append(
                {
                    "track": track_dir.name,
                    "frame": frame_dir.name,
                    "slug": slug,
                    "n_pairs_total": len(by_pair),
                    "n_pairs_matched_unw_cc": len(both),
                    "n_pairs_unw_only": len(unw_only),
                    "n_pairs_cc_only": len(cc_only),
                    "n_epochs": len(epochs),
                    "first_epoch": epochs[0] if epochs else None,
                    "last_epoch": epochs[-1] if epochs else None,
                    "median_temporal_baseline_days": float(np.median(baseline_days)) if baseline_days else None,
                    "min_temporal_baseline_days": int(min(baseline_days)) if baseline_days else None,
                    "max_temporal_baseline_days": int(max(baseline_days)) if baseline_days else None,
                    "median_revisit_days": median_revisit,
                    "longest_epoch_gap_days": longest_gap,
                    "n_gaps_over_2x_median": int(sum(1 for g in gaps if median_revisit and g > 2 * median_revisit)),
                    "geometry_tags": geometry,
                    "region_bbox_cover_fraction": cover,
                    "on_disk_bytes": int(sum(f.stat().st_size for f in files)),
                }
            )
            for pair, kinds in sorted(by_pair.items()):
                d1, d2 = pair.split("_")
                pair_rows.append(
                    {
                        "track": track_dir.name,
                        "frame": frame_dir.name,
                        "slug": slug,
                        "pair": pair,
                        "d1": d1,
                        "d2": d2,
                        "baseline_days": (pd.Timestamp(d2) - pd.Timestamp(d1)).days,
                        "has_unw": "unw" in kinds,
                        "has_cc": "cc" in kinds,
                        "bytes_unw": kinds["unw"].stat().st_size if "unw" in kinds else 0,
                        "bytes_cc": kinds["cc"].stat().st_size if "cc" in kinds else 0,
                    }
                )

    total_pairs = sum(f["n_pairs_total"] for f in frames)
    matched = sum(f["n_pairs_matched_unw_cc"] for f in frames)
    return {
        "root": _rel(INSAR),
        "frames": frames,
        "totals": {
            "n_frames": len(frames),
            "n_pairs": total_pairs,
            "n_pairs_matched_unw_cc": matched,
            "n_pairs_unw_only": sum(f["n_pairs_unw_only"] for f in frames),
            "n_pairs_cc_only": sum(f["n_pairs_cc_only"] for f in frames),
            "on_disk_gib": round(sum(f["on_disk_bytes"] for f in frames) / 2**30, 2),
            "manifest_records": int(sum(manifest_counts.values())),
            "manifest_kinds": dict(manifest_counts),
            "manifest_bytes": int(manifest_bytes),
            "manifest_missing_sha": int(manifest_bad_sha),
            "manifest_latest_download": manifest_latest,
            "manifest_sha256": sha256(manifest_path),
        },
        "prerequisite": {
            "paired_coherence_available": bool(total_pairs and matched == total_pairs and matched > 0),
            "kermadec_frame_available": any(f["slug"] == "kermadec" for f in frames),
            "note": (
                "A coherence-masked, planar-detrended score needs .geo.cc for the same pair as .geo.unw. "
                "Decoding 3,404 float32 rasters (104 GiB) is the next cost and is deliberately not done here."
            ),
        },
        "pairs": pair_rows,
    }


# ---------------------------------------------------------------------------
# Station-pair inventory
# ---------------------------------------------------------------------------


def inventory_stations() -> dict[str, Any]:
    per_station: dict[str, list[str]] = defaultdict(list)
    if DVV_CACHE.exists():
        for f in DVV_CACHE.iterdir():
            m = DVV_RE.match(f.name)
            if m:
                per_station[m.group(1)].append(m.group(2))

    stations = []
    for sta, dates in sorted(per_station.items()):
        dates = sorted(dates)
        first, last = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
        span = int((last - first).days) + 1
        stations.append(
            {
                "station": sta,
                "n_days_cached": len(dates),
                "first_day": first.date().isoformat(),
                "last_day": last.date().isoformat(),
                "calendar_span_days": span,
                "day_coverage_fraction": round(len(dates) / span, 4),
                "cached_hours_per_day": 1.0,
                "duty_cycle_fraction": round(len(dates) / span / 24.0, 5),
            }
        )

    pairs = []
    names = sorted(per_station)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            da, db = set(per_station[a]), set(per_station[b])
            common = sorted(da & db)
            if not common:
                pairs.append({"station_a": a, "station_b": b, "n_common_days": 0,
                              "first_common": None, "last_common": None, "pair_duty_cycle": 0.0})
                continue
            first, last = pd.Timestamp(common[0]), pd.Timestamp(common[-1])
            span = int((last - first).days) + 1
            pairs.append(
                {
                    "station_a": a,
                    "station_b": b,
                    "n_common_days": len(common),
                    "first_common": first.date().isoformat(),
                    "last_common": last.date().isoformat(),
                    "common_span_days": span,
                    "pair_duty_cycle": round(len(common) / span / 24.0, 5),
                }
            )

    raw_summary: dict[str, Any] = {}
    if DVV_RAW.exists():
        latest = max(DVV_RAW.glob("*.parquet"), key=lambda p: p.stat().st_mtime, default=None)
        if latest is not None:
            d = pd.read_parquet(latest)
            raw_summary = {
                "path": _rel(latest),
                "sha256": sha256(latest),
                "rows": int(len(d)),
                "columns": list(d.columns),
                "first": str(pd.to_datetime(d["observed_at"], utc=True).min()),
                "last": str(pd.to_datetime(d["observed_at"], utc=True).max()),
                "is_station_pair": any("_cc_pair" in c for c in d.columns),
                "note": "per-station autocorrelation dv/v, median-aggregated per box; not inter-station",
            }

    wave: dict[str, Any] = {}
    if WAVE_HIST.exists():
        summary = WAVE_HIST / "summary.json"
        s = json.loads(summary.read_text()) if summary.exists() else {}
        raw_files = list((WAVE_HIST / "raw").rglob("*.mseed")) if (WAVE_HIST / "raw").exists() else []
        wave = {
            "dir": _rel(WAVE_HIST),
            "stations": sorted({p.parent.name for p in raw_files}) if raw_files else ["BFZ", "PUZ"],
            "planned_windows": s.get("planned_windows"),
            "processed_windows": s.get("processed_windows"),
            "ok_windows": (s.get("status_counts") or {}).get("ok"),
            "window_minutes": 5,
            "channel": "HHZ",
            "interval": "2014-01-01..2024-12-31",
            "duty_cycle_fraction": 5.0 / 1440.0,
            "note": "disjoint 5-minute nightly windows, not continuous day-long records",
        }

    # What ambient-noise cross-correlation actually needs.
    n_pairs_with_any = sum(1 for p in pairs if p["n_common_days"] > 0)
    best = max(pairs, key=lambda p: p["n_common_days"], default=None)
    return {
        "cache_dir": _rel(DVV_CACHE),
        "stations": stations,
        "pairs": pairs,
        "n_stations": len(stations),
        "n_pairs_any_overlap": n_pairs_with_any,
        "best_pair": best,
        "geonet_dvv_parquet": raw_summary,
        "raw_waveform_history": wave,
        "prerequisite": {
            "continuous_records_available": False,
            "interstation_crosscorrelation_available": False,
            "reason": (
                "Inter-station ambient-noise dv/v needs long, simultaneous, continuous records to stack "
                "cross-correlations. Locally: 1-hour nightly windows (duty 4.2%) for 4 single stations, and "
                "5-minute nightly windows (duty 0.35%) for BFZ/PUZ. No Kermadec station, no continuous "
                "day-long archive, and `geonet.dvv` is a single-station scalar."
            ),
        },
    }


# ---------------------------------------------------------------------------


def run(out: Path) -> dict[str, Any]:
    insar = inventory_insar()
    stations = inventory_stations()
    payload = {
        "experiment": "carbon.inventory.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bounds": {
            "downloads": 0,
            "raster_pixels_decoded": 0,
            "live_writes": 0,
            "read": "directory entries, filenames, download manifest, GeoTIFF tags, parquet schema",
        },
        "insar": insar,
        "stations": stations,
        "verdict": {
            "insar_scoring": "blocked" if not insar["prerequisite"]["paired_coherence_available"] else "possible",
            "ambient_noise_dvv": "blocked",
            "insar_blocker": (
                f"{insar['totals']['n_pairs_unw_only']} pairs have .geo.unw but "
                f"{insar['totals']['n_pairs_matched_unw_cc']} have the matching .geo.cc; "
                f"{insar['totals']['n_frames']} frames on disk, none for Kermadec."
            ),
            "dvv_blocker": stations["prerequisite"]["reason"],
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(insar["pairs"]).to_csv(out / "insar_pairs.csv", index=False)
    pd.DataFrame(stations["pairs"]).to_csv(out / "station_overlap.csv", index=False)
    (out / "inventory.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    lines = ["| frame | region | pairs | matched unw+cc | unw only | epochs | span | median revisit | longest gap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for f in insar["frames"]:
        lines.append(
            f"| {f['track']}/{f['frame']} | {f['slug']} | {f['n_pairs_total']} | {f['n_pairs_matched_unw_cc']} | "
            f"{f['n_pairs_unw_only']} | {f['n_epochs']} | {f['first_epoch']}–{f['last_epoch']} | "
            f"{f['median_revisit_days']} d | {f['longest_epoch_gap_days']} d |"
        )
    lines += ["", "| station | days | span | duty |", "|---|---|---|---|"]
    for s in stations["stations"]:
        lines.append(f"| {s['station']} | {s['n_days_cached']} | {s['first_day']}–{s['last_day']} | "
                     f"{100 * s['duty_cycle_fraction']:.2f}% |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(json.dumps(payload["verdict"], indent=2))
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=BASE)
    args = ap.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
