"""Tests for the Carbon data inventory (bounded feasibility, no downloads).

The inventory must count products honestly: a pair with only `.geo.unw` is not
"paired coherence", and a nightly 1-hour cache is not "continuous data".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))

import carbon_inventory as ci  # noqa: E402


REGION = {"kind": "bbox", "min_lon": 174.0, "max_lon": 180.0, "min_lat": -42.0, "max_lat": -37.0}


def test_bbox_overlap_full_partial_none():
    full = {"lon_min": 173.0, "lon_max": 181.0, "lat_min": -43.0, "lat_max": -36.0}
    assert abs(ci.bbox_overlap_frac(full, REGION) - 1.0) < 1e-9
    half = {"lon_min": 174.0, "lon_max": 177.0, "lat_min": -42.0, "lat_max": -37.0}
    assert abs(ci.bbox_overlap_frac(half, REGION) - 3.0 / 6.0) < 1e-9
    none = {"lon_min": 160.0, "lon_max": 170.0, "lat_min": -42.0, "lat_max": -37.0}
    assert ci.bbox_overlap_frac(none, REGION) == 0.0
    assert ci.bbox_overlap_frac({"error": "x"}, REGION) is None


def _fake_frame(root: Path, track: str, frame: str, pairs: list[tuple[str, str, set[str]]]) -> None:
    d = root / track / frame
    d.mkdir(parents=True)
    for d1, d2, kinds in pairs:
        for kind in kinds:
            (d / f"{d1}_{d2}.geo.{kind}.tif").write_bytes(b"x")


def test_inventory_counts_matched_versus_unw_only(tmp_path, monkeypatch):
    root = tmp_path / "insar"
    _fake_frame(root, "999", "999A_1_2", [
        ("20200101", "20200113", {"unw", "cc"}),
        ("20200113", "20200125", {"unw"}),
        ("20200125", "20200206", {"cc"}),
    ])
    monkeypatch.setattr(ci, "INSAR", root)
    out = ci.inventory_insar()
    assert out["totals"]["n_pairs"] == 3
    assert out["totals"]["n_pairs_matched_unw_cc"] == 1
    assert out["totals"]["n_pairs_unw_only"] == 1
    assert out["totals"]["n_pairs_cc_only"] == 1
    assert out["prerequisite"]["paired_coherence_available"] is False
    assert out["totals"]["manifest_records"] == 0


def test_inventory_matched_requires_all_pairs(tmp_path, monkeypatch):
    root = tmp_path / "insar"
    _fake_frame(root, "175", "175D_12845_111312", [
        ("20200101", "20200113", {"unw", "cc"}),
        ("20200113", "20200125", {"unw", "cc"}),
    ])
    monkeypatch.setattr(ci, "INSAR", root)
    out = ci.inventory_insar()
    assert out["totals"]["n_pairs_matched_unw_cc"] == 2
    assert out["prerequisite"]["paired_coherence_available"] is True
    assert out["frames"][0]["slug"] == "hikurangi"
    assert out["frames"][0]["n_epochs"] == 3
    assert out["frames"][0]["median_temporal_baseline_days"] == 12
    assert out["frames"][0]["longest_epoch_gap_days"] == 12


def test_inventory_flags_missing_kermadec(tmp_path, monkeypatch):
    root = tmp_path / "insar"
    _fake_frame(root, "175", "175D_12845_111312", [("20200101", "20200113", {"unw", "cc"})])
    monkeypatch.setattr(ci, "INSAR", root)
    out = ci.inventory_insar()
    assert out["prerequisite"]["kermadec_frame_available"] is False


def test_station_inventory_reports_duty_and_pairs(tmp_path, monkeypatch):
    cache = tmp_path / "dvv"
    cache.mkdir()
    days_a = ["20250101", "20250102", "20250103", "20250104"]
    days_b = ["20250102", "20250103", "20250104", "20250105"]
    for d in days_a:
        (cache / f"NZ.BFZ.HHZ.{d}.npy").write_bytes(b"x")
    for d in days_b:
        (cache / f"NZ.PUZ.HHZ.{d}.npy").write_bytes(b"x")
    monkeypatch.setattr(ci, "DVV_CACHE", cache)
    monkeypatch.setattr(ci, "DVV_RAW", tmp_path / "no_raw")
    monkeypatch.setattr(ci, "WAVE_HIST", tmp_path / "no_wave")
    out = ci.inventory_stations()
    assert out["n_stations"] == 2
    assert out["best_pair"]["n_common_days"] == 3
    assert out["best_pair"]["station_a"] == "BFZ"
    assert abs(out["best_pair"]["pair_duty_cycle"] - (3 / 3) / 24.0) < 1e-4
    # A 1-hour daily window is never "continuous".
    assert out["prerequisite"]["continuous_records_available"] is False
    assert out["stations"][0]["cached_hours_per_day"] == 1.0


def test_station_inventory_counts_singletons_as_no_pair(tmp_path, monkeypatch):
    cache = tmp_path / "dvv"
    cache.mkdir()
    (cache / "NZ.XYZ.HHZ.20260101.npy").write_bytes(b"x")
    monkeypatch.setattr(ci, "DVV_CACHE", cache)
    monkeypatch.setattr(ci, "DVV_RAW", tmp_path / "no_raw")
    monkeypatch.setattr(ci, "WAVE_HIST", tmp_path / "no_wave")
    out = ci.inventory_stations()
    assert out["n_stations"] == 1
    assert out["pairs"] == []
    assert out["n_pairs_any_overlap"] == 0


def test_run_writes_tables(tmp_path, monkeypatch):
    root = tmp_path / "insar"
    _fake_frame(root, "175", "175D_12845_111312", [("20200101", "20200113", {"unw"})])
    cache = tmp_path / "dvv"
    cache.mkdir()
    (cache / "NZ.BFZ.HHZ.20250101.npy").write_bytes(b"x")
    monkeypatch.setattr(ci, "INSAR", root)
    monkeypatch.setattr(ci, "DVV_CACHE", cache)
    monkeypatch.setattr(ci, "DVV_RAW", tmp_path / "no_raw")
    monkeypatch.setattr(ci, "WAVE_HIST", tmp_path / "no_wave")
    out = tmp_path / "out"
    payload = ci.run(out)
    assert (out / "inventory.json").exists()
    assert (out / "insar_pairs.csv").exists()
    assert (out / "station_overlap.csv").exists()
    assert payload["verdict"]["insar_scoring"] == "blocked"
    assert json.loads((out / "inventory.json").read_text())["experiment"] == "carbon.inventory.v1"


def test_geotiff_tags_read_only_metadata(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "a.geo.unw.tif"
    arr = np.zeros((4, 5), dtype=np.float32)
    tifffile.imwrite(
        path,
        arr,
        extratags=[
            (33550, "d", 3, (0.001, 0.001, 0.0), True),
            (33922, "d", 6, (0.0, 0.0, 0.0, 175.0, -37.0, 0.0), True),
        ],
    )
    tags = ci.read_geotiff_tags(path)
    assert tags["grid_rows"] == 4 and tags["grid_cols"] == 5
    assert abs(tags["lon_min"] - 175.0) < 1e-9
    assert abs(tags["lon_max"] - (175.0 + 0.005)) < 1e-9
    assert abs(tags["lat_min"] - (-37.0 - 0.004)) < 1e-9
