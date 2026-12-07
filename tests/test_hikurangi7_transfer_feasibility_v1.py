"""Tests for the Hikurangi-7 transfer feasibility audit (v1).

Hermetic: synthetic frames only. The research script is loaded by path so the
test does not depend on the run directory or the live archive.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_transfer_feasibility_v1.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("hikurangi7_transfer_feasibility_v1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


tf = _load_module()


def _events(rows):
    frame = pd.DataFrame(rows)
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True)
    if "available_at" not in frame.columns:
        frame["available_at"] = frame["observed_at"]
    else:
        frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True)
    return frame


def test_era_of_boundaries():
    assert tf.era_of(1964) == "1964-1975"
    assert tf.era_of(1975) == "1964-1975"
    assert tf.era_of(1976) == "1976-1989"
    assert tf.era_of(1990) == "1990-1999"
    assert tf.era_of(2026) == "2020-2026"
    assert tf.era_of(1963) is None


def test_spherical_area_one_degree_at_equator():
    region = {"min_lon": 0.0, "max_lon": 1.0, "min_lat": 0.0, "max_lat": 1.0}
    assert tf.spherical_rect_area_km2(region) == pytest.approx(12364.0, rel=1e-3)


def test_hikurangi_area_is_about_270k_km2():
    area = tf.spherical_rect_area_km2(tf.REGIONS["hikurangi"])
    assert 250_000 < area < 300_000


def test_thrust_mask_inclusive_and_nan_safe():
    mask = tf.thrust_mask(pd.Series([45.0, 90.0, 135.0, 44.9, 135.1, np.nan]))
    assert mask.tolist() == [True, True, True, False, False, False]


def test_is_moment_type():
    assert tf.is_moment_type("mww")
    assert tf.is_moment_type("Mw")
    assert tf.is_moment_type("mwc")
    assert not tf.is_moment_type("mb")
    assert not tf.is_moment_type("ms")
    assert not tf.is_moment_type(None)


def test_decluster_v2_drops_nearby_later_aftershock():
    frame = _events(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "magnitude": 6.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "2020-01-02T00:00:00Z", "magnitude": 5.2, "lat": -40.1, "lon": 178.1},
        ]
    )
    keep = tf.decluster_causal_v2(frame, frame, 200.0, 10.0)
    assert keep["magnitude"].tolist() == [6.0]


def test_decluster_v2_keeps_far_event():
    frame = _events(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "magnitude": 6.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "2020-01-02T00:00:00Z", "magnitude": 5.2, "lat": -44.0, "lon": 178.0},
        ]
    )
    keep = tf.decluster_causal_v2(frame, frame, 200.0, 10.0)
    assert len(keep) == 2


def test_decluster_v2_keeps_larger_later_event():
    frame = _events(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "2020-01-02T00:00:00Z", "magnitude": 6.0, "lat": -40.1, "lon": 178.1},
        ]
    )
    keep = tf.decluster_causal_v2(frame, frame, 200.0, 10.0)
    assert len(keep) == 2


def test_weekly_stats_basic_and_closure():
    frame = _events(
        [
            {"observed_at": "2020-01-02T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "2020-01-20T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
        ]
    )
    stats = tf.weekly_stats(frame, pd.Timestamp("2020-02-01T00:00:00Z"), start="2020-01-01")
    assert stats["windows"] == 4
    assert stats["positives"] == 2
    assert stats["episodes"] == 2
    assert stats["rate"] == pytest.approx(0.5)


def test_weekly_stats_empty():
    frame = _events([{"observed_at": "2020-01-02T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0}]).iloc[0:0]
    stats = tf.weekly_stats(frame, pd.Timestamp("2020-02-01T00:00:00Z"), start="2020-01-01")
    assert stats == {"windows": 4, "positives": 0, "rate": 0.0, "episodes": 0}


def test_weekly_stats_consecutive_hits_one_episode():
    frame = _events(
        [
            {"observed_at": "2020-01-02T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "2020-01-09T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
        ]
    )
    stats = tf.weekly_stats(frame, pd.Timestamp("2020-02-01T00:00:00Z"), start="2020-01-01")
    assert stats["positives"] == 2
    assert stats["episodes"] == 1


def test_attach_gcmt_nearest_of_two():
    events = _events([{"observed_at": "2020-01-01T00:00:00Z", "magnitude": 6.0, "lat": 0.0, "lon": 0.0}])
    gcmt = pd.DataFrame(
        [
            {"observed_at": "2020-01-01T00:01:00Z", "cmt_id": "a", "lat": 0.2, "lon": 0.2, "rake": 90.0, "mw": 6.0},
            {"observed_at": "2020-01-01T00:01:00Z", "cmt_id": "b", "lat": 0.05, "lon": 0.05, "rake": 80.0, "mw": 6.1},
        ]
    )
    gcmt["observed_at"] = pd.to_datetime(gcmt["observed_at"], utc=True)
    out = tf.attach_gcmt(events, gcmt)
    assert bool(out.loc[0, "gcmt_match"])
    assert out.loc[0, "gcmt_rake"] == pytest.approx(80.0)
    assert out.loc[0, "gcmt_mw"] == pytest.approx(6.1)


def test_attach_gcmt_distance_gate():
    events = _events([{"observed_at": "2020-01-01T00:00:00Z", "magnitude": 6.0, "lat": 0.0, "lon": 0.0}])
    gcmt = pd.DataFrame(
        [{"observed_at": "2020-01-01T00:01:00Z", "cmt_id": "a", "lat": 2.0, "lon": 2.0, "rake": 90.0, "mw": 6.0}]
    )
    gcmt["observed_at"] = pd.to_datetime(gcmt["observed_at"], utc=True)
    out = tf.attach_gcmt(events, gcmt, max_km=10.0)
    assert not bool(out.loc[0, "gcmt_match"])


def test_attach_gcmt_time_gate():
    events = _events([{"observed_at": "2020-01-01T00:00:00Z", "magnitude": 6.0, "lat": 0.0, "lon": 0.0}])
    gcmt = pd.DataFrame(
        [{"observed_at": "2020-01-01T00:10:00Z", "cmt_id": "a", "lat": 0.0, "lon": 0.0, "rake": 90.0, "mw": 6.0}]
    )
    gcmt["observed_at"] = pd.to_datetime(gcmt["observed_at"], utc=True)
    out = tf.attach_gcmt(events, gcmt, max_s=60.0)
    assert not bool(out.loc[0, "gcmt_match"])


def test_magnitude_diagnostics_floor_limited():
    mags = [4.5] * 60 + [5.0] * 20 + [5.5] * 8 + [6.0] * 2
    frame = pd.DataFrame({"magnitude": mags})
    diag = tf.magnitude_diagnostics(frame)
    assert diag["n45"] == 90
    assert diag["n50"] == 30
    assert diag["ratio_50_45"] == pytest.approx(30 / 90)
    assert diag["mode_mag"] == pytest.approx(4.5)
    assert diag["b_mle"] is not None and diag["b_mle"] > 0


def test_first_usable_year():
    frame = _events(
        [
            {"observed_at": "1990-01-01T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
            {"observed_at": "1991-01-01T00:00:00Z", "magnitude": 5.0, "lat": -40.0, "lon": 178.0},
        ]
    )
    region = tf.REGIONS["hikurangi"]
    assert tf.first_usable_year(frame, region, min_count=1) == 1990
    assert tf.first_usable_year(frame, region, min_count=3) is None


def test_sha256_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("abc", encoding="utf-8")
    assert tf.sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_region_class_frames_monotone():
    rows = []
    for i in range(12):
        rows.append(
            {
                "observed_at": f"2020-{1 + (i % 10):02d}-{1 + i:02d}T00:00:00Z",
                "magnitude": 5.0 + 0.1 * (i % 5),
                "depth_km": 20.0 if i % 3 else 100.0,
                "lat": -40.0 + 0.01 * i,
                "lon": 178.0,
            }
        )
    frame = _events(rows)
    gcmt = pd.DataFrame(
        [
            {
                "observed_at": "2020-01-01T00:00:00Z",
                "cmt_id": "a",
                "lat": -40.0,
                "lon": 178.0,
                "rake": 90.0,
                "mw": 6.0,
            }
        ]
    )
    gcmt["observed_at"] = pd.to_datetime(gcmt["observed_at"], utc=True)
    frames = tf.region_class_frames(frame, gcmt, "hikurangi", 5.0)
    assert len(frames["thrust"]) <= len(frames["shallow"]) <= len(frames["box"])
    assert len(frames["mains_thrust"]) <= len(frames["mains_shallow"]) <= len(frames["mains_all"])
