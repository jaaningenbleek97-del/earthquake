"""Hermetic tests for the Hikurangi-7 clock comparator (research-only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "scripts" / "research" / "hikurangi7_clock_comparator_v1.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_clock_comparator_v1", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cc = _load()


def _mains(rows):
    frame = pd.DataFrame(rows)
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True, format="mixed")
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True, format="mixed")
    frame["magnitude"] = frame["magnitude"].astype(float)
    frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    return frame


def test_windows_are_utc_midnight_and_half_open():
    starts = cc.windows("2020-01-01 13:45", "2020-01-31 23:59")
    assert all(s.hour == 0 and s.minute == 0 for s in starts)
    end = starts[0] + pd.Timedelta(days=7)
    times = pd.to_datetime(["2020-01-01T00:00:00Z", end.isoformat()], utc=True)
    mask = cc.in_window(times, starts[0], end)
    assert mask.tolist() == [True, False]


def test_occurrence_label_ignores_publication_time():
    starts = pd.DatetimeIndex(["2020-01-01"], tz="UTC")
    events = _mains([
        {"observed_at": "2020-01-03T00:00:00Z", "available_at": "2020-01-04T00:00:00Z", "magnitude": 5.1},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-02-01T00:00:00Z"))
    assert bool(frame.loc[0, "occurrence_hit"]) is True
    assert frame.loc[0, "verdict"] == "hit"


def test_late_publication_fails_closed_to_unknown_not_miss():
    starts = pd.DatetimeIndex(["2020-01-01"], tz="UTC")
    events = _mains([
        {"observed_at": "2020-01-03T00:00:00Z", "available_at": "2020-01-20T00:00:00Z", "magnitude": 5.2},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-01-20T00:00:00Z"))
    row = frame.loc[0]
    assert bool(row["occurrence_hit"]) is True
    assert row["verdict"] == "unknown"
    assert row["reason"] == "late_first_availability"
    assert row["late_first_availability_events"] == 1


def test_report_clock_can_flip_a_label():
    starts = pd.DatetimeIndex(["2020-01-08"], tz="UTC")
    events = _mains([
        # occurred before the window, first reported inside it
        {"observed_at": "2020-01-07T23:00:00Z", "available_at": "2020-01-08T02:00:00Z", "magnitude": 5.0},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-02-01T00:00:00Z"))
    row = frame.loc[0]
    assert bool(row["occurrence_hit"]) is False
    assert bool(row["report_clock_hit"]) is True
    assert row["verdict"] == "miss"


def test_maturity_cut_is_frontier_ge_end_plus_lag():
    starts = pd.DatetimeIndex(["2020-01-01"], tz="UTC")
    end = starts[0] + pd.Timedelta(days=7)
    assert cc.maturity_mask(starts, end + pd.Timedelta(hours=24))[0]
    assert not cc.maturity_mask(starts, end + pd.Timedelta(hours=23, minutes=59))[0]


def test_frontier_missing_fails_closed_with_explicit_reason():
    cert = cc.certify_inputs(pd.DataFrame({"available_at": [], "magnitude": []}), None, None)
    assert cert["certified"] is False
    assert "missing_queried_through" in cert["reasons"]


def test_available_at_missing_fails_closed():
    catalog = pd.DataFrame({"observed_at": ["2020-01-01"], "magnitude": [5.0]})
    cert = cc.certify_inputs(catalog, pd.Timestamp("2020-02-01T00:00:00Z"), pd.Timestamp("2020-01-01T00:00:00Z"))
    assert cert["certified"] is False
    assert "missing_available_at" in cert["reasons"]


def test_fail_closed_summary_does_not_invent_positives():
    starts = pd.DatetimeIndex(["2020-01-01", "2020-01-08"], tz="UTC")
    frame = cc.fail_closed_frame(starts)
    summary = cc.summarize(frame, {"certified": False, "reasons": ["missing_queried_through"]})
    assert frame["verdict"].tolist() == ["unknown", "unknown"]
    assert summary["occurrence_positives_all_windows"] == 0
    assert summary["graded_windows"] == 0
    assert summary["unknown"] == 2


def test_unknown_is_not_counted_as_a_miss_or_flip():
    starts = pd.DatetimeIndex(["2020-01-01", "2020-01-08"], tz="UTC")
    events = _mains([
        {"observed_at": "2020-01-02T00:00:00Z", "available_at": "2020-01-30T00:00:00Z", "magnitude": 5.0},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-01-20T00:00:00Z"))
    cert = cc.certify_inputs(events, pd.Timestamp("2020-01-20T00:00:00Z"), pd.Timestamp("2020-01-08T00:00:00Z"))
    summary = cc.summarize(frame, cert)
    assert frame.loc[0, "verdict"] == "unknown"
    assert summary["graded_windows"] == 1  # only the empty second window
    assert summary["flips_occurrence_vs_certified_graded"] == 0
    assert summary["occurrence_hits_downgraded_to_unknown"] == 1


def test_on_time_and_late_event_still_certifies_the_hit():
    starts = pd.DatetimeIndex(["2020-01-01"], tz="UTC")
    events = _mains([
        {"observed_at": "2020-01-02T00:00:00Z", "available_at": "2020-01-03T00:00:00Z", "magnitude": 5.0},
        {"observed_at": "2020-01-04T00:00:00Z", "available_at": "2020-01-30T00:00:00Z", "magnitude": 5.4},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-02-01T00:00:00Z"))
    row = frame.loc[0]
    assert row["verdict"] == "hit"
    assert row["late_first_availability_events"] == 1


def test_window_count_and_rate_are_deterministic():
    starts = cc.windows("2020-01-01", "2020-02-01")
    assert len(starts) == 5
    events = _mains([
        {"observed_at": "2020-01-03T00:00:00Z", "available_at": "2020-01-04T00:00:00Z", "magnitude": 5.0},
    ])
    frame = cc.grade_windows(starts, events, pd.Timestamp("2020-03-01T00:00:00Z"))
    cert = cc.certify_inputs(events, pd.Timestamp("2020-03-01T00:00:00Z"), pd.Timestamp("2020-02-01T00:00:00Z"))
    summary = cc.summarize(frame, cert)
    assert summary["graded_windows"] == 5
    assert summary["occurrence_positives"] == 1
    assert summary["occurrence_rate_graded"] == pytest.approx(0.2)
