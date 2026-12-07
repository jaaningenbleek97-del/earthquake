"""TDD tests for the Hikurangi-7 fixed-roster backfill *feasibility gate* (v3).

The v3 question is a yield question, not a Qc question:

    With an explicitly frozen station/path roster, can a 7-day cadence supply
    30 *effective* accepted coda paths per week?

These tests pin the pieces that must be correct **before** any v3 metadata or
waveform request is issued:

* a validation window made of whole ISO weeks, disjoint from both v1 and v2,
* an explicit, unique station roster and a fixed path definition,
* channel-epoch coverage at the event time (no future epoch leakage),
* eligible-path counting that uses the roster, the distance band and one path
  per event-station,
* effective-sample arithmetic for within-event and within-station dependence,
* the pre-registered pass / conditional / stop gate,
* the hard request/byte budget and the blinding invariants.

No network, outcome, label, ledger or prediction artifact is touched here.
"""
from __future__ import annotations

import importlib.util
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_coda_roster_v3.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_coda_roster_v3", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


cr = _load()


def _dt(y, m, d, h=0):
    return datetime(y, m, d, h, tzinfo=timezone.utc)


def _epoch(station, lat, lon, start, end=None, channel="HHZ"):
    return {"network": "NZ", "station": station, "location": "10",
            "channel": channel, "lat": lat, "lon": lon, "samplerate": 100.0,
            "start": start, "end": end}


def _event(eid, when, lat=-39.0, lon=177.0, depth=15.0, mag=3.5):
    return {"event_id": eid, "time": when, "lat": lat, "lon": lon,
            "depth_km": depth, "mag": mag}


# ------------------------------------------------------------- declaration --
def test_validation_window_is_six_full_iso_weeks():
    weeks = cr.validation_weeks()
    assert len(weeks) == cr.PROTOCOL["yield"]["weeks"] == 6
    for label, ws, we in weeks:
        assert ws.weekday() == 0
        assert (ws.hour, ws.minute, ws.second) == (0, 0, 0)
        assert we - ws == timedelta(days=7)
        assert ws.strftime("%G-W%V") == label


def test_validation_window_is_disjoint_from_v1_and_v2():
    start = cr.parse_time(cr.PROTOCOL["validation"]["start"])
    end = cr.parse_time(cr.PROTOCOL["validation"]["end"])
    for other in cr.PROTOCOL["disjoint_from"]:
        ostart = cr.parse_time(other["start"])
        oend = cr.parse_time(other["end"])
        assert end <= ostart or start >= oend, other


def test_validation_window_is_older_than_the_archive_edge():
    # every validation event must be safely inside the public archive (>= 30 d)
    end = cr.parse_time(cr.PROTOCOL["validation"]["end"])
    frozen = cr.parse_time(cr.PROTOCOL["frozen_at"])
    assert end <= frozen - timedelta(days=30)


def test_roster_is_explicit_unique_and_inside_the_box():
    roster = cr.PROTOCOL["roster"]["stations"]
    assert len(roster) == len(set(roster)) >= 10
    assert all(isinstance(s, str) and s for s in roster)
    b = cr.PROTOCOL["box"]
    for s, (lat, lon) in cr.PROTOCOL["roster"]["coordinates"].items():
        assert s in roster
        assert b["lat"][0] <= lat <= b["lat"][1]
        assert b["lon"][0] <= lon <= b["lon"][1]


def test_protocol_target_is_fixed_and_unaccessed():
    t = cr.PROTOCOL["target"]
    assert t["magnitude_floor"] == 5.0
    assert t["horizon_days"] == 7
    assert t["accessed"] is False
    assert cr.PROTOCOL["outcome_access"] is False
    assert cr.PROTOCOL["blinding"]["queries_above_band"] is False
    assert cr.PROTOCOL["blinding"]["magnitude_band"][1] <= 4.5


def test_protocol_qc_is_pilot_trained_only():
    q = cr.PROTOCOL["qc"]
    assert q["rel_se_max"] == 0.25
    assert q["snr_min"] == 3.0
    assert q["source"].lower().startswith("v1/v2 pilot only")
    assert "no v3 waveform is read before the protocol freeze" in q["source"].lower()


# ------------------------------------------------------------------- epochs --
def test_parse_station_epochs_reads_epoch_bounds():
    text = (
        "#Network|Station|Location|Channel|Latitude|Longitude|Elevation|Depth|"
        "Azimuth|Dip|SensorDescription|Scale|ScaleFreq|ScaleUnits|SampleRate|"
        "StartTime|EndTime\n"
        "NZ|TSZ|10|HHZ|-40.0586|175.9611|0|0|0|0|S|1|1|M/S|100|"
        "2020-01-01T00:00:00|2027-01-01T00:00:00\n"
        "NZ|TSZ|10|HHN|-40.0586|175.9611|0|0|90|0|S|1|1|M/S|100|"
        "2020-01-01T00:00:00|\n"
    )
    rows = cr.parse_station_epochs(text)
    assert len(rows) == 2
    assert rows[0]["station"] == "TSZ"
    assert rows[0]["channel"] == "HHZ"
    assert rows[0]["start"] == _dt(2020, 1, 1)
    assert rows[0]["end"] == _dt(2027, 1, 1)
    assert rows[1]["end"] is None
    assert rows[0]["samplerate"] == 100.0


def test_epoch_covers_is_start_inclusive_end_exclusive():
    e = _epoch("TSZ", -40.0, 176.0, _dt(2026, 1, 1), _dt(2026, 2, 1))
    assert cr.epoch_covers(e, _dt(2026, 1, 1))
    assert cr.epoch_covers(e, _dt(2026, 1, 31, 23))
    assert not cr.epoch_covers(e, _dt(2026, 2, 1))
    assert not cr.epoch_covers(e, _dt(2025, 12, 31))
    open_e = _epoch("TSZ", -40.0, 176.0, _dt(2020, 1, 1), None)
    assert cr.epoch_covers(open_e, _dt(2029, 1, 1))


# ------------------------------------------------------------- path counting --
def test_eligible_paths_uses_roster_band_and_epoch():
    ev = _event("e1", _dt(2026, 1, 6), lat=-39.0, lon=177.0, depth=15.0)
    # TSZ ~ 118 km away -> outside 45-75; NEAR ~ 60 km -> inside; OFF epoch -> out
    stations = [
        _epoch("TSZ", -40.0586, 175.9611, _dt(2020, 1, 1)),
        _epoch("NEAR", -39.0, 177.6, _dt(2020, 1, 1)),
        _epoch("LATE", -39.0, 177.5, _dt(2026, 2, 1)),
    ]
    roster = ("TSZ", "NEAR", "LATE")
    paths = cr.eligible_paths([ev], stations, roster, dmin=45.0, dmax=75.0)
    assert [p["station"] for p in paths] == ["NEAR"]
    assert 45.0 <= paths[0]["hyp_km"] < 75.0
    assert paths[0]["event_id"] == "e1"


def test_eligible_paths_is_one_per_event_station_even_with_duplicate_epochs():
    ev = _event("e1", _dt(2026, 1, 6))
    stations = [
        _epoch("NEAR", -39.0, 177.6, _dt(2020, 1, 1)),
        _epoch("NEAR", -39.0, 177.6, _dt(2025, 1, 1)),
    ]
    paths = cr.eligible_paths([ev], stations, ("NEAR",), 45.0, 75.0)
    assert len(paths) == 1


def test_eligible_paths_ignores_stations_outside_the_roster():
    ev = _event("e1", _dt(2026, 1, 6))
    stations = [_epoch("OTHER", -39.0, 177.6, _dt(2020, 1, 1))]
    assert cr.eligible_paths([ev], stations, ("NEAR",), 45.0, 75.0) == []


def test_eligible_paths_distance_band_bounds_are_half_open():
    ev = _event("e1", _dt(2026, 1, 6), depth=0.0)
    # latitude offsets give ~111.19 km/deg, so the band edges are exact
    stations = [_epoch("A", -39.0 + 45.0 / 111.19, 177.0, _dt(2020, 1, 1)),
                _epoch("B", -39.0 + 75.0 / 111.19, 177.0, _dt(2020, 1, 1))]
    paths = cr.eligible_paths([ev], stations, ("A", "B"), 45.0, 75.0)
    names = {p["station"] for p in paths}
    assert "A" in names
    assert "B" not in names  # upper bound exclusive


# --------------------------------------------------------- effective sample --
def test_effective_paths_equals_count_when_one_path_per_event():
    paths = [{"event_id": f"e{i}", "station": "S"} for i in range(10)]
    assert cr.effective_paths(paths, icc_event=0.44, icc_station=0.0) == pytest.approx(10.0)


def test_effective_paths_matches_declared_formula():
    # two events, 2 paths each -> 2/(1+rho) + 2/(1+rho)
    paths = [{"event_id": "a", "station": "S1"}, {"event_id": "a", "station": "S2"},
             {"event_id": "b", "station": "S1"}, {"event_id": "b", "station": "S2"}]
    rho = 0.5
    assert cr.effective_paths(paths, rho, 0.0) == pytest.approx(4.0 / 1.5)


def test_effective_paths_decreases_with_event_dependence():
    paths = [{"event_id": "a", "station": "S1"}, {"event_id": "a", "station": "S2"}]
    hi = cr.effective_paths(paths, icc_event=0.1, icc_station=0.0)
    lo = cr.effective_paths(paths, icc_event=0.8, icc_station=0.0)
    assert hi > lo


def test_effective_paths_penalises_station_reuse():
    # same station twice in a week is less independent than two stations
    reused = [{"event_id": "a", "station": "S1"}, {"event_id": "b", "station": "S1"}]
    distinct = [{"event_id": "a", "station": "S1"}, {"event_id": "b", "station": "S2"}]
    a = cr.effective_paths(reused, 0.0, icc_station=0.5)
    b = cr.effective_paths(distinct, 0.0, icc_station=0.5)
    assert a < b


def test_yield_bounds_are_ordered():
    paths = [{"event_id": "a", "station": "S1"}, {"event_id": "a", "station": "S2"},
             {"event_id": "b", "station": "S1"}]
    up = cr.bounded_accepted(paths, cr.PROTOCOL["yield"], upper=True)
    lo = cr.bounded_accepted(paths, cr.PROTOCOL["yield"], upper=False)
    assert 0 <= lo <= up <= 3


# ------------------------------------------------------------- weekly yield --
def test_weekly_yield_buckets_events_by_iso_week():
    weeks = cr.validation_weeks()
    ws = weeks[0][1]
    evs = [_event("a", ws + timedelta(hours=1)), _event("b", ws + timedelta(days=8))]
    stations = [_epoch("NEAR", -39.0, 177.6, _dt(2020, 1, 1))]
    rows = cr.weekly_yield(evs, stations, ("NEAR",), weeks, 45.0, 75.0)
    assert len(rows) == 6
    assert rows[0]["n_events"] == 1
    assert rows[1]["n_events"] == 1
    assert sum(r["n_events"] for r in rows) == 2


def test_gate_stops_when_optimistic_yield_is_below_target():
    assert cr.decide_gate(upper=12.0, lower=5.0, target=30.0) == "stop"


def test_gate_passes_only_when_pessimistic_yield_clears_target():
    assert cr.decide_gate(upper=40.0, lower=31.0, target=30.0) == "pass"
    assert cr.decide_gate(upper=40.0, lower=29.9, target=30.0) == "conditional"


def test_gate_stop_is_monotone_in_yield():
    for x in (0.0, 5.0, 20.0):
        assert cr.decide_gate(x + 2, x, 30.0) == "stop"
    for x in (30.0, 60.0):
        assert cr.decide_gate(x + 5, x, 30.0) == "pass"


# ------------------------------------------------------------------ budget ---
def test_budget_raises_on_request_and_byte_caps():
    b = cr.Budget(max_requests=2, max_bytes=100)
    b.charge(10)
    b.charge(10)
    with pytest.raises(cr.BudgetExceeded):
        b.charge(10)
    b2 = cr.Budget(max_requests=10, max_bytes=100)
    with pytest.raises(cr.BudgetExceeded):
        b2.charge(101)


def test_protocol_budget_is_within_the_declared_ceiling():
    b = cr.PROTOCOL["budget"]
    assert b["max_requests"] <= 240
    assert b["max_bytes"] <= 100 * 1024 * 1024
    assert 0.2 <= b["throttle_s"] <= 2.0


# ---------------------------------------------------------------- blinding ---
def test_blinding_guard_rejects_m5_and_forbidden_paths():
    assert cr.blinding_guard([{"mag": 3.5}])
    assert not cr.blinding_guard([{"mag": 5.2}])
    assert not cr.blinding_guard([{"mag": 3.5}], path="data/predictions/batch.json")
    assert not cr.blinding_guard([{"mag": 3.5}], path="data/ledger/foo.json")


def test_band_filter_drops_out_of_band_rows():
    rows = [{"mag": 2.9}, {"mag": 3.0}, {"mag": 4.49}, {"mag": 4.5}, {"mag": 5.1}]
    kept, dropped = cr.band_filter(rows)
    assert [r["mag"] for r in kept] == [3.0, 4.49]
    assert dropped == 3


def test_results_payload_has_no_outcome_field():
    # the analyze payload is declared here, before it exists
    fields = cr.RESULT_FIELDS
    for banned in ("hit", "label", "outcome", "auroc", "score", "precision"):
        assert banned not in fields
