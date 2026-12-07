"""TDD tests for the blinded Hikurangi-7 coda *repeatability* check (v2).

The v2 question is narrower than v1: with a station held fixed and the source
geometry held near-constant, is a weekly coda-Q index limited by estimator
noise or by path/site scatter?  These tests pin the pieces that must be right
before any waveform is fetched:

* independently computed S-P geometry and genuinely disjoint sub-windows,
* a deterministic P/S picker used to validate that geometry,
* the frozen estimator (identical to v1),
* event de-clustering and matched-geometry log ratios,
* clustered uncertainty (jackknife / cluster bootstrap),
* the hard budget and blinding invariants.

No network, label, ledger or prediction artifact is touched here.
"""
from __future__ import annotations

import importlib.util
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_coda_repeat_v2.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_coda_repeat_v2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


cr = _load()


# ------------------------------------------------------------- geometry -----
def test_travel_times_match_independent_constant_velocity():
    tp, ts = cr.travel_times(60.0)
    assert tp == pytest.approx(60.0 / 5.8, rel=1e-12)
    assert ts == pytest.approx(60.0 / 3.36, rel=1e-12)
    assert pytest.approx(7.52, abs=0.02) == ts - tp


def test_travel_times_ordered_and_increasing():
    tp1, ts1 = cr.travel_times(30.0)
    tp2, ts2 = cr.travel_times(90.0)
    assert 0 < tp1 < ts1
    assert tp1 < tp2 and ts1 < ts2


def test_haversine_one_degree_latitude():
    assert abs(cr.haversine_km(-40.0, 175.0, -39.0, 175.0) - 111.19) < 1.0


def test_coda_subwindows_are_genuinely_disjoint():
    """v1 called 1.4-2.4 / 2.2-3.2 'disjoint'; they overlap at 2.2-2.4."""
    tp, ts = cr.travel_times(60.0)
    w = cr.coda_windows(ts - tp, ts)
    assert w["early"][0] < w["early"][1] < w["late"][0] < w["late"][1]
    assert w["primary"][0] == w["early"][0]
    assert w["primary"][1] == w["late"][1]
    # gap is a real, declared hole between the halves
    assert w["late"][0] - w["early"][1] > 0


def test_coda_windows_start_after_s():
    tp, ts = cr.travel_times(60.0)
    w = cr.coda_windows(ts - tp, ts)
    assert w["primary"][0] > ts


# --------------------------------------------------------------- picker -----
def _wave(t, t0, f, amp, width):
    return amp * np.exp(-(((t - t0) / width) ** 2)) * np.sin(2 * np.pi * f * (t - t0))


def test_picker_recovers_known_p_and_s():
    fs = 100.0
    t = np.arange(0.0, 60.0, 1.0 / fs)
    rng = np.random.default_rng(0)
    z = _wave(t, 10.0, 9.0, 1.0, 0.12) + 0.25 * _wave(t, 18.0, 4.0, 0.5, 0.5)
    h = 0.20 * _wave(t, 10.0, 9.0, 0.5, 0.12) + _wave(t, 18.0, 5.0, 1.6, 0.5)
    z += rng.normal(0, 0.01, t.size)
    h += rng.normal(0, 0.01, t.size)
    pick = cr.pick_phases(t, z, h, tp_pred=10.0, ts_pred=18.0)
    assert pick["ok"], pick
    assert abs(pick["p_s"] - 10.0) < 0.8
    assert abs(pick["s_s"] - 18.0) < 0.8
    assert 6.0 < pick["sp_s"] < 10.0


def test_picker_rejects_pure_noise():
    fs = 100.0
    t = np.arange(0.0, 60.0, 1.0 / fs)
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, t.size)
    h = rng.normal(0, 1, t.size)
    pick = cr.pick_phases(t, z, h, tp_pred=10.0, ts_pred=18.0)
    assert not pick["ok"]


# ------------------------------------------------------------- estimator ----
def test_fit_recovers_known_qc():
    f = 8.944
    t, amp = cr.synthetic_coda(80.0, f, 1.0, 60.0, 100.0, 10.0, noise_rel=0.0, seed=1)
    res = cr.fit_qc(t, amp, f, 28.0, 42.0, min_bins=10)
    assert res["ok"], res
    assert abs(res["Qc"] - 80.0) / 80.0 < 0.02
    assert res["r2"] > 0.999


def test_fit_reports_standard_error():
    f = 10.0
    t, amp = cr.synthetic_coda(70.0, f, 1.0, 60.0, 100.0, 10.0, noise_rel=0.10, seed=3)
    res = cr.fit_qc(t, amp, f, 28.0, 42.0, min_bins=10)
    assert res["ok"] and res["Qc_se"] > 0
    assert res["Qc_se"] / res["Qc"] < 0.10


def test_fit_rejects_short_or_growing_signal():
    t = np.arange(4000) / 100.0
    assert not cr.fit_qc(t, np.exp(0.01 * t), 8.0, 5.0, 5.5, 10)["ok"]
    assert not cr.fit_qc(t, np.exp(0.01 * t), 8.0, 5.0, 30.0, 10)["ok"]


def test_qc_gate_is_frozen_precision_first():
    q = cr.PROTOCOL["qc"]
    assert q["rel_se_max"] == 0.25
    assert q["snr_min"] == 3.0
    assert "r2_min" not in q  # v1's r2>=0.80 binding cut is deliberately dropped


# --------------------------------------------------------- sample design ----
def _ev(eid, day, hour, mag, depth=15.0, lat=-39.0, lon=177.0):
    return {"event_id": eid,
            "time": datetime(2026, 5, day, hour, tzinfo=timezone.utc),
            "lat": lat, "lon": lon, "depth_km": depth, "mag": mag}


def test_select_events_respects_band_depth_spacing_and_cap():
    rows = [
        _ev("a", 1, 0, 3.5), _ev("b", 1, 3, 4.0),      # 3 h -> b dropped
        _ev("c", 2, 0, 4.4),                           # kept
        _ev("d", 3, 0, 4.6),                           # out of band
        _ev("e", 4, 0, 3.2, depth=80.0),               # too deep
        _ev("f", 5, 0, 2.9),                           # below band
    ]
    sel = cr.select_events(rows, spacing_h=12.0, limit=10)
    assert [r["event_id"] for r in sel] == ["a", "c"]


def test_select_events_is_deterministic():
    rows = [_ev(f"e{i}", 1 + i, 0, 3.6) for i in range(20)]
    a = cr.select_events(rows, 12.0, 5)
    b = cr.select_events(list(reversed(rows)), 12.0, 5)
    assert [r["event_id"] for r in a] == [r["event_id"] for r in b]
    assert len(a) == 5


def test_decluster_links_close_events_and_separates_far_ones():
    rows = [
        _ev("a", 1, 0, 3.5, lat=-39.0, lon=177.0),
        _ev("b", 1, 6, 3.6, lat=-39.1, lon=177.1),   # 6 h, ~14 km -> same cluster
        _ev("c", 4, 0, 3.5, lat=-41.0, lon=176.0),   # far -> own cluster
    ]
    cl = cr.decluster(rows, dt_h=48.0, km=50.0)
    assert cl["a"] == cl["b"] != cl["c"]
    assert len(set(cl.values())) == 2


def test_pick_stations_prefers_target_distance_and_excludes_out_of_range():
    st = pd.DataFrame({"station": ["NEAR", "TARGET", "FAR", "OUT"],
                       "lat": [-39.27, -39.54, -40.2, -36.0],
                       "lon": [177.0, 177.0, 177.0, 177.0]})
    picked = cr.pick_stations(st, -39.0, 177.0, 15.0, k=3, dmin=25.0, dmax=95.0,
                              target=60.0)
    names = [p["station"] for p in picked]
    assert names[0] == "TARGET"
    assert "OUT" not in names
    assert 55 < picked[0]["hyp_km"] < 65


# ----------------------------------------------------- matched statistics ---
def _df(rows):
    return pd.DataFrame(rows)


def test_matched_log_ratios_same_station_near_distance():
    df = _df([
        {"event_id": "e1", "station": "S1", "hyp_km": 60.0, "Qc": 400.0, "lat": -39.0, "lon": 177.0},
        {"event_id": "e2", "station": "S1", "hyp_km": 64.0, "Qc": 500.0, "lat": -39.1, "lon": 177.1},
        {"event_id": "e3", "station": "S1", "hyp_km": 90.0, "Qc": 900.0, "lat": -39.0, "lon": 178.5},
        {"event_id": "e1", "station": "S2", "hyp_km": 61.0, "Qc": 300.0, "lat": -39.0, "lon": 177.0},
    ])
    pairs = cr.matched_log_ratios(df, group="station", dhyp_km=10.0, near_source_km=None)
    # e1/e2 at S1 are matched; e3 is too far in distance; S2 has only one event
    assert len(pairs) == 1
    assert abs(abs(pairs[0]["dlog"]) - math.log(500.0 / 400.0)) < 1e-12


def test_matched_log_ratios_requires_different_events_and_source_proximity():
    df = _df([
        {"event_id": "e1", "station": "S1", "hyp_km": 60.0, "Qc": 400.0, "lat": -39.0, "lon": 177.0},
        {"event_id": "e1", "station": "S1", "hyp_km": 60.0, "Qc": 410.0, "lat": -39.0, "lon": 177.0},
        {"event_id": "e2", "station": "S1", "hyp_km": 61.0, "Qc": 500.0, "lat": -40.0, "lon": 178.5},
    ])
    pairs_all = cr.matched_log_ratios(df, "station", 10.0, None)
    # the duplicate e1 row is collapsed, so e1-e2 is the only candidate pair
    assert len(pairs_all) == 1
    assert pairs_all[0]["event_a"] != pairs_all[0]["event_b"]
    # the 170 km source separation removes even that pair
    assert cr.matched_log_ratios(df, "station", 10.0, 50.0) == []


def test_log_ratio_stats_and_jackknife_are_finite():
    d = np.array([0.1, -0.2, 0.3, 0.05, -0.15])
    st = cr.log_ratio_stats(d)
    assert st["n"] == 5
    assert st["sd"] > 0
    se = cr.jackknife_sd(d)
    assert np.isfinite(se) and se > 0


def test_cluster_bootstrap_mean_brackets_observed():
    rng = np.random.default_rng(0)
    vals = rng.normal(0, 1, 40)
    clusters = np.repeat(np.arange(10), 4)
    lo, hi = cr.cluster_bootstrap_mean(vals, clusters, reps=300, seed=0)
    assert lo < np.mean(vals) < hi
    assert hi - lo > 0


def test_permutation_station_effect_detects_planted_offset():
    rng = np.random.default_rng(1)
    rows = []
    for e in range(12):
        for s, off in (("A", -0.5), ("B", 0.0), ("C", 0.5)):
            rows.append({"event_id": f"e{e}", "station": s,
                         "Qc": 400.0 * math.exp(off + rng.normal(0, 0.05)),
                         "hyp_km": 60.0, "lat": -39.0, "lon": 177.0})
    df = pd.DataFrame(rows)
    p = cr.permutation_station_effect(df, reps=200, seed=0)
    assert p < 0.05


# ---------------------------------------------------------------- budget ----
def test_budget_raises_on_request_and_byte_caps():
    b = cr.Budget(max_requests=2, max_bytes=100)
    b.charge(10)
    b.charge(10)
    with pytest.raises(cr.BudgetExceeded):
        b.charge(10)
    b2 = cr.Budget(max_requests=10, max_bytes=100)
    with pytest.raises(cr.BudgetExceeded):
        b2.charge(101)


# ----------------------------------------------------- blinding invariants --
def test_protocol_is_blinded_and_bounded():
    p = cr.PROTOCOL
    assert p["outcome_access"] is False
    assert p["blinding"]["queries_above_band"] is False
    assert p["blinding"]["magnitude_band"][1] <= 4.5
    assert p["budget"]["max_bytes"] <= 50 * 1024 * 1024
    assert p["budget"]["max_requests"] <= 120


def test_protocol_window_is_disjoint_from_pilot():
    p = cr.PROTOCOL
    start = cr.parse_time(p["window"]["start"])
    end = cr.parse_time(p["window"]["end"])
    pstart = cr.parse_time(p["disjoint_from_pilot"]["start"])
    pend = cr.parse_time(p["disjoint_from_pilot"]["end"])
    assert end <= pstart or start >= pend


def test_blinding_guard_rejects_m5_and_forbidden_paths():
    assert cr.blinding_guard([{"mag": 3.5}])
    assert not cr.blinding_guard([{"mag": 5.2}])
    assert not cr.blinding_guard([{"mag": 3.5}], path="data/predictions/batch.json")


def test_band_filter_drops_out_of_band_boundary_rows():
    rows = [{"mag": 2.9}, {"mag": 3.0}, {"mag": 4.49}, {"mag": 4.5}, {"mag": 5.1}]
    kept, dropped = cr.band_filter(rows)
    assert [r["mag"] for r in kept] == [3.0, 4.49]
    assert dropped == 3
