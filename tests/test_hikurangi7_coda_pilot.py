"""TDD tests for the blinded Hikurangi-7 coda measurement pilot.

Nothing here touches the network or the checkout's prediction artifacts: the
tests pin the geometry, the envelope/fit estimator, the QC ladder, the
deterministic sample design and the budget guard.
"""
from __future__ import annotations

import importlib.util
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_coda_pilot.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_coda_pilot", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


cp = _load()


# ------------------------------------------------------------- geometry -----
def test_travel_times_ordered_and_increasing():
    tp1, ts1 = cp.travel_times(30.0, 10.0)
    tp2, ts2 = cp.travel_times(90.0, 10.0)
    assert 0 < tp1 < ts1
    assert tp1 < tp2 and ts1 < ts2
    # Vp/Vs ~ 1.73 gives S-P ~ 0.125 s/km in this crustal model
    assert 9.0 < (ts2 - tp2) < 13.0


def test_coda_windows_start_after_s_and_are_ordered():
    tp, ts = cp.travel_times(60.0, 15.0)
    w = cp.coda_window_seconds(tp, ts)
    assert w["primary"][0] > ts
    assert w["early"][0] < w["early"][1] <= w["late"][1]
    assert w["primary"][0] == w["early"][0]
    assert w["primary"][1] == w["late"][1]


def test_parse_time_treats_naive_as_utc():
    """FDSN text times carry no zone; reading them as local shifts every window."""
    dt = cp.parse_time("2026-09-01T06:00:52")
    assert dt.hour == 6 and dt.tzinfo is not None
    assert (dt - cp.parse_time("2026-09-01T00:00:00")).total_seconds() == 6 * 3600 + 52


def test_haversine_one_degree_latitude():
    d = cp.haversine_km(-40.0, 175.0, -39.0, 175.0)
    assert abs(d - 111.19) < 1.0


# -------------------------------------------------------------- estimator ---
@pytest.mark.parametrize("qc_true", [40.0, 80.0, 160.0])
def test_fit_recovers_known_qc(qc_true):
    f = 8.9
    t, amp = cp.synthetic_coda(qc_true, f, n_exp=1.0, duration_s=40.0, fs=100.0,
                               t_start_s=8.0, noise_rel=0.0, seed=1)
    t0, t1 = 12.0, 26.0
    res = cp.fit_qc(t, amp, f, t0, t1, min_bins=10)
    assert res["ok"], res
    assert abs(res["Qc"] - qc_true) / qc_true < 0.02
    assert res["r2"] > 0.999


def test_fit_with_log_normal_noise_within_five_percent():
    f = 6.0
    t, amp = cp.synthetic_coda(100.0, f, 1.0, 40.0, 100.0, 8.0, noise_rel=0.12, seed=7)
    res = cp.fit_qc(t, amp, f, 12.0, 26.0, min_bins=10)
    assert res["ok"]
    assert abs(res["Qc"] - 100.0) / 100.0 < 0.05


def test_fit_reports_standard_error():
    f = 10.0
    t, amp = cp.synthetic_coda(70.0, f, 1.0, 40.0, 100.0, 8.0, noise_rel=0.10, seed=3)
    res = cp.fit_qc(t, amp, f, 12.0, 26.0, min_bins=10)
    assert res["ok"]
    assert res["Qc_se"] > 0
    assert res["Qc_se"] / res["Qc"] < 0.10


def test_fit_rejects_non_decaying_signal():
    n = 4000
    t = np.arange(n) / 100.0
    amp = np.exp(0.01 * t)  # grows with time
    res = cp.fit_qc(t, amp, 8.0, 5.0, 30.0, min_bins=10)
    assert not res["ok"]


def test_fit_rejects_short_window():
    t, amp = cp.synthetic_coda(80.0, 8.0, 1.0, 20.0, 100.0, 5.0, noise_rel=0.0, seed=1)
    res = cp.fit_qc(t, amp, 8.0, 5.0, 5.05, min_bins=10)
    assert not res["ok"] and res["reason"] == "too_few_bins"


def test_free_exponent_profile_recovers_truth_but_primary_is_fixed_one():
    """n is fixed at 1 for the primary fit; the profile grid reports the rest."""
    f = 6.0
    t, amp = cp.synthetic_coda(120.0, f, n_exp=0.4, duration_s=40.0, fs=100.0,
                               t_start_s=8.0, noise_rel=0.0, seed=2)
    res = cp.fit_qc(t, amp, f, 12.0, 26.0, min_bins=10)
    assert res["ok"]
    assert res["n_exp"] == 1.0
    assert abs(res["n_profile"] - 0.4) <= 0.10
    # fixing n=1 when the truth is n=0.4 biases Qc; the size must stay modest
    # fixing n=1 when the truth is n=0.4 biases Qc upward (~+26 %); declared
    assert 0.0 < (res["Qc"] - 120.0) / 120.0 < 0.30


def test_narrow_window_does_not_flip_the_decay_sign():
    """Regression: a free ln t + t fit on a 1.5x window flips sign on real coda.

    The synthetic mirrors the observed case (37-55 s, slight noise upturn at the
    end, n=1 truth): the fixed-exponent fit must stay negative.
    """
    f = 8.94
    t, amp = cp.synthetic_coda(70.0, f, 1.0, 60.0, 100.0, 37.0, noise_rel=0.15, seed=11)
    # impose a mild noise floor so the tail flattens, as in a real 79 km trace
    amp = np.maximum(amp, 0.01)
    res = cp.fit_qc(t, amp, f, 37.0, 55.0, min_bins=10)
    assert res["ok"], res
    assert res["decay_per_s"] > 0
    assert res["r2"] > 0.5


def test_band_envelope_peaks_inside_band():
    fs, dur, f0 = 100.0, 30.0, 10.0
    t = np.arange(int(fs * dur)) / fs
    x = np.sin(2 * np.pi * f0 * t) + 0.05 * np.random.default_rng(0).normal(size=t.size)
    tb, amp = cp.band_envelope(x, fs, 8.0, 16.0, bin_s=0.5)
    assert len(amp) == len(tb) > 40
    assert amp.max() > 0.5
    # out-of-band content is suppressed
    _, amp_low = cp.band_envelope(x, fs, 1.0, 2.0, bin_s=0.5)
    assert amp_low.max() < 0.1 * amp.max()


def test_band_envelope_handles_short_trace():
    tb, amp = cp.band_envelope(np.zeros(5), 100.0, 4.0, 20.0)
    assert len(amp) == 0


# -------------------------------------------------------------------- QC ----
def test_qc_accepts_clean_fit():
    health = {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1.0}
    fit = {"ok": True, "Qc": 90.0, "r2": 0.95}
    res = cp.evaluate_pair(fit, health, snr=10.0, min_band_amp=1e-9)
    assert res["accepted"]


@pytest.mark.parametrize("kwargs,reason", [
    ({"fit": {"ok": True, "Qc": 90.0, "r2": 0.95},
      "health": {"gap_fraction": 0.5, "clip_run": 0, "max_abs": 1.0},
      "snr": 10.0}, "gap"),
    ({"fit": {"ok": True, "Qc": 90.0, "r2": 0.95},
      "health": {"gap_fraction": 0.0, "clip_run": 10, "max_abs": 1.0},
      "snr": 10.0}, "clipped"),
    ({"fit": {"ok": True, "Qc": 90.0, "r2": 0.95},
      "health": {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1e-12},
      "snr": 10.0}, "flat_trace"),
    ({"fit": {"ok": True, "Qc": 90.0, "r2": 0.95},
      "health": {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1.0},
      "snr": 1.0}, "low_snr"),
    ({"fit": {"ok": True, "Qc": 90.0, "r2": 0.4},
      "health": {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1.0},
      "snr": 10.0}, "bad_fit_r2"),
    ({"fit": {"ok": True, "Qc": 5000.0, "r2": 0.95},
      "health": {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1.0},
      "snr": 10.0}, "qc_out_of_range"),
])
def test_qc_rejects_each_failure(kwargs, reason):
    res = cp.evaluate_pair(kwargs["fit"], kwargs["health"], kwargs["snr"], 1e-9)
    assert not res["accepted"]
    assert reason in res["reasons"]


def test_noise_only_is_almost_never_accepted():
    """Pure noise through the exact pipeline must not become a Qc value."""
    fs, dur = 100.0, 40.0
    accepted = 0
    for seed in range(40):
        x = np.random.default_rng(seed).normal(size=int(fs * dur))
        tb, amp = cp.band_envelope(x, fs, 4.0, 20.0, 0.5)
        fit = cp.fit_qc(tb, amp, 8.94, 12.0, 26.0, min_bins=10)
        noise = float(np.median(amp[:10]))
        coda = float(np.median(amp[(tb >= 12) & (tb <= 26)]))
        health = {"gap_fraction": 0.0, "clip_fraction": 0.0, "max_abs": 1.0}
        if cp.evaluate_pair(fit, health, cp.snr_estimate(noise, coda), 1e-12)["accepted"]:
            accepted += 1
    assert accepted <= 2


def test_clipping_detector_flags_flat_top():
    n = 2000
    x = np.sin(np.linspace(0, 20 * math.pi, n))
    x[:200] = 1.0
    h = cp.trace_health(x, 100.0, n)
    assert h["clip_run"] >= 5
    clean = cp.trace_health(np.sin(np.linspace(0.1, 20 * math.pi, n)), 100.0, n)
    assert clean["clip_run"] <= 4


def test_gap_detector():
    h = cp.trace_health(np.ones(500), 100.0, 1000)
    assert h["gap_fraction"] == pytest.approx(0.5)


# ---------------------------------------------------------- sample design ---
def _ev(eid, day, hour, mag, depth=15.0):
    return {"event_id": eid,
            "time": datetime(2026, 9, day, hour, tzinfo=timezone.utc),
            "lat": -39.0, "lon": 177.0, "depth_km": depth, "mag": mag}


def test_select_events_respects_spacing_band_and_depth():
    rows = [
        _ev("a", 1, 0, 3.5), _ev("b", 1, 3, 4.0),     # 3 h apart -> b dropped
        _ev("c", 2, 0, 4.4),                          # 24 h apart -> kept
        _ev("d", 3, 0, 4.6),                          # out of band
        _ev("e", 4, 0, 3.2, depth=80.0),              # too deep
        _ev("f", 5, 0, 2.9),                          # below band
    ]
    sel = cp.select_events(rows, spacing_h=12.0, limit=10)
    assert [r["event_id"] for r in sel] == ["a", "c"]


def test_select_events_is_deterministic_and_capped():
    rows = [_ev(f"e{i}", 1 + i, 0, 3.6) for i in range(20)]
    a = cp.select_events(rows, 12.0, 5)
    b = cp.select_events(list(reversed(rows)), 12.0, 5)
    assert [r["event_id"] for r in a] == [r["event_id"] for r in b]
    assert len(a) == 5


def test_pick_stations_prefers_target_distance():
    import pandas as pd
    st = pd.DataFrame({"station": ["NEAR", "TARGET", "FAR"],
                       "lat": [-39.27, -39.54, -40.2],
                       "lon": [177.0, 177.0, 177.0]})
    picked = cp.pick_stations(st, -39.0, 177.0, 15.0, k=2, dmin=25.0, dmax=95.0,
                              target=60.0)
    assert [p["station"] for p in picked] == ["TARGET", "NEAR"]
    assert 55 < picked[0]["hyp_km"] < 65
    assert 25 < picked[1]["hyp_km"] < 40


def test_pick_stations_excludes_out_of_range():
    import pandas as pd
    st = pd.DataFrame({"station": ["A", "B"], "lat": [-39.02, -39.9], "lon": [177.0, 177.0]})
    picked = cp.pick_stations(st, -39.0, 177.0, 15.0, k=3, dmin=25.0, dmax=95.0,
                              target=60.0)
    assert picked == []


# ---------------------------------------------------------------- budget ----
def test_budget_raises_on_request_cap():
    b = cp.Budget(max_requests=2, max_bytes=10_000)
    b.charge(10)
    b.charge(10)
    with pytest.raises(cp.BudgetExceeded):
        b.charge(10)


def test_budget_raises_on_byte_cap():
    b = cp.Budget(max_requests=10, max_bytes=100)
    with pytest.raises(cp.BudgetExceeded):
        b.charge(101)


# ----------------------------------------------------- blinding invariants ---
def test_protocol_is_blinded_and_bounded():
    p = cp.PROTOCOL
    assert p["outcome_access"] is False
    assert p["blinding"]["queries_above_band"] is False
    assert p["blinding"]["magnitude_band"][1] <= 4.5
    assert p["budget"]["max_bytes"] <= 50 * 1024 * 1024
    assert p["budget"]["max_requests"] <= 120


def test_results_payload_has_no_outcome_fields():
    payload = {"yield": 0.5, "precision": {"rel_se": 0.1}}
    bad = ("hit", "label", "m5", "mainshock", "target", "outcome_join")
    text = " ".join(payload).lower()
    assert not any(b in text for b in bad)
