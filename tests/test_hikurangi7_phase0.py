"""Tests for the Hikurangi M5+ 7-day feasibility / power gate.

Pure-function tests run without the archive. The module is loaded by path so the
research script stays standalone (no `eqpred` import at test time).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_phase0.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("hikurangi7_phase0", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


hk = _load_module()


def _days(n: int, start: str = "1990-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


# ------------------------------------------------------------------ intervals
def test_wilson_interval_known_values():
    lo, hi = hk.wilson_interval(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(0.2775, abs=5e-4)
    lo, hi = hk.wilson_interval(10, 10)
    assert lo == pytest.approx(0.7225, abs=5e-4)
    assert hi == pytest.approx(1.0, abs=1e-12)
    lo, hi = hk.wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=5e-4)
    assert hi == pytest.approx(0.7634, abs=5e-4)


def test_wilson_interval_contains_estimate_and_narrows_with_n():
    for k, n in ((3, 40), (14, 200), (70, 1000)):
        lo, hi = hk.wilson_interval(k, n)
        assert lo <= k / n <= hi
    w_small = np.subtract(*hk.wilson_interval(3, 40)[::-1])
    w_large = np.subtract(*hk.wilson_interval(75, 1000)[::-1])
    assert w_large < w_small


# ------------------------------------------------------------- completeness
def test_maxc_recovers_injected_completeness():
    rng = np.random.default_rng(4)
    mc, b, n = 4.5, 1.0, 6000
    mags = mc + rng.exponential(1.0 / (b * math.log(10.0)), n)
    mags = np.round(mags, 1)
    est = hk.maxc_magnitude(mags, bin_width=0.1)
    assert 4.4 <= est <= 4.7


def test_b_value_recovers_injected_b():
    rng = np.random.default_rng(5)
    mc, b, n = 4.5, 1.0, 40000
    mags = mc + rng.exponential(1.0 / (b * math.log(10.0)), n)
    est = hk.b_value_mle(mags, mc, bin_width=0.1)
    assert 0.95 <= est <= 1.05


def test_era_usable_requires_floor_above_mc():
    assert hk.era_usable(mc=4.8, floor=5.0) is True
    assert hk.era_usable(mc=4.95, floor=5.0) is True
    assert hk.era_usable(mc=5.1, floor=5.0) is False
    assert hk.era_usable(mc=None, floor=5.0) is False


# ------------------------------------------------------------------ calendar
def test_weekly_starts_are_seven_days_apart():
    days = _days(40)
    starts = hk.weekly_starts(days[0], days[-1], phase=0)
    assert (np.diff(starts.values) == np.timedelta64(7, "D")).all()
    assert starts[0] == days[0]


def test_seven_phases_partition_the_daily_calendar():
    days = _days(70)
    union = []
    for phase in range(7):
        starts = hk.weekly_starts(days[0], days[-1], phase=phase)
        assert (np.diff(starts.values) == np.timedelta64(7, "D")).all()
        union.extend(starts.tolist())
    assert sorted(union) == days.tolist()
    # within a phase the 7-day windows are disjoint
    starts = hk.weekly_starts(days[0], days[-1], phase=3)
    assert (np.diff(starts.values) >= np.timedelta64(7, "D")).all()


# ------------------------------------------------------------------- closure
def test_closure_uses_query_frontier_not_last_event():
    end = pd.Timestamp("2026-11-01T00:00:00Z")
    frontier = end + pd.Timedelta(hours=24)
    assert hk.closure_ok(end, frontier, lag_hours=24.0) is True
    assert hk.closure_ok(end, frontier - pd.Timedelta(seconds=1), lag_hours=24.0) is False


def test_certified_coverage_reports_frontier_and_flags_event_timestamp():
    out = hk.certified_coverage(
        queried_through="2026-12-02T18:00:00Z",
        max_observed_at="2026-12-02T16:51:04Z",
    )
    assert out["coverage_end"] == "2026-12-02T18:00:00+00:00"
    assert out["max_observed_at"] == "2026-12-02T16:51:04+00:00"
    assert out["max_event_timestamp_is_not_coverage"] is True
    assert out["source"] == "queried_through"


# ------------------------------------------------------------------ episodes
def test_episode_count_counts_runs_not_positives():
    assert hk.count_episodes(np.array([1, 1, 0, 1], dtype=bool)) == 2
    assert hk.count_episodes(np.array([0, 0, 0], dtype=bool)) == 0
    assert hk.count_episodes(np.array([1, 0, 1, 0, 1], dtype=bool)) == 3


# ------------------------------------------------------------- rolling rate
def test_trailing_rate_is_prefix_invariant():
    rng = np.random.default_rng(0)
    hits = (rng.random(400) < 0.1).astype(float)
    starts = hk.weekly_starts(pd.Timestamp("1990-01-01T00:00:00Z"),
                             pd.Timestamp("1990-01-01T00:00:00Z") + pd.Timedelta(days=7 * 400 - 1),
                             phase=0)
    short = hk.trailing_rate(hits[:200], starts[:200], years=5.0, min_windows=20)
    full = hk.trailing_rate(hits, starts, years=5.0, min_windows=20)
    np.testing.assert_allclose(short, full[:200], equal_nan=True)


def test_trailing_rate_ignores_unclosed_future():
    hits = np.zeros(100)
    starts = hk.weekly_starts(pd.Timestamp("1990-01-01T00:00:00Z"),
                             pd.Timestamp("1990-01-01T00:00:00Z") + pd.Timedelta(days=699),
                             phase=0)
    p1 = hk.trailing_rate(hits, starts, years=2.0, min_windows=10)
    hits2 = hits.copy()
    hits2[50:] = 1.0
    p2 = hk.trailing_rate(hits2, starts, years=2.0, min_windows=10)
    np.testing.assert_allclose(p1[:50], p2[:50], equal_nan=True)


# ------------------------------------------------------------- alternatives
def test_mean_matched_shift_preserves_total_probability():
    p = np.full(200, 0.07)
    mask = np.zeros(200, dtype=bool)
    mask[:20] = True
    out = hk.mean_matched_shift(p, mask, rr=2.0)
    assert out.sum() == pytest.approx(p.sum(), rel=1e-12)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out[mask].mean() > p[mask].mean()
    assert out[~mask].mean() < p[~mask].mean()


def test_mean_matched_shift_rr_one_is_identity():
    p = np.linspace(0.02, 0.2, 50)
    mask = np.zeros(50, dtype=bool)
    mask[::3] = True
    out = hk.mean_matched_shift(p, mask, rr=1.0)
    np.testing.assert_allclose(out, p, atol=1e-12)


def test_brier_gain_is_positive_for_oracle_candidate():
    rng = np.random.default_rng(11)
    p = np.full(20000, 0.07)
    mask = np.zeros(20000, dtype=bool)
    mask[:2000] = True
    pc = hk.mean_matched_shift(p, mask, rr=2.0)
    y = (rng.random(20000) < pc).astype(float)
    assert hk.brier_gain(p, pc, y) > 0


def test_required_windows_formula():
    z = hk.z_for(1.0 - hk.ALPHA) + hk.z_for(0.80)  # one-sided design
    assert hk.required_windows(delta=0.01, var_d=0.01) == pytest.approx(z ** 2 * 0.01 / 0.0001)


# ------------------------------------------------------------------- power
def test_block_t_stat_null_is_not_positive():
    rng = np.random.default_rng(3)
    n = 2000
    p = np.full(n, 0.07)
    mask = rng.random(n) < 0.1
    pc = hk.mean_matched_shift(p, mask, rr=2.0)
    y = (rng.random(n) < p).astype(float)
    d = (p - y) ** 2 - (pc - y) ** 2
    assert hk.block_t_stat(d, block=26) < 1.645


def test_simulated_power_increases_with_effect_size():
    rng = np.random.default_rng(7)
    n = 1500
    p = np.full(n, 0.08)
    mask = rng.random(n) < 0.2
    low = hk.simulate_power(p, mask, rr=1.15, n_windows=1500, reps=300, seed=1)
    high = hk.simulate_power(p, mask, rr=3.0, n_windows=1500, reps=300, seed=1)
    assert high["power"] > low["power"]
    assert 0.0 <= low["power"] <= 1.0


def test_simulation_is_deterministic_for_a_seed():
    rng = np.random.default_rng(9)
    p = np.full(800, 0.07)
    mask = rng.random(800) < 0.1
    a = hk.simulate_power(p, mask, rr=2.0, n_windows=800, reps=100, seed=42)
    b = hk.simulate_power(p, mask, rr=2.0, n_windows=800, reps=100, seed=42)
    assert a["power"] == b["power"]


def test_phase_sensitivity_flags_non_independence():
    out = hk.phase_summary([{"phase": i, "k": 10 + i, "n": 100, "rate": (10 + i) / 100} for i in range(7)])
    assert out["independent_datasets"] is False
    assert out["n_phases"] == 7
    assert out["min_rate"] == pytest.approx(0.10)
    assert out["max_rate"] == pytest.approx(0.16)


# ---------------------------------------------------------------- integrity
def test_hash_is_stable_and_sensitive():
    a = hk.sha256_bytes(b"abc")
    assert a == hk.sha256_bytes(b"abc")
    assert a != hk.sha256_bytes(b"abd")
    assert len(a) == 64


def test_protocol_hash_roundtrip_detects_mutation():
    decl = {"horizon_days": 7, "label": "v2", "baseline": "rolling_climate_5y"}
    h = hk.declaration_hash(decl)
    assert h == hk.declaration_hash(dict(decl))
    decl["horizon_days"] = 30
    assert h != hk.declaration_hash(decl)


# ------------------------------------------------------------------- labels
def test_positive_windows_from_synthetic_catalog():
    days = _days(30)
    quakes = pd.DataFrame({
        "observed_at": pd.to_datetime(["1990-01-03T00:00:00Z", "1990-01-10T12:00:00Z",
                                       "1990-01-16T00:00:00Z", "1990-01-25T00:00:00Z"]),
        "available_at": pd.to_datetime(["1990-01-03T06:00:00Z", "1990-01-11T00:00:00Z",
                                        "1990-01-16T06:00:00Z", "1990-01-25T06:00:00Z"]),
        "magnitude": [5.1, 5.0, 4.9, 5.2],
        "lon": [178.0, 178.0, 178.0, 178.0],
        "lat": [-39.0, -39.0, -39.0, -39.0],
    })
    starts = hk.weekly_starts(days[0], days[-1], phase=0)
    hits = hk.hits_from_events(quakes, starts, horizon_days=7, magnitude_floor=5.0)
    # week 0: 01-03; week 1: 01-10 12:00; week 2: only the M4.9 on 01-16; week 3: 01-25
    assert hits.tolist() == [True, True, False, True, False]


def test_closed_starts_drops_the_open_tail_window():
    frontier = pd.Timestamp("2026-12-02T18:00:00Z")
    starts = hk.closed_starts(pd.Timestamp("2026-11-01T00:00:00Z"), frontier, 0)
    ends = starts + pd.Timedelta(days=7) + pd.Timedelta(hours=24)
    assert (ends <= frontier).all()
    assert starts[-1] + pd.Timedelta(days=7) + pd.Timedelta(hours=24) > frontier - pd.Timedelta(days=7)


def test_closure_drops_the_open_tail_window():
    starts = pd.DatetimeIndex(["2026-11-20T00:00:00Z", "2026-11-27T00:00:00Z"])
    frontier = pd.Timestamp("2026-12-02T18:00:00Z")
    closed = hk.closed_mask(starts, horizon_days=7, coverage_end=frontier, lag_hours=24.0)
    # first window ends 11-27 00:00 (+24h) -> closed; second ends 12-04 -> open
    assert closed.tolist() == [True, False]
