"""Hermetic tests for the Hikurangi-7 boundary-exchange measurement gate.

No parquet, no network, no outcomes. Every test builds its own small arrays.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_boundary_exchange_v1.py"


def load_module():
    spec = importlib.util.spec_from_file_location("h7bx", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h7bx"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def m():
    return load_module()


# ---------------------------------------------------------------- geometry
def test_strike_uv_preserves_distance_and_is_orthogonal(m):
    lon = np.array([174.6, 175.6, 176.6, 177.6])
    lat = np.array([-42.4, -41.9, -41.4, -40.9])
    u, v = m.strike_uv(lon, lat)
    # u/v rotation preserves the local metric: du^2+dv^2 == dx^2+dy^2
    du = np.diff(u)
    dv = np.diff(v)
    dx, dy = m.local_xy(lon, lat)
    assert np.allclose(du**2 + dv**2, np.diff(dx) ** 2 + np.diff(dy) ** 2, rtol=1e-9)
    # a point moved along the strike azimuth must not change v
    assert m.strike_uv(np.array([m.ORIGIN_LON]), np.array([m.ORIGIN_LAT]))[1][0] == pytest.approx(0.0)


def test_patch_boundaries_are_fixed_quantiles_of_training_u(m):
    u = np.arange(0.0, 1000.0, 1.0)
    b = m.patch_boundaries(u, 3)
    assert b.shape == (2,)
    assert b[0] == pytest.approx(1000.0 / 3.0, abs=1.0)
    assert b[1] == pytest.approx(2000.0 / 3.0, abs=1.0)


def test_assign_patch_applies_guard_band_on_both_sides(m):
    b = np.array([100.0, 200.0])
    u = np.array([50.0, 95.0, 100.0, 105.0, 150.0, 195.0, 205.0, 250.0])
    got = m.assign_patch(u, b, guard_km=10.0)
    assert got.tolist() == [0, -1, -1, -1, 1, -1, -1, 2]


# ---------------------------------------------------------------- cleaning
def test_causal_declutter_drops_later_smaller_neighbour(m):
    t = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"], utc=True)
    lon = np.array([175.0, 175.05, 176.0])
    lat = np.array([-40.0, -40.0, -40.0])
    mag = np.array([4.5, 3.6, 4.4])
    keep = m.causal_declutter_mask(t.values, lon, lat, mag, space_km=15.0, time_days=3.0)
    assert keep.tolist() == [True, False, True]


def test_causal_declutter_never_uses_a_later_event_as_parent(m):
    # The first event is smaller; the later larger event must NOT delete it.
    t = pd.to_datetime(["2020-01-01", "2020-01-01 06:00"], utc=True, format="mixed")
    lon = np.array([175.0, 175.01])
    lat = np.array([-40.0, -40.0])
    mag = np.array([3.5, 5.0])
    keep = m.causal_declutter_mask(t.values, lon, lat, mag, space_km=15.0, time_days=3.0)
    assert keep.tolist() == [True, True]


# ---------------------------------------------------------------- flips
def _seq(patches, times):
    return (
        pd.to_datetime(times, utc=True, format="mixed").values,
        np.asarray(patches, dtype=int),
    )


def test_pair_flips_counts_both_directions(m):
    # 0,1,0,1 -> two 0->1 flips and one 1->0 flip
    tt, pp = _seq([0, 1, 0, 1], ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    nij, nji = m.pair_flips(tt, pp, 0, 1, lag_days=5.0)
    assert (nij, nji) == (2, 1)


def test_pair_flips_respects_lag_and_adjacency(m):
    tt, pp = _seq([0, 1, 0, 2], ["2020-01-01", "2020-01-20", "2020-01-21", "2020-01-22"])
    nij, nji = m.pair_flips(tt, pp, 0, 1, lag_days=5.0)
    assert (nij, nji) == (0, 1)
    # pair (0,1) ignores the patch-2 event, but the 20-day gap still blocks the flip
    tt, pp = _seq([0, 1, 0], ["2020-01-01", "2020-01-02", "2020-01-20"])
    nij, nji = m.pair_flips(tt, pp, 0, 1, lag_days=5.0)
    assert (nij, nji) == (1, 0)


def test_pair_flips_ignores_other_patches_in_sequence(m):
    # sequence 0,2,1 with a short gap: the pair (0,1) sees 0 then 1 -> one flip
    tt, pp = _seq([0, 2, 1], ["2020-01-01", "2020-01-02", "2020-01-03"])
    nij, nji = m.pair_flips(tt, pp, 0, 1, lag_days=5.0)
    assert (nij, nji) == (1, 0)


# ---------------------------------------------------------------- statistic
def test_exchange_statistic_is_zero_when_only_one_direction(m):
    tt, pp = _seq([0, 0, 1, 1], ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    out = m.exchange_statistic(tt, pp, n_patches=2, lag_days=5.0)
    assert out["x"] == 0.0
    assert out["eligible_pairs"] == 1
    assert out["reciprocal_pairs"] == 0


def test_exchange_statistic_hand_computed(m):
    # 0,1,0,1,0 in one pair: n01=2, n10=2, E = 3*2/5 = 1.2 -> sqrt(4)/1.2
    tt, pp = _seq([0, 1, 0, 1, 0], ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
    out = m.exchange_statistic(tt, pp, n_patches=2, lag_days=5.0)
    assert out["x"] == pytest.approx(2.0 / 1.2)
    assert out["reciprocal_pairs"] == 1


def test_exchange_statistic_conditions_on_per_patch_counts(m):
    # (2,2) perfect alternation: n01=2, n10=1, E=1 -> sqrt(2)
    tt, pp = _seq([0, 1, 0, 1], ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    two = m.exchange_statistic(tt, pp, n_patches=2, lag_days=5.0)
    assert two["x"] == pytest.approx(math.sqrt(2.0))
    # (4,4) perfect alternation: the raw flip count is larger, the ratio is not explosive
    tt, pp = _seq([0, 1] * 4, [f"2020-01-0{i}" for i in range(1, 9)])
    four = m.exchange_statistic(tt, pp, n_patches=2, lag_days=5.0)
    assert 1.0 < four["x"] < 2.5


def test_exchange_statistic_requires_two_events_per_patch(m):
    tt, pp = _seq([0, 1, 1], ["2020-01-01", "2020-01-02", "2020-01-03"])
    out = m.exchange_statistic(tt, pp, n_patches=2, lag_days=5.0)
    assert out["eligible_pairs"] == 0
    assert math.isnan(out["x"])


def test_window_bounds_end_before_issue_by_availability_edge(m):
    t = pd.Timestamp("2020-06-01", tz="UTC")
    lo, hi = m.window_bounds(t, window_days=21, edge_days=2)
    assert hi == t - pd.Timedelta(days=2)
    assert lo == t - pd.Timedelta(days=23)
    assert (hi - lo) == pd.Timedelta(days=21)


# ---------------------------------------------------------------- inference
def test_auc_perfect_and_reversed(m):
    assert m.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert m.auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert m.auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5


def test_one_sided_p_is_small_for_strong_separation(m):
    pos = np.arange(20.0, 30.0)
    neg = np.arange(0.0, 20.0)
    assert m.mannwhitney_one_sided(pos, neg) < 0.001
    assert m.mannwhitney_one_sided(neg, pos) > 0.99


def test_block_bootstrap_is_seeded_and_brackets_the_estimate(m):
    rng = np.random.default_rng(3)
    pos = rng.normal(1.0, 1.0, 40)
    neg = rng.normal(0.0, 1.0, 300)
    bp = np.repeat(np.arange(10), 4)
    bn = np.repeat(np.arange(10), 30)
    a = m.block_bootstrap_auc(pos, neg, bp, bn, n_boot=200, seed=7)
    b = m.block_bootstrap_auc(pos, neg, bp, bn, n_boot=200, seed=7)
    assert a == b
    assert a["lo"] <= a["auc"] <= a["hi"]


def test_label_shift_preserves_positive_count(m):
    y = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0], dtype=bool)
    s = m.shift_labels(y, 3)
    assert s.sum() == y.sum()
    assert not np.array_equal(s, y)


def test_count_matching_respects_tolerance_and_era(m):
    neg_n = np.array([2, 3, 5, 5, 9, 12])
    neg_year = np.array([2010, 2010, 2011, 2019, 2019, 2020])
    idx = m.match_controls(target_n=5, target_year=2011, neg_n=neg_n, neg_year=neg_year,
                           tol=1, year_tol=2)
    assert idx.tolist() == [2]


def test_power_curve_increases_with_effect_size(m):
    rng = np.random.default_rng(11)
    pos = rng.normal(0.0, 1.0, 40)
    neg = rng.normal(0.0, 1.0, 300)
    curve = m.power_curve(pos, neg, de=1.0, effects=(0.0, 1.0), reps=200, seed=5)
    assert curve["0.00"] < 0.15
    assert curve["1.00"] > 0.90


def test_wilson_interval_brackets_rate(m):
    lo, hi = m.wilson_interval(5, 50)
    assert lo < 0.1 < hi
    lo0, hi0 = m.wilson_interval(0, 10)
    assert lo0 == 0.0 and hi0 > 0.0


def test_maxc_recovers_injected_completeness(m):
    rng = np.random.default_rng(2)
    mags = 3.4 + rng.exponential(0.5, 4000)
    assert m.maxc_magnitude(mags) == pytest.approx(3.4, abs=0.15)


def test_protocol_hash_detects_mutation(m):
    p = {"a": 1, "b": [2, 3]}
    h = m.declaration_hash(p)
    assert h == m.declaration_hash({"b": [2, 3], "a": 1})
    assert h != m.declaration_hash({"a": 1, "b": [2, 4]})


def test_certified_coverage_uses_frontier_not_last_event(m):
    out = m.certified_coverage("2026-12-02T18:00:22Z", "2026-12-02T16:51:04Z")
    assert out["frontier"].startswith("2026-12-02T18:00")
    assert out["last_event_gap_hours"] == pytest.approx(1.156, abs=0.01)
    out2 = m.certified_coverage("2026-12-02T18:00:00Z", "2026-11-01T00:00:00Z")
    assert out2["last_event_gap_hours"] > 24
    assert out2["frontier_is_coverage"] is True


def test_injection_creates_exchange_in_the_target_window(m):
    starts = pd.date_range("2020-01-08", periods=2, freq="7D", tz="UTC")
    t = np.array([], dtype="datetime64[ns]")
    p = np.array([], dtype=int)
    ti, pi = m.inject_exchange(t, p, starts, np.array([0]), 8, 2)
    ser = m.exchange_series(ti, pi, starts, m.MEASURE_WINDOW_DAYS,
                            m.AVAILABILITY_EDGE_DAYS, m.FLIP_LAG_DAYS, 2)
    assert ser.loc[0, "x"] > 0
    empty = m.exchange_series(t, p, starts, m.MEASURE_WINDOW_DAYS,
                              m.AVAILABILITY_EDGE_DAYS, m.FLIP_LAG_DAYS, 2)
    assert empty["eligible_pairs"].sum() == 0


def test_design_effect_is_at_least_one(m):
    rng = np.random.default_rng(4)
    pos = rng.normal(0.0, 1.0, 30)
    neg = rng.normal(0.0, 1.0, 100)
    bp = np.repeat(np.arange(10), 3)
    bn = np.repeat(np.arange(10), 10)
    out = m.design_effect(pos, neg, bp, bn, n_boot=100, seed=3)
    assert out["de"] >= 1.0


def test_geometry_recipe_takes_only_coordinates(m):
    import inspect
    sig = inspect.signature(m.patch_boundaries)
    assert list(sig.parameters) == ["u_train", "n_patches"]
