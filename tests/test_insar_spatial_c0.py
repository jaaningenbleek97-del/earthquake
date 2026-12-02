"""Tests for the InSAR Stage C-0 spatial-location probe (research only).

Pure-function tests: the peak-location extraction, the per-epoch spatial statistic,
the forward join with a declared publication lag, and the expanding calibration /
scoring primitives. A broken join or a look-ahead must fail here before any score
is trusted.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(name="insar_spatial_c0"):
    path = ROOT / "scripts" / "research" / (name + ".py")
    assert path.exists(), name + " missing"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _series(pairs):
    df = pd.DataFrame(pairs, columns=["epoch", "value"])
    df["epoch"] = pd.to_datetime(df["epoch"], utc=True)
    return df


# ------------------------------------------------------------------ peak location
def test_peak_location_finds_the_known_maximum_and_finite_fraction():
    m = load()
    a = np.zeros((10, 20), dtype=np.float32)
    a[:] = np.nan
    a[2:8, 3:12] = -1.0
    a[6, 14] = -7.5          # the strongest finite |LOS|
    a[0, 0] = 99.0           # non-finite, must be ignored
    a[0, 0] = np.nan
    got = m.peak_location(a, min_pixels=10)
    assert got is not None
    assert (got["row"], got["col"]) == (6, 14)
    assert got["peak_abs"] == pytest.approx(7.5)
    assert got["n_rows"] == 10 and got["n_cols"] == 20
    assert got["finite_frac"] == pytest.approx(55 / 200)
    assert got["n_usable"] == 55


def test_peak_location_uses_absolute_value_so_a_negative_peak_wins():
    m = load()
    a = np.full((4, 4), np.nan, dtype=np.float32)
    a[0, 0] = 3.0
    a[1, 2] = -8.0
    got = m.peak_location(a, min_pixels=2)
    assert (got["row"], got["col"]) == (1, 2)
    assert got["peak_abs"] == pytest.approx(8.0)


def test_peak_location_rejects_all_nan_and_all_zero_rasters():
    m = load()
    assert m.peak_location(np.full((8, 8), np.nan, dtype=np.float32), min_pixels=2) is None
    # finite but every value is the zero fill — no usable phase
    assert m.peak_location(np.zeros((8, 8), dtype=np.float32), min_pixels=2) is None


def test_peak_location_rejects_thin_coverage_below_the_pixel_gate():
    m = load()
    a = np.full((100, 100), np.nan, dtype=np.float32)
    a[0, :5] = 1.0
    assert m.peak_location(a, min_pixels=200) is None
    assert m.peak_location(a, min_pixels=5) is not None


def test_peak_location_requires_2d():
    m = load()
    with pytest.raises(ValueError):
        m.peak_location(np.zeros((2, 2, 2), dtype=np.float32), min_pixels=1)


# ------------------------------------------------------------------ pixel scale
def test_pixel_km_matches_degree_scaling_at_frame_centre():
    m = load()
    ky, kx = m.pixel_km(8378, 8874, 0.0005, 0.0005, -40.0555556)
    assert ky == pytest.approx(0.0005 * 111.32, rel=1e-9)
    lat_mid = -40.0555556 - 0.5 * 8378 * 0.0005
    assert kx == pytest.approx(0.0005 * 111.32 * np.cos(np.radians(lat_mid)), rel=1e-9)
    assert kx < ky


# ------------------------------------------------------------------ epoch statistic
def _pairs(rows):
    df = pd.DataFrame(rows, columns=["slug", "epoch", "row", "col", "n_rows", "n_cols",
                                     "px_km_y", "px_km_x"])
    df["epoch"] = pd.to_datetime(df["epoch"], utc=True)
    return df


def test_epoch_stats_reports_zero_dispersion_for_a_single_location():
    m = load()
    df = _pairs([("alpine", "2020-01-01", 100, 200, 1000, 1000, 0.05, 0.04)] * 5)
    out = m.epoch_stats(df, min_pairs=4)
    assert len(out) == 1
    assert out.loc[0, "peak_disp_km"] == pytest.approx(0.0)
    assert out.loc[0, "peak_conc"] == pytest.approx(1.0)
    assert out.loc[0, "n_pairs"] == 5
    # median location in km, from the pixel centre
    assert out.loc[0, "peak_row_km"] == pytest.approx(100.5 * 0.05)
    assert out.loc[0, "peak_col_km"] == pytest.approx(200.5 * 0.04)


def test_epoch_stats_dispersion_grows_with_spread_and_conc_drops():
    m = load()
    tight = _pairs([("hikurangi", "2020-01-01", r, c, 3000, 3000, 0.1, 0.1)
                    for r, c in [(100, 100), (101, 100), (100, 101), (101, 101)]])
    wide = _pairs([("hikurangi", "2020-01-02", r, c, 3000, 3000, 0.1, 0.1)
                   for r, c in [(100, 100), (500, 500), (900, 100), (100, 900)]])
    out = m.epoch_stats(pd.concat([tight, wide], ignore_index=True),
                        min_pairs=4, radius_km=25.0).set_index("epoch")
    assert out.loc[pd.Timestamp("2020-01-01", tz="UTC"), "peak_disp_km"] < 1.0
    assert out.loc[pd.Timestamp("2020-01-02", tz="UTC"), "peak_disp_km"] > 10.0
    assert out.loc[pd.Timestamp("2020-01-01", tz="UTC"), "peak_conc"] == pytest.approx(1.0)
    assert out.loc[pd.Timestamp("2020-01-02", tz="UTC"), "peak_conc"] < 1.0


def test_epoch_stats_drops_epochs_below_the_pair_gate():
    m = load()
    df = _pairs([("alpine", "2020-01-01", 10, 10, 100, 100, 0.05, 0.05)] * 3)
    assert m.epoch_stats(df, min_pairs=4).empty


# ------------------------------------------------------------------ forward join
def test_asof_value_respects_the_declared_lag_exactly():
    m = load()
    s = _series([("2020-01-01", 1.0), ("2020-02-01", 2.0)])
    got = m.asof_value(s, pd.Timestamp("2020-03-02", tz="UTC"), lag_days=30)
    assert got["epoch"] == pd.Timestamp("2020-02-01", tz="UTC")
    assert got["age_days"] == 30
    got = m.asof_value(s, pd.Timestamp("2020-03-01", tz="UTC"), lag_days=30)
    assert got["epoch"] == pd.Timestamp("2020-01-01", tz="UTC")
    assert m.asof_value(s, pd.Timestamp("2020-01-15", tz="UTC"), lag_days=30) is None


def test_asof_value_skips_non_finite_values_and_never_looks_ahead():
    m = load()
    s = _series([("2020-01-01", np.nan), ("2020-02-01", 4.0), ("2020-03-01", 9.0)])
    got = m.asof_value(s, pd.Timestamp("2020-02-15", tz="UTC"), lag_days=0)
    assert got["value"] == 4.0
    got = m.asof_value(s, pd.Timestamp("2020-03-01", tz="UTC"), lag_days=0)
    assert got["value"] == 9.0


def test_build_issue_dates_is_weekly_and_respects_lag_and_end():
    m = load()
    s = _series([("2020-01-01", 1.0), ("2020-03-01", 3.0)])
    days = m.build_issue_dates(s, lag_days=30, stride_days=7,
                               end=pd.Timestamp("2020-03-20", tz="UTC"))
    assert days[0] == pd.Timestamp("2020-01-31", tz="UTC")
    assert all((b - a).days == 7 for a, b in zip(days, days[1:]))
    assert days[-1] <= pd.Timestamp("2020-03-31", tz="UTC")
    assert days[-1] <= pd.Timestamp("2020-03-20", tz="UTC")


def test_build_lane_rows_keeps_label_and_asof_epoch_aligned():
    m = load()
    s = _series([("2020-01-01", 1.0), ("2020-02-01", 2.0)])
    dates = [pd.Timestamp("2020-01-15", tz="UTC"), pd.Timestamp("2020-02-01", tz="UTC")]
    rows = m.build_lane_rows(dates, s, np.array([1.0, 0.0]), lag_days=0)
    assert list(rows["y"]) == [1.0, 0.0]
    assert list(rows["x"]) == [1.0, 2.0]
    assert list(rows["age_days"]) == [14, 0]


# ------------------------------------------------------------------ calibration
def test_expanding_probs_never_uses_the_row_it_is_predicting():
    m = load()
    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(size=n)
    y = (rng.random(n) < 0.35).astype(float)
    issues = pd.date_range("2020-01-01", periods=n, freq="7D", tz="UTC")
    base = m.expanding_probs(x, y, issues, horizon_days=30, min_rows=20, min_events=3)
    flipped = y.copy()
    flipped[-1] = 1.0 - flipped[-1]
    other = m.expanding_probs(x, flipped, issues, horizon_days=30, min_rows=20, min_events=3)
    assert np.isclose(base[-2], other[-2], equal_nan=True)
    # a future label change cannot move any earlier probability
    k = 60
    changed = y.copy()
    changed[k:] = 1.0 - changed[k:]
    later = m.expanding_probs(x, changed, issues, horizon_days=30, min_rows=20, min_events=3)
    assert np.allclose(base[:k], later[:k], equal_nan=True)


def test_expanding_probs_is_nan_until_the_history_is_ready():
    m = load()
    n = 40
    x = np.linspace(-2, 2, n)
    y = (np.arange(n) % 5 == 0).astype(float)
    issues = pd.date_range("2021-01-01", periods=n, freq="7D", tz="UTC")
    p = m.expanding_probs(x, y, issues, horizon_days=30, min_rows=20, min_events=3)
    # rows whose 30-day label has not closed are never scored
    closed = np.array([(issues + pd.Timedelta(days=30) <= t).sum() for t in issues])
    assert np.isnan(p[closed < 20]).all()


# ------------------------------------------------------------------ scoring
def test_brier_and_logloss_match_hand_values():
    m = load()
    p = np.array([0.9, 0.1, 0.5])
    y = np.array([1.0, 0.0, 1.0])
    assert m.brier(p, y) == pytest.approx((0.01 + 0.01 + 0.25) / 3)
    expected = -np.mean([np.log(0.9), np.log(0.9), np.log(0.5)])
    assert m.logloss(p, y) == pytest.approx(expected)


def test_block_bootstrap_is_seeded_and_brackets_the_mean():
    m = load()
    d = np.linspace(-0.2, 0.3, 60)
    a = m.block_bootstrap_ci(d, block=5, reps=200, seed=0)
    b = m.block_bootstrap_ci(d, block=5, reps=200, seed=0)
    assert a == b
    assert a[0] < d.mean() < a[1]
    assert a[0] < a[1]


def test_score_rows_uses_only_rows_where_model_and_baseline_are_both_finite():
    m = load()
    rows = pd.DataFrame({
        "p_model": [0.2, np.nan, 0.8, 0.4],
        "p_base": [0.3, 0.1, np.nan, 0.5],
        "y": [0.0, 1.0, 1.0, 0.0],
    })
    out = m.score_rows(rows)
    assert out["n_rows"] == 2
    assert out["positives"] == 0
    assert out["brier_model"] == pytest.approx(((0.2 - 0) ** 2 + (0.4 - 0) ** 2) / 2)


def test_primary_feature_is_the_new_spatial_location_statistic():
    m = load()
    # Stage C-0 must not reuse the already-scored scalar/pattern features
    assert m.PRIMARY_FEATURE == "peak_disp_km"
    assert not hasattr(m, "spatial_features")
