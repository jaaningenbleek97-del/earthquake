"""Tests for the matched repaired-vs-original InSAR gap score.

Pure-function tests only: the score itself is a research run, but the join, the lag
gate, the expanding calibration and the scoring primitives are unit-tested so a broken
join cannot masquerade as a result.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(name="insar_gap_score"):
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


def test_asof_value_respects_the_declared_lag():
    m = load()
    s = _series([("2020-01-01", 1.0), ("2020-02-01", 2.0)])
    # exactly lag days old is usable
    got = m.asof_value(s, pd.Timestamp("2020-03-02", tz="UTC"), lag_days=30)
    assert got["epoch"] == pd.Timestamp("2020-02-01", tz="UTC")
    assert got["value"] == 2.0
    assert got["age_days"] == 30
    # one day fresher must NOT be usable, so the older epoch wins
    got = m.asof_value(s, pd.Timestamp("2020-03-01", tz="UTC"), lag_days=30)
    assert got["epoch"] == pd.Timestamp("2020-01-01", tz="UTC")
    assert got["age_days"] == 60
    # nothing old enough yet
    assert m.asof_value(s, pd.Timestamp("2020-01-15", tz="UTC"), lag_days=30) is None


def test_asof_value_skips_non_finite_epochs_and_never_looks_ahead():
    m = load()
    s = _series([("2020-01-01", np.nan), ("2020-02-01", 4.0), ("2020-03-01", 9.0)])
    got = m.asof_value(s, pd.Timestamp("2020-03-01", tz="UTC"), lag_days=0)
    assert got["value"] == 9.0
    got = m.asof_value(s, pd.Timestamp("2020-02-15", tz="UTC"), lag_days=0)
    assert got["value"] == 4.0


def test_build_issue_dates_is_shared_weekly_and_ends_at_last_fresh_epoch():
    m = load()
    orig = _series([("2020-01-01", 1.0), ("2020-01-31", 2.0), ("2020-03-01", 3.0)])
    patched = _series([("2020-01-01", 1.0), ("2020-03-01", 3.0), ("2020-05-01", 4.0)])
    days = m.build_issue_dates(orig, patched, lag_days=30, stride_days=7,
                               end=pd.Timestamp("2030-01-01", tz="UTC"))
    assert days[0] == pd.Timestamp("2020-01-31", tz="UTC")  # first epoch + lag
    assert all((b - a).days == 7 for a, b in zip(days, days[1:]))
    last_epoch = max(orig.epoch.max(), patched.epoch.max())
    assert days[-1] <= last_epoch + pd.Timedelta(days=30)
    # both arms had a value at every returned date
    for d in days:
        assert m.asof_value(orig, d, 30) is not None
        assert m.asof_value(patched, d, 30) is not None


def test_epoch_means_use_the_pair_right_endpoint_only():
    m = load()
    pairs = pd.DataFrame({
        "pair": ["20200101_20200113", "20200105_20200113", "20200113_20200125"],
        "std_mm": [1.0, 3.0, 5.0],
    })
    means = m.epoch_means_from_pairs([pairs], "std_mm")
    assert means[pd.Timestamp("2020-01-13", tz="UTC")] == 2.0
    assert means[pd.Timestamp("2020-01-25", tz="UTC")] == 5.0
    assert pd.Timestamp("2020-01-01", tz="UTC") not in means.index


def test_verify_right_endpoint_flags_a_shifted_epoch():
    m = load()
    pairs = pd.DataFrame({"pair": ["20200101_20200113"], "std_mm": [2.0]})
    good = _series([("2020-01-13", 2.0)])
    bad = _series([("2020-01-14", 2.0)])
    ok = m.verify_right_endpoint(good, [pairs], "std_mm")
    assert ok["ok"] and ok["max_abs_diff"] < 1e-9
    miss = m.verify_right_endpoint(bad, [pairs], "std_mm")
    assert not miss["ok"]
    assert miss["n_mismatch"] == 1


def test_expanding_calibration_never_reads_the_future():
    m = load()
    n = 120
    issues = pd.date_range("2020-01-01", periods=n, freq="7D", tz="UTC")
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    y = (rng.random(n) < 0.2).astype(float)
    base = m.expanding_probs(x, y, issues, horizon_days=30, min_rows=40, min_events=6)
    # flip every label after index 80: predictions at and before 80 must not move
    y2 = y.copy()
    y2[81:] = 1.0 - y2[81:]
    alt = m.expanding_probs(x, y2, issues, horizon_days=30, min_rows=40, min_events=6)
    assert np.allclose(base[:81], alt[:81], equal_nan=True)
    assert not np.allclose(base[95:], alt[95:], equal_nan=True)
    # rows without enough closed-label history stay NaN
    assert np.isnan(base[:5]).all()
    assert np.isfinite(base[80])


def test_expanding_calibration_recovers_a_known_monotone_relation():
    m = load()
    n = 400
    issues = pd.date_range("2010-01-01", periods=n, freq="7D", tz="UTC")
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    p_true = 1 / (1 + np.exp(-(-2.0 + 2.5 * x)))
    y = (rng.random(n) < p_true).astype(float)
    p = m.expanding_probs(x, y, issues, horizon_days=30, min_rows=40, min_events=6)
    ok = np.isfinite(p)
    assert ok.sum() > 200
    constant = m.brier(np.full(ok.sum(), y[ok].mean()), y[ok])
    assert m.brier(p[ok], y[ok]) < 0.8 * constant
    # higher x must score higher probability on average
    hi = ok & (x > 1.0)
    lo = ok & (x < -1.0)
    assert p[hi].mean() > p[lo].mean()


def test_brier_and_logloss_known_values():
    m = load()
    p = np.array([0.9, 0.1, 0.5, 0.5])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.isclose(m.brier(p, y), (0.01 + 0.01 + 0.25 + 0.25) / 4)
    assert np.isclose(m.logloss(p, y), (-np.log(0.9) - np.log(0.9) - np.log(0.5) - np.log(0.5)) / 4)
    # clipping keeps a confident miss finite
    assert np.isfinite(m.logloss(np.array([0.0]), np.array([1.0])))
    assert m.logloss(np.array([0.0]), np.array([1.0])) == -np.log(1e-6)


def test_block_bootstrap_is_deterministic_and_contains_zero_for_null_delta():
    m = load()
    d = np.zeros(100)
    lo, hi = m.block_bootstrap_ci(d, block=5, reps=300, seed=0)
    assert lo <= 0.0 <= hi
    a = m.block_bootstrap_ci(d, block=5, reps=300, seed=0)
    b = m.block_bootstrap_ci(d, block=5, reps=300, seed=0)
    assert a == b
    lo, hi = m.block_bootstrap_ci(np.full(100, 0.3), block=5, reps=300, seed=0)
    assert lo > 0.29 and hi < 0.31


def test_positive_run_count_and_row_score():
    m = load()
    y = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 0], dtype=float)
    assert m.count_positive_runs(y) == 3
    rows = pd.DataFrame({"y": y, "p": np.full(10, 0.5)})
    s = m.score_rows(rows, "p", "y")
    assert s["n_rows"] == 10 and s["positives"] == 6 and s["positive_runs"] == 3
    assert np.isclose(s["brier"], 0.25)


def test_lane_and_label_definitions_are_the_frozen_ones():
    m = load()
    assert set(m.LANES) == {"alpine", "hikurangi"}
    assert "hawkes" in m.DIAGNOSTIC_ONLY and "hawkes" not in m.LANES
    assert m.CONFIG["label_version"] == 2
    assert m.CONFIG["horizon_days"] == 30
    assert m.CONFIG["lag_days"] == 30
    assert m.LANE_REGION == {"alpine": "alpine", "hikurangi": "hikurangi"}


def test_rows_are_identical_for_both_arms_by_construction():
    m = load()
    orig = _series([("2020-01-01", 1.0), ("2020-02-01", 2.0), ("2020-03-01", 6.0)])
    patched = _series([("2020-01-01", 1.0), ("2020-02-01", 3.0), ("2020-04-01", 4.0)])
    days = m.build_issue_dates(orig, patched, lag_days=30, stride_days=7,
                               end=pd.Timestamp("2020-06-01", tz="UTC"))
    rows = m.build_lane_rows(days, orig, patched, np.arange(len(days)) % 2, 30)
    assert len(rows) == len(days)
    assert rows["x_orig"].notna().all() and rows["x_patched"].notna().all()
    assert (rows["age_orig"] >= 0).all() and (rows["age_patched"] >= 0).all()
    assert rows["issue"].is_monotonic_increasing
