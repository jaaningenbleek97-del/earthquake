"""Tests for the offline carbon timing v2 repairs.

Covers the two repairs in `scripts/research/carbon_timing_v2.py`:

* overlap/maturity: selection is on the *date* axis, deduplicated, sorted and
  non-overlapping; a thin sample is reported as underpowered instead of being
  silently replaced by overlapping days;
* Davidson vintage/lag: the threshold vintage is locked to `train_end`, the
  +40 d publication shift is applied in the issued order (shift, then fit-only
  budget), and the replay is prefix-bounded so the two exports can say whether
  the series is an *exact recipe emulation* or a *causally proved replay*.

All fixtures are synthetic; nothing here reads or writes a live ledger, batch,
model, recipe, schedule or frozen research output.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _mod():
    path = REPO / "scripts" / "research" / "carbon_timing_v2.py"
    spec = importlib.util.spec_from_file_location("carbon_timing_v2", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TIMING = _mod()
HORIZON = TIMING.HORIZON_DAYS


def _days(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


def _spf(start: str = "1990-01-01", n: int = 11_000) -> pd.DataFrame:
    """Solar polar field with a 27 d rotation, a slow envelope and loud spikes."""
    days = _days(start, n)
    t = np.arange(n, dtype=float)
    north = 60.0 * np.sin(2 * np.pi * t / 27.0) + 260.0 * np.sin(2 * np.pi * t / 3_900.0)
    south = -55.0 * np.sin(2 * np.pi * t / 27.0 + 0.7) + 240.0 * np.sin(2 * np.pi * t / 4_300.0)
    spike = np.zeros(n)
    for k in range(60, n, 211):
        spike[k : k + 3] += 90.0
    north = north + spike
    south = south - spike * 0.6
    return pd.DataFrame(
        {
            "source": "wilcox.spf",
            "observed_at": days,
            "available_at": days + pd.Timedelta(days=40),
            "spf_north_ut": north,
            "spf_south_ut": south,
            "spf_average_ut": (north + south) / 2.0,
        }
    )


# ---------------------------------------------------------------------------
# Overlap: date-axis selection, sorted, unique, non-overlapping
# ---------------------------------------------------------------------------


def test_unsorted_days_are_rejected_not_strided():
    days = pd.DatetimeIndex(
        ["2020-01-10", "2020-01-01", "2020-01-05", "2020-01-03"], tz="UTC"
    )
    mask = np.ones(len(days), dtype=bool)
    with pytest.raises(ValueError, match="chronolog|sorted|monoton"):
        TIMING.strict_nonoverlap(days, mask, horizon=HORIZON, min_keep=1)


def test_duplicate_days_are_deduplicated():
    days = pd.DatetimeIndex(
        ["2020-01-01", "2020-01-01", "2020-02-01", "2020-03-01"], tz="UTC"
    )
    mask = np.ones(len(days), dtype=bool)
    out = TIMING.strict_nonoverlap(days, mask, horizon=30, min_keep=1)
    # 2020 is a leap year: 2020-02-01 + 29 d is still short of the 30 d window.
    assert out["kept_days"] == ["2020-01-01", "2020-02-01"]
    assert out["duplicate_days"] == 1


def test_naive_positional_stride_overlaps_on_duplicated_calendar():
    """Interleaved rows are what a positional stride cannot survive."""
    days = _days("2020-01-01", 30)
    duplicated = days.repeat(2)  # 60 rows, each day appearing twice
    mask = np.ones(len(duplicated), dtype=bool)

    naive = list(range(0, len(duplicated), 30))  # 0, 30: days 0 and 15
    naive_days = sorted(set(duplicated[naive]))
    assert (naive_days[1] - naive_days[0]).days < 30

    out = TIMING.strict_nonoverlap(duplicated, mask, horizon=30, min_keep=1)
    assert out["duplicate_days"] == 30
    assert out["positional_stride_kept"] == len(naive)
    assert out["kept"] == 1
    assert out["kept_days"] == ["2020-01-01"]
    assert out["overlap_violations"] == 0


def test_thin_sample_is_reported_underpowered_without_fallback():
    days = _days("2020-01-01", 120)
    mask = np.zeros(120, dtype=bool)
    mask[10:] = True
    out = TIMING.strict_nonoverlap(days, mask, horizon=30, min_keep=25)
    assert out["candidate_days"] == 110
    assert out["kept"] == 4
    assert out["insufficient"] is True
    assert out["power_limited"] is True
    assert out["fallback_used"] is False
    assert out["min_keep"] == 25
    assert out["kept"] != out["candidate_days"]


def test_maturity_excludes_windows_that_cannot_close():
    days = _days("2019-12-01", 60)
    coverage_end = pd.Timestamp("2020-01-15", tz="UTC")
    mature = TIMING.maturity_mask(days, coverage_end, horizon=30)
    kept = days[mature]
    # A label issued on 2019-12-16 covers [2019-12-16, 2020-01-15) and closes.
    assert pd.Timestamp("2019-12-16", tz="UTC") in kept
    assert pd.Timestamp("2019-12-17", tz="UTC") not in kept
    assert int(mature.sum()) == 16


def test_maturity_uses_availability_lag():
    days = _days("2019-12-01", 60)
    observed_end = pd.Timestamp("2020-01-15", tz="UTC")
    available_end = observed_end + pd.Timedelta(days=2)
    strict = TIMING.maturity_mask(days, observed_end, horizon=30)
    conservative = TIMING.maturity_mask(
        days, observed_end, horizon=30, availability_lag_days=2.0
    )
    assert int(conservative.sum()) == int(strict.sum()) - 2
    assert available_end >= observed_end


# ---------------------------------------------------------------------------
# Davidson: vintage, shift order, fit-only budget
# ---------------------------------------------------------------------------


def _series(start: str, values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=_days(start, len(values)))


def test_budget_cutoff_is_fit_only_on_the_train_era():
    n = 4_000
    idx = _days("2005-01-01", n)
    windows = pd.Series(True, index=idx)
    strength = pd.Series(np.linspace(0.0, 100.0, n), index=idx)
    train_end = "2012-12-31"

    base, cut = TIMING.issued_alarm(
        windows, strength, train_end, shift_days=40, order="shift_then_budget"
    )
    boosted = strength.copy()
    boosted.loc[boosted.index >= pd.Timestamp("2013-01-01", tz="UTC")] = 1e9
    _out, cut2 = TIMING.issued_alarm(
        windows, boosted, train_end, shift_days=40, order="shift_then_budget"
    )
    assert cut == cut2
    assert float(base.sum()) > 0
    # Training-era flags are unchanged: the threshold never sees the holdout.
    other, _ = TIMING.issued_alarm(
        windows.reindex(idx), boosted, train_end, shift_days=40, order="shift_then_budget"
    )
    train = base.index < pd.Timestamp("2013-01-01", tz="UTC")
    assert bool((base.loc[train].to_numpy() == other.reindex(base.index).loc[train].to_numpy()).all())


def test_shift_order_changes_the_alarm_and_is_pinned():
    n = 6_000
    idx = _days("2005-01-01", n)
    windows = pd.Series(True, index=idx)
    strength = pd.Series(np.linspace(0.0, 100.0, n), index=idx)
    train_end = "2012-12-31"

    shifted, cut_shift = TIMING.issued_alarm(
        windows, strength, train_end, shift_days=40, order="shift_then_budget"
    )
    budgeted, cut_budget = TIMING.issued_alarm(
        windows, strength, train_end, shift_days=40, order="budget_then_shift"
    )
    assert cut_shift < cut_budget
    assert float(shifted.sum()) > float(budgeted.sum())


def test_budget_denominator_padding_widens_the_issued_alarm():
    """`apply_train_budget` divides by calendar days, not by eligible days."""
    cal = _days("1995-01-01", 4_000)
    windows_days = _days("2000-01-01", 1_500)
    windows = pd.Series(True, index=windows_days)
    strength = pd.Series(np.linspace(1.0, 100.0, len(windows_days)), index=windows_days)
    train_end = "2003-12-31"

    stream, cut_stream = TIMING.issued_alarm(
        windows, strength, train_end, shift_days=0, order="budget_then_shift"
    )
    padded, cut_padded = TIMING.build_calendar_alarm(
        windows, strength, cal, train_end, shift_days=0
    )
    assert cut_padded < cut_stream
    assert int(padded.sum()) > int(stream.sum())


def test_shift_moves_an_alarm_to_the_publication_day():
    n = 400
    idx = _days("2020-01-01", n)
    windows = pd.Series(False, index=idx)
    windows.iloc[100] = True
    windows.iloc[101:] = False
    strength = pd.Series(1.0, index=idx)
    out, cut = TIMING.issued_alarm(
        windows, strength, "2018-12-31", shift_days=40, order="shift_then_budget"
    )
    assert cut == 0.0
    assert out.index[out.to_numpy()].tolist() == [idx[140]]


def test_availability_lag_equality_check():
    spf = _spf(n=300)
    ok = TIMING.availability_lag_equality(spf, shift_days=40)
    assert ok["equal"] is True
    assert ok["rows_checked"] == 300

    broken = spf.copy()
    broken.loc[5, "available_at"] = broken.loc[5, "observed_at"]
    bad = TIMING.availability_lag_equality(broken, shift_days=40)
    assert bad["equal"] is False
    assert bad["mismatched_rows"] == 1


# ---------------------------------------------------------------------------
# Prefix causality and replay classification
# ---------------------------------------------------------------------------


def test_prefix_lookahead_is_bounded_by_the_centered_extrema():
    spf = _spf(n=9_000)
    out = TIMING.prefix_lookahead(
        spf, cut="2015-01-01", train_end="2009-12-31", margin_days=10
    )
    assert out["max_lookahead_days"] <= TIMING.CENTERED_LOOKAHEAD_DAYS
    assert out["prefix_invariant_before_margin"] is True
    assert out["lookahead_consistent"] is True


def test_score_series_uses_one_holdout_calendar_and_reports_maturity():
    idx = _days("2018-01-01", 800)
    flags = pd.Series(False, index=idx)
    flags.iloc[400:520] = True
    m8 = pd.DatetimeIndex(["2019-03-01", "2020-06-01"], tz="UTC")
    coverage_end = pd.Timestamp("2020-03-01", tz="UTC")
    out = TIMING.score_series(
        flags, m8, holdout_start="2019-01-01", coverage_end=coverage_end
    )
    hold = idx[idx >= pd.Timestamp("2019-01-01", tz="UTC")]
    mature_days = int((hold + pd.Timedelta(days=HORIZON) <= coverage_end).sum())
    assert out["holdout_days"] == int(hold.size)
    assert out["mature_days"] == mature_days
    assert out["mature_days"] < out["holdout_days"]
    assert out["n_m8"] == 2
    assert out["m8_mature"] == 1
    assert out["m8_in_window"] == 1


def test_compare_flags_separates_tail_from_genuine_mismatch():
    idx = _days("2020-01-01", 100)
    replay = pd.Series(True, index=idx)
    feature = replay.copy()
    out = TIMING.compare_flags(replay, feature, ignore_after="2020-03-01")
    assert out["compared_days"] == 61
    assert out["mismatch_days"] == 0
    assert out["tail_only_days"] == 39

    feature2 = feature.copy()
    feature2.iloc[10] = False
    out2 = TIMING.compare_flags(replay, feature2, ignore_after="2020-03-01")
    assert out2["mismatch_days"] == 1
    assert out2["over_flag_days"] == 1
    assert out2["under_flag_days"] == 0
