"""TDD tests for the isolated solar-flux / southward-Bz direction-aware retest.

Protocol under test: scripts/research/solar_carbon.py
Predeclaration: docs/solar-carbon-v1.md and data/eval/research/solar_carbon_v1/protocol.json

These tests pin the two failure modes the retest exists to repair:
  * a predeclared direction must never be scored as "abs(AUROC-0.5)";
  * a negative/southward physical sign must not be reported as a sign bug or a survivor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/research"))


# --- causal aggregation / availability ------------------------------------


def test_trailing_mean_never_reads_future_values():
    from solar_carbon import trailing_mean

    idx = pd.date_range("2020-01-01", periods=40, tz="UTC")
    s = pd.Series(np.arange(40, dtype=float), index=idx)
    base = trailing_mean(s, 7, min_periods=5)
    changed = s.copy()
    changed.iloc[20:] = 1e6
    after = trailing_mean(changed, 7, min_periods=5)
    np.testing.assert_allclose(base.iloc[:20], after.iloc[:20], equal_nan=True)
    assert after.iloc[20] != base.iloc[20]


def test_asof_uses_latency_and_refuses_to_bridge_stale_rows():
    from solar_carbon import asof_available

    raw = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(["2020-01-01", "2020-01-02"], utc=True),
            "x": [1.0, 2.0],
        }
    )
    days = pd.DatetimeIndex(pd.to_datetime(["2020-01-04", "2020-01-06"], utc=True))
    got = asof_available(raw, days, "x", latency_days=3, max_stale_days=0)
    assert got.iloc[0] == 1.0  # observed 1 Jan, available 4 Jan
    assert np.isnan(got.iloc[1])  # 6 Jan would need availability after 5 Jan

def test_asof_returns_nan_when_only_old_rows_exist():
    from solar_carbon import asof_available

    raw = pd.DataFrame(
        {"observed_at": pd.to_datetime(["2020-01-01"], utc=True), "x": [1.0]}
    )
    days = pd.DatetimeIndex(pd.to_datetime(["2020-01-10"], utc=True))
    got = asof_available(raw, days, "x", latency_days=3, max_stale_days=1)
    assert np.isnan(got.iloc[0])


def test_southward_score_is_positive_for_negative_bz():
    from solar_carbon import southward_score

    assert southward_score(np.array([-10.0, -5.0, 0.0, 5.0])).tolist() == [10.0, 5.0, 0.0, -5.0]
    assert np.isnan(southward_score(np.array([np.nan, -3.0]))[0])


def test_low_flux_score_rises_as_flux_falls():
    from solar_carbon import low_flux_score

    assert low_flux_score(np.array([80.0, 120.0, 200.0])).tolist() == [-80.0, -120.0, -200.0]


# --- strict non-overlap ----------------------------------------------------


def test_nonoverlap_issue_days_are_at_least_one_horizon_apart():
    from solar_carbon import nonoverlap_indices

    days = pd.date_range("2020-01-01", periods=120, tz="UTC")
    mask = np.ones(len(days), dtype=bool)
    idx = nonoverlap_indices(days, mask, horizon=30, last_closed_day=days[-1])
    assert len(idx) == 3
    assert np.all(np.diff(days[idx]).astype("timedelta64[D]").astype(int) >= 30)


def test_nonoverlap_drops_windows_that_cross_the_closed_day():
    from solar_carbon import nonoverlap_indices

    days = pd.date_range("2020-01-01", periods=60, tz="UTC")
    mask = np.ones(len(days), dtype=bool)
    last = days[30]
    idx = nonoverlap_indices(days, mask, horizon=30, last_closed_day=last)
    assert idx.tolist() == [0]


# --- direction-aware decision gate ----------------------------------------


def test_direction_gate_never_calls_an_auc_below_half_supported():
    from solar_carbon import direction_verdict

    v = direction_verdict(
        train_coef=0.4, holdout_auroc=0.42, perm_p=0.001, brier_gain=0.01,
        n=300, positives=80,
    )
    assert v["status"] != "supported"
    assert v["status"] == "refuted_direction"


def test_direction_gate_names_a_wrong_sign_coefficient_as_directional_refutation():
    from solar_carbon import direction_verdict

    v = direction_verdict(
        train_coef=-0.4, holdout_auroc=0.60, perm_p=0.001, brier_gain=0.01,
        n=300, positives=80,
    )
    assert v["status"] == "refuted_direction"
    assert v["direction_ok"] is False


def test_direction_gate_is_honest_about_low_power():
    from solar_carbon import direction_verdict

    v = direction_verdict(
        train_coef=0.2, holdout_auroc=0.55, perm_p=0.04, brier_gain=0.005,
        n=40, positives=4,
    )
    assert v["status"] == "insufficient_power"


def test_direction_gate_supports_only_positive_predeclared_evidence():
    from solar_carbon import direction_verdict

    v = direction_verdict(
        train_coef=0.2, holdout_auroc=0.56, perm_p=0.02, brier_gain=0.004,
        n=300, positives=80,
    )
    assert v["status"] == "supported"
    assert v["direction_ok"] is True


# --- fair baseline and proper scores --------------------------------------


def test_calendar_design_is_only_annual_harmonics():
    from solar_carbon import calendar_design

    days = pd.date_range("2020-01-01", "2021-12-31", tz="UTC")
    z = calendar_design(days)
    assert z.shape == (len(days), 5)
    assert np.allclose(z[:, 0], 1.0)
    # 2020 is a leap year, so the next 1 January is 366 rows later.
    jan1 = pd.DatetimeIndex(days).get_loc(pd.Timestamp("2020-01-01", tz="UTC"))
    next_jan1 = pd.DatetimeIndex(days).get_loc(pd.Timestamp("2021-01-01", tz="UTC"))
    assert np.allclose(z[jan1, 1:], z[next_jan1, 1:])


def test_era_indices_purge_fit_windows_before_the_holdout():
    from solar_carbon import era_indices

    days = pd.date_range("1990-01-01", "2010-12-31", tz="UTC")
    fit, hold = era_indices(days, 30, days[-1])
    assert fit.size > 0 and hold.size > 0
    assert (days[fit] + pd.Timedelta(days=30) <= pd.Timestamp("2009-01-01", tz="UTC")).all()
    assert (days[hold] >= pd.Timestamp("2009-01-01", tz="UTC")).all()
    assert days[fit].max() < days[hold].min()
    assert np.all(np.diff(days[fit]).astype("timedelta64[D]").astype(int) >= 30)
    assert np.all(np.diff(days[hold]).astype("timedelta64[D]").astype(int) >= 30)


def test_skill_score_is_relative_to_the_reference():
    from solar_carbon import skill_score

    assert skill_score(0.75, 1.0) == pytest.approx(0.25)
    assert skill_score(1.0, 1.0) == pytest.approx(0.0)
    assert skill_score(1.0, 0.0) is None


def test_paired_scores_show_no_gain_when_candidate_equals_baseline():
    from solar_carbon import paired_scores

    y = np.array([0, 1, 0, 1, 1, 0], dtype=float)
    p = np.array([0.2, 0.7, 0.3, 0.6, 0.6, 0.4])
    out = paired_scores(y, p, p.copy())
    assert out["n"] == 6
    assert out["brier_skill"] == pytest.approx(0.0)
    assert out["mean_log_gain"] == pytest.approx(0.0)


def test_fit_offset_finds_positive_slope_for_planted_signal():
    from solar_carbon import fit_offset_logistic, predict_offset

    rng = np.random.default_rng(3)
    n = 4000
    z = rng.normal(size=n)
    base = np.full(n, 0.35)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.6 + 1.8 * z)))).astype(float)
    fitted = fit_offset_logistic(z[:2000], y[:2000], base[:2000])
    assert fitted["beta"][1] > 0.5
    p = predict_offset(fitted, z[2000:], base[2000:])
    assert p.shape == (2000,)


def test_block_permutation_p_is_small_for_aligned_signal_and_large_for_noise():
    from solar_carbon import block_permutation_p

    rng = np.random.default_rng(11)
    n = 400
    y = rng.binomial(1, 0.4, size=n).astype(float)
    aligned = np.clip(0.4 + 0.5 * (y - 0.4), 1e-3, 1 - 1e-3)
    baseline = np.full(n, 0.4)
    strong = block_permutation_p(y, aligned, baseline, block=10, n_perm=200, seed=5)
    assert strong["p_value"] < 0.05
    noise = block_permutation_p(y, np.full(n, 0.4), baseline, block=10, n_perm=200, seed=5)
    assert noise["p_value"] > 0.05


# --- predeclared inputs ----------------------------------------------------


def test_tape_is_v2_and_uses_the_registry_magnitudes():
    meta = json.loads((ROOT / "data/eval/strategy_tape_2008_v2/meta.json").read_text())
    assert meta["label_version"] == 2
    mags = meta["horizons"]["30"]["mags"]
    assert mags == {"global": 7.0, "hikurangi": 5.0, "alpine": 5.0, "kermadec": 6.0}


def test_driver_definitions_are_frozen_constants():
    from solar_carbon import BZ_WINDOW, FIT_END, FIT_START, HOLD_START, LOW_FLUX_WINDOW

    assert (LOW_FLUX_WINDOW, BZ_WINDOW) == (27, 7)
    assert (FIT_START, FIT_END, HOLD_START) == ("1990-01-01", "2008-12-31", "2009-01-01")
