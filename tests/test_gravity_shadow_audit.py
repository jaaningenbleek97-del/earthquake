import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/research'))


def test_series_stats_separates_static_baseline_from_monthly_change():
    from gravity_shadow_audit import series_stats
    maps = np.zeros((4, 1, 3))
    maps[0, 0] = [100.0, 101.0, 99.0]
    maps[1, 0] = [100.01, 101.01, 99.01]
    maps[2, 0] = [100.02, 101.02, 99.02]
    maps[3, 0] = [0.0, 60.0, -60.0]
    out = series_stats(maps)
    assert abs(out['mean_drop']) > 50
    assert abs(out['step_mean'][0]) < 0.1
    assert abs(out['step_mean'][-1]) > 50
    assert out['step_std'][-1] > 20


def test_endpoint_terms_follow_the_six_and_twelve_month_definitions():
    from gravity_shadow_audit import endpoint_terms
    values = np.zeros((12, 1, 1))
    values[-1, 0, 0] = 6.0
    r6, r12 = endpoint_terms(values)
    assert r6[0, 0] == pytest.approx(5.0)
    assert r12[0, 0] == pytest.approx(5.5)


def test_trend_extrapolation_is_zero_for_a_constant_field():
    from gravity_shadow_audit import trend_extrapolation
    maps = np.ones((36, 1, 1))
    dates = pd.date_range('2018-06-15', periods=36, freq='MS', tz='UTC')
    out = trend_extrapolation(maps, dates, pd.Timestamp('2026-09-15', tz='UTC'))
    assert abs(out['mean']) < 1e-9
    assert abs(out['std']) < 1e-9


def test_trend_extrapolation_recovers_known_ramp():
    from gravity_shadow_audit import trend_extrapolation
    from gravity_scoring import nuisance_design
    dates = pd.date_range('2018-06-15', periods=36, freq='MS', tz='UTC')
    maps = np.arange(36, dtype=float).reshape(-1, 1, 1)
    target = pd.Timestamp('2026-09-15', tz='UTC')
    out = trend_extrapolation(maps, dates, target)
    design = nuisance_design(dates)
    t = (target - pd.Timestamp('2003-01-01', tz='UTC')).total_seconds() / 86400.0 / 365.25
    coef = np.linalg.lstsq(design, maps.reshape(len(maps), -1), rcond=None)[0]
    expected = float(coef[1, 0] * (t - design[:, 1].mean()))
    assert out['mean'] == pytest.approx(expected, rel=1e-6)


def test_bound_width_is_the_two_sided_95_percent_span():
    from gravity_shadow_audit import bound_width
    from scipy.special import ndtri
    values = np.arange(1, 11, dtype=float).reshape(10, 1, 1)
    out = bound_width(values)
    assert out == pytest.approx(2 * ndtri(0.95) * values.std(ddof=1))


def test_four_way_and_station_alarm_counts():
    from gravity_shadow_audit import four_way_cells, station_alarm_count
    score = np.array([0.0, 1.0, -2.0, 0.0])
    assert four_way_cells(score) == 2
    lat = np.array([0.0, 0.0, 10.0, 10.0])
    lon = np.array([0.0, 10.0, 0.0, 10.0])
    from gravity_broad_panel import xyz
    sites = [{'lat': 0.0, 'lon': 10.0}, {'lat': 0.0, 'lon': 0.0}]
    for site in sites:
        site['center_xyz'] = xyz(np.array([site['lon']]), np.array([site['lat']]))[0]
    assert station_alarm_count(score, sites, lat, lon) == 1


def test_score_reproduction_requires_exact_agreement():
    from gravity_shadow_audit import score_matches
    stored = {'a': 1.0, 'b': None}
    assert score_matches(stored, {'a': 1.0, 'b': None})
    assert not score_matches(stored, {'a': 1.0, 'b': 0.0})
    assert not score_matches(stored, {'a': 1.1, 'b': None})
