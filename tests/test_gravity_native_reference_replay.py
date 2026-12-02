"""Narrow regression tests for the historical native-reference replay."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/research'))

PRODUCTS = ROOT/'data/eval/research/gravity_broad_v1/isdc_products'
REBUILD = ROOT/'data/eval/research/gravity_native_reference_v2/historical_rebuild_v1'


def _frame(offset=0.0, degenerate=None):
    rows = []
    for station in ('A', 'B'):
        for year in (2019, 2020, 2021):
            for month in range(1, 13):
                rows.append(dict(
                    station=station, month=f'{year}-{month:02d}',
                    end=pd.Timestamp(f'{year}-{month:02d}-01', tz='UTC') + pd.offsets.MonthEnd(),
                    signed=float(np.sin(month) + 0.1 * year) + (offset if station == 'B' else 0.0)))
    frame = pd.DataFrame(rows)
    if degenerate is not None:
        origin = (frame.station == 'B') & (frame.month == '2019-06')
        frame.loc[(frame.station == 'B') & ~origin, 'signed'] += degenerate
    for name in ('energy', 'parallel'):
        frame[name] = 1.0
    return frame


def test_fixed_native_plan_stores_the_origin_difference():
    if not (REBUILD/'native_fields/plan.json').exists():
        pytest.skip('rebuilt historical native archive is not installed')
    from gravity_broad_fields import native_coefficients

    plan = json.loads((REBUILD/'native_fields/plan.json').read_text(encoding='utf-8'))
    rows = sorted((r for r in plan['records'] if r['source'] == 'csr_fo'), key=lambda r: r['observed_start'])
    origin, later = rows[0], rows[-1]
    with gzip.open(PRODUCTS/origin['archive_member'], 'rt', encoding='utf8') as f:
        first = native_coefficients(origin['archive_member'], f.read())[1]
    with gzip.open(PRODUCTS/later['archive_member'], 'rt', encoding='utf8') as f:
        absolute = native_coefficients(later['archive_member'], f.read())[1]
    got0 = np.loadtxt(origin['coefficients_path'])
    got1 = np.loadtxt(later['coefficients_path'])
    assert np.abs(got0[:, 2:]).max() == 0.0
    assert abs(absolute[0, 2] - 1.0) < 1e-9           # archived GSM is an absolute field
    assert abs(got1[0, 2]) < 1e-12                     # the rebuilt block is an anomaly
    assert np.allclose(got1[:, 2:], absolute[:, 2:] - first[:, 2:], rtol=0, atol=1e-15)
    assert not np.allclose(got1[:, 2:], absolute[:, 2:], rtol=0, atol=1e-6)


def test_standardization_absorbs_a_station_constant():
    from gravity_broad_score import standardize

    base = standardize(_frame(), ['signed', 'energy', 'parallel'], '2022-01-01')
    shifted = standardize(_frame(offset=50.0), ['signed', 'energy', 'parallel'], '2022-01-01')
    assert np.allclose(base.signed, shifted.signed)
    # energy/parallel are constant here, so their standardized value is the same NaN on both sides.
    assert np.allclose(base.energy, shifted.energy, equal_nan=True)


def test_one_unshifted_origin_month_suppresses_later_detector_scale():
    from gravity_broad_score import standardize

    clean = standardize(_frame(), ['signed', 'energy', 'parallel'], '2022-01-01')
    # Archive shape: every month carries the absolute field except the zero origin month.
    damaged = standardize(_frame(degenerate=50.0), ['signed', 'energy', 'parallel'], '2022-01-01')
    site = damaged.station == 'B'
    june = damaged.month.str.endswith('-06')
    later = damaged.loc[site & ~june, 'signed'].abs().max()
    clean_later = clean.loc[site & ~june, 'signed'].abs().max()
    origin = damaged.loc[site & (damaged.month == '2019-06'), 'signed'].abs().max()
    assert origin > 4.0                       # the degenerate month itself is an outlier
    assert later < 0.05 * clean_later         # but every later month is compressed


def test_timing_matcher_rejects_products_created_after_the_issue():
    from gravity_native_reference_replay import select_for

    end = pd.Timestamp('2025-06-30', tz='UTC')
    record = dict(end=end, assumed=end + pd.Timedelta(days=60), created=end + pd.Timedelta(days=100), cmr=None)
    issue = end + pd.Timedelta(days=65)
    assert select_for([record], issue, 'assumed') is record
    assert select_for([record], issue, 'created') is None
    assert select_for([record], issue, 'cmr') is None
