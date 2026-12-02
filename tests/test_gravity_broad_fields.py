from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_nominal_only_fo_uses_explicit_conservative_timing():
    from gravity_broad_fields import aiub_timing
    row = aiub_timing('AIUB-GRACE-FO-rl02op_2018-06.gfc')
    assert row['time_quality'] == 'nominal month only; padded seven days'
    assert pd.Timestamp(row['observed_end_exclusive']) == pd.Timestamp('2018-07-08', tz='UTC')


def test_global_grid_excludes_poles_and_duplicate_dateline():
    from gravity_broad_fields import grid_source, PRIOR
    text = grid_source((PRIOR/'authors_code/Commands.f90').read_text(encoding='latin1'))
    for spec in ('grdlatmin = -85.d0', 'grdlatmax = 85.d0', 'grdlonmin = 0.d0',
                 'grdlonmax = 355.d0', 'grdpaslon = 5.d0', 'grdpaslat = 5.d0'):
        assert spec in text


def test_native_level2_is_normalized_and_preserves_filename_bounds():
    from gravity_broad_fields import native_coefficients
    s = '''normalization : fully normalized
    earth_gravity_param   :
      value : 3.986004415e14
    mean_equator_radius   :
      value : 6378136.46
    time_coverage_end : 2018-07-01T00:00:00.00
GRCOF2 1 1 3.0E-6 4.E-6
GRCOF2 0 0 1 0
GRCOF2 1 0 0 0
'''
    row, cs = native_coefficients('GSM-2_2018152-2018181_GRFO_UTCSR_BB01_0603.gz', s, 1)
    assert row['source'] == 'csr_fo'
    assert datetime.fromisoformat(row['observed_end_exclusive']) == datetime(2018, 7, 1, tzinfo=timezone.utc)
    assert cs[2].tolist() == [1., 1., 3e-6, 4e-6]


def test_native_plan_keeps_a_fixed_first_month_reference(tmp_path):
    import gzip

    import numpy as np
    import pytest

    from gravity_broad_fields import native_coefficients, native_plan, sha

    root = Path(__file__).resolve().parents[1]
    archive = root/'data/eval/research/gravity_broad_v1/isdc_products'
    if not (archive/'download_manifest.jsonl').exists():
        pytest.skip('local native coefficient archive not installed')
    plan = native_plan(tmp_path, archive)
    rows = [row for row in plan if row['source'] == 'csr_fo'][:2]
    assert len(rows) == 2
    coefficients = []
    for row in rows:
        product = row['archive_member']
        with gzip.open(archive/product, 'rt', encoding='utf8') as f:
            coefficients.append(native_coefficients(product, f.read())[1])
        assert sha(row['coefficients_path']) == row['input_sha256']
    first, second = coefficients
    np.testing.assert_array_equal(first[:, :2], second[:, :2])
    np.testing.assert_array_equal(np.loadtxt(rows[0]['coefficients_path'])[:, 2:], 0)
    np.testing.assert_array_equal(np.loadtxt(rows[1]['coefficients_path'])[:, 2:], second[:, 2:] - first[:, 2:])
