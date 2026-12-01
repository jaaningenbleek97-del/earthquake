"""Offline tests for research-only GRACE coefficient intake."""
import importlib.util
from pathlib import Path


def module():
    path = Path(__file__).resolve().parents[1]/'scripts/research/gravity_replication.py'
    assert path.exists(), 'GRACE replication implementation missing'
    spec = importlib.util.spec_from_file_location('gravity_replication', path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_reads_grgs_and_icgem_without_inventing_coefficients():
    g = module()
    rows = '\n'.join(f'{n} {m} {1.0 if n == 0 else 0.0} 0.0' for n in range(3) for m in range(n+1))
    grgs = 'EARTH 3.986004415D14 6378136.46\nSHM 2 2 1.00 fully normalized exclusive permanent tide\n' + '\n'.join('GRCOF2 '+r for r in rows.splitlines())
    icgem = 'radius 6378136.46\nearth_gravity_constant 3.986004415E14\nnorm fully_normalized\ntide_system zero_tide\nend_of_head\n' + '\n'.join('gfc '+r for r in rows.splitlines())
    a, b = g.parse_coefficients(grgs, 2), g.parse_coefficients(icgem, 2)
    assert a['coefficients'] == b['coefficients']
    assert a['radius_m'] == b['radius_m'] == 6378136.46
    assert a['gm'] == b['gm'] == 3.986004415e14
    assert len(a['coefficients']) == 6


def test_rejects_missing_duplicate_nonfinite_or_unsupported_coefficients():
    import pytest
    g = module()
    head = 'radius 6378136.46\nearth_gravity_constant 3.986004415e14\nnorm fully_normalized\n'
    rows = ['gfc '+f'{n} {m} 0.0 0.0' for n in range(3) for m in range(n+1)]
    for body in [rows[:-1], rows+[rows[-1]], rows[:-1]+['gfc 2 2 nan 0.0']]:
        with pytest.raises(ValueError):
            g.parse_coefficients(head+'\n'.join(body), 2)
    with pytest.raises(ValueError):
        g.parse_coefficients(head.replace('fully_normalized', 'unnormalized')+'\n'.join(rows), 2)


def test_download_retains_raw_bytes_and_provenance(tmp_path):
    import hashlib
    import json
    g = module()
    source = tmp_path/'source.gfc'
    text = 'radius 6378136.46\nearth_gravity_constant 3.986004415e14\nnorm fully_normalized\ngfc 0 0 1.0 0.0\n'
    source.write_text(text)
    target = tmp_path/'cache'/'coefficient.gfc'
    g.fetch_coefficients(source.as_uri(), target, 0)
    assert target.read_bytes() == source.read_bytes()
    records = [json.loads(line) for line in (target.parent/'downloads.jsonl').read_text().splitlines()]
    assert records[-1]['sha256'] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert records[-1]['url'] == source.as_uri()
    assert records[-1]['downloaded_at']
    assert g.fetch_coefficients(source.as_uri(), target, 0)['coefficients'] == [(0, 0, 1.0, 0.0)]


def test_reads_real_fortran_rotated_and_unrotated_column_layouts(tmp_path):
    import numpy as np
    g = module()
    for columns in [11, 12]:
        data = np.arange(2*columns).reshape(2, columns).astype(float)
        path = tmp_path/f'rotation{columns}.txt'
        np.savetxt(path, data)
        result = g.read_gradient_output(path)
        np.testing.assert_array_equal(result['tpp_eotvos'], data[:, 7])
        np.testing.assert_array_equal(result['lat'], data[:, 1])


def test_seasonal_fit_is_training_only_and_recovers_planted_change():
    import numpy as np
    import pandas as pd
    g = module()
    dates = pd.date_range('2003-01-01', '2011-02-01', freq='MS', tz='UTC')
    days = (dates-pd.Timestamp('2003-01-01', tz='UTC')).total_seconds().to_numpy()/86400
    y = 4+0.2*days/365.25+2*np.sin(2*np.pi*days/365.25)+3*np.cos(2*np.pi*days/161)
    exam = dates.year >= 2010
    y[exam] += 1
    result = g.seasonal_residual(dates, y[:, None])
    np.testing.assert_allclose(result['residual'][~exam, 0], 0, atol=1e-10)
    np.testing.assert_allclose(result['residual'][exam, 0], 1, atol=1e-10)
    altered = y.copy()
    altered[-1] = 1000
    replay = g.seasonal_residual(dates, altered[:, None])
    np.testing.assert_allclose(result['coefficients'], replay['coefficients'])
    np.testing.assert_allclose(result['residual'][:-1], replay['residual'][:-1])
