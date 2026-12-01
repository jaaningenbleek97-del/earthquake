"""Offline engineering tests; synthetic fixtures are not earthquake evidence."""
import importlib.util
from pathlib import Path
import sys


def module():
    folder = Path(__file__).resolve().parents[1]/'scripts/research'
    sys.path.insert(0, str(folder))
    path = folder/'gravity_multiregion.py'
    assert path.exists(), 'Multi-region GRACE implementation missing'
    spec = importlib.util.spec_from_file_location('gravity_multiregion', path)
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_fixed_geographic_grids_do_not_take_event_locations():
    g = module()
    grids = g.fixed_grids()
    assert set(grids) == {'japan','kurils','sumatra','chile','solomons','tonga','samoa','nz'}
    for name, points in grids.items():
        assert len(points) == len(set(points)) == 9
        lat0, lat1, lon0, lon1 = g.REGION_BOXES[name]
        wrap = lambda x: (x+180)%360-180
        assert (lat0,wrap(lon0)) in points and (lat1,wrap(lon1)) in points
        mid_lon = (g.lon_offsets(lon0,lon1)[1]+180)%360-180
        assert ((lat0+lat1)/2,mid_lon) in points


def test_archive_reader_preserves_missing_months_and_actual_windows(tmp_path):
    import io
    import tarfile
    g = module()
    header = 'EARTH 3.986004415E14 6378136.46\nSHM 2 2 1.00 fully normalized exclusive permanent tide\n'
    text = header+'\n'.join(f'GRCOF2 {n} {m} 0.0 0.0' for n in range(3) for m in range(n+1))
    archive = tmp_path/'models.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for interval in ['2003001-2003031','2003060-2003090','2010001-2010031']:
            payload = text.encode()
            member = tarfile.TarInfo('GSM-2_'+interval+'_0031_GRGS_0002_03v3.txt')
            member.size = len(payload)
            tar.addfile(member,io.BytesIO(payload))
    records = g.archive_models(archive,'grgs',2,'2003-12')
    assert [r['month'] for r in records] == ['2003-01','2003-03']
    assert records[0]['observed_end_exclusive'] == '2003-02-01T00:00:00+00:00'
    assert len(records[0]['model']['coefficients']) == 6


def test_fortran_grid_configuration_changes_only_six_constants():
    g = module()
    names = ['grdlatmin','grdlatmax','grdlonmin','grdlonmax','grdpaslat','grdpaslon']
    original = '! original algorithm\n'+'\n'.join(f'       real*8, parameter :: {n} = 0.5d0' for n in names)+'\n! original algorithm end\n'
    changed = g.regional_source(original,g.REGION_BOXES['chile'])
    assert changed.startswith('! original algorithm\n')
    assert changed.endswith('\n! original algorithm end\n')
    assert 'grdlatmin = -45.0000000000d0' in changed
    assert 'grdpaslat = 15.0000000000d0' in changed
    assert 'grdpaslon = 7.5000000000d0' in changed


def test_input_preparation_keeps_exam_out_of_coefficient_baseline(tmp_path):
    import io
    import tarfile
    import numpy as np
    g = module()
    archive = tmp_path/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for year,value in [(2003,1),(2004,3),(2010,100)]:
            text = 'EARTH 3.986004415E14 6378136.46\nSHM 2 2 1.00 fully normalized exclusive permanent tide\n'
            text += '\n'.join(f'GRCOF2 {n} {m} {value if (n,m)==(2,0) else 0} 0' for n in range(3) for m in range(n+1))
            payload = text.encode()
            member = tarfile.TarInfo(f'GSM-2_{year}001-{year}031_0031_GRGS_0002_03v3.txt')
            member.size = len(payload)
            tar.addfile(member,io.BytesIO(payload))
    specs = [dict(source='grgs',archive=str(archive),degree=2,last_month='2010-12')]
    plan = g.prepare_inputs(tmp_path/'out',specs)
    data = np.load(tmp_path/'out/models/grgs.npz')
    assert data['baseline'][3,0] == 2
    assert len(plan['records']) == 3
    first = np.loadtxt(plan['records'][0]['coefficients_path'])
    assert first[3,2] == -1


def test_native_overlapping_products_are_not_silently_dropped(tmp_path):
    import zipfile
    g = module()
    header = 'radius 6378136.46\nearth_gravity_constant 3.986004415e14\nnorm fully_normalized\n'
    text = header+'\n'.join(f'gfc {n} {m} 0.0 0.0' for n in range(3) for m in range(n+1))
    path = tmp_path/'native.zip'
    with zipfile.ZipFile(path,'w') as z:
        for interval in ['2003001-2003031','2003016-2003046']:
            z.writestr('kfilter_DDK6_GSM-2_'+interval+'_GRAC_UTCSR_BB01_0600.gfc',text)
    records = g.archive_models(path,'csr',2,'2003-12')
    assert len(records) == 2
    assert records[0]['month'] == records[1]['month'] == '2003-01'
    assert [r['window_id'] for r in records] == ['2003001-2003031','2003016-2003046']


def test_fortran_stdin_quotes_relative_paths_with_slashes():
    g = module()
    stdin = g.engine_stdin('../../../../inputs/grgs/2003001-2003031.txt',80)
    assert stdin.splitlines()[0] == '"../../../../inputs/grgs/2003001-2003031.txt" 80 1'
    assert stdin.splitlines()[2:6] == ['3','1200 1400 200','1','90']


def test_monthly_sampling_uses_closing_window_not_midpoint_label():
    g = module()
    rows = [dict(window_id='first',observed_start='2011-10-01T00:00:00+00:00',observed_end_exclusive='2011-11-01T00:00:00+00:00'),
            dict(window_id='overlap',observed_start='2011-10-16T00:00:00+00:00',observed_end_exclusive='2011-11-16T00:00:00+00:00'),
            dict(window_id='later',observed_start='2011-11-01T00:00:00+00:00',observed_end_exclusive='2011-12-01T00:00:00+00:00')]
    sampled = g.monthly_products(rows)
    assert [r['window_id'] for r in sampled] == ['first','later']
    assert sampled[0]['bucket_end'] == '2011-11-01T00:00:00+00:00'
    assert sampled[1]['bucket_end'] == '2011-12-01T00:00:00+00:00'
    assert rows[1]['window_id'] == 'overlap'


def test_boxes_never_cross_the_dateline():
    g = module()
    for name,(lat0,lat1,lon0,lon1) in g.REGION_BOXES.items():
        assert -180. <= lon0 < lon1 <= 180., name
        assert lat0 < lat1, name
    assert g.lon_offsets(165.,180.) == [165.,172.5,180.]
    for name in ('tonga','samoa'):
        assert len(g.fixed_grids()[name]) == 9
