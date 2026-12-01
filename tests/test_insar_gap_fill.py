"""Tests for gap-fill merge and disk-guarded repair, without touching frozen caches."""
import importlib.util
from pathlib import Path
import pandas as pd


def load():
    root = Path(__file__).resolve().parents[1]/'scripts/research'
    path = root/'insar_gap_fill.py'
    assert path.exists(), 'Gap-fill implementation missing'
    spec = importlib.util.spec_from_file_location('insar_gap_fill',path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_patch_overrides_dirty_rows_and_series_is_recomputed():
    m = load()
    base = pd.DataFrame(dict(pair=['20200101_20200113','20200113_20200125','20200101_20200125'],
                             std_mm=[1.0,float('nan'),3.0], grad_mm=[.1,.2,.3]))
    patch = pd.DataFrame(dict(pair=['20200113_20200125'],std_mm=[2.0],grad_mm=[.2]))
    merged = m.merge_patch(base,patch)
    assert len(merged) == 3
    assert merged.set_index('pair').loc['20200113_20200125','std_mm'] == 2.0
    series = m.derive_series(merged,'std_mm')
    assert series['epoch'].dt.strftime('%Y%m%d').tolist() == ['20200113','20200125']
    assert series['los_mm'].tolist() == [1.0,2.5]
    assert base.std_mm.isna().sum() == 1


def test_incomplete_pairs_do_not_blank_a_valid_epoch_or_fill_an_empty_epoch():
    m = load()
    frame = pd.DataFrame(dict(pair=['20200101_20200125', '20200113_20200125', '20200113_20200206'],
                              std_mm=[3., float('nan'), float('nan')]))
    series = m.derive_series(frame, 'std_mm')
    assert series.los_mm.iloc[0] == 3.
    assert pd.isna(series.los_mm.iloc[1])


def test_disk_guard_refuses_to_start_below_floor(tmp_path):
    m = load()
    assert hasattr(m,'check_space'), 'Disk guard missing'
    m.check_space(free_bytes=30*2**30, floor_gib=25)
    try:
        m.check_space(free_bytes=10*2**30, floor_gib=25)
    except RuntimeError as exc:
        assert 'free space' in str(exc)
    else:
        raise AssertionError('Disk guard did not stop a low-space run')


def test_cache_only_recovers_valid_raster_without_fetching_missing_pair(tmp_path, monkeypatch):
    import numpy as np
    import tifffile

    m = load()
    monkeypatch.setattr(m, 'RAW_DIR', tmp_path, raising=False)
    t, f = '52', 'frame'
    p = tmp_path / t / f / '20200101_20200113.geo.unw.tif'
    p.parent.mkdir(parents=True)
    image = np.arange(400, dtype='float32').reshape(20, 20)
    tifffile.imwrite(p, image)
    monkeypatch.setattr(m, 'fetch_tif_cached', lambda *_: (_ for _ in ()).throw(AssertionError('network called')))
    assert m.fetch_one(t, f, '20200101_20200113', cache_only=True) == dict(pair='20200101_20200113', **m.spatial_features(image))
    assert m.fetch_one(t, f, '20200113_20200125', cache_only=True) is None
