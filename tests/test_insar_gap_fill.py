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
