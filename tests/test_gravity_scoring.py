"""Offline tests for the fixed, pre-registered multi-region scoring rule."""
import importlib.util
from pathlib import Path
import sys


def module():
    folder = Path(__file__).resolve().parents[1]/'scripts/research'
    sys.path.insert(0, str(folder))
    path = folder/'gravity_scoring.py'
    assert path.exists(), 'Multi-region scoring implementation missing'
    spec = importlib.util.spec_from_file_location('gravity_scoring', path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_energy_statistic_is_rotation_invariant():
    import numpy as np
    g = module()
    theta = np.deg2rad(37.0)
    rotation = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    tensor = np.array([[1.0,0.4],[0.4,-0.7]])
    rotated = rotation@tensor@rotation.T
    assert abs(g.horizontal_energy(tensor)-g.horizontal_energy(rotated)) < 1e-12
    assert abs(g.horizontal_energy(np.array([[2.,0.],[0.,3.]]))-np.sqrt(13)) < 1e-12


def test_trailing_mean_never_uses_future_buckets():
    import numpy as np
    import pandas as pd
    g = module()
    months = pd.period_range('2009-01',periods=15,freq='M').to_timestamp()
    values = np.arange(15.0)
    fast = g.trailing_anomaly(months,values,window=12,minimum=10)
    assert np.isnan(fast[:9]).all() and np.isfinite(fast[9])
    assert fast[11] == values[11]-values[0:12].mean()
    mutated = values.copy(); mutated[-1] = 1e6
    assert np.allclose(g.trailing_anomaly(months,mutated,12,10)[:-1],fast[:-1],equal_nan=True)
