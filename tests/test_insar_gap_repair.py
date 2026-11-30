"""Tests for lossless archive gap repair and bounded-memory InSAR statistics."""
import importlib.util
from pathlib import Path
import sys
import numpy as np


def load(name):
    root = Path(__file__).resolve().parents[1]/'scripts/research'
    sys.path.insert(0,str(root))
    path = root/(name+'.py')
    assert path.exists(), name+' missing'
    spec = importlib.util.spec_from_file_location(name,path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_blocked_pattern_matches_original_equations_across_row_boundaries():
    m = load('insar_pattern')
    rng = np.random.default_rng(31)
    image = rng.normal(size=(80,90)).astype('float32')
    image[::7,::3] = 0.
    image[::9,::11] = np.nan
    original = image.copy()
    uw = image.astype(float)
    uw[(~np.isfinite(uw)) | (uw == 0.)] = np.nan
    expected_std = np.nanstd(uw)*m.PHASE_TO_MM
    expected_gradient = np.nanmean(np.r_[np.abs(np.diff(uw,axis=0)).ravel(),np.abs(np.diff(uw,axis=1)).ravel()])*m.PHASE_TO_MM
    result = m.spatial_features(image,rows_per_chunk=13)
    assert np.isclose(result['std_mm'],expected_std,rtol=1e-12)
    assert np.isclose(result['grad_mm'],expected_gradient,rtol=1e-12)
    np.testing.assert_array_equal(image,original)
