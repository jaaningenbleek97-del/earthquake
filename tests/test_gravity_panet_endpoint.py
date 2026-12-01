import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/research'))


def test_endpoint_uses_final_complete_span_and_preserves_missing_months():
    from gravity_panet_endpoint import residual
    v = np.arange(10, dtype=float)[:, None]
    v[8] = np.nan
    r = residual(v, 6)
    assert np.isnan(r[8, 0])
    assert np.isclose(r[-1, 0], 9 - np.mean([4, 5, 6, 7, 9]))
    np.testing.assert_allclose(residual(v[:7], 6)[-1], [2.5])


def test_map_requires_both_residuals_extreme_in_same_direction():
    from gravity_panet_endpoint import combine
    np.testing.assert_equal(combine([4., 4., -4., np.nan], [6., -6., 1., 5.],
                                   [-2.]*4, [2.]*4, [-2.]*4, [2.]*4), [5., 0., 0., np.nan])
