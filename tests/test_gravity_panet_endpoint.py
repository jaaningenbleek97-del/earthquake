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


def test_reference_residual_requires_half_window_of_later_months():
    from gravity_panet_endpoint import residual
    v = np.arange(30, dtype=float)[:, None]
    centred = residual(v, 12)[12, 0]
    # Series ending five months after the reference month reproduces the span.
    np.testing.assert_allclose(residual(v[:18], 12)[12, 0], centred)
    # Ending only two months later forces a backward-clamped span: value changes.
    assert not np.isclose(residual(v[:15], 12)[12, 0], centred)


def test_endpoint_residual_is_causal_at_issue_month():
    from gravity_panet_endpoint import residual
    v = np.arange(20, dtype=float)[:, None]
    r = residual(v, 6)
    np.testing.assert_allclose(r[-1, 0], 19 - np.mean(np.arange(14, 20)))
    # Mutating months before the trailing span leaves the issue-month value alone.
    earlier = v.copy()
    earlier[:14] = -999.0
    np.testing.assert_allclose(residual(earlier, 6)[-1, 0], r[-1, 0])
    # Mutating a month inside the span must move it.
    inside = v.copy()
    inside[18] = 100.0
    assert not np.isclose(residual(inside, 6)[-1, 0], r[-1, 0])
