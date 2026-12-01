from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_signed_projection_changes_with_polarity_while_energy_does_not():
    from gravity_broad_controls import project
    tensors = np.array([[[2, 0, 0], [-2, 0, 0]]], dtype=float)
    signed, energy = project(tensors, 0.0, [1, -1])
    reversed_signed, reversed_energy = project(-tensors, 0.0, [1, -1])
    np.testing.assert_allclose([signed[0], energy[0], reversed_signed[0], reversed_energy[0]], [2, 2, -2, 2])
    parallel, _ = project(tensors, 90.0, [1, -1])
    np.testing.assert_allclose(parallel, [0], atol=1e-12)


def test_event_step_excludes_straddling_products_and_requires_coverage():
    from gravity_broad_controls import event_step
    starts = pd.date_range('2011-01-01', periods=5, freq='MS', tz='UTC')
    ends = starts + pd.offsets.MonthBegin()
    x = np.array([[0], [2], [20], [6], [8]], dtype=float)
    step, pre, post = event_step(starts, ends, x, pd.Timestamp('2011-03-11', tz='UTC'), count=2)
    np.testing.assert_allclose(step, [6])
    assert list(pre) == [0, 1] and list(post) == [3, 4]
    assert event_step(starts, ends, x, pd.Timestamp('2011-05-10', tz='UTC'), count=2) is None


def test_injection_is_linear_in_a_fixed_signed_template():
    from gravity_broad_controls import project, inject
    x = np.zeros((2, 2, 3))
    shifted = inject(x, 45, [1, -1], 0.043)
    score, _ = project(shifted, 45, [1, -1])
    np.testing.assert_allclose(score, [0.043, 0.043])
    np.testing.assert_allclose(x, 0)
