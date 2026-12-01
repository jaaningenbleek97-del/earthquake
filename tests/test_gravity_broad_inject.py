from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_coefficient_perturbation_changes_sign_when_lobes_swap():
    from gravity_broad_inject import coefficient_dipole
    ctr = [[8., 13.], [15., 21.]]
    a = coefficient_dipole(ctr, 7)
    b = coefficient_dipole(ctr[::-1], 7)
    np.testing.assert_allclose(a[:,2:], -b[:,2:])
    np.testing.assert_allclose(a[:3,2:], 0)
    assert np.max(np.abs(a[3:,2:])) > 0
