from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_ocean_robust_rule_rejects_reversal_and_retains_weaker_amplitude():
    from gravity_ocean_control import agree
    a = np.array([[2., -5., 7., 0.], [3., -3., 1., 1.], [4., -4., -2., 1.], [5., -2., 2., 1.]])
    np.testing.assert_equal(agree(a), [2., -2., 0., 0.])


def test_az2_equals_author_rotated_tpp_on_real_archived_field():
    from gravity_ocean_control import az2
    from gravity_replication import read_gradient_output
    r=Path('data/eval/research/gravity_replication_v1/runs/grgs/201102')
    if not r.is_dir():
        import pytest
        pytest.skip('Historical research artifacts are not in Git')
    field=read_gradient_output(r/'gradient.Sc.1200.Rot.000')['tensor'][:,[1,2,5]]
    expected=np.mean([read_gradient_output(r/f'gradient.Sc.1200.Rot.{a:03d}')['tpp_eotvos'] for a in range(60,90,5)],axis=0)
    np.testing.assert_allclose(az2(field),expected,rtol=1e-11,atol=1e-14)
