import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_author_format_preserves_point_major_order(tmp_path):
    from gravity_panet_authors_replay import write_matrix
    data = np.array([[1., -4.], [2.5, 6.], [3., 8.]])
    path = tmp_path/'matrix'
    write_matrix(path, data)
    lines = path.read_text().splitlines()
    assert lines[0] == '3 2'
    assert all(len(line) == 72 for line in lines[1:])
    np.testing.assert_equal(np.loadtxt(path, skiprows=1), data.T)
