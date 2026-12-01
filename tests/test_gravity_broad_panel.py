from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_opposite_bird_polarities_invert_the_sampling_flanks():
    from gravity_broad_panel import stations
    seg = lambda name: {'properties': {'Name': name, 'Type': 'subduction'},
                        'geometry': {'type': 'LineString', 'coordinates': [[179, -10], [179, 10]]}}
    a = stations({'features': [seg('AA/BB')]})[0]
    b = stations({'features': [seg('AA\\BB')]})[0]
    np.testing.assert_allclose(a['upper_xyz'], b['lower_xyz'], atol=1e-12)
    np.testing.assert_allclose(a['lower_xyz'], b['upper_xyz'], atol=1e-12)
    left = (a['upper_lon']-a['lon']+180)%360-180
    right = (a['lower_lon']-a['lon']+180)%360-180
    assert left < 0 < right


def test_dateline_segment_interpolates_near_180_not_greenwich():
    from gravity_broad_panel import stations
    f = {'properties': {'Name': 'AA/BB', 'Type': 'subduction'},
         'geometry': {'type': 'LineString', 'coordinates': [[179, 4], [-179, 4]]}}
    s = stations({'features': [f]})[0]
    assert abs(s['lon']) > 179
