from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_asof_uses_delay_and_does_not_bridge_stale_solution():
    from gravity_broad_score import asof_panel
    e = pd.DataFrame({'station':['a','a','a'], 'end':pd.to_datetime(['2020-02-01','2020-03-01','2020-09-01'], utc=True), 'x':[1,2,9]})
    issues = pd.DatetimeIndex(pd.to_datetime(['2020-04-10','2020-06-30','2020-10-01'], utc=True))
    got = asof_panel(e, issues, 60, 45)
    assert got['x'].iloc[0] == 1
    assert got['x'].iloc[1:].isna().all()


def test_alert_budget_counts_each_event_once_across_overlapping_windows():
    from gravity_broad_score import alert_budget
    rows = pd.DataFrame({'station':['a','b','a','b'], 'event_ids':['x','','x',''],
                         'y':[True,False,True,False], 'pr':[.9,.1,.8,.2],
                         'issue':pd.date_range('2020-01-01', periods=4, tz='UTC')})
    out = alert_budget(rows, 'pr', 1)
    assert out == {'false_alert_windows':1,'true_alert_windows':2,'events_caught':1}


def test_flank_interpolation_wraps_at_dateline_and_keeps_signed_contrast():
    from gravity_broad_score import measure
    from gravity_broad_panel import xyz
    lat, lon = np.meshgrid(np.arange(-85,86,5), np.arange(0,360,5), indexing='ij')
    field = np.zeros((lat.size,3))
    field[:,0] = np.cos(np.deg2rad(lon.ravel()))
    a = {'upper_lon':-1,'upper_lat':0,'lower_lon':5,'lower_lat':0,
         'axis_xyz':[0.,0.,1.]}
    out = measure(lat.ravel(),lon.ravel(),field,[a]); assert 0 < out[0,0] < .01
    np.testing.assert_allclose(out[0,2],0,atol=1e-12)


def test_post_event_exclusion_uses_only_known_shocks():
    from gravity_broad_score import labels
    now = pd.Timestamp('2020-01-02',tz='UTC')
    event = pd.DataFrame(dict(station=['a'], event_id=['young'], v2_main=[True], depth_km=[10.],
        magnitude=[7.6], lon=[0.], lat=[0.], observed_at=[now-pd.Timedelta(hours=3)],
        available_at=[now+pd.Timedelta(hours=21)]))
    rows = pd.DataFrame(dict(station=['a','a'],issue=[now,now+pd.Timedelta(days=1)]))
    out = labels(rows,[{'station':'a','center_xyz':[1.,0.,0.]}],event,7.5,90,180)
    assert out.excluded.tolist() == [False,True]
    assert out.recent_m6.tolist() == [0.,np.log(2.)]
