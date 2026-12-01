from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_window_needs_both_centres_before_issue_and_cannot_bridge_stale_data():
    from gravity_exact_gate import pick
    issue = pd.Timestamp('2025-04-15', tz='UTC')
    row = dict(end=pd.Timestamp('2025-03-01', tz='UTC'),
               created=pd.Timestamp('2025-04-10', tz='UTC'), cmr=pd.Timestamp('2025-04-20', tz='UTC'))
    assert pick([row], issue, 'cmr') is None
    assert pick([row], issue, 'created') is row
    assert pick([row], issue + pd.Timedelta(days=61), 'created') is None
    assert pick([dict(row, end=issue+pd.Timedelta(days=1))], issue, 'created') is None
