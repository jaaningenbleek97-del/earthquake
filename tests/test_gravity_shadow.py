from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/research'))


def test_issue_rejects_stale_or_not_yet_received_fields():
    from gravity_shadow import ready
    t=pd.Timestamp('2026-12-01T14:00:00Z')
    assert ready(t,t-pd.Timedelta(days=60),[t,t-pd.Timedelta(days=1)])
    assert not ready(t,t-pd.Timedelta(days=106),[t])
    assert not ready(t,t-pd.Timedelta(days=60),[t+pd.Timedelta(seconds=1)])
    assert not ready(t,t-pd.Timedelta(days=60),[])
