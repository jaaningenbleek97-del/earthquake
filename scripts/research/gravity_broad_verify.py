"""Audit saved primary GRACE scores and replay each processing centre on identical rows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from gravity_broad_score import alert_budget, event_count


def verify(root, dest):
    root,dest=Path(root),Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    primary='lag60_post180_7.5_90'
    published=json.loads((root/'forecast_results.json').read_text())['results'][primary]
    out={}
    for area,centres in {'original_grace':('grgs','csr'),'follow_on':('csr_fo','gfz_fo'),
                         'nz_transfer':()}.items():
        p=pd.read_parquet(root/f'lag60_post180_{area}_7.5_90.parquet')
        d=published[area]
        assert len(p)==d['rows'] and int(p.y.sum())==d['event_windows']
        assert event_count(p.event_ids)==d['events']
        assert not p.duplicated(['station','issue']).any()
        for name,arm in d['arms'].items():
            pred=p[name+'_p']
            assert abs(log_loss(p.y,pred,labels=[False,True])-arm['log_loss'])<1e-12
            assert abs(brier_score_loss(p.y,pred)-arm['brier'])<1e-12
            assert abs(roc_auc_score(p.y,pred)-arm['auroc'])<1e-12
            assert alert_budget(p,name+'_p',d['realized_false_alarm_budget'])==arm['equal_false_alarm_diagnostic']
        if not centres:
            out[area]=dict(events=sorted({i for s in p.event_ids for i in s.split('|') if i}))
            continue
        w=d['weights']['signed']; cols=w['coefficients']
        stat={}
        for j in centres:
            prediction=expit(w['intercept']+cols['catalog_rate']*p.catalog_rate+
                 cols['recent_m6']*p.recent_m6+cols['signed']*p['signed_'+j]).clip(1e-7,1-1e-7)
            p['signed_'+j+'_p']=prediction
            stat[j]=dict(log_loss_gain=float(d['arms']['catalog']['log_loss']-log_loss(p.y,prediction)),
                         brier_gain=float(d['arms']['catalog']['brier']-brier_score_loss(p.y,prediction)),
                         auroc=float(roc_auc_score(p.y,prediction)),
                         alerts=alert_budget(p,'signed_'+j+'_p',d['realized_false_alarm_budget']))
        same=np.abs((p['end_'+centres[0]]-p['end_'+centres[1]]).dt.total_seconds())/86400
        stat['centre_agreement']=dict(correlation=float(p['signed_'+centres[0]].corr(p['signed_'+centres[1]])),
                  max_end_difference_days=float(same.max()), windows_gt15_days=int((same>15).sum()))
        out[area]=stat
        p.to_parquet(dest/(area+'.parquet'),index=False)
    report=dict(primary_replay='Passed: independent sklearn Brier/log/AUROC and deduplicated alert counts',
                centre_sensitivity='Frozen combined logistic coefficients, one processing-centre score substituted on exact same primary test rows; not independent measurements', results=out)
    (dest/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--forecast',required=True)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    verify(a.forecast,a.out)
