"""Regional known-case check of the Panet six/twelve-month directional anomaly gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def residual(values, width):
    """Even centred span, clamped to first/last complete calendar span; no imputation."""
    if width % 2 or width < 2 or len(values) < width:
        raise ValueError('Require even window and sufficient calendar months')
    out = np.full(values.shape, np.nan)
    for i in range(width//2, len(values)):
        start = min(i-width//2, len(values)-width)
        span = values[start:start+width]
        count = np.isfinite(span).sum(axis=0)
        mu = np.divide(np.nansum(span, axis=0), count, where=count>=width-1,
                       out=np.full(count.shape, np.nan))
        out[i] = values[i]-mu
    return out


def combine(a, b, lo_a, hi_a, lo_b, hi_b):
    a,b,lo_a,hi_a,lo_b,hi_b=map(np.asarray,(a,b,lo_a,hi_a,lo_b,hi_b))
    valid = np.isfinite(a)&np.isfinite(b)&np.isfinite(lo_a)&np.isfinite(lo_b)&np.isfinite(hi_a)&np.isfinite(hi_b)
    agreement = ((a>hi_a)&(b>hi_b)) | ((a<lo_a)&(b<lo_b))
    return np.where(valid, np.where(agreement,(a+b)*.5,0.), np.nan)


def main(root, out):
    rows=[]; summaries={}; provenance={}
    for centre, tail in [('grgs',.01),('csr',.05)]:
        p=root/'analysis_v1'/f'{centre}_fields.npz'
        plan=root/f'{centre}_run_plan.json'
        provenance[centre]={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in (p,plan)}
        z=np.load(p,allow_pickle=False)
        dates=pd.DatetimeIndex(z['month']); observed=pd.DatetimeIndex([s['month']+'-01' for s in json.loads(plan.read_text())['records']])
        if observed.has_duplicates or not observed.is_monotonic_increasing or observed[-1]!=dates[-1]:
            raise ValueError('Cached output rows not chronological')
        v=np.full((len(dates),*z['residual'].shape[1:]),np.nan)
        loc=dates.get_indexer(observed)
        if (loc<0).any():
            raise ValueError('Unexpected observed month')
        v[loc]=z['residual']*1000.
        ref=(dates>='2003-07-01')&(dates<='2010-02-01')
        r6=residual(v,6); r12=residual(v,12)
        bounds=[]
        for residuals in (r6,r12):
            a=residuals[ref]; mu=np.nanmean(a,axis=0); sd=np.nanstd(a,axis=0,ddof=1)
            bounds.extend([mu+norm.ppf(tail)*sd,mu+norm.ppf(1-tail)*sd])
        final=combine(r6[-1],r12[-1],*bounds)
        lat,lon=z['lat'],z['lon']
        for j,scale in enumerate((1200,1400)):
            for k,az in enumerate(('Az1','Az2')):
                for i in range(len(lat)):
                    values=[r6[-1,j,k,i],r12[-1,j,k,i],*[a[j,k,i] for a in bounds],final[j,k,i]]
                    rows.append((centre,scale,az,float(lat[i]),float(lon[i]),*map(float,values)))
        i=np.flatnonzero((lat==44)&(lon==142)).item()
        summaries[centre]=dict(endpoint=str(dates[-1].date()),az2_1200_mE=float(final[0,1,i]),
                               az2_1400_mE=float(final[1,1,i]), az2_1200_cells=int(np.count_nonzero(np.nan_to_num(final[0,1]))),
                               reference_6_months=int(np.isfinite(r6[ref,0,1,i]).sum()),
                               reference_12_months=int(np.isfinite(r12[ref,0,1,i]).sum()))
    df=pd.DataFrame(rows,columns=['centre','scale_km','azimuth','lat','lon','r6_mE','r12_mE',
                                  'lo6','hi6','lo12','hi12','selected_mE'])
    dest=out/'endpoint_maps.csv'
    df.to_csv(dest,mode='x',index=False)
    a=df[df.azimuth=='Az2'].pivot(index=['scale_km','lat','lon'],columns='centre',values='selected_mE').dropna()
    both=(a.grgs*a.csr)>0
    report=dict(status='Historical Tohoku component check only; no warning, no future outcome scored',
                summaries=summaries, same_sign_nonzero_by_scale={str(s):int(both.xs(s).sum()) for s in (1200,1400)},
                missing_policy='Calendar spans, at most one absent month per span; no imputation. Even-window centre convention explicit in code.',
                omissions=['Global cluster/overlap tests', 'Ocean restoration', 'Exact paper input vintages',
                           'Full prospective alarm rule', 'New event score'],input_sha256=provenance)
    with (out/'endpoint_report.json').open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('data/eval/research/gravity_replication_v1'))
    a=p.parse_args()
    main(a.root,a.out)
