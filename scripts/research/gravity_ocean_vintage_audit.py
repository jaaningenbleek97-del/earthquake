"""Gate the nonzero ocean-control precursors against byte-specific publication and prior events."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from gravity_broad_fields import sha
from gravity_broad_panel import R, xyz


def main(base, inputs, vintage):
    hits=json.loads((base/'event_controls.json').read_text())
    table=pd.read_csv(vintage)
    catalog=pd.read_parquet(inputs).set_index('event_id')
    rows=[]
    for h in hits:
        if h['phase']!='pre' or not h.get('four_way',0):
            continue
        q=catalog.loc[h['id']]; t=q.observed_at
        v=table.loc[table.file.str.contains(h['window'],regex=False)]
        if set(v.centre)!= {'CSR','GFZ'} or len(v)!=2 or not v.cmr_content_match.all():
            raise ValueError('No unique checksum-backed product pair')
        created=pd.to_datetime(v.created,utc=True,format='ISO8601').max()
        cmr=pd.to_datetime(v.cmr,utc=True,format='ISO8601').max()
        distance=2*R*np.arcsin(np.clip(np.linalg.norm(xyz(catalog.lon.to_numpy(),catalog.lat.to_numpy())-xyz(q.lon,q.lat),axis=1)/2,0,1))
        prior=catalog[catalog.observed_at.between(t-pd.Timedelta(days=180),t,inclusive='left') &
                      (catalog.magnitude>=7.5) & (catalog.depth_km<=70) & (distance<=750)].assign(distance_km=distance[
                          catalog.observed_at.between(t-pd.Timedelta(days=180),t,inclusive='left') &
                          (catalog.magnitude>=7.5) & (catalog.depth_km<=70) & (distance<=750)])
        prior_events=[dict(id=i, time=r.observed_at.isoformat(), mag=float(r.magnitude),km=float(r.distance_km)) for i,r in prior.iterrows()]
        rows.append(dict(id=h['id'], place=h['place'], window=h['window'],quake=t.isoformat(),
                         paired_gsm_creation=created.isoformat(),paired_gsm_cmr=cmr.isoformat(),
                         days_after_quake_created=float((created-t)/pd.Timedelta(days=1)),
                         eligible_by_gsm_creation=bool(created<=t),prior_events=prior_events,
                         same_window_used_as_post=[x['id'] for x in hits if x['phase']=='post' and
                              x.get('window')==h['window'] and x['station']==h['station']]))
    report=dict(rows=rows,input_sha256={str(p):sha(p) for p in [base/'event_controls.json',vintage,inputs]},
                warning='Production dates of the current GSM bytes are optimistic bounds, not the first availability of older editions. GAD can only make the four-way check later.')
    with (base/'pre_hit_vintage_audit.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--catalog',type=Path,default=Path('data/eval/research/gravity_broad_v1/panel/catalog.parquet'))
    p.add_argument('--vintage',type=Path,default=Path('data/eval/research/gravity_exact_v1/vintage_products.csv'))
    a=p.parse_args(); main(a.run,a.catalog,a.vintage)
