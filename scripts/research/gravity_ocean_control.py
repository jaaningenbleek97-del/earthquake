"""Retrospective Az2 ocean-model sensitivity; no operational scoring or live changes."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from gravity_broad_fields import sha
from gravity_scoring import fit_nuisance
from gravity_panet_endpoint import combine, residual
from gravity_broad_panel import xyz

SOURCES=('csr_fo','gfz_fo','csr_fo_ocean','gfz_fo_ocean')
CUTOFF=pd.Timestamp('2022-01-01',tz='UTC')


def az2(tensor):
    a=np.deg2rad(np.arange(60,90,5))
    w=np.array([np.mean(np.sin(a)**2),np.mean(np.cos(a)**2),np.mean(np.sin(2*a))])
    return tensor@w


def agree(a):
    a=np.asarray(a)
    finite=np.isfinite(a).all(axis=0)
    strength=np.min(np.abs(a),axis=0)
    return np.where(finite,np.where((a>0).all(axis=0),strength,np.where((a<0).all(axis=0),-strength,0.)),np.nan)


def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    runs=root/'native_fields/complete.jsonl'
    index={}
    for l in runs.read_text().splitlines():
        r=json.loads(l); key=r['window_id'],r['source']
        if key in index:
            raise ValueError('Duplicate native product')
        index[key]=r
    matched=[]
    for key in sorted({k[0] for k in index}):
        rows=[index.get((key,s)) for s in SOURCES]
        if any(r is None for r in rows):
            continue
        if len({r['month'] for r in rows})!=1:
            raise ValueError('Matched window month mismatch')
        matched.append(dict(key=key,month=rows[0]['month'],start=min(r['observed_start'] for r in rows),
                            end=max(r['observed_end_exclusive'] for r in rows),records=rows))
    matched=sorted({m['month']:m for m in sorted(matched,key=lambda x:(x['end'],x['key']))}.values(),key=lambda m:m['month'])
    matched=pd.DataFrame(matched)
    days=pd.DatetimeIndex(pd.to_datetime(matched.end,utc=True)); use=np.asarray(days<=CUTOFF)
    months=pd.date_range(matched.month.iloc[0]+'-01',matched.month.iloc[-1]+'-01',freq='MS',tz='UTC')
    mpos=months.get_indexer(pd.to_datetime(matched.month+'-01',utc=True))
    if np.any(mpos<0) or not use.any():
        raise ValueError('Invalid timeline')
    measures=[]; lon=lat=None
    for rows in matched.records:
        xs=[]
        for r in rows:
            if sha(r['fields'])!=r['fields_sha256']:
                raise ValueError('Field checksum changed')
            with np.load(r['fields'],allow_pickle=False) as f:
                if int(f['scales'][0])!=1200:
                    raise ValueError('Scale mismatch')
                if lat is None:
                    lat,lon=f['lat'],f['lon']
                if not np.array_equal(lat,f['lat']) or not np.array_equal(lon,f['lon']):
                    raise ValueError('Tensor grids differ')
                xs.append(az2(f['horizontal'][0])*1000.)
        measures.append([xs[0],xs[1],xs[0]+xs[2],xs[1]+xs[3]])
    x=np.asarray(measures)
    v=np.full((len(months),*x.shape[1:]),np.nan)
    v[mpos]=fit_nuisance(days,x.reshape(len(x),-1),use).reshape(x.shape)
    last=mpos[np.flatnonzero(use)[-1]]
    # Drop every centered reference window whose right edge exceeds the fit cutoff.
    limits=[]
    for width in (6,12):
        ref=residual(v[:last+1],width)[width//2:last-width//2+2]
        count=np.isfinite(ref).sum(axis=0)
        if count.min()<12:
            raise ValueError('Insufficient reference support')
        mu=np.nanmean(ref,axis=0); sd=np.nanstd(ref,axis=0,ddof=1)
        limits.extend([mu-norm.ppf(.95)*sd,mu+norm.ppf(.95)*sd])
    maps=[]
    for i in mpos:
        if i<=last:
            maps.append(np.full_like(v[0],np.nan)); continue
        maps.append(combine(residual(v[i-11:i+1],6)[-1],residual(v[i-11:i+1],12)[-1],*limits))
    maps=np.stack(maps)
    gsm=agree(maps[:,:2].transpose(1,0,2)); restored=agree(maps[:,2:].transpose(1,0,2)); all4=agree(maps.transpose(1,0,2))
    count=lambda a:((a!=0)&np.isfinite(a)).sum(axis=1)
    matched['gsm_cells']=count(gsm); matched['restored_cells']=count(restored); matched['four_way_cells']=count(all4)
    matched['valid_cells']=np.isfinite(all4).sum(axis=1)
    matched.drop(columns='records').to_csv(out/'months.csv',mode='x',index=False)
    np.savez_compressed(out/'maps.npz',gsm=gsm,restored=restored,four_way=all4,maps=maps,lat=lat,lon=lon,
                        window=matched.key.to_numpy(dtype=str),bounds=np.asarray(limits))
    sites={s['station']:s for s in json.loads((root/'panel/stations.json').read_text())}
    e=pd.read_parquet(root/'panel/catalog.parquet'); e=e[e.v2_main&(e.magnitude>=7.5)&(e.depth_km<=70)&e.station.notna()]
    ev=e[e.observed_at.between('2022-01-01','2025-12-31T23:59:59Z')]
    starts=pd.DatetimeIndex(pd.to_datetime(matched.start,utc=True))
    result=[]
    for event in ev.itertuples():
        s=sites[event.station]; g=int(np.argmin(np.linalg.norm(xyz(lon,lat)-s['center_xyz'],axis=1)))
        stamp=event.observed_at
        near=e[(e.station==event.station)].observed_at
        for phase in ('pre','post'):
            delta=(days-stamp)/pd.Timedelta(days=1)
            candidates=np.flatnonzero(((-90<=delta)&(delta<=-1) if phase=='pre' else
                                       (starts>=stamp)&(delta<=90))&np.isfinite(all4[:,g]))
            if not len(candidates):
                result.append(dict(id=event.event_id,phase=phase,station=event.station,place=event.place,status='no usable monthly field'))
                continue
            i=candidates[-1] if phase=='pre' else candidates[0]
            same=matched.month.str[-2:].eq(matched.month.iloc[i][-2:]).to_numpy(copy=True)
            for t in near:
                same &= np.abs((days-t)/pd.Timedelta(days=1))>180
            null=np.flatnonzero(same&np.isfinite(all4[:,g]))
            score=abs(all4[i,g]); nulls=np.abs(all4[null,g]);
            result.append(dict(id=event.event_id,phase=phase,station=event.station,place=event.place,time=str(stamp),
                    window=matched.key.iloc[i],status='scored',days_from_origin=float(delta[i]),
                    gsm=float(gsm[i,g]),restored=float(restored[i,g]),four_way=float(all4[i,g]),
                    null_months=matched.month.iloc[null].tolist(),null_four_way_abs=nulls.tolist(),
                    strictly_exceeds_null=bool(len(null) and score>nulls.max())))
    with (out/'event_controls.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    valid=(matched.valid_cells>0)
    report=dict(matched_products=len(matched),training_months=int(use.sum()),scored_maps=int(valid.sum()),
                nonzero_pixels={k:int(matched.loc[valid,k+'_cells'].sum()) for k in ('gsm','restored','four_way')},
                phases={p:{'eligible_events':len(ev),'covered':len(a),'gsm_hits':sum(r['gsm']!=0 for r in a),
                            'restored_hits':sum(r['restored']!=0 for r in a),'four_way_hits':sum(r['four_way']!=0 for r in a),
                            'events_with_placebos':sum(bool(r['null_months']) for r in a),
                            'strictly_exceeds_placebos':sum(r['strictly_exceeds_null'] for r in a)} for p in ('pre','post')
                        for a in [[r for r in result if r['phase']==p and r['status']=='scored'] ]},
                evidence='Observation-time retrospective only; event-control/placebo diagnostic, not an operational or calibrated forecast.',fields_manifest_sha256=sha(runs))
    with (out/'summary.json').open('x') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/eval/research/gravity_broad_v1'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); main(a.root,a.out)
