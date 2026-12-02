"""Issue an isolated, receipt-timed GRACE shadow experiment without modifying live cards."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import gzip
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.special import ndtri

from gravity_broad_fields import native_coefficients, sha, synthesize
from gravity_broad_panel import R, xyz
from gravity_ocean_control import SOURCES, az2, agree
from gravity_panet_endpoint import combine, residual
from gravity_scoring import nuisance_design

BASE=Path('data/eval/research')
RULE=Path('docs/gravity-shadow-v1.md')


def ready(issue, end, receipts):
    return bool(receipts and end <= issue <= end+pd.Timedelta(days=105) and max(receipts)<=issue)


def valid_receipts(folder):
    manifest=folder/'download_manifest.jsonl'
    return {Path(r['local']).name:r for ln in manifest.read_text().splitlines() for r in [json.loads(ln)]
            if r.get('returncode')==0 and r.get('response','').startswith('200 ') and r.get('sha256')}


def read_verified(path, receipt):
    if sha(path)!=receipt['sha256']:
        raise ValueError(f'Download digest mismatch: {path.name}')
    return path.read_bytes()


def actual_utc():
    return pd.Timestamp(datetime.now(timezone.utc))


def creation_group(rows):
    paired={}
    for row in rows:
        streams=paired.setdefault(row['window_id'],{})
        if row['source'] in streams:
            raise ValueError('Duplicate source window')
        streams[row['source']]=row
    result={}
    for key,d in paired.items():
        if set(d)!=set(SOURCES):
            continue
        rr=[d[s] for s in SOURCES]
        if len({r['month'] for r in rr})!=1:
            raise ValueError('Nominal month mismatch')
        end=max(pd.Timestamp(r['observed_end_exclusive']) for r in rr)
        m=rr[0]['month']; old=result.get(m)
        if old is None or (end,key)>(old[0],old[1][0]['window_id']):
            result[m]=(end,rr)
    return result


def fields(rr):
    data=[]; lat=lon=None
    for r in rr:
        if sha(r['fields'])!=r['fields_sha256']:
            raise ValueError('Tensor field digest mismatch')
        with np.load(r['fields'],allow_pickle=False) as f:
            if lat is not None and not (np.array_equal(lat,f['lat']) and np.array_equal(lon,f['lon'])):
                raise ValueError('Field grids differ')
            lat,lon=f['lat'],f['lon']; data.append(az2(f['horizontal'][0])*1000.)
    a,b,oa,ob=data
    return np.stack((a,b,a+oa,b+ob)),lat,lon


def main(out,broad,catalog,products):
    calendar=actual_utc().strftime('%Y-%m'); issues=out/'issues'; issues.mkdir(parents=True,exist_ok=True)
    issue_path=issues/(calendar+'.json')
    if issue_path.exists():
        raise FileExistsError('UTC month already enrolled')
    work=(out/'runs'/calendar).resolve(); work.mkdir(parents=True,exist_ok=False)
    native=broad/'native_fields'; archive=broad/'isdc_products'
    receipt=valid_receipts(archive)
    if products is not None:
        receipt.update(valid_receipts(products))
    paths={name: (products/name if products is not None and (products/name).exists() else archive/name) for name in receipt}
    native_rows=[json.loads(l) for l in (native/'complete.jsonl').read_text().splitlines()]
    historical=creation_group(native_rows)
    plan=json.loads((native/'plan.json').read_text())
    exe=(native/'engine/gradient.exe').resolve()
    if sha(exe)!=plan['engine_sha256']:
        raise ValueError('Engine changed')
    frozen_path=BASE/'gravity_ocean_control_v1/replay_v3/maps.npz'
    frozen_months=pd.read_csv(frozen_path.with_name('months.csv'))
    with np.load(frozen_path,allow_pickle=False) as f:
        limits=f['bounds']; ref_lat=f['lat']; ref_lon=f['lon']
    train=frozen_months.iloc[:40]
    names=train.month.tolist(); fit_dates=pd.DatetimeIndex(pd.to_datetime(train.end,utc=True))
    grouped=[historical[m][1] for m in names]
    if any(r[0]['window_id']!=k for r,k in zip(grouped,train.key)):
        raise ValueError('Training windows do not match frozen run')
    x=np.stack([fields(rr)[0] for rr in grouped]); shape=x.shape[1:]
    design=nuisance_design(fit_dates); coef=np.linalg.lstsq(design,x.reshape(len(x),-1),rcond=None)[0]
    refcal=pd.date_range(names[0]+'-01',names[-1]+'-01',freq='MS',tz='UTC')
    ref=np.full((len(refcal),*shape),np.nan)
    ref[refcal.get_indexer(pd.to_datetime(pd.Series(names)+'-01',utc=True))]=(x.reshape(len(x),-1)-design@coef).reshape(x.shape)
    recovered=[]
    for w in (6,12):
        v=residual(ref,w)[w//2:len(refcal)-w//2+1]
        mu,sd=np.nanmean(v,axis=0),np.nanstd(v,axis=0,ddof=1)
        recovered.extend((mu-ndtri(.95)*sd,mu+ndtri(.95)*sd))
    np.testing.assert_allclose(recovered,limits,rtol=5e-10,atol=1e-9)
    origins={}
    for stream in SOURCES:
        first=min((r for r in native_rows if r['source']==stream),key=lambda r:r['observed_start'])
        name=first['archive_member']; blob=read_verified(paths[name],receipt[name]); origins[stream]=native_coefficients(name,gzip.decompress(blob).decode('utf8'))[1][:,2:]
    extra=[]
    for name,rec in sorted(receipt.items()):
        if not re.fullmatch(r'(GSM-2_\d{7}-\d{7}_GRFO_(UTCSR|GFZOP)_BB01|GAD-2_\d{7}-\d{7}_GRFO_(UTCSR|GFZOP)_BC01)_0603\.gz',name) or name.split('_')[1]<'2026001':
            continue
        blob=read_verified(paths[name],rec)
        row,coeff=native_coefficients(name,gzip.decompress(blob).decode('utf8'))
        row['receipt']=rec; row['coefficients']=coeff
        extra.append(row)
    frames=creation_group(native_rows+extra)
    probe=actual_utc()
    available=[m for m,(end,rr) in frames.items() if ready(probe,end,[pd.Timestamp(receipt[r['archive_member']]['finished_at']) for r in rr])]
    if not available:
        raise ValueError('No fresh matched input, no issue written')
    latest=max(available); end,_=frames[latest]
    prefix=pd.date_range(end=pd.Timestamp(latest+'-01',tz='UTC'),periods=12,freq='MS')
    workin=work/'inputs'; workin.mkdir()
    prep=[]; inputs=[]
    for m in prefix.strftime('%Y-%m'):
        if m not in frames:
            continue
        t,rr=frames[m]
        for r in rr:
            name=r['archive_member']; rec=receipt[name]
            if sha(paths[name])!=rec['sha256'] or pd.Timestamp(rec['finished_at'])>probe or t>probe:
                raise ValueError('Prefix product violates receipt or digest gate')
            inputs.append(dict(month=m,window=r['window_id'],source=r['source'],raw=name,sha256=rec['sha256'],
                               received_at=rec['finished_at'],url=rec['url']))
            if 'coefficients' in r:
                raw=r.pop('coefficients'); raw[:,2:]-=origins[r['source']]
                file=workin/(r['source']+'_'+m+'.txt')
                np.savetxt(file,raw,fmt=['%d','%d','%.17e','%.17e'])
                r.update(coefficients_path=str(file),input_sha256=sha(file)); prep.append(r)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r,receipt_field in zip(prep,pool.map(lambda r:synthesize(work,exe,r),prep)):
            r.update(receipt_field)
    values=np.full((12,*shape),np.nan)
    for i,m in enumerate(prefix.strftime('%Y-%m')):
        if m not in frames:
            continue
        t,rr=frames[m]; data,lat,lon=fields(rr)
        if not (np.array_equal(lat,ref_lat) and np.array_equal(lon,ref_lon)):
            raise ValueError('Issue grid differs from frozen training grid')
        seasonal=(nuisance_design(pd.DatetimeIndex([t]))@coef).reshape(shape)
        values[i]=data-seasonal
    score=agree(combine(residual(values[-6:],6)[-1],residual(values,12)[-1],*limits))
    source=catalog/'usgs_recent.json'; rec=valid_receipts(catalog)[source.name]
    geo=json.loads(read_verified(source,rec))
    if geo['metadata']['count']!=len(geo['features']):
        raise ValueError('Current catalog count mismatch')
    historical_catalog=broad/'panel/catalog.parquet'; events=pd.read_parquet(historical_catalog)
    training=events[events.v2_main & (events.observed_at<'2026-01-01') & (events.magnitude>=7.5) & (events.depth_km<=70)]
    sites_path=broad/'panel/stations.json'; sites=json.loads(sites_path.read_text())
    current=actual_utc()
    if current.strftime('%Y-%m')!=calendar or not ready(current,end,[pd.Timestamp(r['received_at']) for r in inputs]):
        raise ValueError('Issue expired before serialization')
    if pd.Timestamp(rec['started_at'])<current-pd.Timedelta(hours=6):
        raise ValueError('Catalog snapshot stale; no issue written')
    recent=[]
    for f in geo['features']:
        q=f['properties']; t=pd.Timestamp(q['time'],unit='ms',tz='UTC'); a,b,dep=f['geometry']['coordinates']
        if current-pd.Timedelta(days=180)<=t<=pd.Timestamp(rec['finished_at']) and dep<=70 and q['mag']>=7.5:
            recent.append((f['id'],xyz(a,b)))
    rows=[]
    for s in sites:
        point=s['center_xyz']; j=int(np.argmin(np.linalg.norm(xyz(ref_lon,ref_lat)-point,axis=1)))
        blocked=[i for i,v in recent if 2*R*np.arcsin(np.clip(np.linalg.norm(v-point)/2,0,1))<=750]
        finite=np.isfinite(score[j]); covered=bool(finite and not blocked)
        count=int((training.station==s['station']).sum())
        rows.append(dict(station=s['station'],lat=s['lat'],lon=s['lon'],grid_lat=float(ref_lat[j]),grid_lon=float(ref_lon[j]),
                         score_mE=float(score[j]) if finite else None, covered=covered, masked_by=blocked,
                         alarm=(bool(score[j]!=0) if covered else None),catalog_prior_count=count,
                         catalog_rank_rate=(count+.5)/(53+15)))
    report=dict(issued_at=current.isoformat(),window_ends=(current+pd.Timedelta(days=90)).isoformat(),
                status='Experimental shadow issue only; not an earthquake warning',observation_month=latest,
                observation_end=end.isoformat(),min_magnitude=7.5,max_depth_km=70,
                locked_protocol_sha256=sha(RULE),scorer_sha256=sha(__file__),
                frozen_bounds_sha256=sha(frozen_path),calibration_windows=train.key.tolist(),
                prefix_calendar_months=prefix.strftime('%Y-%m').tolist(),inputs=inputs,sites=rows,
                sites_sha256=sha(sites_path),catalog_receipt=rec,baseline_catalog_sha256=sha(historical_catalog),
                alarm_count=sum(r['alarm'] is True for r in rows),covered_sites=sum(r['covered'] for r in rows))
    with issue_path.open('x',encoding='utf8') as f:
        json.dump(report,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    print(json.dumps({k:report[k] for k in ('issued_at','window_ends','observation_month','covered_sites','alarm_count')},indent=2))
    print('Saved',issue_path,'SHA-256',sha(issue_path))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=BASE/'gravity_shadow_v1')
    p.add_argument('--broad',type=Path,default=BASE/'gravity_broad_v1')
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--products',type=Path)
    a=p.parse_args(); main(a.out,a.broad,a.catalog,a.products)
