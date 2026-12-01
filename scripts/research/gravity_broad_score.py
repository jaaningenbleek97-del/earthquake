"""Point-in-time-shaped, retrospective GRACE forecast comparison; no live writes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from sklearn.linear_model import LogisticRegression

from gravity_broad_fields import sha
from gravity_broad_panel import R, xyz
from gravity_scoring import roc_auc

NAMES = ['signed','energy','parallel']
HORIZONS = [(7.5,90), (8.,90), (7.5,30)]
ARMS = {'catalog': [], 'signed':['signed'], 'energy':['energy'], 'parallel':['parallel']}
REPRO = ['official20100227063411530_30','official20110311054624120_30']


def measure(lats, lons, field, sites):
    order = np.lexsort((lons, lats))
    la, lo = np.unique(lats), np.unique(lons)
    ar = field[order].reshape(len(la), len(lo), 3)
    i = RegularGridInterpolator((la,np.r_[lo,360.]), np.concatenate((ar,ar[:, :1]),axis=1))
    axis = np.asarray([s['axis_xyz'] for s in sites])
    out = []
    for side in ('upper','lower'):
        lat = np.asarray([s[f'{side}_lat'] for s in sites]); lon = np.asarray([s[f'{side}_lon'] for s in sites])
        t = i(np.column_stack((lat,lon%360)))
        phi, lam = np.deg2rad(lat), np.deg2rad(lon)
        south = np.column_stack((np.sin(phi)*np.cos(lam), np.sin(phi)*np.sin(lam), -np.cos(phi)))
        east = np.column_stack((-np.sin(lam), np.cos(lam), np.zeros_like(lam)))
        c, b = (axis*south).sum(axis=1), (axis*east).sum(axis=1)
        norm = np.hypot(c,b); c,b = c/norm,b/norm
        tt, pp, tp = t.T
        out.append(np.column_stack((tt*c*c+pp*b*b+2*tp*c*b,
                                   np.sqrt(tt*tt+pp*pp+2*tp*tp), tt*b*b+pp*c*c-2*tp*c*b)))
    up, low = out
    return np.column_stack((up[:,0]-low[:,0], (up[:,1]+low[:,1])/2, up[:,2]-low[:,2]))


def read_fields(folders, sites):
    rows = []
    for folder in folders:
        plan = json.loads((folder/'plan.json').read_text())
        records = [json.loads(s) for s in (folder/'complete.jsonl').read_text().splitlines()]
        if len(records) != plan['n']:
            raise ValueError(f'Field extraction incomplete: {folder}')
        for r in records:
            if sha(r['fields']) != r['fields_sha256']:
                raise ValueError('Field digest mismatch')
            with np.load(r['fields'], allow_pickle=False) as f:
                readings = measure(f['lat'], f['lon'], f['horizontal'][0], sites)*1000.
            rows.append(pd.DataFrame(readings, columns=NAMES).assign(
                source=r['source'], station=[s['station'] for s in sites], month=r['month'],
                start=pd.Timestamp(r['observed_start']), end=pd.Timestamp(r['observed_end_exclusive']),
                window_id=r['window_id']))
    table = pd.concat(rows, ignore_index=True)
    if table.duplicated(['source','station','window_id']).any():
        raise ValueError('Duplicate field window')
    return table


def standardize(data, columns, cutoff):
    """Source/site training-only seasonal centering, with one product per nominal month in fit."""
    calendar = data.month.str[-2:].astype(int)
    data = data.assign(calendar=calendar)
    bounded = (data['end'] <= pd.Timestamp(cutoff, tz='UTC'))
    train = data[bounded].sort_values('end').drop_duplicates(['station','month'],keep='last')
    if train.empty:
        return data.assign(**{c:np.nan for c in columns})
    means = train.groupby(['station','calendar'])[columns].mean()
    sta = train.join(means, on=['station','calendar'],rsuffix='_season')
    residual = sta[columns]-sta[[c+'_season' for c in columns]].set_axis(columns,axis=1)
    scales = residual.assign(station=sta.station).groupby('station')[columns].std().replace(0,np.nan)
    data = data.join(means, on=['station','calendar'],rsuffix='_season').join(scales,on='station',rsuffix='_scale')
    for c in columns:
        data[c] = ((data[c]-data.pop(c+'_season'))/data.pop(c+'_scale')).clip(-8,8)
    return data.drop(columns='calendar')


def asof_panel(frame, issues, lag, max_age):
    rows = []
    for site, d in frame.groupby('station',sort=False):
        d = d.drop(columns='station').sort_values('end')
        if d['end'].duplicated().any():
            # Stable resolution: use longest observed interval for an identical end.
            d = d.assign(duration=d['end']-d['start']).sort_values(['end','duration','window_id']).drop_duplicates('end',keep='last').drop(columns='duration')
        d = d.assign(availability=d.end+pd.Timedelta(days=lag))
        rows.append(pd.merge_asof(pd.DataFrame({'issue':issues}), d, left_on='issue',
                                  right_on='availability',tolerance=pd.Timedelta(days=max_age)).assign(station=site))
    return pd.concat(rows,ignore_index=True)


def combined(data, sources, issues, lag):
    both = None
    for c in sources:
        d = data[data.source == c]
        pending = asof_panel(d,issues,lag,45)[['issue','station','window_id','end',*NAMES]].set_index(['issue','station'])
        pending = pending.add_suffix('_'+c)
        both = pending if both is None else both.join(pending,how='inner',validate='one_to_one')
    assert both is not None
    for key in NAMES:
        both[key] = both[[key+'_'+c for c in sources]].mean(axis=1,skipna=False)
    return both.reset_index()


def date_grid(start,stop):
    return pd.date_range(start,stop,freq='MS',tz='UTC')+pd.Timedelta(days=14)


def soil_series(path, sites):
    with netCDF4.Dataset(path) as nc:
        time = nc['time']; dates = pd.DatetimeIndex(netCDF4.num2date(time[:], time.units,
                calendar=getattr(time,'calendar','standard'),only_use_cftime_datetimes=False),tz='UTC')
        lon, lat = np.asarray(nc['lon'][:]), np.asarray(nc['lat'][:])
        idx = np.flatnonzero(dates >= pd.Timestamp('2018-01-01',tz='UTC'))
        all_vals = []
        for s in sites:
            x, y = s['lon'],s['lat']
            ii = np.flatnonzero(np.abs(lat-y)<=5)
            jj = np.flatnonzero(np.abs((lon-x+180)%360-180)<=5/max(.35,np.cos(np.deg2rad(y))))
            values = np.ma.masked_invalid(nc['soilw'][idx,ii,jj])
            row = np.ma.average(np.ma.mean(values,axis=2),weights=np.cos(np.deg2rad(lat[ii])),axis=1).filled(np.nan)
            all_vals.append(pd.DataFrame(dict(station=s['station'],month=dates[idx].strftime('%Y-%m'),
                  start=dates[idx],end=dates[idx]+pd.offsets.MonthBegin(),soil=row)))
    return pd.concat(all_vals, ignore_index=True)


def labels(panel, sites, events, magnitude, horizon, post_days):
    ans = []
    big = events[events.v2_main & (events.depth_km<=70) & (events.magnitude>=7.5)]
    ev = big[big.magnitude>=magnitude]
    all_xyz=xyz(big.lon.to_numpy(),big.lat.to_numpy())
    ns=lambda x: pd.DatetimeIndex(x).as_unit('ns').asi8
    day=pd.Timedelta(days=1).value
    for s in sites:
        site=s['station']
        issue=panel.loc[panel.station==site,'issue']
        t=ns(issue)
        g=events[events.station==site]
        local=ev[ev.station==site].sort_values('observed_at')
        te=ns(local.observed_at)
        ids=local.event_id.to_numpy()
        left=np.searchsorted(te,t,side='right')
        right=np.searchsorted(te,t+horizon*day,side='right')
        targets=[ids[a:b] for a,b in zip(left,right)]
        repro=np.array([any(i in REPRO for i in seq) for seq in targets],dtype=bool)
        sid=[('' if drop else '|'.join(seq)) for drop,seq in zip(repro,targets)]
        known=np.searchsorted(np.sort(ns(local.available_at)),t,side='right')
        years=np.maximum(1,(t-pd.Timestamp('1973-01-01',tz='UTC').value)/day/365.25)
        rate=np.log((known+.5)/(years+15))
        recent=((ns(g.observed_at)[None,:]>t[:,None]-365*day)&(ns(g.available_at)[None,:]<=t[:,None])).sum(axis=1)
        dist=2*R*np.arcsin(np.clip(np.linalg.norm(all_xyz-np.asarray(s['center_xyz']),axis=1)/2,0,1))
        near=big[dist<=750]
        post=((ns(near.observed_at)[None,:]>=t[:,None]-post_days*day)&
              (ns(near.available_at)[None,:]<=t[:,None])).any(axis=1) if post_days else np.zeros(len(t),bool)
        ans.append(pd.DataFrame(dict(station=site,issue=issue.to_numpy(),y=np.array([bool(s) for s in sid]),
            event_ids=sid,excluded=post|repro,catalog_rate=rate,recent_m6=np.log1p(recent))))
    lab=pd.concat(ans,ignore_index=True)
    return panel.merge(lab,on=['station','issue'],validate='one_to_one')


def event_count(series):
    return len({i for row in series for i in row.split('|') if i})


def alert_budget(rows, column, n_false):
    """Retrospective rank comparison at equal actual false-alert count, not a deployable rule."""
    sort=rows.sort_values([column,'issue','station'],ascending=[False,True,True]).copy()
    selected=sort[(~sort.y).cumsum()<=n_false]
    return dict(false_alert_windows=int((~selected.y).sum()), true_alert_windows=int(selected.y.sum()),
                events_caught=event_count(selected.event_ids))


def losses(p,y):
    return (p-y)**2, -(y*np.log(p)+(1-y)*np.log1p(-p))


def fitted_predict(model, frame, cols):
    return np.clip(model.predict_proba(frame[cols])[:,1],1e-7,1-1e-7)


def metrics(p, y):
    br,ll=losses(p,y)
    auc=roc_auc(p,y)
    return dict(brier=float(br.mean()), log_loss=float(ll.mean()), auroc=float(auc) if np.isfinite(auc) else None)


def interval(paired, time):
    d=pd.DataFrame(dict(delta=paired,year=time.dt.year)).groupby('year').delta.agg(['sum','size']).to_numpy()
    if len(d)<3:
        return None
    ii=np.random.default_rng(235).integers(len(d),size=(2000,len(d)))
    res=d[ii].sum(axis=1)
    return np.quantile(res[:,0]/res[:,1],[.025,.975]).tolist()


def placebo(model, cols, test, anomaly, base_p):
    # Shift across whole years within the test period, preserving month of year.
    # Drop absent shifted windows and compare observed and shifted on the identical subset.
    dates=test.issue
    yrs=np.arange(dates.dt.year.min(),dates.dt.year.max()+1)
    length=len(yrs)
    if length<3:
        return []
    lookup=test.set_index(['station','issue'])[anomaly]
    out=[]
    for k in range(1,length):
        shifted_year=(dates.dt.year-yrs[0]+k)%length+yrs[0]
        when=pd.to_datetime(dict(year=shifted_year,month=dates.dt.month,day=dates.dt.day),utc=True)
        values=lookup.reindex(pd.MultiIndex.from_arrays([test.station,when])).to_numpy()
        ok=np.isfinite(values)
        if not ok.any():
            continue
        x=test.loc[ok].copy(); x[anomaly]=values[ok]
        y=x.y.to_numpy(dtype=float)
        base=losses(base_p[ok],y)[1]
        actual=losses(fitted_predict(model,test.loc[ok],cols),y)[1]
        fake=losses(fitted_predict(model,x,cols),y)[1]
        out.append(dict(years_shift=k, rows=int(ok.sum()), events=event_count(x.event_ids),
                        actual_gain=float((base-actual).mean()), shifted_gain=float((base-fake).mean())))
    return out


def fit_arms(train,test,out,arm_spec=ARMS):
    base=['catalog_rate','recent_m6']
    active_cols=list(dict.fromkeys(c for cols in arm_spec.values() for c in cols))
    train=train.dropna(subset=base+active_cols).reset_index(drop=True)
    test=test.dropna(subset=base+active_cols).reset_index(drop=True)
    support=dict(train_rows=len(train),train_events=event_count(train.event_ids),rows=len(test),
                 event_windows=int(test.y.sum()),events=event_count(test.event_ids))
    if support['train_events'] < 3 or not len(test):
        return dict(support, note='Insufficient common data or training events')
    models,pred,coeff={},test.copy(),{}
    y=test.y.to_numpy(dtype=float)
    for arm, added in arm_spec.items():
        cols=base+added
        model=LogisticRegression(C=.5,max_iter=1500,solver='lbfgs')
        model.fit(train[cols],train.y)
        models[arm]=model
        pred[arm+'_p']=fitted_predict(model,test,cols)
        coeff[arm]=dict(intercept=float(model.intercept_[0]), coefficients=dict(zip(cols,model.coef_[0].tolist())))
    baseline=pred.catalog_p.to_numpy()
    f_budget=int((~pred.y).sum()*.05)
    info={}
    for arm, added in arm_spec.items():
        p=pred[arm+'_p'].to_numpy()
        base_br,base_ll=losses(baseline,y); br,ll=losses(p,y)
        info[arm]=dict(metrics(p,y), brier_gain=float((base_br-br).mean()),log_loss_gain=float((base_ll-ll).mean()),
                       year_block_log_loss_gain_ci=interval(base_ll-ll,test.issue),
                       equal_false_alarm_diagnostic=alert_budget(pred,arm+'_p',f_budget))
        if len(added)==1:
            info[arm]['year_shift_placebos']=placebo(models[arm],base+added,test,added[0],baseline)
    pred.to_parquet(out,index=False)
    return dict(support,arms=info,weights=coeff,realized_false_alarm_budget=f_budget)


def masks(frame, stop, start):
    return (~frame.excluded)&(frame.issue>=start)&(frame.issue<stop)


def sensitivity_labels(raw, sites, events, horizon, magnitude, post_days):
    labelled=labels(raw, sites, events, magnitude, horizon, post_days)
    return labelled[labelled.issue+pd.Timedelta(days=horizon)<pd.Timestamp('2026-02-01',tz='UTC')]


def transfer_fit(historical, follow, sites, events, out, magnitude, horizon, post_days, scenario, arms=ARMS):
    h=sensitivity_labels(historical,sites,events,horizon,magnitude,post_days)
    f=sensitivity_labels(follow,sites,events,horizon,magnitude,post_days)
    cutoff=pd.Timestamp('2013-01-01',tz='UTC')
    train=h[masks(h,cutoff-pd.Timedelta(days=horizon),'2008-01-01')&~h.nz]
    subsets={'original_grace':h[masks(h,'2016-06-01',cutoff)&~h.nz],
             'follow_on':f[masks(f,'2026-02-01','2022-01-01')&~f.nz],
             'nz_transfer':pd.concat([h[masks(h,'2016-06-01','2008-01-01')&h.nz],
                                       f[masks(f,'2026-02-01','2022-01-01')&f.nz]],ignore_index=True)}
    return {key:fit_arms(train,d,out/f'{scenario}_{key}_{magnitude}_{horizon}.parquet',arms) for key,d in subsets.items()}


def control_transfer(follow, cal, out, sites, events):
    # Build a stationary nuisance adjustment using only 2018-2021 pairs of
    # contemporaneous GAD and CPC; labels are never used in this adjustment.
    d=follow.merge(cal,on=['station','issue'],how='inner',validate='one_to_one')
    d['signed_clean']=np.nan
    d['control_ready']=False
    for s,g in d.groupby('station'):
        ok=g[['signed','ocean','soil']].notna().all(axis=1)
        t=g[ok & (g.issue<'2022-01-01')]
        if len(t)<18:
            continue
        x=np.column_stack((np.ones(len(t)),t[['ocean','soil']].to_numpy()))
        w=np.linalg.solve(x.T@x+np.diag([.0,5.,5.]),x.T@t.signed.to_numpy())
        d.loc[g.index[ok],'signed_clean']=g.loc[ok,'signed']-w[0]-g.loc[ok,['ocean','soil']].to_numpy()@w[1:]
        d.loc[g.index[ok],'control_ready']=True
    d.to_parquet(out/'follow_on_controlled_features.parquet',index=False)
    ev=sensitivity_labels(d,sites,events,90,7.5,180)
    return ev


def main(root, out):
    root,out=Path(root),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    sites=json.loads((root/'panel/stations.json').read_text())
    ev=pd.read_parquet(root/'panel/catalog.parquet')
    raw=read_fields([root/'global_fields',root/'native_fields'],sites)
    raw.to_parquet(out/'gravity_feature_raw.parquet',index=False)
    parts=[]
    for c,g in raw.groupby('source'):
        cutoff='2008-01-01' if c in ('grgs','csr') else '2021-01-01'
        parts.append(standardize(g,NAMES,cutoff))
    norm=pd.concat(parts,ignore_index=True)
    hist_grid=date_grid('2008-01-01','2016-05-01'); fo_grid=date_grid('2019-01-01','2026-01-01')
    regions=pd.DataFrame(sites)[['station','nz']]
    results={}
    for lag,post in ((60,180),(90,180),(60,0)):
        h=combined(norm,('grgs','csr'),hist_grid,lag).merge(regions,on='station',validate='many_to_one')
        f=combined(norm,('csr_fo','gfz_fo'),fo_grid,lag).merge(regions,on='station',validate='many_to_one')
        k=f'lag{lag}_post{post}'
        for mag,hor in (HORIZONS if (lag,post)==(60,180) else HORIZONS[:1]):
            results[f'{k}_{mag}_{hor}']=transfer_fit(h,f,sites,ev,out,mag,hor,post,k)
        if (lag,post)==(60,180):
            cpc=standardize(soil_series(root/'isdc_products/cpc_soilw_full.nc',sites),['soil'],'2021-01-01')
            soil=asof_panel(cpc,fo_grid,60,45)[['station','issue','soil']]
            ocean=combined(norm,('csr_fo_ocean','gfz_fo_ocean'),fo_grid,60)[['station','issue','signed']].rename(columns={'signed':'ocean'})
            ctl=control_transfer(f,soil.merge(ocean,on=['station','issue'],validate='one_to_one'),out,sites,ev)
            ctl=ctl[masks(ctl,'2026-02-01','2022-01-01')&~ctl.nz&ctl.control_ready]
            # Apply the already specified historical signed coefficient; no Follow-On outcomes tune it.
            hc=sensitivity_labels(h.assign(signed_clean=h.signed),sites,ev,90,7.5,180)
            tr=hc[masks(hc,pd.Timestamp('2013-01-01',tz='UTC')-pd.Timedelta(days=90),'2008-01-01')&~hc.nz]
            results['matched_cpc_gad_sensitivity']=fit_arms(tr,ctl,out/'matched_cpc_gad.parquet',
                {'catalog':[],'signed':['signed'],'signed_clean':['signed_clean']})
    report=dict(kind='Retrospective; assumed gravity and catalog availability, reprocessed releases',
                protocol=dict(primary='M7.5+ first/mainshock within 90 days, 60 day latency, 180 day post-mask',
                    main_split='original GRACE training 2008 to horizon before 2013; original GRACE eval 2013–May 2016; separate Follow-On eval 2022 onward',
                    supports='Check distinct event counts; annual-block intervals and whole-year shift are diagnostics, not independence claims',
                    residuals='station/centre calendar-month means and pooled residual SD fitted before 2008 or 2021 only, same terms applied in time order',
                    catalog='history-smoothed regional M target count and past-year M6+ count, 1 day assumed latency',
                    temporal_censor='prior nearby (750 km) M7.5+ v2 first shocks; no future status used to drop post-event dates; known reproduction targets excluded',
                    geography='closest fixed PB2002 station within 500 km; NZ held out of model training'),results=results)
    (out/'forecast_results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for key,result in results.items():
        items={'controls':result} if key.startswith('matched') else result
        for area,row in items.items():
            print(key,area,row.get('rows'),row.get('events'),
                  {a:round(v['log_loss_gain'],7) for a,v in row.get('arms',{}).items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='data/eval/research/gravity_broad_v1')
    p.add_argument('--out',required=True)
    args=p.parse_args(); main(args.root,args.out)
