"""Post-hoc matched waveform controls; protocol docs/raw-waveform-robustness-v2.md."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw_waveform_score import fit_offset, predict_offset, paired_scores


def matched_compare(wave, control, y, base, training, exam):
    wave, control = np.asarray(wave, float), np.asarray(control, float)
    y, base = np.asarray(y, float), np.asarray(base, float)
    valid = (np.isfinite(wave).all(axis=1) & np.isfinite(control).all(axis=1)
             & np.isfinite(y) & np.isfinite(base))
    train = np.asarray(training, bool) & valid
    test = np.asarray(exam, bool) & valid
    full = np.column_stack([control, wave])
    model = fit_offset(full[train], y[train], base[train])
    null = fit_offset(control[train], y[train], base[train])
    intercept = fit_offset(np.empty((int(train.sum()), 0)), y[train], base[train])
    p, q, r = [np.full(len(y), np.nan) for _ in range(3)]
    if test.any():
        p[test] = predict_offset(model, full[test], base[test])
        q[test] = predict_offset(null, control[test], base[test])
        r[test] = predict_offset(intercept, np.empty((int(test.sum()), 0)), base[test])
    return dict(train_rows=int(train.sum()),
                waveform_vs_catalog=paired_scores(y[test], p[test], base[test]),
                control_vs_catalog=paired_scores(y[test], q[test], base[test]),
                intercept_vs_catalog=paired_scores(y[test], r[test], base[test]),
                waveform_vs_control=paired_scores(y[test], p[test], q[test]),
                waveform_predictions=p, control_predictions=q, intercept_predictions=r,
                fitted_models=dict(waveform=model, control=null, intercept=intercept))


def window_context(records, days):
    context = pd.DataFrame({'issue_time': pd.DatetimeIndex(days)})
    rows = records.loc[(records.status == 'ok') & (records.period == 'night')].copy()
    for field in ['start', 'window_end', 'available_at_assumed', 'response_start']:
        rows[field] = pd.to_datetime(rows[field], utc=True, format='mixed')
    for station in ['BFZ', 'PUZ']:
        selected = rows.loc[rows.station == station].copy()
        names = {'start': station+'_window_start', 'window_end': station+'_window_end',
                 'available_at_assumed': station+'_available', 'response_start': station+'_response_start'}
        if selected.empty:
            for name in names.values():
                context[name] = pd.Series(pd.NaT, index=context.index, dtype='datetime64[ns, UTC]')
            continue
        if selected.duplicated('available_at_assumed').any():
            raise ValueError('Duplicate successful window provenance')
        selected = selected[list(names)].rename(columns=names)
        context = pd.merge_asof(context.sort_values('issue_time'), selected.sort_values(station+'_available'),
                                left_on='issue_time', right_on=station+'_available',
                                direction='backward', tolerance=pd.Timedelta(days=1))
    return context


def coda_at_windows(context, catalog, coordinates):
    """M5+, <=250km, in 24h ending at the selected record end, known by issue."""
    catalog = catalog.loc[catalog.magnitude >= 5.].copy()
    catalog['observed'] = pd.to_datetime(catalog.observed_at, utc=True, format='mixed')
    catalog['available'] = pd.to_datetime(catalog.available_at, utc=True, format='mixed')
    result = np.zeros(len(context), bool)
    for station, (lat, lon) in coordinates.items():
        phi1, phi2 = np.radians(lat), np.radians(catalog.lat.to_numpy(float))
        dphi, dlambda = phi2-phi1, np.radians(catalog.lon.to_numpy(float)-lon)
        h = np.sin(dphi/2)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
        distance = 6371.*2*np.arcsin(np.sqrt(np.clip(h, 0., 1.)))
        local = catalog.loc[distance <= 250.].sort_values('observed')
        stamps = local['observed'].to_numpy(dtype='datetime64[ns]').view('int64')
        available = local['available'].to_numpy(dtype='datetime64[ns]').view('int64')
        for i, (end, issue) in enumerate(zip(context[station+'_window_end'], context.issue_time)):
            if pd.isna(end):
                continue
            a = np.searchsorted(stamps, (end-pd.Timedelta(days=1)).value, side='left')
            b = np.searchsorted(stamps, end.value, side='right')
            if np.any(available[a:b] <= issue.value):
                result[i] = True
    return result


def weather_controls(context, weather):
    weather = weather.copy()
    weather['observed'] = pd.to_datetime(weather.observed_at, utc=True, format='mixed').dt.floor('D')
    weather['available'] = pd.to_datetime(weather.available_at, utc=True, format='mixed')
    if weather.duplicated('observed').any():
        raise ValueError('Duplicate weather observation dates')
    station_values = []
    for station in ['BFZ', 'PUZ']:
        left = pd.DataFrame({'observed': context[station+'_window_start'].dt.floor('D'),
                             'issue': context.issue_time})
        joined = left.merge(weather[['observed', 'available', 'era5_sp_pa', 'era5_swvl1']],
                            on='observed', how='left', validate='many_to_one')
        values = joined[['era5_sp_pa', 'era5_swvl1']].copy()
        values.loc[joined.available.isna() | (joined.available > joined.issue), :] = np.nan
        station_values.append(values)
    return (station_values[0]+station_values[1])/2.


def robust_summary(days, y, p, q):
    days = pd.DatetimeIndex(days)
    y, p, q = np.asarray(y, float), np.asarray(p, float), np.asarray(q, float)
    anchor = pd.Timestamp('2014-01-01', tz='UTC')
    grid = np.asarray(((days-anchor).days % 31) == 0)
    good = np.isfinite(y) & np.isfinite(p) & np.isfinite(q)
    clipped_p, clipped_q = np.clip(p, 1e-6, 1-1e-6), np.clip(q, 1e-6, 1-1e-6)
    diff_brier = np.where(good, (clipped_q-y)**2-(clipped_p-y)**2, np.nan)
    diff_log = np.where(good, y*np.log(clipped_p/clipped_q)+(1-y)*np.log((1-clipped_p)/(1-clipped_q)), np.nan)
    # Reindex to a complete calendar so missing days don't compress time.
    complete = pd.date_range(days.min(), days.max(), freq='D')
    values = pd.DataFrame({'brier': diff_brier, 'log': diff_log}, index=days).reindex(complete).to_numpy(float)
    draws = []
    rng = np.random.default_rng(0)
    for _ in range(1000):
        starts = rng.integers(0, len(values), size=int(np.ceil(len(values)/90)))
        indices = ((starts[:, None]+np.arange(90)) % len(values)).ravel()[:len(values)]
        sample = values[indices]
        if np.isfinite(sample[:, 0]).any():
            draws.append(np.nanmean(sample, axis=0))
    intervals = np.quantile(draws, [.025, .975], axis=0) if draws else np.full((2, 2), np.nan)
    return dict(daily=paired_scores(y, p, q), nonoverlap_31day=paired_scores(y[grid], p[grid], q[grid]),
                brier_improvement_ci95=intervals[:, 0].tolist(), log_gain_ci95=intervals[:, 1].tolist(),
                bootstrap='circular 90-calendar-day blocks, 1000 replicates, seed 0; exploratory')


def evaluate(out, days, wave, calendar, weather, coda, labels, baselines):
    import json
    from raw_waveform_score import era_masks
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'scores.json').exists():
        raise ValueError('Preserve earlier audit; use a new output directory')
    for directory in ['models', 'predictions']:
        (out/directory).mkdir(exist_ok=True)
    masks = era_masks(days)
    variants = {'calendar': calendar.to_numpy(float),
                'calendar_weather': np.column_stack([calendar, weather])}
    report = {}
    for version, y in labels.items():
        base = baselines[version]
        report[f'label_v{version}'] = {}
        for name, control in variants.items():
            for subset, include in [('all', np.ones(len(days), bool)), ('coda_excluded', ~coda)]:
                key = name+'/'+subset
                report[f'label_v{version}'][key] = {}
                for era in ['development', 'historical_check']:
                    try:
                        result = matched_compare(wave, control, y, base, masks['train'] & include, masks[era] & include)
                    except (ValueError, RuntimeError) as exc:
                        report[f'label_v{version}'][key][era] = dict(error=str(exc))
                        continue
                    stem = f'v{version}_{name}_{subset}_{era}'
                    pd.DataFrame(dict(issue_time=days, y=y, catalog=base,
                                      waveform=result['waveform_predictions'], control=result['control_predictions'],
                                      intercept=result['intercept_predictions'])).to_csv(out/'predictions'/(stem+'.csv'), index=False)
                    models = result.pop('fitted_models')
                    (out/'models'/(stem+'.json')).write_text(json.dumps(models, default=lambda a: a.tolist(), indent=2))
                    result['paired'] = robust_summary(days[masks[era]], np.asarray(y)[masks[era]],
                        result['waveform_predictions'][masks[era]], result['control_predictions'][masks[era]])
                    for field in ['waveform_predictions', 'control_predictions', 'intercept_predictions']:
                        result.pop(field)
                    report[f'label_v{version}'][key][era] = result
    (out/'scores.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    import argparse
    import json
    import hashlib
    import shutil
    from obspy import read_inventory
    from raw_waveform_score import asof_waveforms, era_masks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'input_manifest.json').exists() or (out/'scores.json').exists():
        raise ValueError('Use a fresh audit directory; prior artifacts remain immutable')
    inputs = dict(records=root/'data/eval/research/raw_waveform_scores_final1/records_merged.csv',
                  collection_plan=root/'data/eval/research/raw_waveform_history_v1/plan.json',
                  weather=max((root/'data/raw/copernicus.era5').glob('*.parquet'), key=lambda p:p.stat().st_mtime_ns),
                  catalog=max((root/'data/raw/geonet.fdsn').glob('*.parquet'), key=lambda p:p.stat().st_mtime_ns))
    for station in ['BFZ', 'PUZ']:
        inputs[station+'_xml'] = root/'data/eval/research/raw_waveform_history_v1/raw'/station/'response.xml'
    for name in ['raw_waveform_audit.py', 'raw_waveform_score.py']:
        inputs[name] = Path(__file__).parent/name
    snapshots = out/'inputs'
    snapshots.mkdir(exist_ok=True)
    manifest = []
    for key, path in inputs.items():
        target = snapshots/(key.replace('.', '_')+path.suffix)
        shutil.copyfile(path, target)
        manifest.append(dict(key=key, original=str(path.resolve()), snapshot=str(target.resolve()),
                             sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (out/'input_manifest.json').write_text(json.dumps(manifest, indent=2))
    records = pd.read_csv(inputs['records'])
    accepted = records.loc[records.status == 'ok']
    if accepted.duplicated(['station', 'start']).any():
        raise ValueError('Successful retry records need explicit conflict reconciliation')
    plan = json.loads(inputs['collection_plan'].read_text())
    expected = {(b['station'], pd.Timestamp(w['start']).tz_localize('UTC')) for b in plan for w in b['windows']}
    actual = set(zip(records.station, pd.to_datetime(records.start, utc=True, format='mixed')))
    if actual != expected:
        raise ValueError('Collection record identities differ from frozen plan')
    days = pd.date_range('2014-01-01', '2024-12-31', tz='UTC')
    context = window_context(records, days)
    weather = weather_controls(context, pd.read_parquet(inputs['weather']))
    coordinates = {}
    for station in ['BFZ', 'PUZ']:
        inventory = read_inventory(str(inputs[station+'_xml']))
        positions = {(c.latitude, c.longitude) for n in inventory for s in n for c in s}
        if len(positions) != 1:
            raise ValueError('Station moved: require epoch-aware coordinates before proceeding')
        coordinates[station] = positions.pop()
    coda = coda_at_windows(context, pd.read_parquet(inputs['catalog']), coordinates)
    wave = asof_waveforms(records, days).drop(columns='issue_time')
    fraction = days.dayofyear/365.25
    calendar = pd.DataFrame(dict(annual_sin=np.sin(2*np.pi*fraction), annual_cos=np.cos(2*np.pi*fraction),
        semi_sin=np.sin(4*np.pi*fraction), semi_cos=np.cos(4*np.pi*fraction),
        weekend=(days.dayofweek>=5).astype(float), weekday=days.dayofweek.astype(float)))
    labels, baselines = {}, {}
    for version, folder_name in [(2, 'strategy_tape_2008_v2'), (1, 'strategy_tape_2008')]:
        folder = root/'data/eval'/folder_name
        with np.load(folder/'tape.npz') as arrays:
            meta = json.loads(str(arrays['__meta__'])) if '__meta__' in arrays.files else json.loads((folder/'meta.json').read_text())
            if meta.get('label_version') != version or meta['horizons']['30']['mags']['hikurangi'] != 5.:
                raise ValueError('Tape identity/magnitude differs from protocol')
            tape_days = pd.date_range(pd.Timestamp(meta['start'], tz='UTC'), periods=len(arrays['30_hikurangi_y']))
            indices = tape_days.get_indexer(days)
            if (indices < 0).any():
                raise ValueError('Tape does not span required dates')
            labels[version] = np.asarray(arrays['30_hikurangi_y'], float)[indices]
            baselines[version] = np.asarray(arrays['30_hikurangi_c'], float)[indices]
        pd.DataFrame(dict(issue_time=days, y=labels[version], catalog=baselines[version])).to_csv(out/f'targets_v{version}.csv', index=False)
        (out/f'tape_v{version}_meta.json').write_text(json.dumps(meta, indent=2))
        with (folder/'tape.npz').open('rb') as fh:
            tape_hash = hashlib.file_digest(fh, 'sha256').hexdigest()
        manifest.append(dict(key=f'tape_v{version}', original=str((folder/'tape.npz').resolve()), sha256=tape_hash,
                             snapshot=f'targets_v{version}.csv and tape_v{version}_meta.json'))
    context['coda_contaminated'] = coda
    context.to_csv(out/'selected_window_context.csv', index=False)
    pd.concat([pd.DataFrame({'issue_time': days}), wave, calendar, weather], axis=1).to_parquet(out/'audit_features.parquet', index=False)
    (out/'input_manifest.json').write_text(json.dumps(manifest, indent=2))
    masks = era_masks(days)
    (out/'coverage.json').write_text(json.dumps(dict(unique_planned_windows=len(expected), unique_accepted_windows=len(accepted),
        coda_flagged_days=int(coda.sum()), weather_rows_by_era={k:int((weather.notna().all(axis=1).to_numpy() & v).sum()) for k,v in masks.items()},
        coordinates=coordinates, availability='Archive and catalog publication times are assumed, not verified as-of',
        weather_scope='NZ/Kermadec mean pressure and soil moisture only; not comprehensive local weather'), indent=2))
    evaluate(out, days, wave, calendar, weather, coda, labels, baselines)
