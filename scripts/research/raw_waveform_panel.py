"""Bounded GeoNet waveform quality panel, research-only; never issues forecasts."""
from __future__ import annotations
import numpy as np
from scipy.signal import welch
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone
import urllib.request


def fetch_saved(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = path.parent/'downloads.jsonl'
    if path.exists():
        records = [json.loads(s) for s in manifest.read_text().splitlines()] if manifest.exists() else []
        matches = [r for r in records if r.get('local') == str(path.resolve()) and r.get('status') == 'saved']
        if not matches or matches[-1]['url'] != url or hashlib.sha256(path.read_bytes()).hexdigest() != matches[-1]['sha256']:
            raise ValueError('Cache checksum/provenance mismatch: '+str(path))
        return path
    record = dict(url=url, local=str(path.resolve()), requested_at=datetime.now(timezone.utc).isoformat())
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
            record['http_status'] = response.status
        part = path.with_suffix(path.suffix+'.part')
        part.write_bytes(body)
        part.replace(path)
        record.update(status='saved', bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        with manifest.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record)+'\n')
    return path


def spectral_shape(x, fs):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < int(20*fs) or not np.isfinite(x).all():
        raise ValueError('Invalid/short/nonfinite waveform')
    frequencies, power = welch(x, fs=fs, nperseg=min(len(x), int(20*fs)), detrend='linear')
    bands = [(0.2, .5, '0p2_0p5'), (.5, 2., '0p5_2'), (2., 8., '2_8')]
    values = {name: float(power[(frequencies >= lo) & (frequencies < hi)].sum())
              for lo, hi, name in bands}
    total = sum(values.values())
    if total <= 0 or not np.isfinite(total):
        raise ValueError('No spectral energy')
    return {'fraction_'+name: value/total for name, value in values.items()}


def window_features(stream, inventory, start, seconds=300):
    from obspy import UTCDateTime
    start = UTCDateTime(start)
    selected = stream.copy().trim(start, start+seconds, nearest_sample=False)
    if selected.get_gaps() or len(selected) != 1:
        raise ValueError('gap/overlap or multiple trace segments')
    trace = selected[0]
    fs = float(trace.stats.sampling_rate)
    trace.trim(start, start+seconds-1/fs, nearest_sample=False)
    if (trace.stats.npts < .99*seconds*fs or np.ma.is_masked(trace.data)
            or not np.isfinite(trace.data).all()):
        raise ValueError('gap/nonfinite/incomplete window')
    if inventory is None:
        raise ValueError('Instrument response required')
    selected_inventory = inventory.select(network=trace.stats.network, station=trace.stats.station,
                                           location=trace.stats.location, channel=trace.stats.channel,
                                           starttime=start, endtime=start+seconds)
    channels = [channel for network in selected_inventory for station in network for channel in station]
    if len(channels) != 1:
        raise ValueError('Missing/ambiguous response epoch')
    channel = channels[0]
    if ((channel.start_date is not None and channel.start_date > start) or
            (channel.end_date is not None and channel.end_date < start+seconds)):
        raise ValueError('Window crosses response epoch')
    raw = trace.data.astype(float)
    extreme_fraction = max(float(np.mean(raw == raw.min())), float(np.mean(raw == raw.max())))
    if extreme_fraction > .01:
        raise ValueError('Flat/clipping-like repeated extrema')
    trace.remove_response(inventory=selected_inventory, output='VEL',
                          pre_filt=(.05, .1, 15., 20.), water_level=60.)
    x = trace.data
    features = spectral_shape(x, fs)
    rms = float(np.sqrt(np.mean(x*x)))
    features.update(id=trace.id, window_start=str(start), window_end=str(start+seconds),
                    available_at_assumed=str(start+seconds+7*86400),
                    npts=int(trace.stats.npts), sample_rate=fs, rms_m_per_s=rms,
                    excess_kurtosis=float(np.mean((x-x.mean())**4)/np.var(x)**2-3),
                    extreme_fraction=extreme_fraction,
                    response_start=str(channel.start_date), response_end=str(channel.end_date))
    return features


def fixed_plan():
    from urllib.parse import urlencode
    from obspy import UTCDateTime
    plan = []
    for station in ['BFZ', 'PUZ']:
        response_url = 'https://service.geonet.org.nz/fdsnws/station/1/query?'+urlencode(dict(
            network='NZ', station=station, location='10', channel='HHZ', level='response',
            starttime='2018-01-01', endtime='2018-07-08'))
        for month, season in [(1, 'summer'), (7, 'winter')]:
            for day in range(1, 8):
                for hour, period in [(11, 'night'), (0, 'day')]:
                    start = UTCDateTime(2018, month, day, hour)
                    url = 'https://service.geonet.org.nz/fdsnws/dataselect/1/query?'+urlencode(dict(
                        network='NZ', station=station, location='10', channel='HHZ',
                        starttime=str(start), endtime=str(start+300)))
                    plan.append(dict(station=station, start=str(start), season=season,
                                     period=period, response_url=response_url, waveform_url=url))
    return plan


def run_panel(out, plan):
    from obspy import read, read_inventory
    import pandas as pd
    from collections import Counter
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frozen = out/'plan.json'
    if frozen.exists() and json.loads(frozen.read_text()) != plan:
        raise ValueError('Plan changed; use a fresh output directory')
    if not frozen.exists():
        frozen.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    results = out/'results.jsonl'
    if results.exists():
        raise ValueError('Run already has results; retain it and use a new output directory')
    rows = []
    with results.open('x', encoding='utf-8') as fh:
        for item in plan:
            result = dict(item)
            try:
                response_path = fetch_saved(item['response_url'], out/'raw'/f'{item["station"]}_response.xml')
                stamp = item['start'].replace(':', '').replace('-', '')
                raw_path = fetch_saved(item['waveform_url'], out/'raw'/f'{item["station"]}_{stamp}.mseed')
                stream = read(str(raw_path))
                expected_id = f'NZ.{item["station"]}.10.HHZ'
                if {trace.id for trace in stream} != {expected_id}:
                    raise ValueError('Unexpected channel identity')
                result.update(window_features(stream, read_inventory(str(response_path)), item['start']))
                result['status'] = 'ok'
            except Exception as exc:
                result.update(status='error', error=f'{type(exc).__name__}: {exc}')
            fh.write(json.dumps(result)+'\n')
            fh.flush()
            rows.append(result)
            print(f'{len(rows)}/{len(plan)} {item["station"]} {item["start"]} {result["status"]}', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'features.csv', index=False)
    accepted = frame[frame['status'] == 'ok']
    summary = dict(selected_windows=len(plan), accepted_windows=len(accepted),
                   errors=dict(Counter(r.get('error') for r in rows if r['status'] != 'ok')),
                   prediction_tested=False, availability='window end + 7 days, assumed not verified',
                   warning='Technical QA only; not evidence of a precursor. Weather/coda confounding untested.')
    metrics = ['rms_m_per_s', 'fraction_0p2_0p5', 'fraction_0p5_2', 'fraction_2_8', 'excess_kurtosis']
    if not accepted.empty:
        grouped = accepted.groupby(['station', 'season', 'period'])[metrics].median().reset_index()
        grouped.to_csv(out/'group_medians.csv', index=False)
        summary['group_medians'] = grouped.to_dict('records')
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run_panel(args.out, fixed_plan())
