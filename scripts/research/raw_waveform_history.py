"""Frozen, month-batched waveform research collection; never changes live data."""
from __future__ import annotations
from pathlib import Path
from urllib.parse import urlencode
import pandas as pd
import sys
import json
import hashlib
import urllib.request
import urllib.error
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw_waveform_panel import fetch_saved, window_features


def fetch_bulk(url, body, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request_path = path.with_suffix('.request.txt')
    manifest = path.parent/'downloads.jsonl'
    payload = body.encode('ascii')
    request_hash = hashlib.sha256(payload).hexdigest()
    if path.exists():
        records = [json.loads(s) for s in manifest.read_text().splitlines()] if manifest.exists() else []
        matches = [r for r in records if r.get('local') == str(path.resolve()) and r.get('status') == 'saved']
        if not matches or matches[-1]['url'] != url or matches[-1]['request_sha256'] != request_hash:
            raise ValueError('Bulk cache provenance mismatch')
        if hashlib.sha256(path.read_bytes()).hexdigest() != matches[-1]['sha256']:
            raise ValueError('Bulk cache checksum mismatch')
        return path
    if request_path.exists() and request_path.read_bytes() != payload:
        raise ValueError('Request provenance mismatch')
    request_path.write_bytes(payload)
    record = dict(url=url, local=str(path.resolve()), method='POST', request_sha256=request_hash,
                  request_local=str(request_path.resolve()), requested_at=datetime.now(timezone.utc).isoformat())
    try:
        request = urllib.request.Request(url, data=payload, headers={'Content-Type': 'text/plain'}, method='POST')
        with urllib.request.urlopen(request, timeout=90) as response:
            raw = response.read()
            record['http_status'] = response.status
        if not raw:
            raise ValueError('Empty bulk response')
        part = path.with_suffix('.part')
        part.write_bytes(raw)
        part.replace(path)
        record.update(status='saved', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        if isinstance(exc, urllib.error.HTTPError):
            error_path = path.with_suffix('.http_error.bin')
            error_path.write_bytes(exc.read())
            record['error_body_local'] = str(error_path.resolve())
        raise
    finally:
        record['completed_at'] = datetime.now(timezone.utc).isoformat()
        with manifest.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record)+'\n')
    return path


def fixed_batches(start='2014-01-01', end='2024-12-31'):
    days = pd.date_range(start, end, freq='D', tz='UTC')
    batches = {}
    for day in days:
        for station in ['BFZ', 'PUZ']:
            month = day.strftime('%Y%m')
            key = (month, station)
            if key not in batches:
                response_url = 'https://service.geonet.org.nz/fdsnws/station/1/query?'+urlencode(dict(
                    network='NZ', station=station, location='10', channel='HHZ', level='response',
                    starttime=start, endtime=str(pd.Timestamp(end)+pd.Timedelta(days=1))[:10]))
                batches[key] = dict(month=month, station=station, response_url=response_url,
                                    url='https://service.geonet.org.nz/fdsnws/dataselect/1/query',
                                    windows=[], body='')
            batch = batches[key]
            periods = [(11, 'night')]+([(0, 'day')] if day.weekday() == 0 else [])
            for hour, period in periods:
                t = day+pd.Timedelta(hours=hour)
                first, last = t.strftime('%Y-%m-%dT%H:%M:%S'), (t+pd.Timedelta(minutes=5)).strftime('%Y-%m-%dT%H:%M:%S')
                batch['windows'].append(dict(start=first, period=period))
                batch['body'] += f'NZ {station} 10 HHZ {first} {last}\n'
    return [batches[key] for key in sorted(batches)]


def run(out, batches, limit=None):
    from obspy import read, read_inventory
    import os
    import shutil
    from collections import Counter
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = out/'collector.lock'
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError('Collector lock exists; check owner before removing') from exc
    os.write(descriptor, str(os.getpid()).encode())
    os.close(descriptor)
    try:
        frozen = out/'plan.json'
        if frozen.exists() and json.loads(frozen.read_text()) != batches:
            raise ValueError('Frozen collection plan changed')
        if not frozen.exists():
            frozen.write_text(json.dumps(batches, indent=2), encoding='utf-8')
        source_dir = out/'source'
        source_dir.mkdir(exist_ok=True)
        for name in ['raw_waveform_history.py', 'raw_waveform_panel.py']:
            source = Path(__file__).parent/name
            saved = source_dir/name
            if saved.exists() and saved.read_bytes() != source.read_bytes():
                raise ValueError('Collector source changed; preserve run and version explicitly')
            if not saved.exists():
                shutil.copyfile(source, saved)
        results = out/'results.jsonl'
        rows = [json.loads(s) for s in results.read_text().splitlines()] if results.exists() else []
        done = {(r['station'], r['start']) for r in rows}
        new_batches = 0
        failure_streak = 0
        halted = None
        with results.open('a', encoding='utf-8') as fh:
            for batch in batches:
                pending = [w for w in batch['windows'] if (batch['station'], w['start']) not in done]
                if not pending:
                    continue
                if limit is not None and new_batches >= limit:
                    break
                error = None
                station = batch['station']
                try:
                    metadata = fetch_saved(batch['response_url'], out/'raw'/station/'response.xml')
                    waveform = fetch_bulk(batch['url'], batch['body'], out/'raw'/station/(batch['month']+'.mseed'))
                    stream = read(str(waveform))
                    if {t.id for t in stream} != {f'NZ.{station}.10.HHZ'}:
                        raise ValueError('Unexpected channel identity in bulk response')
                    inventory = read_inventory(str(metadata))
                    failure_streak = 0
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                    failure_streak += 1
                for window in pending:
                    row = dict(station=station, month=batch['month'], **window)
                    try:
                        if error:
                            raise ValueError(error)
                        row.update(window_features(stream, inventory, window['start']))
                        row['status'] = 'ok'
                    except Exception as exc:
                        row.update(status='error', error=f'{type(exc).__name__}: {exc}')
                    fh.write(json.dumps(row)+'\n')
                    fh.flush()
                    rows.append(row)
                    done.add((station, window['start']))
                os.fsync(fh.fileno())
                new_batches += 1
                print(f'{batch["month"]} {station}: {len(rows)} / {sum(len(b["windows"]) for b in batches)} windows; '+
                      str(dict(Counter(r['status'] for r in rows))), flush=True)
                if failure_streak >= 3:
                    halted = 'Three consecutive batch-level failures; inspect saved errors before resuming'
                    break
        pd.DataFrame(rows).to_csv(out/'features.csv', index=False)
        summary = dict(planned_batches=len(batches), planned_windows=sum(len(b['windows']) for b in batches),
                       processed_windows=len(rows), status_counts=dict(Counter(r['status'] for r in rows)),
                       prediction_tested=False, halted_reason=halted,
                       raw_bytes=sum(p.stat().st_size for p in (out/'raw').rglob('*') if p.is_file()),
                       availability='window end + 7 days, assumed not verified')
        (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    finally:
        lock.unlink()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit-batches', type=int)
    args = parser.parse_args()
    run(args.out, fixed_batches(), args.limit_batches)
