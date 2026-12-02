"""Read-only source audit; derived station/day summaries are NOT lossless raw backups.

All outputs are research-only. No deletion, live-ingest overwrite or schedule changes.
"""
from __future__ import annotations
import bz2
import hashlib
import struct
from pathlib import Path
from eqpred.ingest.unwin import scan_fitacf


def audit_file(path: str) -> dict:
    p = Path(path)
    compressed = p.read_bytes()
    result = {'path': str(p.resolve()), 'bytes': len(compressed),
              'sha256': hashlib.sha256(compressed).hexdigest(),
              'station': p.name.split('.')[3], 'status': 'error'}
    try:
        raw = bz2.decompress(compressed)
        offset = records = 0
        while offset < len(raw):
            if offset + 16 > len(raw):
                raise ValueError('truncated record header')
            magic, size, ns, na = struct.unpack_from('<4i', raw, offset)
            if magic != 65537 or size < 16 or offset + size > len(raw):
                raise ValueError(f'invalid record boundary at {offset}')
            records += 1
            offset += size
        if not records:
            raise ValueError('empty FITACF stream')
        daily = scan_fitacf(raw)
        if not daily:
            raise ValueError('no accepted daily measurements')
        result.update(status='ok', records=records, daily={str(k): list(v) for k, v in daily.items()})
    except Exception as exc:
        result.update(error=f'{type(exc).__name__}: {exc}')
    return result


def aggregate(records):
    import pandas as pd
    from collections import defaultdict
    from datetime import datetime, timezone
    seen = set()
    totals = defaultdict(lambda: [0, 0, 0., 0])
    for rec in records:
        key = (rec['station'], rec['sha256'])
        if rec['status'] != 'ok' or key in seen:
            continue
        seen.add(key)
        for day, values in rec['daily'].items():
            bucket = totals[(rec['station'], int(day))]
            for i, value in enumerate(values):
                bucket[i] += value
    rows = []
    for (station, ordinal), (qual, iono, vsum, nv) in sorted(totals.items()):
        when = datetime.fromordinal(ordinal).replace(tzinfo=timezone.utc)
        if qual:
            rows.append(dict(station=station, observed_at=when,
                             available_at=when + pd.Timedelta(days=3),
                             sdarn_quality_gates=qual, sdarn_iono_share=iono/qual,
                             sdarn_abs_v=vsum/nv if nv else float('nan')))
    return pd.DataFrame(rows)


def run(source: Path, out: Path, limit=None, station=None):
    import json
    import os
    from collections import Counter
    from datetime import datetime, timezone
    out.mkdir(parents=True, exist_ok=True)
    inventory = []
    for root, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(root)/d).is_symlink())
        for name in sorted(files):
            p = Path(root)/name
            stat = p.stat()
            inventory.append(dict(path=str(p.resolve()), bytes=stat.st_size,
                                  mtime_ns=stat.st_mtime_ns,
                                  fitacf=name.endswith('.fitacf.bz2')))
    ip = out/'inventory.jsonl'
    if ip.exists():
        previous = [json.loads(s) for s in ip.read_text().splitlines()]
        if previous != inventory:
            raise RuntimeError('Source inventory changed; use a new output directory')
    else:
        ip.write_text(''.join(json.dumps(r)+'\n' for r in inventory), encoding='utf-8')
    checkpoint = out/'per_file.jsonl'
    records = []
    if checkpoint.exists():
        records = [json.loads(s) for s in checkpoint.read_text().splitlines()]
    done = {r['path'] for r in records}
    selected = [r for r in inventory if r['fitacf'] and
                (station is None or Path(r['path']).name.split('.')[3] == station)]
    candidates = [r for r in selected if r['path'] not in done]
    if limit is not None:
        candidates = candidates[:limit]
    with checkpoint.open('a', encoding='utf-8') as fh:
        for i, entry in enumerate(candidates, 1):
            result = audit_file(entry['path'])
            result['audited_at'] = datetime.now(timezone.utc).isoformat()
            fh.write(json.dumps(result)+'\n')
            fh.flush()
            records.append(result)
            if i % 25 == 0 or i == 1:
                print(f'processed {len(records)}/{sum(r["fitacf"] for r in inventory)}; latest {result["status"]}', flush=True)
    frame = aggregate(records)
    if not frame.empty:
        frame.to_parquet(out/'daily_by_station.parquet', index=False)
        frame.to_csv(out/'daily_by_station.csv', index=False)
    report = dict(source=str(source.resolve()), inventory_files=len(inventory),
                  inventory_bytes=sum(r['bytes'] for r in inventory),
                  fitacf_files=sum(r['fitacf'] for r in inventory),
                  station_filter=station, selected_files=len(selected), processed=len(records),
                  status_counts=dict(Counter(r['status'] for r in records)),
                  station_day_rows=len(frame),
                  deletion_safe=False,
                  note='Daily aggregates are lossy. Raw files retained. Historical publication times unverified; +3d latency is an assumption, not a verified as-of archive.')
    (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('C:/Users/User/Documents/superdarn-unwin'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--station', help='Only this radar code, e.g. unw for New Zealand')
    args = ap.parse_args()
    run(args.source, args.out, args.limit, args.station)
