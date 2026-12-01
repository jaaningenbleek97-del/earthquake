"""Availability gate for a Panet-style GRACE follow-up; does not score earthquakes."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

import pandas as pd


CUTOFF = pd.Timestamp('2025-12-31T23:59:59Z')
MAX_AGE = pd.Timedelta(days=105)  # previous study: 60-day lag + 45-day expiry


def pick(records, issue, timing):
    available = [r for r in records if r[timing] is not None and r[timing] <= issue
                 and issue-MAX_AGE <= r['end'] <= issue]
    return max(available, key=lambda r: r['end'], default=None)


def read_archive(directory, metadata):
    rows = []
    for centre, tag in [('CSR','UTCSR'),('GFZ','GFZOP')]:
        data = json.loads((metadata/f'{centre}_cmr.json').read_text(encoding='utf8'))
        if len(data['items']) != data['hits']:
            raise ValueError('Incomplete CMR metadata')
        cmr = {q['meta']['native-id']:q for q in data['items']}
        for gz in sorted(directory.glob(f'GSM*{tag}*BB01*gz')):
            body = gzip.decompress(gz.read_bytes())
            text = body.decode('utf8')
            header = lambda key: pd.to_datetime(re.search(rf'(?m)^\s*{key}\s*:\s*(\S+)', text)[1], utc=True)
            end = header('time_coverage_end')
            if end > CUTOFF+pd.Timedelta(seconds=1):
                continue
            created = header('date_created')
            item = cmr.get(gz.stem)
            verified = date = None
            digest = hashlib.sha512(body).hexdigest()
            if item:
                umm, meta = item['umm'], item['meta']
                verified = any(c.get('Algorithm')=='SHA-512' and c.get('Value','').lower()==digest
                               for a in umm['DataGranule']['ArchiveAndDistributionInformation']
                               if (c:=a.get('Checksum')))
                if verified:
                    # A dated CMR revision of this exact digest is archive evidence,
                    # not proof that this was its first public availability anywhere.
                    date = pd.to_datetime(meta['revision-date'], utc=True)
            rows.append(dict(centre=centre, file=gz.name, start=header('time_coverage_start'), end=end,
                             created=created, cmr=date, cmr_content_match=verified,
                             sha512_inflated=digest, assumed=end+pd.Timedelta(days=60)))
    return rows


def run(broad, exact):
    rows = read_archive(broad/'isdc_products', exact/'raw')
    per = {c:[r for r in rows if r['centre']==c] for c in ('CSR','GFZ')}
    grid = pd.date_range('2022-01-01', '2026-01-01', freq='MS', tz='UTC')+pd.Timedelta(days=14)
    checks = []
    for t in grid:
        row = dict(issue=t)
        for label in ('assumed','created','cmr'):
            products = [pick(ls, t, label) for ls in per.values()]
            # Match the centres on their native observation time, not just the calendar month.
            pair = all(products) and abs(products[0]['end']-products[1]['end'])<=pd.Timedelta(days=7)
            row[label+'_paired'] = bool(pair)
            for c, p in zip(per, products):
                row[label+'_'+c] = p['file'] if p else None
        checks.append(row)
    table = pd.DataFrame(checks)
    pred = pd.read_parquet(broad/'forecast_v2/lag60_post180_follow_on_7.5_90.parquet')
    def covered(col):
        w=pred[pred.issue.isin(table.loc[table[col], 'issue'])]
        return len({i for r in w.event_ids for i in r.split('|') if i})
    report = dict(files=len(rows), sha512_matched=sum(r['cmr_content_match'] is True for r in rows),
                  files_by_centre=dict(Counter(r['centre'] for r in rows)),
                  created_after_assumed_60_days=sum(r['created']>r['assumed'] for r in rows),
                  checked_issue_dates=len(grid), paired_issue_dates={k:int(table[k+'_paired'].sum()) for k in ('assumed','created','cmr')},
                  previous_test_event_ids_on_paired_issue_dates={k:covered(k+'_paired') for k in ('assumed','created','cmr')},
                  notes=['Assumed timing is not archive evidence. Header creation is only an optimistic bound.',
                         'Checksum-matched CMR revision proves archive metadata at that revision, not first public availability.',
                         'Event counts are timing overlap with the prior exploratory test, not new alerts or a forecast score.',
                         'No GRGS equivalent, ocean restoration or directional forecast was scored by this gate.'])
    pd.DataFrame(rows).to_csv(exact/'vintage_products.csv',index=False,mode='x')
    table.to_csv(exact/'vintage_issue_dates.csv',index=False,mode='x')
    with (exact/'vintage_gate.json').open('x') as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--broad',type=Path,default=Path('data/eval/research/gravity_broad_v1'))
    p.add_argument('--out',type=Path,default=Path('data/eval/research/gravity_exact_v1'))
    a=p.parse_args(); run(a.broad,a.out)
