"""Score the frozen GRACE shadow issue after its outcome window, offline.

The utility refuses to score before `window_ends`, requires a later catalog vintage
with digest and window-coverage provenance, assigns each v2 mainshock to the nearest
frozen station *before* the mask (no reassignment when that station is masked), and
compares the gravity alarms with a catalog-prior alert set at the same budget.
It never issues, revises or downloads anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

R_EARTH_KM = 6371.0088
ASSIGN_KM = 500.0


class NotMature(Exception):
    """The frozen outcome window has not closed, or the issue lacks a window."""


def sha256(path):
    with Path(path).open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def maturity(issue, now):
    if 'issued_at' not in issue or 'window_ends' not in issue:
        raise ValueError('Issue lacks issued_at/window_ends')
    issued = pd.Timestamp(issue['issued_at'])
    ends = pd.Timestamp(issue['window_ends'])
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize('UTC')
    if issued.tzinfo is None:
        issued = issued.tz_localize('UTC')
    if ends.tzinfo is None:
        ends = ends.tz_localize('UTC')
    if ends <= issued:
        raise ValueError('Issue window is not positive')
    if now < ends:
        return False, f'outcome window has not ended (ends {ends.isoformat()})'
    return True, 'matured'


def utc(value):
    stamp = pd.Timestamp(value)
    return stamp if stamp.tzinfo is not None else stamp.tz_localize('UTC')


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return float(2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def assign_events(events, sites):
    """Nearest frozen station by geometry only; the mask is applied after the choice."""
    stations = np.array([[s['lat'], s['lon']] for s in sites], dtype=float)
    assigned = []
    for event in events:
        distance = np.array([haversine_km(event['lat'], event['lon'], lat, lon)
                             for lat, lon in stations])
        j = int(np.argmin(distance))
        station = sites[j]['station'] if distance[j] <= ASSIGN_KM else None
        if station is None:
            coverage = 'no_station'
        else:
            coverage = 'covered' if sites[j].get('covered') is True else 'masked'
        assigned.append(dict(event_id=str(event['event_id']), station=station,
                             distance_km=float(distance[j]),
                             observed_at=utc(event['observed_at']),
                             coverage=coverage))
    return assigned


def select_events(catalog, issue):
    frame = catalog.copy()
    required = {'event_id', 'lat', 'lon', 'observed_at', 'magnitude', 'depth_km', 'v2_main'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError('Catalog lacks ' + ', '.join(sorted(missing)))
    if not pd.api.types.is_bool_dtype(frame.v2_main) or frame.v2_main.isna().any():
        raise ValueError('Catalog v2_main must be non-null boolean labels')
    frame['observed_at'] = pd.to_datetime(frame['observed_at'], utc=True)
    issued, ends = utc(issue['issued_at']), utc(issue['window_ends'])
    keep = (frame.observed_at.gt(issued) & frame.observed_at.le(ends)
            & frame.magnitude.ge(float(issue['min_magnitude']))
            & frame.depth_km.le(float(issue['max_depth_km'])) & frame.v2_main)
    frame = frame[keep].sort_values(['observed_at', 'event_id'])
    return frame.drop_duplicates('event_id', keep='first')


def score_hits(issue, assignments):
    issued, ends = utc(issue['issued_at']), utc(issue['window_ends'])
    unique = {}
    for row in assignments:
        if not (issued < row['observed_at'] <= ends):
            continue
        unique.setdefault(row['event_id'], row)
    alarms = {s['station'] for s in issue['sites'] if s.get('covered') and s.get('alarm') is True}
    hits, gaps, unassigned = [], 0, 0
    for event_id, row in unique.items():
        if row['coverage'] == 'masked':
            gaps += 1
        elif row['coverage'] == 'no_station':
            unassigned += 1
        elif row['station'] in alarms:
            hits.append(event_id)
    hit_stations = {unique[e]['station'] for e in hits}
    false_alerts = sorted(alarms - hit_stations)
    return dict(events=int(len(unique)), hits=int(len(hits)), hit_events=sorted(hits),
                false_alerts=false_alerts, coverage_gaps=gaps, unassigned=unassigned,
                alerts=len(alarms),
                covered_sites=sum(bool(s.get('covered')) for s in issue['sites']))


def equal_budget(sites, budget):
    covered = [s for s in sites if s.get('covered')]
    if not 0 <= budget <= len(covered):
        raise ValueError('Alert budget outside the covered station-issues')
    rate = lambda s: round(float(s['catalog_rank_rate']), 12)
    ordered = sorted(covered, key=lambda s: (-rate(s), str(s['station'])))
    selected = ordered[:budget]
    if not selected:
        return dict(selected=[], budget=0, covered=len(covered), tie=None,
                    budget_fraction=0.0)
    boundary = rate(selected[-1])
    group = [s for s in covered if rate(s) == boundary]
    slots = sum(1 for s in selected if rate(s) == boundary)
    tie = dict(rate=boundary, size=len(group), slots=slots, ambiguous=len(group) > slots)
    return dict(selected=[str(s['station']) for s in selected], budget=int(budget),
                covered=int(len(covered)), tie=tie, budget_fraction=budget / len(covered))


def expected_boundary_hits(tie_hits, tie_size, slots):
    if tie_size <= 0 or slots <= 0:
        return 0.0
    return float(tie_hits) * slots / tie_size


def check_provenance(entry, path, start, end):
    path = Path(path)
    digest = sha256(path)
    if str(entry.get('sha256', '')).lower() != digest:
        raise ValueError('Catalog digest does not match the provenance manifest')
    coverage_start = pd.Timestamp(entry['coverage_start'])
    coverage_end = pd.Timestamp(entry['coverage_end'])
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if coverage_start.tzinfo is None:
        coverage_start = coverage_start.tz_localize('UTC')
    if coverage_end.tzinfo is None:
        coverage_end = coverage_end.tz_localize('UTC')
    if coverage_start > start:
        raise ValueError('Catalog does not cover the start of the issue window')
    if coverage_end < end:
        raise ValueError('Catalog does not cover the end of the issue window')
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size,
                url=entry.get('url'), local=entry.get('local'),
                coverage_start=str(coverage_start), coverage_end=str(coverage_end),
                finished_at=entry.get('finished_at'))


def load_catalog(path):
    path = Path(path)
    if path.suffix.lower() == '.parquet':
        return pd.read_parquet(path)
    payload = json.loads(path.read_text(encoding='utf8'))
    if isinstance(payload, dict):
        payload = payload.get('features', payload.get('events', []))
        rows = []
        for item in payload:
            if 'geometry' in item:
                lon, lat = item['geometry']['coordinates'][:2]
                props = item['properties']
                rows.append(dict(event_id=item.get('id', props.get('ids')),
                                 lat=lat, lon=lon, magnitude=props.get('mag'),
                                 depth_km=props.get('depth', props.get('dep')),
                                 observed_at=pd.to_datetime(props['time'], unit='ms', utc=True)))
            else:
                rows.append(item)
        payload = rows
    return pd.DataFrame(payload)


def load_manifest(path):
    text = Path(path).read_text(encoding='utf8').strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, list) else payload.get('entries', [])
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def find_entry(entries, path):
    for entry in entries:
        local = Path(str(entry.get('local', '')))
        if local.name == Path(path).name:
            return entry
    raise ValueError('No provenance entry for the catalog basename')


def station_hits(assignments):
    unique = {}
    for row in assignments:
        unique.setdefault(row['event_id'], row)
    return {row['station'] for row in unique.values()
            if row['coverage'] == 'covered' and row['station'] is not None}


def baseline_hits(selected, hits):
    return sorted(set(selected) & set(hits))


def evaluate(issue, catalog_path, manifest_path, now):
    ok, reason = maturity(issue, now)
    if not ok:
        raise NotMature(reason)
    entries = load_manifest(manifest_path)
    entry = find_entry(entries, catalog_path)
    provenance = check_provenance(entry, catalog_path, issue['issued_at'], issue['window_ends'])
    frame = load_catalog(catalog_path)
    if frame.empty:
        raise ValueError('Catalog has no rows')
    finished = pd.Timestamp(provenance['finished_at'])
    if finished.tzinfo is None:
        finished = finished.tz_localize('UTC')
    if pd.to_datetime(frame.observed_at, utc=True).max() > finished:
        raise ValueError('Catalog contains an observation after its receipt')
    events = select_events(frame, issue)
    assignments = assign_events(events.to_dict('records'), issue['sites'])
    gravity = score_hits(issue, assignments)
    if 'alarm_count' in issue and gravity['alerts'] != int(issue['alarm_count']):
        raise ValueError('Issue alarm_count does not match its covered alarm sites')
    if 'covered_sites' in issue and gravity['covered_sites'] != int(issue['covered_sites']):
        raise ValueError('Issue covered_sites does not match its covered sites')
    budget = gravity['alerts']
    comparison = equal_budget(issue['sites'], budget)
    selected = set(comparison['selected'])
    baseline_issue = dict(issue, sites=[dict(s, alarm=s['station'] in selected) for s in issue['sites']])
    baseline = score_hits(baseline_issue, assignments)
    tie = comparison['tie']
    if tie and tie['ambiguous']:
        boundary = {s['station'] for s in issue['sites']
                    if s.get('covered') and round(float(s['catalog_rank_rate']), 12) == tie['rate']}
        boundary_events = [row for row in assignments
                           if row['coverage'] == 'covered' and row['station'] in boundary]
        tie['boundary_event_stations'] = sorted({row['station'] for row in boundary_events})
        tie['expected_boundary_hits'] = expected_boundary_hits(len(boundary_events), tie['size'], tie['slots'])
    return dict(
        status='Experimental offline score; not a validated warning',
        issue=dict(path=None, issued_at=issue['issued_at'], window_ends=issue['window_ends'],
                   observation_month=issue.get('observation_month'),
                   protocol_sha256=issue.get('locked_protocol_sha256')),
        catalog=provenance,
        distinct_events=int(len(events)),
        gravity=gravity,
        baseline=baseline,
        budget=budget,
        budget_fraction=round(float(comparison['budget_fraction']), 4),
        degenerate_budget=bool(comparison['budget_fraction'] >= 0.9),
        tie=tie,
        assignments=assignments,
    )


def main(issue_path, catalog, manifest, out, now=None):
    issue = json.loads(Path(issue_path).read_text(encoding='utf8'))
    ok, reason = maturity(issue, now or pd.Timestamp.now(tz='UTC'))
    if not ok:
        print('REFUSED:', reason)
        return None
    if catalog is None or manifest is None:
        raise ValueError('--catalog and --manifest are required once the issue has matured')
    report = evaluate(issue, catalog, manifest, now or pd.Timestamp.now(tz='UTC'))
    report['issue']['path'] = str(issue_path)
    report['issue']['sha256'] = sha256(issue_path)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'score.json'
        if path.exists():
            raise FileExistsError('Score already written; keep prior scores immutable')
        path.write_text(json.dumps(report, indent=2, default=str), encoding='utf8')
        print('Saved', path, 'SHA-256', sha256(path))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issue', type=Path, required=True)
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--now', type=str)
    args = parser.parse_args()
    result = main(args.issue, args.catalog, args.manifest, args.out, args.now)
    raise SystemExit(3 if result is None else 0)
