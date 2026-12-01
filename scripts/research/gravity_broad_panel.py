"""Fixed worldwide trench stations; quake association and gravity measurements kept separate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from eqpred.eval.decluster import decluster_causal_v2

R = 6371.0088
SPACING_KM = 800.
FLANK_KM = 450.
MAX_EVENT_KM = 500.


def xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)


def lonlat(x):
    return np.rad2deg(np.arctan2(x[1], x[0])), np.rad2deg(np.arctan2(x[2], np.linalg.norm(x[:2])))


def stations(geo):
    rows = []
    for j, feature in enumerate(geo['features']):
        p = feature['properties']
        if p['Type'] != 'subduction':
            continue
        name = p['Name']
        if len(name) != 5 or name[2] not in '/\\' or feature['geometry']['type'] != 'LineString':
            raise ValueError(f'Unexpected original Bird polarity for {name}')
        lon, lat = np.asarray(feature['geometry']['coordinates']).T[:2]
        coords = xyz(lon, lat)
        arc = 2*np.arcsin(np.clip(np.linalg.norm(np.diff(coords, axis=0), axis=1)/2., 0, 1))
        dist = np.r_[0., np.cumsum(arc)*R]
        if dist[-1] == 0:
            continue
        n = max(1, int(np.ceil(dist[-1]/SPACING_KM)))
        for k, offset in enumerate((np.arange(n)+.5)*dist[-1]/n):
            i = int(np.searchsorted(dist, offset, side='right')-1)
            if arc[i] <= 0:
                raise ValueError('Zero-length interpolation interval')
            a, b = coords[i:i+2]
            local = (offset-dist[i])/R
            pole = np.cross(a, b)
            pole /= np.linalg.norm(pole)
            center = np.cos(local)*a+np.sin(local)*np.cross(pole, a)
            axis = pole if name[2] == '/' else -pole  # follows Bird §8: normal toward upper plate
            upper = center*np.cos(FLANK_KM/R)+axis*np.sin(FLANK_KM/R)
            lower = center*np.cos(FLANK_KM/R)-axis*np.sin(FLANK_KM/R)
            lon0, lat0 = lonlat(center)
            up_lon, up_lat = lonlat(upper)
            low_lon, low_lat = lonlat(lower)
            if max(abs(up_lat), abs(low_lat)) >= 85:
                raise ValueError('Flank exceeds gravity grid')
            rows.append(dict(station=f'{j:03d}_{k:02d}', boundary=name, lon=lon0, lat=lat0,
                             upper_lon=up_lon, upper_lat=up_lat, lower_lon=low_lon, lower_lat=low_lat,
                             center_xyz=center.tolist(), upper_xyz=upper.tolist(), lower_xyz=lower.tolist(),
                             axis_xyz=axis.tolist(), nz=bool(-48 <= lat0 <= -33 and 163 <= lon0%360 <= 183)))
    return rows


def events(payload, sites):
    if payload['metadata']['count'] != len(payload['features']):
        raise ValueError('Catalog count mismatch')
    rows = []
    for event in payload['features']:
        p = event['properties']
        if p['type'] != 'earthquake' or p['mag'] is None:
            continue
        lon, lat, dep = event['geometry']['coordinates']
        origin = pd.Timestamp(p['time'], unit='ms', tz='UTC')
        rows.append(dict(event_id=event['id'], lon=lon, lat=lat, depth_km=dep,
                         observed_at=origin, available_at=origin+pd.Timedelta(days=1),
                         magnitude=p['mag'], place=p['place']))
    frame = pd.DataFrame(rows).sort_values('observed_at')
    if frame.event_id.duplicated().any():
        raise ValueError('Duplicate ComCat event ID')
    tree = cKDTree([r['center_xyz'] for r in sites])
    chord, idx = tree.query(xyz(frame.lon.to_numpy(), frame.lat.to_numpy()))
    frame['distance_km'] = 2*R*np.arcsin(np.clip(chord/2., 0, 1))
    frame['station'] = np.asarray([r['station'] for r in sites])[idx]
    frame.loc[frame.distance_km > MAX_EVENT_KM, 'station'] = None
    frame['nz'] = frame.station.isin([r['station'] for r in sites if r['nz']])
    parents = frame[frame.magnitude >= 7.5]
    mains = decluster_causal_v2(parents, parents)
    frame['v2_main'] = frame.event_id.isin(mains.event_id)
    frame['known_reproduction'] = frame.event_id.isin(['official20100227063411530_30','official20110311054624120_30'])
    return frame


def preflight(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    geo = json.loads((root/'raw/bird.json').read_text())
    sites = stations(geo)
    (out/'stations.json').write_text(json.dumps(sites, indent=2))
    payload = json.loads((root/'extra/usgs_m6.json').read_text(encoding='utf-8'))
    ev = events(payload, sites)
    ev.to_parquet(out/'catalog.parquet', index=False)
    candidate = ev[ev.v2_main & ~ev.known_reproduction & (ev.depth_km <= 70) & ev.station.notna()]
    spans = dict(grace=('2003-01-01','2016-06-01'), follow_on=('2018-06-01','2026-02-01'),
                 follow_on_later=('2022-01-01','2026-02-01'))
    counts = {}
    for label, (start, stop) in spans.items():
        group = candidate[(candidate.observed_at >= start) & (candidate.observed_at < stop)]
        counts[label] = dict(m75=len(group), m8=int((group.magnitude >= 8).sum()), nz=int(group.nz.sum()))
    report = dict(stations=len(sites), nz_stations=sum(s['nz'] for s in sites), catalog_rows=len(ev),
                  candidate_counts=counts, scope='Catalog incidence near fixed stations, not scored events; no tensor or observation availability gate applied.')
    (out/'coverage.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='data/eval/research/gravity_broad_v1')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    preflight(a.root, a.out)
