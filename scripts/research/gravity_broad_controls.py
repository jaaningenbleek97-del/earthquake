"""Real-field control pilot for the wider GRACE challenge; never issues forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gravity_scoring as gs
from gravity_multiregion_score import ROOT, load_records

CENTRES = ('grgs', 'csr')
TRAIN_END = pd.Timestamp('2010-01-01', tz='UTC')
AMPLITUDES_ME = (0., .010, .025, .043, .075, .150, .300)
# Laboratory templates, not claims about the direction of fault slip or the paper's detector.
PILOT_TEMPLATES = {'japan': (90., (-1, 0, 1)*3), 'chile': (90., (-1, 0, 1)*3)}
CASES = {'Tohoku': ('japan', '2011-03-11T05:46:24Z'), 'Maule': ('chile', '2010-02-27T06:34:11Z')}


def direction(azimuth):
    a = np.deg2rad(azimuth)
    return np.cos(a), np.sin(a)


def project(tensors, azimuth, weights):
    """Azimuth east of local south; components are theta-theta, phi-phi, theta-phi."""
    t = np.asarray(tensors, float)
    w = np.asarray(weights, float)
    c, s = direction(azimuth)
    q = t[..., 0]*c*c + t[..., 1]*s*s + 2*t[..., 2]*c*s
    signed = (q*w).sum(axis=-1)/np.abs(w).sum()
    energy = np.sqrt(t[..., 0]**2 + t[..., 1]**2 + 2*t[..., 2]**2).mean(axis=-1)
    return signed, energy


def inject(tensors, azimuth, weights, amplitude):
    c, s = direction(azimuth)
    w = np.asarray(weights, float)
    if not np.isin(w, (-1, 0, 1)).all():
        raise ValueError('Use signed unit weights for the planted template')
    return tensors + amplitude*w[:, None]*np.array([c*c, s*s, c*s])


def event_step(starts, ends, x, stamp, count=3, max_days=180):
    bound = pd.Timedelta(days=max_days)
    pre = np.flatnonzero((ends <= stamp) & (starts >= stamp-bound))[-count:]
    post = np.flatnonzero((starts >= stamp) & (ends <= stamp+bound))[:count]
    if len(pre) != count or len(post) != count:
        return None
    return x[post].mean(axis=0)-x[pre].mean(axis=0), pre, post


def field_series(records, source, region):
    rows = sorted((r for r in records if r['source'] == source and r['region'] == region),
                  key=lambda r: r['observed_end_exclusive'])
    starts = pd.DatetimeIndex([r['observed_start'] for r in rows])
    ends = pd.DatetimeIndex([r['observed_end_exclusive'] for r in rows])
    vals = []
    for row in rows:
        with np.load(row['fields'], allow_pickle=False) as fields:
            vals.append(fields['horizontal'][0]*1000.)  # E -> mE
    x = np.stack(vals)
    residual = gs.fit_nuisance(ends, x.reshape(len(x), -1), ends <= TRAIN_END).reshape(x.shape)
    return starts, ends, residual


def quiet_masks(ends, region, events):
    from gravity_multiregion_score import in_box
    from gravity_multiregion import REGION_BOXES
    local = events[[in_box(lat, lon, REGION_BOXES[region]) for lat, lon in zip(events.lat, events.lon)]]
    return ~gs.censor_mask(ends, local.time, 180, 180)


def control_rows(case, stamp, source, starts, ends, x):
    result = event_step(starts, ends, x, stamp)
    if result is None:
        return None
    step, pre, post = result
    amplitude = lambda vec: float(np.sqrt(np.mean(vec[..., 0]**2+vec[..., 1]**2+2*vec[..., 2]**2)))
    nulls = []
    for year in range(2004, 2010):
        fake = stamp.replace(year=year)
        result = event_step(starts, ends, x, fake)
        if result is not None and (ends[result[2]] <= TRAIN_END).all():
            nulls.append({'pseudo_event': fake.isoformat(), 'rms_mE': amplitude(result[0])})
    observed = amplitude(step)
    return dict(case=case, source=source, pre=[ends[i].isoformat() for i in pre],
                post=[ends[i].isoformat() for i in post], rms_mE=observed, step_mE=step.tolist(),
                same_season_reference=nulls,
                exceeds_all_reference=bool(nulls and observed > max(v['rms_mE'] for v in nulls)))


def injection_rows(region, source, ends, x, quiet):
    azimuth, w = PILOT_TEMPLATES[region]
    s0, e0 = project(x, azimuth, w)
    training = (ends <= TRAIN_END) & quiet
    evaluation = (ends > TRAIN_END) & quiet
    q_s, q_e = np.quantile(s0[training], .9), np.quantile(e0[training], .9)
    stamp = ends[evaluation]
    backgrounds = x[evaluation]
    rows = []
    for a in AMPLITUDES_ME:
        planted = inject(backgrounds, azimuth, w, a)
        s, e = project(planted, azimuth, w)
        orth, _ = project(planted, azimuth+90, w)
        orth0, _ = project(backgrounds, azimuth+90, w)
        if not np.allclose(s-s0[evaluation], a) or not np.allclose(orth, orth0):
            raise AssertionError('Projection does not recover known perturbation')
        rows.extend(dict(region=region, source=source, window_end=t, amplitude_mE=a, signed_mE=v,
                         energy_mE=u, signed_alert=bool(v > q_s), energy_alert=bool(u > q_e))
                    for t, v, u in zip(stamp, s, e))
    return rows, dict(training=int(training.sum()), evaluation=int(evaluation.sum()),
                      signed_threshold=float(q_s), energy_threshold=float(q_e))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    records = load_records()
    catalog = pd.read_parquet(ROOT/'catalog_snapshot.parquet')
    catalog['time'] = pd.to_datetime(catalog.observed_at, utc=True, format='ISO8601')
    posts, injections, thresholds = [], [], {}
    for case, (region, when) in CASES.items():
        stamp = pd.Timestamp(when)
        for source in CENTRES:
            starts, ends, residual = field_series(records, source, region)
            posts.append(control_rows(case, stamp, source, starts, ends, residual))
            rows, thresh = injection_rows(region, source, ends, residual, quiet_masks(ends, region, catalog))
            injections.extend(rows)
            thresholds[f'{region}_{source}'] = thresh
    table = pd.DataFrame(injections)
    table.to_csv(out/'injections.csv', index=False)
    summary = table.groupby('amplitude_mE').agg(trials=('signed_alert', 'size'),
                                               signed_rate=('signed_alert', 'mean'),
                                               energy_rate=('energy_alert', 'mean')).reset_index()
    summary.to_csv(out/'injection_summary.csv', index=False)
    report = dict(kind='Retrospective control pilot; no earthquake prediction scores',
                  records=len(records), post_event=posts, injection_thresholds=thresholds,
                  injection_summary=summary.to_dict('records'),
                  limitation='Planted patterns injected after the spherical harmonic transform and nuisance fit; optimal-template recovery, not geophysical sensitivity or a sky-to-alert detection floor. Post-event contrasts do not isolate causes.')
    with (out/'controls.json').open('x') as fh:
        json.dump(report, fh, indent=2, allow_nan=False)
    print(summary.to_string(index=False))
    print([(p['case'], p['source'], p['rms_mE'], p['exceeds_all_reference']) for p in posts if p])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    main(ap.parse_args().out)
