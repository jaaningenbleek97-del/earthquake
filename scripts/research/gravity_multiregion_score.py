"""Score the fixed multi-region GRACE challenge; retrospective research only.

One pre-registered primary statistic: 1200 km region-mean horizontal energy
(E/sigma_p), both processing centres above their own training 90th percentile,
shallow v2-declustered M8+ within 90 days of a deterministic monthly issue date.
Everything else is secondary and labelled as such.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gravity_scoring as gs
from gravity_multiregion import REGION_BOXES

ROOT = Path('data/eval/research/gravity_multiregion_v1')
SCALE_INDEX = 0
MIN_MAG_PRIMARY = 8.0
MIN_MAG_SECONDARY = 7.5
DEPTH_MAX = 70.0
TRAIN_CENSOR_DAYS = 180
POST_EVENT_CENSOR_DAYS = 365
REPRODUCTION = {'official20100227063411530_30', 'official20110311054624120_30'}


def in_box(lat, lon, box) -> bool:
    a, b, c, d = box
    return a <= lat <= b and c <= lon <= d


def load_records() -> list[dict]:
    """Authoritative extraction records: verification files whose engine hash matches the build."""
    engines = {region: json.loads((ROOT/'engines'/region/'build.json').read_text())['executable_sha256']
               for region in REGION_BOXES}
    best = {}
    for folder in ['runs', 'runs_v2', 'runs_v3']:
        for proof in (ROOT/folder).glob('*/*/*/verification.json'):
            record = json.loads(proof.read_text())
            record['fields'] = record.get('fields') or str(proof.parent/'fields.npz')
            if record['region'] not in engines:
                continue   # superseded dateline-crossing box, preserved on disk
            key = (record['source'], record['region'], record['window_id'])
            if record['engine_sha256'] != engines[record['region']] or not Path(record['fields']).exists():
                continue
            best[key] = record
    return list(best.values())


def build_series(records: list[dict], source: str) -> dict:
    """Per region: month x point x component (tt, pp, tp) at the primary scale."""
    out = {}
    for region in REGION_BOXES:
        rows = [r for r in records if r['source'] == source and r['region'] == region]
        rows.sort(key=lambda r: r['bucket_end'] if 'bucket_end' in r else r['observed_end_exclusive'])
        months, block, ends = [], [], []
        for row in rows:
            fields = np.load(row['fields'])
            end = pd.Timestamp(row['observed_end_exclusive']).tz_convert('UTC')
            month = ((end-pd.Timedelta(days=1)).tz_localize(None).to_period('M')
                     .to_timestamp().tz_localize('UTC'))
            months.append(month)
            ends.append(pd.Timestamp(row['observed_end_exclusive']))
            block.append(fields['horizontal'][SCALE_INDEX])
        if not months:
            continue
        out[region] = dict(months=pd.DatetimeIndex(months), values=np.array(block),
                           observed_end=pd.DatetimeIndex(ends))
    return out


def region_scores(series: dict, train_by_region: dict, source: str) -> pd.DataFrame:
    frames = []
    for region, data in series.items():
        months = data['months']
        values = data['values']            # month x point x component
        blocked = gs.censor_mask(months, train_by_region.get(region, []),
                                 TRAIN_CENSOR_DAYS, TRAIN_CENSOR_DAYS)
        train = (data['observed_end'] <= pd.Timestamp(gs.TRAIN_END).tz_localize('UTC')) & ~blocked
        residual = np.zeros_like(values)
        for point in range(values.shape[1]):
            for component in range(values.shape[2]):
                residual[:, point, component] = gs.fit_nuisance(
                    months, values[:, point, component], train)
        energy = np.array([[gs.horizontal_energy(residual[m, p]) for p in range(values.shape[1])]
                           for m in range(len(months))])
        fast = np.zeros_like(energy)
        for point in range(energy.shape[1]):
            fast[:, point] = gs.trailing_anomaly(months, energy[:, point])
        sigma = np.nanstd(np.where(train[:, None], fast, np.nan), axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            z = fast/sigma
        z = np.where(np.isfinite(z), z, np.nan)
        row_score = (pd.DataFrame(z).mean(axis=1, skipna=True)
                     .where(pd.DataFrame(z).notna().sum(axis=1) > 0).to_numpy())
        frames.append(pd.DataFrame(dict(source=source, region=region, month=months,
                                        score=row_score,
                                        points_used=int(fast.shape[1]),
                                        train=train)))
    return pd.concat(frames, ignore_index=True)


def deterministic_issues(scores: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    """One row per region-month where both centres have a fresh product."""
    merged = None
    for source in sources:
        frame = scores[scores.source == source][['region', 'month', 'score', 'train']]
        frame = frame.rename(columns={'score': f'score_{source}', 'train': f'train_{source}'})
        merged = frame if merged is None else merged.merge(frame, on=['region', 'month'], how='inner')
    merged['train'] = np.logical_and.reduce([merged[f'train_{s}'].to_numpy() for s in sources])
    merged = merged.sort_values(['region', 'month'])
    merged['issue'] = merged['month']+pd.Timedelta(days=gs.LAG_DAYS+31)
    return merged.dropna(subset=[f'score_{s}' for s in sources])


def label_rows(issues: pd.DataFrame, events: pd.DataFrame, magnitude: float) -> pd.DataFrame:
    out = issues.copy()
    out['outcome'] = False
    out['event_id'] = None
    targets = events[events.magnitude >= magnitude]
    for i, row in out.iterrows():
        window = targets[(targets.time > row['issue']) &
                         (targets.time <= row['issue']+pd.Timedelta(days=gs.HORIZON_DAYS))]
        region_hits = window[window.region == row['region']]
        if len(region_hits):
            out.at[i, 'outcome'] = True
            out.at[i, 'event_id'] = region_hits.iloc[0].event_id
    return out


def evaluate(frame: pd.DataFrame, sources: list[str], label: str) -> dict:
    usable = frame.dropna(subset=[f'score_{s}' for s in sources]).reset_index(drop=True)
    combined = usable[[f'score_{s}' for s in sources]].min(axis=1)
    alerts = np.ones(len(usable), dtype=bool)
    thresholds = {}
    for source in sources:
        scored = gs.threshold_and_score(usable.loc[usable.train, f'score_{source}'].to_numpy(),
                                        usable[f'score_{source}'].to_numpy())
        thresholds[source] = scored['threshold']
        alerts &= scored['alert']
    within = ((usable['issue'] >= pd.Timestamp(gs.ISSUE_START).tz_localize('UTC')) &
              (usable['issue'] <= pd.Timestamp(gs.ISSUE_END).tz_localize('UTC'))).to_numpy()
    audit = within & (~usable['train'].to_numpy()) & np.isfinite(combined.to_numpy())
    values = combined.to_numpy()[audit]
    labels = usable['outcome'].to_numpy()[audit]
    strata = usable['region'].to_numpy()[audit]
    audit_alerts = alerts[audit]
    auc = gs.roc_auc(values, labels)
    permutation = gs.stratified_permutation_p(values, labels, strata, auc)
    per_event = []
    for position in np.flatnonzero(audit):
        if not usable.at[position, 'outcome']:
            continue
        score = float(combined.iloc[position])
        per_event.append(dict(region=usable.at[position, 'region'],
                              event_id=usable.at[position, 'event_id'],
                              issue=str(usable.at[position, 'issue'].date()),
                              score=score, alerted=bool(alerts[position]),
                              percentile=float((values < score).mean()*100)))
    return dict(label=label, rows=int(audit.sum()), positives=int(labels.sum()),
                distinct_events=int(usable.loc[audit & usable['outcome'].to_numpy(), 'event_id'].nunique()),
                thresholds=thresholds, auroc=auc, permutation_p=permutation['p'],
                null_auc_mean=permutation['null_mean'],
                alert_rate=float(audit_alerts.mean()) if audit.any() else None,
                false_alert_months=int((audit_alerts & ~labels).sum()),
                hits=int((audit_alerts & labels).sum()),
                missed_event_windows=int((~audit_alerts & labels).sum()),
                matched_rate_brier=gs.matched_rate_reference(audit_alerts, labels),
                per_centre_auroc={s: gs.roc_auc(usable.loc[audit, f'score_{s}'], labels) for s in sources},
                per_event=per_event)


def main() -> None:
    result_path = ROOT/'scoring_v3.json'
    if result_path.exists():
        raise SystemExit('Preserve earlier scoring; choose a new version')
    records = load_records()
    catalog = pd.read_parquet(ROOT/'catalog_snapshot.parquet')
    catalog['time'] = pd.to_datetime(catalog.observed_at, utc=True, format='ISO8601')
    events = pd.read_parquet(ROOT/'v2_mains.parquet')
    events['time'] = pd.to_datetime(events.observed_at, utc=True, format='ISO8601')
    events['region'] = [next((name for name, box in REGION_BOXES.items()
                              if in_box(lat, lon, box)), None)
                        for lat, lon in zip(events.lat, events.lon)]
    events = events.dropna(subset=['region'])
    events = events[(events.magnitude >= MIN_MAG_SECONDARY) & (events.depth_km <= DEPTH_MAX)]

    training = events[(events.time < pd.Timestamp(gs.TRAIN_END).tz_localize('UTC')) &
                      (events.magnitude >= MIN_MAG_SECONDARY)]
    train_by_region = {region: list(group.time) for region, group in training.groupby('region')}
    frames = []
    for source in ['grgs', 'csr']:
        frames.append(region_scores(build_series(records, source), train_by_region, source))
    scores = pd.concat(frames, ignore_index=True)
    issues = deterministic_issues(scores, ['grgs', 'csr'])

    scored_frames = {}
    for magnitude, name in [(MIN_MAG_PRIMARY, 'primary_M8'), (MIN_MAG_SECONDARY, 'secondary_M7.5')]:
        labelled = label_rows(issues, events, magnitude).reset_index(drop=True)
        keep = np.ones(len(labelled), dtype=bool)
        for region, group in labelled.groupby('region'):
            blocked = gs.censor_mask(pd.DatetimeIndex(group['month']), train_by_region.get(region, []),
                                     0, POST_EVENT_CENSOR_DAYS)
            keep[group.index.to_numpy()] &= ~blocked
        repro_times = list(events.loc[events.event_id.isin(REPRODUCTION), 'time'])
        for stamp in repro_times:
            keep &= ~((labelled['issue'] <= stamp) &
                      (labelled['issue'] >= stamp-pd.Timedelta(days=gs.HORIZON_DAYS)))
        scored_frames[name] = labelled[keep]

    report = dict(
        kind='Retrospective counterfactual research; NOT operational and NOT an untouched holdout',
        primary_statistic='1200 km region-mean horizontal energy, both centres above own train p90',
        issue_rule='deterministic monthly, issue = month end + 60 days, <=45 days data age, both centres',
        horizon_days=gs.HORIZON_DAYS,
        rows_by_label={k: int(len(v)) for k, v in scored_frames.items()},
        results={name: evaluate(frame, ['grgs', 'csr'], name)
                 for name, frame in scored_frames.items()},
        nz_case_table={name: frame[frame.region == 'nz'][['month', 'outcome', 'event_id']].assign(
            score=frame[frame.region == 'nz'][['score_grgs', 'score_csr']].min(axis=1)).to_dict('records')
            for name, frame in scored_frames.items()},
    )
    result_path.write_text(json.dumps(report, indent=2, default=str))
    issues.to_csv(ROOT/'scoring_v3_issues.csv', index=False)
    print(json.dumps(report, indent=2, default=str)[:3000])


if __name__ == '__main__':
    main()
