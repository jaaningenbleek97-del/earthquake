"""Interim waveform-vs-baseline scoring run (research only).

Fixed protocol: docs/raw-waveform-history-v1.md (scoring gate) + this file's
constant-free design. No hyperparameter search, no era-dependent choices.
Writes every input snapshot, merged provenance and score table locally.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw_waveform_score import asof_waveforms, era_masks, fit_offset, paired_scores, predict_offset

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT/'data/eval/research/raw_waveform_history_v1'
RETRY = ROOT/'data/eval/research/raw_waveform_history_retry1'


def load_records():
    rows = []
    for folder in [HISTORY, RETRY]:
        path = folder/'results.jsonl'
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row['source_run'] = folder.name
                rows.append(row)
    frame = pd.DataFrame(rows)
    duplicates = frame.loc[frame.status == 'ok'].duplicated(['station', 'start'])
    if duplicates.any():
        frame = frame.loc[~(duplicates & (frame.source_run == RETRY.name))]
    return frame


def nuisance(days, stations):
    out = pd.DataFrame(index=range(len(days)))
    fraction = days.dayofyear/365.25
    out['annual_sin'], out['annual_cos'] = np.sin(2*np.pi*fraction), np.cos(2*np.pi*fraction)
    out['semi_sin'], out['semi_cos'] = np.sin(4*np.pi*fraction), np.cos(4*np.pi*fraction)
    out['weekend'] = (days.dayofweek >= 5).astype(float)
    out['weekday'] = days.dayofweek.astype(float)
    return out


def score_era(fitted, features, y, base, mask, require_finite=False):
    """Score only rows that genuinely have every feature; imputation is for fitting, not scoring."""
    x_all = features.to_numpy(float)
    mask = np.asarray(mask, bool)
    if require_finite:
        mask = mask & np.isfinite(x_all).all(axis=1)
    x = features.loc[mask].to_numpy(float)
    scores = paired_scores(y[mask], predict_offset(fitted, x, base[mask]), base[mask])
    scores['era_rows_available'] = int(np.asarray(mask).sum())
    return scores


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'scores.json').exists():
        raise ValueError('Results exist; preserve and use a new directory')
    records = load_records()
    records.to_csv(out/'records_merged.csv', index=False)
    tapes = {}
    for version, name in [(2, 'strategy_tape_2008_v2'), (1, 'strategy_tape_2008')]:
        folder = ROOT/'data/eval'/name
        arrays = np.load(folder/'tape.npz')
        meta = json.loads((folder/'meta.json').read_text())
        if str(meta.get('label_version')) != str(version):
            raise ValueError(f'{name} label version is {meta.get("label_version")}, not {version}')
        days = pd.date_range(pd.Timestamp(meta['start'], tz='UTC'), periods=len(arrays['30_hikurangi_y']))
        tapes[version] = dict(arrays=arrays, meta=meta, days=days)
    days = tapes[2]['days']
    waveforms = asof_waveforms(records, days)
    waveforms.to_csv(out/'waveform_features.csv', index=False)
    stations = ['BFZ', 'PUZ']
    wave_cols = [f'{s}_{n}' for s in stations for n in ['log_rms', 'log_low_mid', 'log_high_mid', 'kurtosis']]
    wave = waveforms[wave_cols]
    nuisance_frame = nuisance(days, stations)
    coverage = wave.notna().mean().to_dict()
    masks = era_masks(days)
    report = dict(protocol='docs/raw-waveform-history-v1.md', label_primary='fresh.v2',
                  horizon_days=30, region='hikurangi', magnitude_min=tapes[2]['meta']['horizons']['30']['mags']['hikurangi'],
                  availability='window end + 7 days (assumed, flagged)', collection_complete=False,
                  records=int(len(records)), accepted_records=int((records.status == 'ok').sum()),
                  coverage=coverage, eras={k: int(v.sum()) for k, v in masks.items()},
                  results={})
    for version, tape in tapes.items():
        packed = tape['arrays']
        y = np.asarray(packed['30_hikurangi_y'], float)
        base = np.asarray(packed['30_hikurangi_c'], float)
        blocks = []
        for label, cols in [('waveform', wave_cols),
                            ('station_bfz', [c for c in wave_cols if c.startswith('BFZ')]),
                            ('station_puz', [c for c in wave_cols if c.startswith('PUZ')])]:
            features = pd.concat([wave[cols].reset_index(drop=True), nuisance_frame], axis=1)
            train = masks['train'] & np.isfinite(features.to_numpy(float)).all(axis=1)
            try:
                fitted = fit_offset(features.loc[train].to_numpy(float), y[train], base[train])
            except ValueError as exc:
                blocks.append(dict(model=label, error=str(exc)))
                continue
            row = dict(model=label, train_rows=int(train.sum()))
            complete = np.isfinite(features.to_numpy(float)).all(axis=1)
            for era in ['development', 'historical_check']:
                era_mask = masks[era]
                row[era] = score_era(fitted, features, y, base, era_mask, require_finite=True)
                row[era+'_coverage'] = float(complete[era_mask].mean()) if era_mask.any() else None
            blocks.append(row)
        empty = np.empty((len(days), 0))
        fitted_only = fit_offset(empty[masks['train']], y[masks['train']], base[masks['train']])
        intercept_only = dict(model='intercept_only_recalibration', train_rows=int(masks['train'].sum()),
                              development=paired_scores(y[masks['development']],
                                                        predict_offset(fitted_only, empty[masks['development']], base[masks['development']]),
                                                        base[masks['development']]),
                              historical_check=paired_scores(y[masks['historical_check']],
                                                             predict_offset(fitted_only, empty[masks['historical_check']], base[masks['historical_check']]),
                                                             base[masks['historical_check']]))
        nuisance_only = nuisance_frame
        train = masks['train']
        fitted_null = fit_offset(nuisance_only.loc[train].to_numpy(float), y[train], base[train])
        null_row = dict(model='calendar_nuisance_only', train_rows=int(train.sum()),
                        development=score_era(fitted_null, nuisance_only, y, base, masks['development']),
                        historical_check=score_era(fitted_null, nuisance_only, y, base, masks['historical_check']))
        calibration = {era: dict(observed=float(np.nanmean(y[m])),
                                 baseline_mean=float(np.nanmean(base[m])),
                                 baseline_brier=float(np.nanmean((np.clip(base[m], 1e-6, 1-1e-6)-y[m])**2)))
                       for era, m in masks.items()}
        report['results'][f'label_v{version}'] = dict(blocks=blocks, nuisance_control=null_row,
                                                      intercept_only=intercept_only,
                                                      baseline_calibration=calibration,
                                                      positives=int(np.nansum(y[masks['development']])))
    coda = coda_masks(days)
    report['coda_sensitivity'] = {}
    for version, tape in tapes.items():
        packed = tape['arrays']
        y = np.asarray(packed['30_hikurangi_y'], float)
        base = np.asarray(packed['30_hikurangi_c'], float)
        features = pd.concat([wave.reset_index(drop=True), nuisance_frame], axis=1)
        train = masks['train'] & np.isfinite(features.to_numpy(float)).all(axis=1) & ~coda
        try:
            fitted = fit_offset(features.loc[train].to_numpy(float), y[train], base[train])
            report['coda_sensitivity'][f'label_v{version}'] = dict(
                flagged_days=int(coda.sum()),
                rule='M>=5.0 within 24h before the feature window end (issue day = window day + 7)',
                development=score_era(fitted, features, y, base, masks['development'] & ~coda),
                historical_check=score_era(fitted, features, y, base, masks['historical_check'] & ~coda))
        except ValueError as exc:
            report['coda_sensitivity'][f'label_v{version}'] = dict(error=str(exc))
    (out/'scores.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def coda_masks(days, magnitude_floor=5.0, hours=24):
    """Sensitivity flag for the issue day whose feature window was coda-contaminated.

    The issue day t uses the window from t-7 (7-day assumed archive delay); flag t
    when a catalogued M>=5.0 event fell in the 24h before that window's end.
    Uses the latest local GeoNet catalog; it is NOT an as-of publication mask and
    never enters the main features.
    """
    folder = ROOT/'data/raw/geonet.fdsn'
    latest = max(folder.glob('*.parquet'), key=lambda p: p.stat().st_mtime_ns)
    catalog = pd.read_parquet(latest, columns=['observed_at', 'magnitude'])
    observed = pd.to_datetime(catalog.observed_at, utc=True).dt.tz_convert('UTC').dt.tz_localize(None)
    strong = np.sort(observed.loc[catalog.magnitude >= magnitude_floor].to_numpy(dtype='datetime64[ns]').view('int64'))
    if not len(strong):
        return np.zeros(len(days), bool)
    end = (pd.DatetimeIndex(days) - pd.Timedelta(days=7) + pd.Timedelta(minutes=5))
    end = end.tz_convert('UTC').tz_localize(None).to_numpy(dtype='datetime64[ns]').view('int64')
    start = end - int(pd.Timedelta(hours=hours).total_seconds()*1e9)
    left = np.searchsorted(strong, start, side='right')
    right = np.searchsorted(strong, end, side='right')
    return right > left


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.out)
