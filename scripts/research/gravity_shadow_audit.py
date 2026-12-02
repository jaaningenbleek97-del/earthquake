"""Outcome-blind reconstruction of the December 2026 GRACE shadow issue.

Reads the frozen issue, its archived field outputs and the frozen calibration. It
reproduces the issued station scores bit-for-bit, then decomposes the saturation
into input-scale, nuisance-extrapolation and endpoint-window terms. Nothing here
scores an earthquake outcome, writes an issue, or changes a live artifact.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from gravity_broad_fields import native_coefficients, sha, synthesize
from gravity_broad_panel import xyz
from gravity_ocean_control import SOURCES, agree, az2
from gravity_panet_endpoint import combine, residual
from gravity_scoring import nuisance_design
from gravity_shadow_score import equal_budget

BASE = Path('data/eval/research')
DEFAULT_ISSUE = BASE / 'gravity_shadow_v1/issues/2026-12.json'
DEFAULT_OUT = BASE / 'gravity_shadow_audit_v1'
SHADOW = BASE / 'gravity_shadow_v1'
FROZEN = BASE / 'gravity_ocean_control_v1/replay_v3'
NATIVE = BASE / 'gravity_broad_v1/native_fields'


def grid_field(path, scale=0):
    """One source's 1200 km Az2 tensor component in mE plus its 5-degree grid."""
    with np.load(path, allow_pickle=False) as f:
        return az2(f['horizontal'][scale]) * 1000.0, f['lat'], f['lon']


def series_stats(maps):
    """Separate the static baseline from the month-to-month change."""
    maps = np.asarray(maps, dtype=float)
    monthly_mean = maps.mean(axis=(1, 2))
    return dict(monthly_mean=[round(float(x), 6) for x in monthly_mean],
                monthly_std=[round(float(x), 6) for x in maps.std(axis=(1, 2))],
                step_std=[round(float(np.std(maps[i + 1] - maps[i])), 6)
                          for i in range(len(maps) - 1)],
                step_mean=[round(float(maps[i + 1].mean() - maps[i].mean()), 6)
                           for i in range(len(maps) - 1)],
                mean_drop=round(float(monthly_mean[-1] - monthly_mean[0]), 6))


def trend_extrapolation(maps, dates, target):
    """Spurious drift from the fitted linear trend between the fit centroid and target."""
    maps = np.asarray(maps, dtype=float)
    dates = pd.DatetimeIndex(dates)
    design = nuisance_design(dates)
    coef = np.linalg.lstsq(design, maps.reshape(len(maps), -1), rcond=None)[0]
    t = (pd.Timestamp(target) - pd.Timestamp('2003-01-01', tz='UTC')).total_seconds() / 86400.0 / 365.25
    offset = (coef[1] * (t - design[:, 1].mean())).reshape(maps.shape[1:])
    return dict(mean=float(offset.mean()), std=float(offset.std()))


def endpoint_terms(values):
    """The issued six-month and twelve-month endpoint residuals."""
    values = np.asarray(values, dtype=float)
    return residual(values[-6:], 6)[-1], residual(values, 12)[-1]


def bound_width(values):
    """Median two-sided 95% span, matching the frozen calibration convention."""
    return float(np.nanmedian(2.0 * ndtri(0.95) * np.nanstd(values, axis=0, ddof=1)))


def four_way_cells(score):
    score = np.asarray(score, dtype=float)
    return int(np.count_nonzero(np.isfinite(score) & (score != 0)))


def station_alarm_count(score, sites, lat, lon):
    score = np.asarray(score, dtype=float)
    points = xyz(np.asarray(lon), np.asarray(lat))
    total = 0
    for site in sites:
        if site.get('covered') is False:
            continue
        j = int(np.argmin(np.linalg.norm(points - np.asarray(site['center_xyz']), axis=1)))
        if np.isfinite(score[j]) and score[j] != 0:
            total += 1
    return total


def score_matches(stored, computed, tol=1e-9):
    """Exact agreement, with None and NaN treated as the same missing score."""
    if set(stored) != set(computed):
        return False
    for key, value in stored.items():
        other = computed[key]
        if value is None or other is None:
            if value is not other:
                return False
        elif abs(float(value) - float(other)) > tol:
            return False
    return True


def head_blob_sha(relative):
    """SHA-256 of the exact HEAD blob, so a later worktree edit cannot pass as locked."""
    try:
        blob = subprocess.run(['git', 'show', 'HEAD:' + relative], capture_output=True,
                              check=True, cwd=Path(__file__).resolve().parents[2]).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return hashlib.sha256(blob).hexdigest()


def load_issue(path):
    issue = json.loads(Path(path).read_text(encoding='utf8'))
    if len(issue['sites']) != 103:
        raise ValueError('Frozen issue does not carry 103 fixed sites')
    if issue['prefix_calendar_months'][-1] != issue['observation_month']:
        raise ValueError('Prefix does not end at the observation month')
    return issue


def training_frames(train):
    rows = [json.loads(line) for line in (NATIVE / 'complete.jsonl').read_text().splitlines()]
    frames = []
    for key in train.key:
        frames.append([next(r for r in rows if r['window_id'] == key and r['source'] == source)
                       for source in SOURCES])
    return frames, rows


def current_frames(shadow, issue, rows):
    """The exact fields the scorer selected: archived native rows plus the new 2026 runs."""
    extra = {}
    for path in sorted((shadow / 'runs/2026-12/runs').glob('*/*/verification.json')):
        row = json.loads(path.read_text())
        row['fields'] = str(path.with_name('fields.npz'))
        extra[(row['month'], row['source'])] = row
    frames = []
    for month in issue['prefix_calendar_months']:
        group = []
        for source in SOURCES:
            if (month, source) in extra:
                group.append(extra[(month, source)])
                continue
            candidates = [r for r in rows if r['month'] == month and r['source'] == source]
            if not candidates:
                raise ValueError(f'No field output for {month} {source}')
            group.append(sorted(candidates, key=lambda r: (r['observed_end_exclusive'], r['window_id']))[-1])
        frames.append((month, group, all((month, source) in extra for source in SOURCES)))
    return frames


def four_maps(group):
    values = []
    lat = lon = None
    for row in group:
        if sha(row['fields']) != row['fields_sha256']:
            raise ValueError('Archived tensor field digest changed')
        value, lat, lon = grid_field(row['fields'])
        values.append(value)
    a, b, ocean_a, ocean_b = values
    return np.stack((a, b, a + ocean_a, b + ocean_b)), lat, lon


def ensure_origin(root, source, row, exe):
    """Synthesize the zero-difference origin map once, from an archived product."""
    run = root / 'origin_runs' / source
    fields = run / 'fields.npz'
    if fields.exists():
        return fields
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    name = row['archive_member']
    raw = BASE / 'gravity_broad_v1/isdc_products' / name
    parsed, coefficients = native_coefficients(name, gzip.decompress(raw.read_bytes()).decode('utf8'))
    source_file = run / 'coefficients.txt'
    np.savetxt(source_file, coefficients, fmt=['%d', '%d', '%.17e', '%.17e'])
    parsed = dict(parsed, coefficients_path=str(source_file), input_sha256=sha(source_file),
                  window_id='origin2018')
    produced = synthesize(run, exe, parsed)
    shutil.copyfile(produced['fields'], fields)
    return fields


def main(issue_path, out, counterfactual=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    issue = load_issue(issue_path)
    panel = {row['station']: row for row in json.loads((BASE / 'gravity_broad_v1/panel/stations.json').read_text())}
    sites = [dict(row, center_xyz=panel[row['station']]['center_xyz']) for row in issue['sites']]
    train = pd.read_csv(FROZEN / 'months.csv').iloc[:40]
    with np.load(FROZEN / 'maps.npz', allow_pickle=False) as frozen:
        limits = frozen['bounds']
        ref_lat, ref_lon = frozen['lat'], frozen['lon']
    frames, native_rows = training_frames(train)
    train_maps = np.stack([four_maps(group)[0] for group in frames])
    train_dates = pd.DatetimeIndex(pd.to_datetime(train.end, utc=True))
    design = nuisance_design(train_dates)
    coef = np.linalg.lstsq(design, train_maps.reshape(len(train_maps), -1), rcond=None)[0]
    shape = train_maps.shape[1:]

    prefix = current_frames(SHADOW, issue, native_rows)
    values = np.full((12, *shape), np.nan)
    for i, (month, group, _) in enumerate(prefix):
        maps, lat, lon = four_maps(group)
        if not (np.array_equal(lat, ref_lat) and np.array_equal(lon, ref_lon)):
            raise ValueError('Issue grid differs from the frozen grid')
        t = pd.Timestamp(max(row['observed_end_exclusive'] for row in group))
        seasonal = (nuisance_design(pd.DatetimeIndex([t])) @ coef).reshape(shape)
        values[i] = maps - seasonal
    score = agree(combine(*endpoint_terms(values), *limits))

    stored = {site['station']: site['score_mE'] for site in issue['sites']}
    computed = {}
    for site in sites:
        j = int(np.argmin(np.linalg.norm(xyz(ref_lon, ref_lat) - np.asarray(site['center_xyz']), axis=1)))
        computed[site['station']] = float(score[j]) if np.isfinite(score[j]) else None
    if not score_matches(stored, computed):
        bad = [key for key in stored if not score_matches({key: stored[key]}, {key: computed[key]})]
        raise AssertionError(f'Reconstruction does not reproduce the frozen issue: {bad[:5]}')
    reproduced = len(stored)

    r6, r12 = endpoint_terms(values)
    a6_beyond = int(np.count_nonzero(((r6 > limits[1]).all(axis=0)) | ((r6 < limits[0]).all(axis=0))))
    a12_beyond = int(np.count_nonzero(((r12 > limits[3]).all(axis=0)) | ((r12 < limits[2]).all(axis=0))))
    map_corr = float(np.min(np.corrcoef(r12)))
    sign4 = float(np.mean(np.abs(np.sign(r12).sum(axis=0)) == 4))

    hist = train_maps[[train.month.tolist().index(m) for m in (train.month.iloc[0], train.month.iloc[-1])]]
    hist_stats = series_stats(hist)
    recent_stats = series_stats(np.stack([four_maps(group)[0] for _, group, _ in prefix[-9:]]))
    archive_stats = series_stats(np.stack([four_maps(group)[0] for _, group, _ in prefix[:3]]))
    first_synthetic = next(i for i, row in enumerate(prefix) if row[2])
    boundary = np.stack([four_maps(prefix[first_synthetic - 1][1])[0],
                         four_maps(prefix[first_synthetic][1])[0]])

    # Sensitivity of the 2025 residuals to each nuisance column set.
    variants = {}
    for label, columns in (('intercept', [0]), ('intercept_trend', [0, 1]), ('full', list(range(8)))):
        sub = design[:, columns]
        fit = np.linalg.lstsq(sub, train_maps.reshape(len(train_maps), -1), rcond=None)[0]
        residuals = {'2025': [], '2026': []}
        for month, group, _ in prefix[:3] + prefix[-2:]:
            t = pd.Timestamp(max(row['observed_end_exclusive'] for row in group))
            prediction = (nuisance_design(pd.DatetimeIndex([t]))[:, columns] @ fit).reshape(shape)
            bucket = '2025' if month < '2026-01' else '2026'
            residuals[bucket].append(float((four_maps(group)[0] - prediction).std()))
        variants[label] = {f'residual_std_{key}': [round(x, 3) for x in value]
                           for key, value in residuals.items()}

    residuals = (train_maps.reshape(len(train_maps), -1) - design @ coef).reshape(train_maps.shape)
    calendar = pd.date_range(train.month.iloc[0] + '-01', train.month.iloc[-1] + '-01',
                             freq='MS', tz='UTC')
    series = np.full((len(calendar), *shape), np.nan)
    series[calendar.get_indexer(pd.to_datetime(pd.Series(train.month.tolist()) + '-01', utc=True))] = residuals
    centered = dict(width_6m=bound_width(residual(series, 6)[3:len(calendar) - 2]),
                    width_12m=bound_width(residual(series, 12)[6:len(calendar) - 5]))
    trailing_6 = np.stack([series[i] - np.nanmean(series[i - 5:i + 1], axis=0) for i in range(5, len(calendar))])
    trailing_12 = np.stack([series[i] - np.nanmean(series[i - 11:i + 1], axis=0) for i in range(11, len(calendar))])
    trailing = dict(width_6m=bound_width(trailing_6), width_12m=bound_width(trailing_12))
    observed_months = set(train.month.tolist())
    gaps = {}
    for width in (6, 12):
        count = 0
        for i in range(width // 2, len(calendar) - width // 2 + 1):
            start = max(0, min(i - width // 2, len(calendar) - width))
            if any(d.strftime('%Y-%m') not in observed_months for d in calendar[start:start + width]):
                count += 1
        gaps[f'{width}m'] = count

    report = dict(
        status='Outcome-blind audit only; no earthquake outcome, issue or live artifact touched',
        issue=dict(path=str(issue_path), sha256=sha(issue_path), issued_at=issue['issued_at'],
                   window_ends=issue['window_ends'], observation_month=issue['observation_month'],
                   stored_alarm_count=issue['alarm_count'], stored_covered=issue['covered_sites'],
                   protocol_sha256=issue['locked_protocol_sha256'],
                   protocol_head_blob_sha256=head_blob_sha('docs/gravity-shadow-v1.md'),
                   scorer_sha256=issue['scorer_sha256']),
        provenance=dict(inputs=len(issue['inputs']), prefix_months=len(issue['prefix_calendar_months']),
                        missing_prefix_months=12 - len({i['month'] for i in issue['inputs']}),
                        observation_end=issue['observation_end'],
                        native_fields_manifest_sha256=sha(NATIVE / 'complete.jsonl'),
                        frozen_calibration_sha256=sha(FROZEN / 'maps.npz'),
                        catalog_panel_sha256=sha(BASE / 'gravity_broad_v1/panel/catalog.parquet')),
        reconstruction=dict(matched_stations=reproduced, expected_stations=len(issue['sites']),
                            four_way_cells=four_way_cells(score), grid_cells=int(np.isfinite(score).sum()),
                            station_alarms=station_alarm_count(score, sites, ref_lat, ref_lon)),
        endpoint=dict(r6_std_mE=round(float(r6.std()), 3), r12_std_mE=round(float(r12.std()), 3),
                      r6_beyond_bounds_cells=a6_beyond, r12_beyond_bounds_cells=a12_beyond,
                      four_way_cells=four_way_cells(score),
                      map_correlation_min=round(map_corr, 6),
                      identical_sign_fraction=round(sign4, 6),
                      frozen_bound_width_6m_mE=round(float(np.median(limits[1] - limits[0])), 3),
                      frozen_bound_width_12m_mE=round(float(np.median(limits[3] - limits[2])), 3)),
        scale=dict(historical=hist_stats, archive_2025=archive_stats, recent=recent_stats,
                   historical_months=[train.month.iloc[0], train.month.iloc[-1]],
                   archive_2025_months=issue['prefix_calendar_months'][:3],
                   recent_months='2026-01..2026-09',
                   boundary_step=dict(from_month=prefix[first_synthetic - 1][0],
                                      to_month=prefix[first_synthetic][0],
                                      mean_mE=round(float(boundary[1].mean() - boundary[0].mean()), 6),
                                      std_mE=round(float(np.std(boundary[1] - boundary[0])), 6),
                                      cell_max_abs_mE=round(float(np.max(np.abs(boundary[1] - boundary[0]))), 6))),
        nuisance=dict(intercept_mean_mE=round(float(coef[0].mean()), 3),
                      intercept_std_mE=round(float(coef[0].std()), 3),
                      trend_mean_mE_per_year=round(float(coef[1].mean()), 3),
                      trend_std_mE_per_year=round(float(coef[1].std()), 3),
                      trend_offset_at_2026_09_mE=trend_extrapolation(train_maps, train_dates,
                                                                     pd.Timestamp('2026-09-15', tz='UTC')),
                      seasonal_std_mE=[round(float(coef[k].std()), 3) for k in range(2, 8)],
                      residual_std_by_columns=variants),
        calibration=dict(centered=centered, trailing=trailing),
        missingness=dict(calendar_slots=int(len(calendar)), observed_months=int(len(train)),
                         absent_months=int(len(calendar) - len(train)),
                         absent_calendar_months=[d.strftime('%Y-%m') for d in calendar
                                                 if d.strftime('%Y-%m') not in train.month.tolist()],
                         prefix_nan_cells=int(np.isnan(values).sum()),
                         prefix_missing_months=int(np.isnan(values).all(axis=(1, 2)).sum()),
                         calibration_spans_with_gap=gaps),
        equal_alert_budget=dict(budget=int(issue['alarm_count']), covered=int(issue['covered_sites']),
                                fraction=round(issue['alarm_count'] / issue['covered_sites'], 4),
                                tie=equal_budget(sites, issue['alarm_count'])['tie']),
    )

    if counterfactual:
        exe = (NATIVE / 'engine/gradient.exe').resolve()
        if sha(exe) != json.loads((NATIVE / 'plan.json').read_text())['engine_sha256']:
            raise ValueError('Engine changed since the archive was built')
        origin_root = out / 'counterfactual'
        origins = {}
        origin_manifest = {}
        for source in SOURCES:
            first = min((r for r in native_rows if r['source'] == source), key=lambda r: r['observed_start'])
            fields = ensure_origin(origin_root, source, first, exe)
            origins[source] = grid_field(fields)[0]
            coefficients = origin_root / 'origin_runs' / source / 'coefficients.txt'
            origin_manifest[source] = dict(product=first['archive_member'],
                                           coefficients=str(coefficients),
                                           coefficients_sha256=sha(coefficients),
                                           fields=str(fields), fields_sha256=sha(fields))

        def aligned(month, group, synthetic=False):
            values = [grid_field(row['fields'])[0] for row in group]
            if not synthetic:
                if month == train.month.iloc[0]:
                    return np.zeros((4, len(values[0])))
                values = [value - origins[source] for value, source in zip(values, SOURCES)]
            a, b, ocean_a, ocean_b = values
            return np.stack((a, b, a + ocean_a, b + ocean_b))

        aligned_train = np.stack([aligned(month, group) for month, group in zip(train.month.tolist(), frames)])
        coef_a = np.linalg.lstsq(design, aligned_train.reshape(len(aligned_train), -1), rcond=None)[0]
        res_a = (aligned_train.reshape(len(aligned_train), -1) - design @ coef_a).reshape(aligned_train.shape)
        series_a = np.full((len(calendar), *shape), np.nan)
        series_a[calendar.get_indexer(pd.to_datetime(pd.Series(train.month.tolist()) + '-01', utc=True))] = res_a
        limits_a = []
        for width in (6, 12):
            ref = residual(series_a, width)[width // 2:len(calendar) - width // 2 + 1]
            mu, sd = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0, ddof=1)
            limits_a.extend([mu - ndtri(0.95) * sd, mu + ndtri(0.95) * sd])
        aligned_prefix = np.stack([aligned(month, group, synthetic) for month, group, synthetic in prefix])
        a6, a12 = endpoint_terms(aligned_prefix)
        cf = agree(combine(a6, a12, *limits_a))
        cf_frozen = agree(combine(a6, a12, *limits))
        report['counterfactual'] = dict(
            method='Every month re-referenced to the 2018-06 origin with the archived engine; nuisance and bounds refit.',
            honest_bound_width_6m_mE=round(float(np.median(limits_a[1] - limits_a[0])), 4),
            honest_bound_width_12m_mE=round(float(np.median(limits_a[3] - limits_a[2])), 4),
            four_way_cells=four_way_cells(cf), grid_cells=int(np.isfinite(cf).sum()),
            station_alarms=station_alarm_count(cf, sites, ref_lat, ref_lon),
            four_way_cells_with_frozen_bounds=four_way_cells(cf_frozen),
            station_alarms_with_frozen_bounds=station_alarm_count(cf_frozen, sites, ref_lat, ref_lon),
            r6_std_mE=round(float(a6.std()), 4), r12_std_mE=round(float(a12.std()), 4),
            engine_sha256=sha(exe), input_manifest=origin_manifest)

    path = out / 'audit.json'
    with path.open('w', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report['reconstruction'], indent=2))
    print('Saved', path, 'SHA-256', sha(path))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issue', type=Path, default=DEFAULT_ISSUE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--no-counterfactual', action='store_true')
    args = parser.parse_args()
    main(args.issue, args.out, counterfactual=not args.no_counterfactual)
