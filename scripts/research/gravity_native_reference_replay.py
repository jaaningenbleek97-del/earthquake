"""Replay the historical broad GRACE detector on a correctly referenced native archive.

Rebuilds the four native coefficient streams (CSR/GFZ GSM and GAD) from the bytes
already archived under ``gravity_broad_v1/isdc_products`` using the fixed, non-mutating
origin subtraction in ``gravity_broad_fields.native_plan``, re-synthesizes both the
1200 km and 1400 km tensors with the archived engine whose SHA-256 is recorded in the
historical ``native_fields/plan.json``, and then re-runs the exact historical
``gravity_broad_score`` geometry (panel, dates, lags, horizons, masks, arms) on the
staged panel plus the unchanged historical GRGS/CSR fields.

Research only.  Everything is written under a fresh output root; the historical
``gravity_broad_v1`` tree, the frozen shadow issue, models, cards and ledger are only
read.  No network access and no downloads.

Stages
------
stage       copy the unchanged panel, stage the archived engine, write the global-field
            manifest (paths + digests only, no duplicated arrays) and input receipts.
synthesize  rebuild native coefficients and both tensor scales for all four streams,
            after an engine-fidelity replay of the historical origin month.
score       run the historical scoring protocol on the rebuilt fields.
verify      run ``gravity_broad_verify.py`` as an independent process.
audit       re-derive the byte/CMR timestamp table and apply it to the new forecasts.
compare     old-vs-new integrity control, regime deltas and feature-scale receipts.

Run each stage as ``.venv/Scripts/python.exe scripts/research/gravity_native_reference_replay.py
<stage> --out data/eval/research/gravity_native_reference_v2/historical_rebuild_v1``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from gravity_broad_fields import BROAD, DEGREE, native_plan, sha, synthesize  # noqa: E402
import gravity_broad_score as S  # noqa: E402

GIB = 2 ** 30
MIN_FREE = 25 * GIB
SOURCES = ('csr_fo', 'gfz_fo', 'csr_fo_ocean', 'gfz_fo_ocean')
PRIMARY = 'lag60_post180_7.5_90'
FORECAST_AREAS = ('original_grace', 'follow_on', 'nz_transfer')


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def record_stage(out: Path, name: str, payload) -> None:
    """Append the stage's structured transcript under the new output root."""
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    (out / 'logs' / f'{name}.log').write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)


def check_free(path: Path) -> dict:
    usage = shutil.disk_usage(path)
    if usage.free < MIN_FREE:
        raise RuntimeError(f'Refusing to run with {usage.free/GIB:.1f} GiB free (<25 GiB)')
    return dict(free_gib=round(usage.free / GIB, 2), total_gib=round(usage.total / GIB, 2))


def git_state() -> dict:
    def git(*args):
        p = subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return dict(head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                dirty=[line for line in (git('status', '--porcelain') or '').splitlines() if line])


# --------------------------------------------------------------------------- stage
def stage(out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f'Output root already exists: {out}')
    out.mkdir(parents=True)
    (out / 'logs').mkdir()
    free = check_free(out)
    panel = out / 'panel'
    panel.mkdir()
    copied = {}
    for name in ('stations.json', 'catalog.parquet', 'coverage.json'):
        src, dst = BROAD / 'panel' / name, panel / name
        shutil.copy2(src, dst)
        if sha(src) != sha(dst):
            raise ValueError(f'Panel copy digest mismatch: {name}')
        copied[name] = dict(sha256=sha(dst), bytes=dst.stat().st_size, source=str(src))

    old_native = BROAD / 'native_fields'
    old_plan = json.loads((old_native / 'plan.json').read_text(encoding='utf-8'))
    engine_sha = old_plan['engine_sha256']
    engine_dst = out / 'native_fields' / 'engine'
    shutil.copytree(old_native / 'engine', engine_dst)
    staged_engine_sha = sha(engine_dst / 'gradient.exe')
    if staged_engine_sha != engine_sha:
        raise ValueError('Archived engine does not match the historical plan engine hash')

    glob = BROAD / 'global_fields'
    plan = json.loads((glob / 'plan.json').read_text(encoding='utf-8'))
    records = read_jsonl(glob / 'complete.jsonl')
    if len(records) != plan['n']:
        raise ValueError('Historical global field extraction is incomplete')
    for row in records:
        path = Path(row['fields'])
        if not path.is_file() or sha(path) != row['fields_sha256']:
            raise ValueError(f'Historical global field digest mismatch: {path}')
        row['fields_rel'] = path.resolve().relative_to(REPO).as_posix()
    manifest = dict(
        note='Paths and digests only; arrays stay in the untouched gravity_broad_v1 tree.',
        source_folder=str(glob), plan_path=str(glob / 'plan.json'), plan_sha256=sha(glob / 'plan.json'),
        complete_path=str(glob / 'complete.jsonl'), complete_sha256=sha(glob / 'complete.jsonl'),
        n=len(records), engine_sha256=plan.get('engine_sha256'), records=records)
    write_json(out / 'global_fields_manifest.json', manifest)

    inputs: dict = dict(created_at=now(), git=git_state(), free_disk=free,
                  python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                  panel=copied,
                  historical_native_plan=dict(path=str(old_native / 'plan.json'), sha256=sha(old_native / 'plan.json'),
                                              engine_sha256=engine_sha, n=old_plan['n']),
                  historical_complete_sha256=sha(old_native / 'complete.jsonl'),
                  staged_engine=dict(sha256=staged_engine_sha, bytes=(engine_dst / 'gradient.exe').stat().st_size,
                                     source=str(old_native / 'engine' / 'gradient.exe')),
                  products=dict(folder=str(BROAD / 'isdc_products'),
                                manifest_sha256=sha(BROAD / 'isdc_products' / 'download_manifest.jsonl')),
                  cpc_soilw=dict(path=str(BROAD / 'isdc_products' / 'cpc_soilw_full.nc'),
                                 sha256=sha(BROAD / 'isdc_products' / 'cpc_soilw_full.nc'),
                                 mode='read-only existing input path'),
                  frozen_shadow_issue=dict(path='data/eval/research/gravity_shadow_v1/issues/2026-12.json',
                                           sha256=sha(REPO / 'data/eval/research/gravity_shadow_v1/issues/2026-12.json')),
                  scope='Research replay; retrospective; no downloads, cards, ledger, model or schedule touched.')
    write_json(out / 'receipts' / 'inputs.json', inputs)
    record_stage(out, 'stage', dict(stage='stage', out=str(out), panel=len(copied),
                                    engine_sha256=staged_engine_sha, global_records=len(records),
                                    frozen_shadow_issue_sha256=inputs['frozen_shadow_issue']['sha256'], **free))
    return inputs


# ---------------------------------------------------------------------- synthesize
def synthesize_stage(out: Path, workers: int) -> dict:
    free = check_free(out)
    old_native = BROAD / 'native_fields'
    old_plan = json.loads((old_native / 'plan.json').read_text(encoding='utf-8'))
    old_complete = {(row['source'], row['window_id']): row
                    for row in read_jsonl(old_native / 'complete.jsonl')}
    old_by = {(row['source'], row['window_id']): row for row in old_plan['records']}
    engine = out / 'native_fields' / 'engine' / 'gradient.exe'
    if sha(engine) != old_plan['engine_sha256']:
        raise ValueError('Staged engine changed')

    nf = out / 'native_fields'
    if (nf / 'plan.json').exists() and (nf / 'complete.jsonl').exists():
        raise FileExistsError('Native field stage already published; refuse to overwrite')
    # An earlier attempt stopped mid-stage: drop the unpublished derivations and
    # re-derive them from the immutable archived products.
    for name in ('native_inputs', 'plan.json', 'complete.jsonl'):
        target = nf / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    plan = native_plan(nf, BROAD / 'isdc_products')

    same, changed, origin_rows, expected_origin = [], [], {}, {}
    for source in SOURCES:
        expected_origin[source] = min((r for r in old_plan['records'] if r['source'] == source),
                                      key=lambda r: r['observed_start'])
    for row in plan:
        key = (row['source'], row['window_id'])
        if key not in old_by:
            raise ValueError(f'Unexpected new window {key}')
        old = old_by[key]
        if row['input_sha256'] == old['input_sha256']:
            same.append(dict(source=row['source'], window_id=row['window_id'], month=row['month'],
                             sha256=row['input_sha256']))
            origin_rows[row['source']] = row
        else:
            changed.append(dict(source=row['source'], window_id=row['window_id'], month=row['month'],
                                old_sha256=old['input_sha256'], new_sha256=row['input_sha256']))
    for source in SOURCES:
        want = expected_origin[source]
        got = origin_rows.get(source)
        if got is None or got['window_id'] != want['window_id'] or got['input_sha256'] != want['input_sha256']:
            raise ValueError(f'Origin month is not byte-identical for {source}')
        # The origin month must difference to an all-zero coefficient block.
        block = np.loadtxt(got['coefficients_path'])
        if np.abs(block[:, 2:]).max() != 0.0:
            raise ValueError(f'Origin block is not exactly zero for {source}')

    reference = dict(historical_plan=str(old_native / 'plan.json'), historical_plan_sha256=sha(old_native / 'plan.json'),
                     engine_sha256=old_plan['engine_sha256'], engine_source=str(old_native / 'engine' / 'gradient.exe'),
                     reference='Archived engine reused byte-for-byte; verified against the historical plan hash.')
    write_json(nf / 'plan.json', dict(n=len(plan), grid_degrees=5, degree=DEGREE,
                                      engine_sha256=old_plan['engine_sha256'], reference=reference, records=plan))

    # Engine fidelity: replay the historical origin-month inputs through the archived
    # engine and require the tensor fields to reproduce the historical bytes.
    replay_root = out / 'audit' / 'engine_replay'
    if replay_root.exists():
        shutil.rmtree(replay_root)
    replay_root.mkdir(parents=True)
    fidelity = {}
    for source in SOURCES:
        old = expected_origin[source]
        old_rec = old_complete[(old['source'], old['window_id'])]
        rec = synthesize(replay_root, engine.resolve(), old)
        with np.load(old_rec['fields'], allow_pickle=False) as a, \
                np.load(rec['fields'], allow_pickle=False) as b:
            equal = {k: bool(np.array_equal(a[k], b[k])) for k in ('horizontal', 'lat', 'lon', 'scales')}
        fidelity[source] = dict(window_id=old['window_id'], bytes_equal=rec['fields_sha256'] == old_rec['fields_sha256'],
                                arrays_equal=equal, old_fields_sha256=old_rec['fields_sha256'],
                                new_fields_sha256=rec['fields_sha256'], seconds=rec['seconds'])
        if not all(equal.values()):
            raise ValueError(f'Engine replay differs from the historical field for {source}')

    t0 = monotonic()
    per = []
    exe = engine.resolve()
    with ThreadPoolExecutor(max_workers=workers) as pool, (nf / 'complete.jsonl').open('x', encoding='utf-8') as fh:
        for n, rec in enumerate(pool.map(lambda r: synthesize(nf, exe, r), plan), 1):
            fh.write(json.dumps(rec) + '\n')
            fh.flush()
            per.append(dict(source=rec['source'], month=rec['month'], seconds=rec['seconds']))
            if n % 20 == 0 or n == len(plan):
                print(n, rec['source'], rec['month'], round(rec['seconds'], 2), flush=True)
    elapsed = monotonic() - t0
    complete = read_jsonl(nf / 'complete.jsonl')
    if len(complete) != len(plan):
        raise ValueError('Incomplete native field synthesis')
    df = pd.DataFrame(per)
    stats = dict(products=len(plan), maps=2 * len(plan), elapsed_seconds=round(elapsed, 2),
                 median_seconds=float(df.seconds.median()), min_seconds=float(df.seconds.min()),
                 max_seconds=float(df.seconds.max()),
                 by_source={s: dict(count=int((df.source == s).sum()), seconds=round(float(df[df.source == s].seconds.sum()), 2))
                            for s in SOURCES})
    receipt = dict(stage='synthesize', completed_at=now(), free_disk=free, plan_sha256=sha(nf / 'plan.json'),
                   complete_sha256=sha(nf / 'complete.jsonl'), unchanged_origin=len(same),
                   changed_later_months=len(changed), fidelity=fidelity, timing=stats,
                   plan_delta=dict(unchanged=identical_preview(same), changed=len(changed)))
    write_json(out / 'receipts' / 'synthesize.json', receipt)
    record_stage(out, 'synthesize', receipt)
    return receipt


def identical_preview(rows):
    return rows


# --------------------------------------------------------------------------- score
def read_manifest(path: Path, sites):
    manifest = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for r in manifest['records']:
        if sha(r['fields']) != r['fields_sha256']:
            raise ValueError(f'Global field digest mismatch: {r["fields"]}')
        with np.load(r['fields'], allow_pickle=False) as f:
            readings = S.measure(f['lat'], f['lon'], f['horizontal'][0], sites) * 1000.
        rows.append(pd.DataFrame(readings, columns=S.NAMES).assign(
            source=r['source'], station=[s['station'] for s in sites], month=r['month'],
            start=pd.Timestamp(r['observed_start']), end=pd.Timestamp(r['observed_end_exclusive']),
            window_id=r['window_id']))
    table = pd.concat(rows, ignore_index=True)
    if table.duplicated(['source', 'station', 'window_id']).any():
        raise ValueError('Duplicate global field window')
    return table


def score_stage(out: Path) -> dict:
    free = check_free(out)
    sites = json.loads((out / 'panel' / 'stations.json').read_text(encoding='utf-8'))
    ev = pd.read_parquet(out / 'panel' / 'catalog.parquet')
    hist = read_manifest(out / 'global_fields_manifest.json', sites)
    native = S.read_fields([out / 'native_fields'], sites)
    raw = pd.concat([hist, native], ignore_index=True)
    if raw.duplicated(['source', 'station', 'window_id']).any():
        raise ValueError('Duplicate field window across roots')

    old_report = json.loads((BROAD / 'forecast_v2' / 'forecast_results.json').read_text(encoding='utf-8'))
    fc = out / 'forecast'
    fc.mkdir()
    raw.to_parquet(fc / 'gravity_feature_raw.parquet', index=False)

    parts = []
    for c, g in raw.groupby('source'):
        cutoff = '2008-01-01' if c in ('grgs', 'csr') else '2021-01-01'
        parts.append(S.standardize(g, S.NAMES, cutoff))
    norm = pd.concat(parts, ignore_index=True)
    hist_grid = S.date_grid('2008-01-01', '2016-05-01')
    fo_grid = S.date_grid('2019-01-01', '2026-01-01')
    regions = pd.DataFrame(sites)[['station', 'nz']]
    results = {}
    t0 = monotonic()
    for lag, post in ((60, 180), (90, 180), (60, 0)):
        h = S.combined(norm, ('grgs', 'csr'), hist_grid, lag).merge(regions, on='station', validate='many_to_one')
        f = S.combined(norm, ('csr_fo', 'gfz_fo'), fo_grid, lag).merge(regions, on='station', validate='many_to_one')
        k = f'lag{lag}_post{post}'
        for mag, hor in (S.HORIZONS if (lag, post) == (60, 180) else S.HORIZONS[:1]):
            results[f'{k}_{mag}_{hor}'] = S.transfer_fit(h, f, sites, ev, fc, mag, hor, post, k)
        if (lag, post) == (60, 180):
            cpc = S.standardize(S.soil_series(BROAD / 'isdc_products/cpc_soilw_full.nc', sites), ['soil'], '2021-01-01')
            soil = S.asof_panel(cpc, fo_grid, 60, 45)[['station', 'issue', 'soil']]
            ocean = S.combined(norm, ('csr_fo_ocean', 'gfz_fo_ocean'), fo_grid, 60)[['station', 'issue', 'signed']].rename(columns={'signed': 'ocean'})
            ctl = S.control_transfer(f, soil.merge(ocean, on=['station', 'issue'], validate='one_to_one'),
                                     fc, sites, ev)
            ctl = ctl[S.masks(ctl, '2026-02-01', '2022-01-01') & ~ctl.nz & ctl.control_ready]
            hc = S.sensitivity_labels(h.assign(signed_clean=h.signed), sites, ev, 90, 7.5, 180)
            tr = hc[S.masks(hc, pd.Timestamp('2013-01-01', tz='UTC') - pd.Timedelta(days=90), '2008-01-01') & ~hc.nz]
            results['matched_cpc_gad_sensitivity'] = S.fit_arms(
                tr, ctl, fc / 'matched_cpc_gad.parquet',
                {'catalog': [], 'signed': ['signed'], 'signed_clean': ['signed_clean']})
    elapsed = monotonic() - t0

    integrity = integrity_control(results, old_report)
    report = dict(
        kind='Retrospective replay; assumed gravity and catalog availability, reprocessed releases',
        replay=dict(
            root=str(out), completed_at=now(),
            native_archive='Rebuilt with the fixed non-mutating origin subtraction from the archived ISDC bytes; '
                           'archived engine reused byte-for-byte.',
            scope='Research only. Previously explored years 2008-2016 and 2022-2026 stay retrospective; '
                  'the 60/90-day availability offsets are assumed latencies, not first-publication dates.',
            changed_inputs='Only the four native GSM/GAD coefficient streams change; panel and historical '
                           'GRGS/CSR fields are byte-identical copies of gravity_broad_v1.',
            integrity_control=integrity),
        protocol=old_report['protocol'], results=results)
    write_json(fc / 'forecast_results.json', report)
    receipt = dict(stage='score', completed_at=now(), free_disk=free, elapsed_seconds=round(elapsed, 2),
                   raw_rows=int(len(raw)), field_sources=sorted(raw.source.unique().tolist()),
                   feature_raw_sha256=sha(fc / 'gravity_feature_raw.parquet'),
                   forecast_results_sha256=sha(fc / 'forecast_results.json'),
                   integrity_control=integrity,
                   result_keys={k: row.get('rows') for k, row in results.items()})
    write_json(out / 'receipts' / 'score.json', receipt)
    record_stage(out, 'score', dict(stage='score', elapsed=receipt['elapsed_seconds'], rows=receipt['raw_rows'],
                                    integrity=integrity))
    return receipt


def integrity_control(results, old_report) -> dict:
    old = old_report['results']
    out = {}
    for key in results:
        if key not in old:
            continue
        areas = {'controls': results[key]} if key.startswith('matched') else results[key]
        old_areas = {'controls': old[key]} if key.startswith('matched') else old[key]
        for area, row in areas.items():
            if area not in old_areas:
                continue
            if area == 'original_grace':
                out.setdefault('original_grace', {})[key] = arm_deltas(row, old_areas[area])
    return out


def arm_deltas(new_row, old_row) -> dict:
    if not new_row.get('arms') or not old_row.get('arms'):
        return dict(skipped='no fitted arms on one side')
    delta = {}
    for arm in set(new_row['arms']) & set(old_row['arms']):
        a, b = new_row['arms'][arm], old_row['arms'][arm]
        same_alert = a['equal_false_alarm_diagnostic'] == b['equal_false_alarm_diagnostic']
        delta[arm] = dict(
            max_metric_diff=max(abs(a[k] - b[k]) for k in ('brier', 'log_loss', 'auroc') if a[k] is not None and b[k] is not None),
            alert_diagnostic_equal=same_alert,
            new=dict(log_loss=a['log_loss'], brier=a['brier'], auroc=a['auroc']),
            old=dict(log_loss=b['log_loss'], brier=b['brier'], auroc=b['auroc']))
    return dict(rows_equal=new_row.get('rows') == old_row.get('rows'),
                events_equal=new_row.get('events') == old_row.get('events'), arms=delta)


# -------------------------------------------------------------------------- verify
def verify_stage(out: Path) -> dict:
    fc, dest = out / 'forecast', out / 'verification'
    log = subprocess.run([sys.executable, str(HERE / 'gravity_broad_verify.py'),
                          '--forecast', str(fc), '--out', str(dest)],
                         cwd=REPO, capture_output=True, text=True, timeout=900)
    (out / 'logs' / 'verify.log').write_text(log.stdout + log.stderr, encoding='utf-8')
    if log.returncode != 0:
        raise RuntimeError('gravity_broad_verify.py failed; see logs/verify.log')
    report = json.loads((dest / 'verification.json').read_text(encoding='utf-8'))
    receipt = dict(stage='verify', completed_at=now(), returncode=log.returncode,
                   status=report['primary_replay'], output=str(dest),
                   verification_sha256=sha(dest / 'verification.json'))
    write_json(out / 'receipts' / 'verify.json', receipt)
    record_stage(out, 'verify', receipt)
    return receipt


# --------------------------------------------------------------------------- audit
def audit_stage(out: Path) -> dict:
    from gravity_exact_gate import read_archive

    exact = REPO / 'data/eval/research/gravity_exact_v1'
    rows = read_archive(BROAD / 'isdc_products', exact / 'raw')
    per = {c: [r for r in rows if r['centre'] == c] for c in ('CSR', 'GFZ')}
    grid = pd.date_range('2022-01-01', '2026-01-01', freq='MS', tz='UTC') + pd.Timedelta(days=14)
    checks = []
    for t in grid:
        row = dict(issue=t)
        for label in ('assumed', 'created', 'cmr'):
            products = [select_for(ls, t, label) for ls in per.values()]
            pair = all(products) and abs(products[0]['end'] - products[1]['end']) <= pd.Timedelta(days=7)
            row[label + '_paired'] = bool(pair)
            row[label + '_rejected'] = not pair
            for c, p in zip(per, products):
                row[label + '_' + c] = p['file'] if p else None
        checks.append(row)
    table = pd.DataFrame(checks)
    pred = pd.read_parquet(out / 'forecast' / f'lag60_post180_follow_on_7.5_90.parquet')

    def covered(col):
        w = pred[pred.issue.isin(table.loc[table[col], 'issue'])]
        return len({i for r in w.event_ids for i in r.split('|') if i})

    dest = out / 'audit'
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / 'vintage_products.csv', index=False)
    table.to_csv(dest / 'vintage_issue_dates.csv', index=False)

    existing = pd.read_csv(exact / 'vintage_products.csv')
    keys = ['file', 'created', 'cmr', 'cmr_content_match']
    ours = pd.read_csv(dest / 'vintage_products.csv')
    same_bytes = existing[keys].sort_values('file').reset_index(drop=True).equals(
        ours[keys].sort_values('file').reset_index(drop=True))
    gate = json.loads((exact / 'vintage_gate.json').read_text(encoding='utf-8'))
    report = dict(
        stage='audit', completed_at=now(),
        matcher_inputs=dict(products=str(BROAD / 'isdc_products'), cmr_metadata=str(exact / 'raw'),
                            forecast=str(out / 'forecast' / 'lag60_post180_follow_on_7.5_90.parquet')),
        matcher_needs='Product bytes plus CMR metadata only; neither the old nor the new field root is an input. '
                      'Only the exploratory event-overlap column is evaluated on the new forecast.',
        files=len(rows), sha512_matched=int(sum(r['cmr_content_match'] is True for r in rows)),
        files_by_centre={k: len(v) for k, v in per.items()},
        created_after_assumed_60_days=int(sum(r['created'] > r['assumed'] for r in rows)),
        checked_issue_dates=len(grid),
        paired_issue_dates={k: int(table[k + '_paired'].sum()) for k in ('assumed', 'created', 'cmr')},
        rejected_issue_dates={k: int(table[k + '_rejected'].sum()) for k in ('assumed', 'created', 'cmr')},
        previous_test_event_ids_on_paired_issue_dates={k: covered(k + '_paired') for k in ('assumed', 'created', 'cmr')},
        identical_to_existing_vintage_table=bool(same_bytes),
        historical_gate_counts=dict(files=gate['files'], sha512_matched=gate['sha512_matched'],
                                    created_after_assumed_60_days=gate['created_after_assumed_60_days'],
                                    paired_issue_dates=gate['paired_issue_dates'],
                                    previous_test_event_ids_on_paired_issue_dates=gate['previous_test_event_ids_on_paired_issue_dates']),
        notes=['Assumed timing is not archive evidence; header creation is only an optimistic bound.',
               'Checksum-matched CMR revision proves archive metadata at that revision, not first public availability.',
               'Rejections are issue dates whose assumed/header/CMR timing cannot be supported by the archived bytes.',
               'Event counts are timing overlap with the exploratory window set, not new alerts or a forecast score.'])
    write_json(dest / 'timing_audit.json', report)
    write_json(out / 'receipts' / 'audit.json', dict(sha256=sha(dest / 'timing_audit.json'), **report))
    record_stage(out, 'audit', report)
    return report


def select_for(records, issue, timing):
    available = [r for r in records if r[timing] is not None and r[timing] <= issue
                 and issue - pd.Timedelta(days=105) <= r['end'] <= issue]
    return max(available, key=lambda r: r['end'], default=None)


# ------------------------------------------------------------------------- compare
def compare_stage(out: Path) -> dict:
    old = json.loads((BROAD / 'forecast_v2' / 'forecast_results.json').read_text(encoding='utf-8'))
    new = json.loads((out / 'forecast' / 'forecast_results.json').read_text(encoding='utf-8'))
    ver = json.loads((out / 'verification' / 'verification.json').read_text(encoding='utf-8'))
    syn = json.loads((out / 'receipts' / 'synthesize.json').read_text(encoding='utf-8'))
    aud = json.loads((out / 'audit' / 'timing_audit.json').read_text(encoding='utf-8'))
    inputs = json.loads((out / 'receipts' / 'inputs.json').read_text(encoding='utf-8'))

    # Prediction-level integrity on the untouched anchor.
    pred_cmp = {}
    for area in FORECAST_AREAS:
        pa = pd.read_parquet(BROAD / 'forecast_v2' / f'lag60_post180_{area}_7.5_90.parquet')
        pb = pd.read_parquet(out / 'forecast' / f'lag60_post180_{area}_7.5_90.parquet')
        merged = pa.merge(pb, on=['station', 'issue'], suffixes=('_old', '_new'), validate='one_to_one')
        numeric = [c for c in merged.columns if c.endswith('_old') and c[:-4] + '_new' in merged.columns
                   and pd.api.types.is_numeric_dtype(merged[c])]

        def column_diff(name):
            a = merged[name].to_numpy()
            b = merged[name[:-4] + '_new'].to_numpy()
            if a.dtype == bool or b.dtype == bool:
                return 0.0 if (a == b).all() else 1.0
            return float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))

        diffs = {c[:-4]: column_diff(c) for c in numeric}
        pred_cmp[area] = dict(rows=len(merged), max_abs_prediction_diff=max(diffs.values()) if diffs else None,
                              per_column=diffs)

    # Feature-scale receipt: the static offset that the bug left in the old archive.
    def scale(path):
        d = pd.read_parquet(path)
        d = d[d.source.isin(SOURCES)]
        g = d.groupby('source').signed.agg(['mean', 'std']).round(6)
        return g.to_dict('index')
    old_scale = scale(BROAD / 'forecast_v2' / 'gravity_feature_raw.parquet')
    new_scale = scale(out / 'forecast' / 'gravity_feature_raw.parquet')

    def coefficient_scale(folder):
        plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
        out_rows = {}
        for source in SOURCES:
            rec = max((r for r in plan['records'] if r['source'] == source), key=lambda r: r['observed_start'])
            block = np.loadtxt(rec['coefficients_path'])
            out_rows[source] = dict(month=rec['month'], abs_c00=float(abs(block[0, 2])),
                                    abs_c20=float(abs(block[np.where((block[:, 0] == 2) & (block[:, 1] == 0))[0][0], 2])))
        return out_rows
    old_coef = coefficient_scale(BROAD / 'native_fields')
    new_coef = coefficient_scale(out / 'native_fields')

    deltas = {}
    for key, result in new['results'].items():
        if key not in old['results']:
            continue
        areas = {'controls': result} if key.startswith('matched') else result
        old_areas = {'controls': old['results'][key]} if key.startswith('matched') else old['results'][key]
        for area, row in areas.items():
            if area not in old_areas or not row.get('arms'):
                continue
            if area == 'original_grace':
                continue
            o = old_areas[area]
            if not o.get('arms'):
                continue
            deltas.setdefault(key, {})[area] = {
                arm: dict(old_log_loss=o['arms'][arm]['log_loss'], new_log_loss=row['arms'][arm]['log_loss'],
                          old_gain=o['arms'][arm]['log_loss_gain'], new_gain=row['arms'][arm]['log_loss_gain'],
                          old_brier=o['arms'][arm]['brier'], new_brier=row['arms'][arm]['brier'],
                          old_events=o['arms'][arm]['equal_false_alarm_diagnostic']['events_caught'],
                          new_events=row['arms'][arm]['equal_false_alarm_diagnostic']['events_caught'],
                          old_false=o['arms'][arm]['equal_false_alarm_diagnostic']['false_alert_windows'],
                          new_false=row['arms'][arm]['equal_false_alarm_diagnostic']['false_alert_windows'])
                for arm in set(row['arms']) & set(o['arms'])}

    frozen = sha(REPO / 'data/eval/research/gravity_shadow_v1/issues/2026-12.json')
    integrity = new['replay']['integrity_control']
    fitted = [v for v in integrity.get('original_grace', {}).values() if 'arms' in v]
    anchor_ok = bool(fitted) and all(
        v['rows_equal'] and v['events_equal'] and
        all(a['max_metric_diff'] < 1e-9 and a['alert_diagnostic_equal'] for a in v['arms'].values())
        for v in fitted)
    report = dict(
        stage='compare', completed_at=now(),
        integrity_control=dict(original_grace_anchor_matches=bool(anchor_ok), detail=integrity),
        prediction_level=pred_cmp,
        coefficient_scale=dict(old=old_coef, new=new_coef),
        native_feature_level=dict(old=old_scale, new=new_scale),
        follow_on_and_control_deltas=deltas,
        verification=dict(status=ver['primary_replay'], output=str(out / 'verification')),
        synthesis=syn['timing'], origin_bytes_unchanged=syn['unchanged_origin'], later_months_rebuilt=syn['changed_later_months'],
        vintage_audit={k: aud[k] for k in ('files', 'sha512_matched', 'paired_issue_dates', 'rejected_issue_dates',
                                           'previous_test_event_ids_on_paired_issue_dates',
                                           'identical_to_existing_vintage_table')},
        frozen_shadow_issue_sha256=frozen, frozen_shadow_issue_unchanged=frozen == inputs['frozen_shadow_issue']['sha256'],
        free_disk=check_free(out),
        labels=['Retrospective: all evaluated years were previously explored; no prospective claim.',
                'Assumed 60/90 day availability latencies, not first-publication timestamps.',
                'Research only; no model, card, ledger, schedule or frozen issue was modified.'])
    write_json(out / 'audit' / 'comparison.json', report)
    write_json(out / 'receipts' / 'compare.json', dict(sha256=sha(out / 'audit' / 'comparison.json'),
                                                       anchor_ok=bool(anchor_ok), frozen_ok=report['frozen_shadow_issue_unchanged']))
    record_stage(out, 'compare', report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('stage', 'synthesize', 'score', 'verify', 'audit', 'compare'))
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    a.out = a.out.resolve()
    # The imported research modules use repository-relative data paths, as their
    # historical invocations did; run every stage from the checkout root.
    os.chdir(REPO)
    if a.stage == 'stage':
        stage(a.out)
    elif a.stage == 'synthesize':
        synthesize_stage(a.out, a.workers)
    elif a.stage == 'score':
        score_stage(a.out)
    elif a.stage == 'verify':
        verify_stage(a.out)
    elif a.stage == 'audit':
        audit_stage(a.out)
    else:
        compare_stage(a.out)


if __name__ == '__main__':
    main()
