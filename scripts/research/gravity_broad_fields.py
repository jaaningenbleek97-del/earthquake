"""Reconstruct a fixed worldwide gravity tensor grid, isolated from live data and models."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic
import zipfile

import numpy as np
import pandas as pd

from gravity_replication import parse_coefficients, read_gradient_output

BASE = Path('data/eval/research')
PRIOR = BASE/'gravity_replication_v1'
BROAD = BASE/'gravity_broad_v1'
OLD = BASE/'gravity_multiregion_v1'
ORDER = ['Constants.f90','LibHS.f90','Utils.f90','DerHS.f90','Commands.f90',
         'LibCWT.f90','Lib_SynthHS.f90','MainAnalyse.f90']
DEGREE = 80


def grid_source(text):
    for key, val in dict(grdlatmin=-85, grdlatmax=85, grdlonmin=0, grdlonmax=355,
                         grdpaslon=5, grdpaslat=5).items():
        text, n = re.subn(rf'(?m)^(\s*real\*8, parameter :: {key} = )[^\r\n]*', rf'\g<1>{val}.d0', text)
        if n != 1:
            raise ValueError(f'Unexpected grid source: {key}')
    return text


def aiub_timing(member):
    match = re.fullmatch(r'AIUB-GRACE-FO-rl02op_(\d{4}-\d{2})\.gfc', member)
    if match is None:
        raise ValueError('Unrecognized AIUB member')
    start = pd.Timestamp(match[1]+'-01', tz='UTC')
    end = start + pd.offsets.MonthBegin() + pd.Timedelta(days=7)
    return dict(source='aiub_fo', month=match[1], window_id=match[1],
                observed_start=start.isoformat(), observed_end_exclusive=end.isoformat(),
                time_quality='nominal month only; padded seven days', archive_member=member)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def native_coefficients(name, text, degree=DEGREE):
    match = re.fullmatch(r'(GSM|GAD)-2_(\d{7})-(\d{7})_GRFO_(UTCSR|GFZOP)_B[BC]01_0603\.gz', name)
    if match is None:
        raise ValueError('Wrong ISDC product: '+name)
    dates = [datetime.strptime(match[i], '%Y%j').replace(tzinfo=timezone.utc) for i in (2, 3)]
    start, end = dates[0], dates[1] + timedelta(days=1)
    header_end = re.search(r'(?m)^\s*time_coverage_end\s*:\s*(\S+)', text)
    if header_end:
        exact_end = pd.to_datetime(header_end[1], utc=True).to_pydatetime()
        if abs(exact_end-end) > timedelta(days=2):
            raise ValueError(f'Header and filename end differ by more than two days: {name}')
        end = max(end, exact_end)
    vals = []
    for key in ('earth_gravity_param', 'mean_equator_radius'):
        attr = re.search(rf'(?m)^\s+{key}\s*:\s*\n(?:[^\S\n]{{6,}}[^\n]*\n)*?\s+value\s*:\s*(\S+)', text)
        if attr is None:
            raise ValueError(f'Missing {key}: {name}')
        vals.append(float(attr[1]))
    parsed = parse_coefficients(f'earth_gravity_constant {vals[0]}\nradius {vals[1]}\n'+text, degree)
    coeff = np.asarray(parsed['coefficients'])
    coeff[:, 2:] *= ((vals[0]/3.986004415e14)*(vals[1]/6378136.46)**coeff[:, 0])[:, None]
    source = {'UTCSR':'csr_fo', 'GFZOP':'gfz_fo'}[match[4]] + ('_ocean' if match[1] == 'GAD' else '')
    mid = start + (end-start)/2
    row = dict(source=source, month=mid.strftime('%Y-%m'), window_id=match[2]+'-'+match[3],
               observed_start=start.isoformat(), observed_end_exclusive=end.isoformat(),
               time_quality='native filename and conservative header end', archive_member=name, degree=degree)
    return row, coeff


def native_plan(root, raw_dir):
    raw_dir = Path(raw_dir)
    manifest = [json.loads(line) for line in (raw_dir/'download_manifest.jsonl').read_text().splitlines()]
    downloaded = {Path(row['local']).name: row for row in manifest if row['returncode'] == 0 and
                  row['response'].startswith('200 ') and Path(row['local']).suffix == '.gz'}
    histories = {}
    for name, receipt in sorted(downloaded.items()):
        path = raw_dir/name
        if sha(path) != receipt['sha256']:
            raise ValueError(f'Raw digest changed: {name}')
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            row, coeff = native_coefficients(name, f.read())
        if row['month'] <= '2025-12':
            histories.setdefault(row['source'], []).append((row, coeff))
    plan = []
    for source, ch in sorted(histories.items()):
        ch.sort(key=lambda item: item[0]['observed_start'])
        if len(ch) < 70:
            raise ValueError(f'Insufficient archived products for {source}: {len(ch)}')
        folder = root/'native_inputs'/source
        folder.mkdir(parents=True)
        # The first iteration differences the origin month to zero. Keep its
        # reference independent of the coefficient arrays being processed.
        keys = ch[0][1][:, :2].copy()
        origin = ch[0][1][:, 2:].copy()
        origin.setflags(write=False)
        for row, coeff in ch:
            if not np.array_equal(coeff[:, :2], keys):
                raise ValueError(f'Native harmonic order changed: {row["archive_member"]}')
            path = folder/(row['window_id']+'.txt')
            relative = np.column_stack((keys, coeff[:, 2:] - origin))
            np.savetxt(path, relative, fmt=['%d','%d','%.17e','%.17e'])
            plan.append(dict(row, coefficients_path=str(path), input_sha256=sha(path)))
    if set(histories) != {'gfz_fo','csr_fo','gfz_fo_ocean','csr_fo_ocean'}:
        raise ValueError('Missing one or more native processing streams')
    return plan


def build(folder):
    folder.mkdir()
    for name in ORDER:
        original = PRIOR/'authors_code'/name
        dest = folder/name
        if name == 'Commands.f90':
            dest.write_bytes(grid_source(original.read_bytes().decode('latin1')).encode('latin1'))
        else:
            shutil.copy2(original, dest)
    compiler = (PRIOR/'toolchain/w64devkit/bin/gfortran.exe').resolve()
    cmd = [str(compiler), '-O2', '-fallow-argument-mismatch', '-o', 'gradient.exe', *ORDER]
    p = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=120)
    (folder/'build.json').write_text(json.dumps(dict(command=cmd, returncode=p.returncode,
                                                     stdout=p.stdout, stderr=p.stderr), indent=2))
    p.check_returncode()
    return folder/'gradient.exe'


def input_plan(root, benchmark):
    historical = json.loads((OLD/'input_plan.json').read_text())['records']
    for row in historical:
        row['time_quality'] = 'native filename observation interval'
    archive = BROAD/'raw/aiub_fo_rl02.zip'
    aiub = []
    folder = root/'aiub_inputs'
    folder.mkdir()
    with zipfile.ZipFile(archive) as z:
        members = sorted(z.namelist())
        if benchmark:
            members = members[:1]
        origin = None
        for member in members:
            row = aiub_timing(member)
            m = parse_coefficients(z.read(member).decode('utf-8'), DEGREE)
            coeff = np.asarray(m['coefficients'])
            norm = (m['gm']/3.986004415e14)*(m['radius_m']/6378136.46)**coeff[:, 0]
            normalized = coeff[:, 2:]*norm[:, None]
            if origin is None:
                origin = normalized.copy()
            path = folder/(row['month']+'.txt')
            np.savetxt(path, np.column_stack((coeff[:, :2], normalized-origin)), fmt=['%d','%d','%.17e','%.17e'])
            aiub.append(dict(row, coefficients_path=str(path), input_sha256=sha(path), degree=DEGREE))
    if benchmark:
        historical = [next(r for r in historical if r['source'] == c and r['month'] == '2011-02') for c in ('grgs', 'csr')]
    return historical+aiub


def synthesize(root, exe, row):
    run = root/'runs'/row['source']/row['window_id']
    run.mkdir(parents=True, exist_ok=False)
    src = Path(row['coefficients_path'])
    if sha(src) != row['input_sha256']:
        raise ValueError(f'Input digest changed: {src}')
    relative = os.path.relpath(src, run).replace('\\', '/')
    if len(relative) >= 100 or any(c in relative for c in '\"\n\r'):
        raise ValueError('Fortran relative path limit')
    spec = f'"{relative}" {DEGREE} 1\n0\n3\n1200 1400 200\n1\n180\ngradient\n'
    (run/'stdin.txt').write_text(spec)
    t0 = monotonic()
    p = subprocess.run([str(exe)], input=spec, cwd=run, capture_output=True, text=True, timeout=180)
    (run/'execution.log').write_text(p.stdout+p.stderr)
    p.check_returncode()
    fields = []
    expect = {(float(x), float(y)) for x in range(-85, 86, 5) for y in range(0, 360, 5)}
    for scale in (1200, 1400):
        d = read_gradient_output(run/f'gradient.Sc.{scale}.Rot.000')
        if set(zip(d['lat'], d['lon']%360)) != expect or len(d['lat']) != len(expect):
            raise ValueError('Incorrect global field grid')
        if np.abs(d['tensor'][:, :3].sum(axis=1)).max() >= 1e-10:
            raise ValueError('Nonzero trace')
        fields.append(d['tensor'][:, [1, 2, 5]])
    dst = run/'fields.npz'
    np.savez_compressed(dst, horizontal=np.stack(fields), lat=d['lat'], lon=d['lon']%360,
                        scales=np.array([1200, 1400]))
    rec = dict(row, fields=str(dst), fields_sha256=sha(dst), seconds=monotonic()-t0)
    (run/'verification.json').write_text(json.dumps(rec, indent=2))
    return rec


def main(directory, benchmark, isdc=None):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = input_plan(root, benchmark) if isdc is None else native_plan(root, isdc)
    exe = build(root/'engine').resolve()
    (root/'plan.json').write_text(json.dumps(dict(n=len(plan), grid_degrees=5, degree=DEGREE,
                                                engine_sha256=sha(exe), records=plan), indent=2))
    print('GLOBAL FIELD JOBS', len(plan), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool, (root/'complete.jsonl').open('x') as fh:
        for n, rec in enumerate(pool.map(lambda r: synthesize(root, exe, r), plan), 1):
            fh.write(json.dumps(rec)+'\n')
            fh.flush()
            if benchmark or n % 20 == 0 or n == len(plan):
                print(n, rec['source'], rec['month'], round(rec['seconds'], 2), flush=True)
    print('GLOBAL FIELDS COMPLETE', len(plan), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--benchmark', action='store_true')
    p.add_argument('--isdc')
    args = p.parse_args()
    main(args.out, args.benchmark, args.isdc)
