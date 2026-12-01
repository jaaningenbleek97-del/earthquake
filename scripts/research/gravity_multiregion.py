"""Fixed-region retrospective GRACE research; no live forecast integration."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import tarfile
import zipfile
import json
import hashlib

from gravity_replication import parse_coefficients

REGION_BOXES = {
    'japan': (30.,46.,130.,150.),
    'kurils': (46.,56.,146.,162.),
    'sumatra': (-10.,8.,90.,110.),
    'chile': (-45.,-15.,-80.,-65.),
    'solomons': (-15.,-3.,150.,170.),
    'tonga': (-30.,-12.,173.,180.),
    'samoa': (-30.,-12.,-178.,-168.),
    'nz': (-48.,-33.,165.,180.),
}


def fixed_grids() -> dict:
    """Nine geographic points per fixed box; never centred on an event."""
    result = {}
    for name, (a,b,c,d) in REGION_BOXES.items():
        lats = [a,(a+b)/2,b] if a <= b else [a,(a+b)/2,b]
        lons = lon_offsets(c,d)
        result[name] = [(lat,(lon+180)%360-180) for lat in lats for lon in lons]
    return result


def lon_offsets(start: float, end: float) -> list[float]:
    """Three longitudes as unwrapped degrees, allowing a dateline wrap."""
    if end < start:
        end += 360.
    span = end-start
    if span <= 0 or span > 360.:
        raise ValueError('Invalid longitude span')
    return [start, start+span/2, end]


def archive_models(path: Path, source: str, degree: int, last_month: str) -> list[dict]:
    """Read full coefficient fields, using filenames for actual observation bounds."""
    if source not in ('grgs', 'csr'):
        raise ValueError('Unsupported archive source')
    records = []
    archive = tarfile.open(path) if source == 'grgs' else zipfile.ZipFile(path)
    with archive:
        names = [m.name for m in archive.getmembers() if m.isfile()] if isinstance(archive, tarfile.TarFile) else archive.namelist()
        for name in names:
            match = re.search(r'GSM-2_(\d{7})-(\d{7})_', name)
            if not match:
                continue
            start = datetime.strptime(match[1], '%Y%j').replace(tzinfo=timezone.utc)
            end = datetime.strptime(match[2], '%Y%j').replace(tzinfo=timezone.utc)+timedelta(days=1)
            month = (start+(end-start)/2).strftime('%Y-%m')
            if not '2003-01' <= month <= last_month:
                continue
            if isinstance(archive, tarfile.TarFile):
                stream = archive.extractfile(name)
                if stream is None:
                    raise ValueError('Archive member is not a regular coefficient file')
                text = stream.read()
            else:
                text = archive.read(name)
            model = parse_coefficients(text.decode(), degree)
            records.append(dict(month=month, window_id=match[1]+'-'+match[2], observed_start=start.isoformat(),
                                observed_end_exclusive=end.isoformat(), member=name,
                                model=model))
    records.sort(key=lambda r: r['observed_end_exclusive'])
    if len({r['window_id'] for r in records}) != len(records):
        raise ValueError('Repeated observation window/product version: resolve explicitly')
    return records


def regional_source(original: str, box) -> str:
    """Change only the six spatial grid constants in a separate Fortran copy."""
    a,b,c,d = box
    values = dict(grdlatmin=a,grdlatmax=b,grdlonmin=c,grdlonmax=d,
                  grdpaslat=(b-a)/2,grdpaslon=(d-c)/2)
    for name, value in values.items():
        expression = r'(?m)^(\s*real\*8,\s*parameter\s*::\s*'+name+r'\s*=)[^\n]*'
        original, count = re.subn(expression, lambda match: match[1]+f' {value:.10f}d0', original)
        if count != 1:
            raise ValueError('Expected exactly one grid declaration for '+name)
    return original


def engine_stdin(coefficients_path: str, degree: int) -> str:
    """Quote paths: slash terminates an unquoted Fortran list-directed read."""
    if len(coefficients_path) >= 100 or any(c in coefficients_path for c in ['"', '\n', '\r']):
        raise ValueError('Unsafe or too-long Fortran input filename')
    return f'"{coefficients_path}" {degree} 1\n0\n3\n1200 1400 200\n1\n90\ngradient\n'


def monthly_products(rows: list[dict]) -> list[dict]:
    """One deterministic product per calendar month: the window closing within it.

    An overlapping window that closes in the next month is retained in the plan,
    never silently dropped, but it is not an independent monthly observation.
    """
    chosen = {}
    for row in rows:
        end = datetime.fromisoformat(row['observed_end_exclusive'])
        start = datetime.fromisoformat(row['observed_start'])
        if not (end.day == 1 and (end-start).days <= 32):
            continue
        key = end.strftime('%Y-%m')
        if key in chosen:
            raise ValueError('Multiple products close in '+key+'; resolve explicitly')
        chosen[key] = dict(row, bucket_end=row['observed_end_exclusive'])
    return [chosen[key] for key in sorted(chosen)]


def prepare_inputs(out: Path, source_specs: list[dict]) -> dict:
    """Persist raw coefficient arrays and shared, train-centred engine inputs."""
    import numpy as np
    out = Path(out).resolve()
    if (out/'models').exists() or (out/'input_plan.json').exists():
        raise ValueError('Preserve prepared inputs; use a new output version')
    (out/'models').mkdir(parents=True)
    records = []
    sources = []
    for spec in source_specs:
        name = spec['source']
        archive = Path(spec['archive']).resolve()
        models = archive_models(archive,name,spec['degree'],spec['last_month'])
        if not models:
            raise ValueError('No coefficient months for '+name)
        degrees = np.array([row[0] for row in models[0]['model']['coefficients']])
        coeff = np.array([np.array([row[2:] for row in m['model']['coefficients']]) *
                          (m['model']['gm']/3.986004415e14) *
                          (m['model']['radius_m']/6378136.46)**degrees[:,None] for m in models])
        train = np.array([datetime.fromisoformat(m['observed_end_exclusive']) <=
                          datetime(2010,1,1,tzinfo=timezone.utc) for m in models])
        if not train.any():
            raise ValueError('No training coefficient mean')
        baseline = coeff[train].mean(axis=0)
        np.savez_compressed(out/'models'/f'{name}.npz',coefficients=coeff,baseline=baseline,
                            train=train,month=np.array([m['month'] for m in models]),
                            window_id=np.array([m['window_id'] for m in models]),
                            observed_end_exclusive=np.array([m['observed_end_exclusive'] for m in models]),
                            indices=np.array([row[:2] for row in models[0]['model']['coefficients']]))
        folder = out/'inputs'/name
        folder.mkdir(parents=True)
        for model, anomaly in zip(models,coeff-baseline):
            path = folder/(model['window_id']+'.txt')
            text = ''.join(f'{row[0]} {row[1]} {value[0]:.17e} {value[1]:.17e}\n'
                           for row,value in zip(model['model']['coefficients'],anomaly))
            path.write_text(text)
            records.append(dict(source=name,degree=spec['degree'],month=model['month'],window_id=model['window_id'],
                                observed_start=model['observed_start'],
                                observed_end_exclusive=model['observed_end_exclusive'],
                                coefficients_path=str(path),archive_member=model['member'],
                                input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        sources.append(dict(source=name,archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                            months=len(models),training_months=int(train.sum()),degree=spec['degree']))
    plan = dict(kind='Counterfactual retrospective research; not historical real-time inputs',
                sources=sources,regions=REGION_BOXES,scales_km=[1200,1400],records=records)
    (out/'input_plan.json').write_text(json.dumps(plan,indent=2))
    return plan
