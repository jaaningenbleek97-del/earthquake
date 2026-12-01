"""Research-only GRACE directional-gradient replication; never a live forecast."""
from __future__ import annotations

import math
import hashlib
import json
import threading
import urllib.request
import urllib.error
import uuid
from datetime import datetime, timezone
from pathlib import Path

_MANIFEST_LOCK = threading.Lock()


def parse_coefficients(text: str, max_degree: int) -> dict:
    """Read fully-normalized GRGS GRCOF2 or ICGEM gfc coefficients."""
    if not isinstance(max_degree, int) or max_degree < 0:
        raise ValueError('Invalid maximum degree')
    coefficients = {}
    radius = gm = None
    normalized = False
    tide_system = 'unrecorded'
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if 'fully normalized' in line.lower() or fields[:2] == ['norm', 'fully_normalized']:
            normalized = True
        if fields[0] == 'EARTH':
            gm, radius = [float(v.replace('D', 'E')) for v in fields[1:3]]
            tide_system = 'tide_free' if 'exclusive permanent tide' in text else 'unrecorded'
        elif fields[0] == 'radius':
            radius = float(fields[1].replace('D', 'E'))
        elif fields[0] == 'earth_gravity_constant':
            gm = float(fields[1].replace('D', 'E'))
        elif fields[0] == 'tide_system':
            tide_system = fields[1]
        elif fields[0] in ('GRCOF2', 'gfc'):
            n, m = map(int, fields[1:3])
            if n <= max_degree:
                values = tuple(float(v.replace('D', 'E')) for v in fields[3:5])
                if not 0 <= m <= n or (n, m) in coefficients or len(values) != 2 or not all(map(math.isfinite, values)):
                    raise ValueError('Invalid, repeated, or nonfinite coefficient')
                coefficients[n, m] = values
    if not normalized or radius is None or gm is None:
        raise ValueError('Missing fully-normalized convention or dimensional metadata')
    if not math.isfinite(radius) or not math.isfinite(gm) or radius <= 0 or gm <= 0:
        raise ValueError('Invalid dimensional metadata')
    expected = {(n, m) for n in range(max_degree+1) for m in range(n+1)}
    if set(coefficients) != expected:
        raise ValueError('Incomplete coefficient triangle; never fill missing coefficients with zero')
    return dict(coefficients=[(n, m, *v) for (n, m), v in sorted(coefficients.items())],
                radius_m=radius, gm=gm, tide_system=tide_system)


def fetch_coefficients(url: str, destination: Path, max_degree: int) -> dict:
    """Cache exact responses and verify coefficient structure, with audit log."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return parse_coefficients(destination.read_text(), max_degree)
    stamp = datetime.now(timezone.utc).isoformat()
    response_path = destination.with_name(destination.name+'.response.'+uuid.uuid4().hex)
    record: dict[str, object] = dict(url=url, downloaded_at=stamp, path=str(response_path.resolve()))
    try:
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'eqpred-gravity-research/0.1'}), timeout=90)
        except urllib.error.HTTPError as exc:
            response_path.write_bytes(exc.read())
            record.update(http_status=exc.code, error=str(exc))
            raise
        with response, response_path.open('wb') as stream:
            record['http_status'] = getattr(response, 'status', None)
            record['headers'] = dict(response.headers.items())
            while chunk := response.read(65536):
                stream.write(chunk)
        parsed = parse_coefficients(response_path.read_text(), max_degree)
        response_path.replace(destination)
        record.update(path=str(destination.resolve()), status='verified')
        return parsed
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        retained = Path(str(record['path']))
        if retained.exists():
            record.update(bytes=retained.stat().st_size, sha256=hashlib.sha256(retained.read_bytes()).hexdigest())
        with _MANIFEST_LOCK, (destination.parent/'downloads.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')


def read_gradient_output(path: Path) -> dict:
    """Fortran output omits horizontal-gradient norm at nonzero rotation."""
    import numpy as np
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] not in (11, 12) or not np.isfinite(data).all():
        raise ValueError('Invalid original-code output')
    return dict(lon=data[:, 0], lat=data[:, 1], tpp_eotvos=data[:, 7],
                tensor=data[:, [5, 6, 7, 8, 9, 10]])


def seasonal_residual(dates, values) -> dict:
    """Fixed retrospective nuisance fit through 2009, never fit on 2010/2011."""
    import numpy as np
    import pandas as pd
    dates = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) != len(dates) or not np.isfinite(values).all():
        raise ValueError('Require finite [time, channel] values; absent months are not zero')
    days = np.asarray((dates-pd.Timestamp('2003-01-01', tz='UTC')).total_seconds())/86400
    design = [np.ones(len(dates)), days/365.25]
    for period in [365.25, 182.625, 161.0]:
        design.extend([np.sin(2*np.pi*days/period), np.cos(2*np.pi*days/period)])
    design = np.column_stack(design)
    train = np.asarray((dates >= pd.Timestamp('2003-01-01', tz='UTC')) &
                       (dates < pd.Timestamp('2010-01-01', tz='UTC')))
    if train.sum() < 24 or np.linalg.matrix_rank(design[train]) < design.shape[1]:
        raise ValueError('Insufficient training support')
    coefficients = np.linalg.lstsq(design[train], values[train], rcond=None)[0]
    return dict(residual=values-design@coefficients, coefficients=coefficients, train=train)
