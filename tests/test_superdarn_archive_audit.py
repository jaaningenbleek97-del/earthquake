"""Audit ingestion must preserve station identity and reject incomplete parsing."""
import bz2
import importlib.util
import struct
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / 'scripts/research/superdarn_archive_audit.py'

def load():
    spec = importlib.util.spec_from_file_location('radar_audit', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def record():
    body = b''
    for name, value in [(b'time.yr', 2018), (b'time.mo', 1), (b'time.dy', 2)]:
        body += name + b'\0' + bytes([2]) + struct.pack('<h', value)
    for name, kind, data in [(b'qflg', 1, b'\1\1'), (b'gflg', 1, b'\0\1'),
                             (b'v', 4, struct.pack('<2f', 100., -20.))]:
        body += name + b'\0' + bytes([kind]) + struct.pack('<ii', 1, 2) + data
    return struct.pack('<4i', 65537, len(body)+16, 3, 3) + body

def test_full_file_ingestion_has_hash_station_and_daily_counts(tmp_path):
    assert SCRIPT.exists(), 'Audited archive ingester is not implemented yet'
    m = load()
    path = tmp_path / '20180102.0001.00.unw.fitacf.bz2'
    path.write_bytes(bz2.compress(record()))
    result = m.audit_file(str(path))
    assert result['status'] == 'ok'
    assert result['station'] == 'unw'
    assert len(result['sha256']) == 64
    assert result['records'] == 1
    assert list(result['daily'].values()) == [[2, 1, 100., 1]]


def test_summary_deduplicates_bytes_and_keeps_stations_separate():
    m = load()
    base = {'status': 'ok', 'station': 'unw', 'sha256': 'a',
            'daily': {'736696': [2, 1, 100., 1]}}
    assert hasattr(m, 'aggregate'), 'No audit aggregation yet'
    frame = m.aggregate([base, dict(base), dict(base, station='tig', sha256='b')])
    assert len(frame) == 2
    assert set(frame['station']) == {'unw', 'tig'}
    assert list(frame['sdarn_quality_gates']) == [2, 2]


def test_corrupt_trailer_is_not_silently_ingested(tmp_path):
    m = load()
    path = tmp_path / '20180102.0001.00.unw.fitacf.bz2'
    path.write_bytes(bz2.compress(record() + b'broken'))
    assert m.audit_file(str(path))['status'] == 'error'


def test_run_saves_inventory_results_and_does_not_modify_source(tmp_path):
    m = load()
    source = tmp_path / 'source'
    source.mkdir()
    path = source / '20180102.0001.00.unw.fitacf.bz2'
    original = bz2.compress(record())
    path.write_bytes(original)
    assert hasattr(m, 'run'), 'No durable audit runner yet'
    out = tmp_path / 'out'
    report = m.run(source, out, limit=None)
    assert report['processed'] == 1
    assert (out / 'daily_by_station.parquet').exists()
    assert (out / 'inventory.jsonl').exists()
    assert (out / 'per_file.jsonl').exists()
    assert path.read_bytes() == original


def test_station_filter_only_ingests_unwin(tmp_path):
    m = load()
    source = tmp_path / 'source'
    source.mkdir()
    for station in ['unw', 'tig']:
        (source / f'20180102.0001.00.{station}.fitacf.bz2').write_bytes(bz2.compress(record()))
    report = m.run(source, tmp_path / 'out', station='unw')
    assert report['processed'] == 1
    assert report['selected_files'] == 1
