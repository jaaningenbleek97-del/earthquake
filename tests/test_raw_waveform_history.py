"""Tests for frozen, resumable month-batched waveform research intake."""
import importlib.util
from pathlib import Path


def load():
    path = Path(__file__).resolve().parents[1]/'scripts/research/raw_waveform_history.py'
    assert path.exists(), 'History collector missing'
    spec = importlib.util.spec_from_file_location('history', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_monthly_plan_has_only_fixed_nights_and_monday_controls():
    m = load()
    batches = m.fixed_batches('2018-01-01', '2018-01-02')
    assert len(batches) == 2
    assert sum(len(b['windows']) for b in batches) == 6
    assert {b['station'] for b in batches} == {'BFZ', 'PUZ'}
    for batch in batches:
        assert len(batch['body'].strip().splitlines()) == 3
        assert sum(w['period'] == 'day' for w in batch['windows']) == 1
        assert all('2018-01' in w['start'] for w in batch['windows'])
        assert 'level=response' in batch['response_url']


def test_bulk_request_and_raw_response_are_saved_and_verified(tmp_path):
    import threading
    import json
    import hashlib
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import pytest
    received = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'raw mseed fixture')
        def log_message(self, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        m = load()
        assert hasattr(m, 'fetch_bulk'), 'Bulk downloader missing'
        url = f'http://127.0.0.1:{server.server_port}/query'
        target = tmp_path/'bulk.mseed'
        body = 'NZ BFZ 10 HHZ 2018-01-01T11:00:00 2018-01-01T11:05:00\n'
        m.fetch_bulk(url, body, target)
        assert received == [body.encode()]
        assert target.read_bytes() == b'raw mseed fixture'
        assert target.with_suffix('.request.txt').read_text() == body
        manifest = json.loads((tmp_path/'downloads.jsonl').read_text().splitlines()[0])
        assert manifest['request_sha256'] == hashlib.sha256(body.encode()).hexdigest()
        m.fetch_bulk(url, body, target)
        assert len(received) == 1
        with pytest.raises(ValueError, match='provenance'):
            m.fetch_bulk(url, body+'\n', target)
        target.write_bytes(b'corrupt')
        with pytest.raises(ValueError, match='checksum'):
            m.fetch_bulk(url, body, target)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_collection_checkpoints_gaps_and_resumes_without_download(tmp_path):
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import numpy as np
    from obspy import Trace, Stream, UTCDateTime
    from obspy.core.inventory import Inventory, Network, Station, Channel, Response
    m = load()
    assert hasattr(m, 'run'), 'Resumable history runner missing'
    trace = Trace((1000*np.sin(2*np.pi*np.arange(31000)/100)).astype(np.int32))
    trace.stats.update(dict(network='NZ', station='BFZ', location='10', channel='HHZ',
                            starttime=UTCDateTime('2018-01-01T10:59:55'), sampling_rate=100.))
    buffer = io.BytesIO()
    Stream([trace]).write(buffer, format='MSEED')
    response = Response.from_paz(zeros=[], poles=[], stage_gain=1000.,
                                 input_units='M/S', output_units='COUNTS')
    channel = Channel(code='HHZ', location_code='10', latitude=-40., longitude=177.,
                      elevation=0., depth=0., sample_rate=100., response=response)
    inventory = Inventory([Network(code='NZ', stations=[Station(code='BFZ', latitude=-40.,
                           longitude=177., elevation=0., channels=[channel])])], source='synthetic')
    xml = tmp_path/'metadata.xml'
    inventory.write(str(xml), format='STATIONXML')
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(buffer.getvalue())
        def log_message(self, format, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        batch = m.fixed_batches('2018-01-01', '2018-01-01')[0]
        batch.update(response_url=xml.as_uri(), url=f'http://127.0.0.1:{server.server_port}/query')
        first = m.run(tmp_path/'out', [batch])
        second = m.run(tmp_path/'out', [batch])
        assert first['processed_windows'] == 2
        assert first['status_counts'] == {'ok': 1, 'error': 1}
        assert second['processed_windows'] == 2
        assert len(calls) == 1
        assert (tmp_path/'out'/'features.csv').exists()
        import pytest
        (tmp_path/'out'/'collector.lock').write_text('another process')
        with pytest.raises(RuntimeError, match='lock'):
            m.run(tmp_path/'out', [batch])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
