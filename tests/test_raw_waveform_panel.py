"""Offline controls for the research-only raw waveform intake."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest


def load():
    path = Path(__file__).resolve().parents[1] / 'scripts/research/raw_waveform_panel.py'
    assert path.exists(), 'Waveform panel implementation missing'
    spec = importlib.util.spec_from_file_location('panel', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_spectrum_recovers_tone_and_is_amplitude_invariant():
    m = load()
    t = np.arange(30000) / 100
    x = np.sin(2 * np.pi * t)
    a, b = m.spectral_shape(x, 100), m.spectral_shape(17*x, 100)
    assert a['fraction_0p5_2'] > .99
    assert a['fraction_0p2_0p5'] < .001
    assert a['fraction_2_8'] < .001
    assert a['fraction_0p5_2'] == pytest.approx(b['fraction_0p5_2'])


def test_fetch_keeps_raw_and_manifest_and_checks_cache(tmp_path):
    import json
    import hashlib
    m = load()
    source = tmp_path/'source.bin'
    source.write_bytes(b'actual bytes')
    target = tmp_path/'cache'/'raw.bin'
    assert hasattr(m, 'fetch_saved'), 'Durable downloader missing'
    assert m.fetch_saved(source.as_uri(), target) == target
    record = json.loads((target.parent/'downloads.jsonl').read_text().splitlines()[0])
    assert record['sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert record['url'] == source.as_uri()
    source.unlink()
    assert m.fetch_saved(record['url'], target) == target
    target.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        m.fetch_saved(record['url'], target)


def test_reject_flat_and_nonfinite():
    m = load()
    for x in [np.zeros(3000), np.full(3000, np.nan)]:
        with pytest.raises(ValueError):
            m.spectral_shape(x, 100)


def make_trace():
    from obspy import Trace, Stream, UTCDateTime
    t = np.arange(31000)/100
    trace = Trace((1000*np.sin(2*np.pi*t)).astype(np.int32))
    trace.stats.update(dict(network='NZ', station='BFZ', location='10', channel='HHZ',
                            starttime=UTCDateTime('2018-01-01T10:59:55'), sampling_rate=100.))
    return Stream([trace])


def test_window_rejects_gaps_and_missing_calibration():
    from obspy import UTCDateTime
    m = load()
    assert hasattr(m, 'window_features'), 'Window QA missing'
    start = UTCDateTime('2018-01-01T11:00:00')
    with pytest.raises(ValueError, match='response'):
        m.window_features(make_trace(), None, start)
    stream = make_trace()
    stream += stream[0].copy().trim(start+100, start+110)
    with pytest.raises(ValueError, match='gap|overlap'):
        m.window_features(stream, None, start)


def test_response_calibration_and_outside_window_invariance():
    from obspy import UTCDateTime
    from obspy.core.inventory import Inventory, Network, Station, Channel, Response
    m = load()
    response = Response.from_paz(zeros=[], poles=[], stage_gain=1000.,
                                 input_units='M/S', output_units='COUNTS')
    channel = Channel(code='HHZ', location_code='10', latitude=-40., longitude=177.,
                      elevation=0., depth=0., sample_rate=100., response=response)
    inventory = Inventory([Network(code='NZ', stations=[Station(code='BFZ', latitude=-40.,
                           longitude=177., elevation=0., channels=[channel])])], source='synthetic')
    start = UTCDateTime('2018-01-01T11:00:00')
    assert hasattr(m, 'window_features'), 'Window extraction missing'
    stream = make_trace()
    first = m.window_features(stream, inventory, start)
    stream[0].data[:400] = 2**30
    second = m.window_features(stream, inventory, start)
    assert first['fraction_0p5_2'] > .98
    assert first['rms_m_per_s'] == pytest.approx(second['rms_m_per_s'])
    assert first['npts'] == 30000
    assert first['rms_m_per_s'] == pytest.approx(2**-.5, rel=.1)
    assert first['available_at_assumed'].startswith('2018-01-08T11:05:00')


def test_fixed_panel_and_end_to_end_local_files(tmp_path):
    from obspy.core.inventory import Inventory, Network, Station, Channel, Response
    m = load()
    assert hasattr(m, 'fixed_plan'), 'Fixed panel plan missing'
    plan = m.fixed_plan()
    assert len(plan) == 56
    assert {r['station'] for r in plan} == {'BFZ', 'PUZ'}
    assert {r['period'] for r in plan} == {'day', 'night'}
    assert {r['season'] for r in plan} == {'summer', 'winter'}
    response = Response.from_paz(zeros=[], poles=[], stage_gain=1000.,
                                 input_units='M/S', output_units='COUNTS')
    channel = Channel(code='HHZ', location_code='10', latitude=-40., longitude=177.,
                      elevation=0., depth=0., sample_rate=100., response=response)
    inventory = Inventory([Network(code='NZ', stations=[Station(code='BFZ', latitude=-40.,
                           longitude=177., elevation=0., channels=[channel])])], source='synthetic')
    xml, waveform = tmp_path/'response.xml', tmp_path/'wave.mseed'
    inventory.write(str(xml), format='STATIONXML')
    make_trace().write(str(waveform), format='MSEED')
    fixture = [dict(plan[0], response_url=xml.as_uri(), waveform_url=waveform.as_uri())]
    assert hasattr(m, 'run_panel'), 'Executable panel missing'
    summary = m.run_panel(tmp_path/'out', fixture)
    assert summary['selected_windows'] == 1
    assert summary['accepted_windows'] == 1
    assert (tmp_path/'out'/'features.csv').exists()
    assert summary['prediction_tested'] is False

