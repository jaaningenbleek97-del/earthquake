"""Tests for the independent laboratory-failure intake."""
import hashlib
import importlib.util
from pathlib import Path
import pytest


def load():
    path = Path(__file__).resolve().parents[1]/'scripts/research/lab_transfer.py'
    assert path.exists(), 'Lab-transfer implementation missing'
    spec = importlib.util.spec_from_file_location('lab_transfer', path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_download_resumes_and_preserves_hash_manifest(tmp_path):
    import json
    m = load()
    original = bytes(range(256))*10
    source = tmp_path/'original.bin'
    source.write_bytes(original)
    target = tmp_path/'cache'/'wave.hdf5'
    target.parent.mkdir()
    target.with_suffix('.hdf5.part').write_bytes(original[:300])
    m.download_file(source.as_uri(), target, len(original), hashlib.md5(original).hexdigest())
    assert target.read_bytes() == original
    rows = [json.loads(s) for s in (target.parent/'downloads.jsonl').read_text().splitlines()]
    assert rows[-1]['sha256'] == hashlib.sha256(original).hexdigest()
    assert rows[-1]['status'] == 'saved'
    source.unlink()
    m.download_file(source.as_uri(), target, len(original), hashlib.md5(original).hexdigest())
    assert target.read_bytes() == original
    with pytest.raises(ValueError, match='checksum'):
        m.download_file(source.as_uri(), target, len(original), '0'*32)


def test_cycle_windows_exclude_split_crossings_and_future_failure():
    import numpy as np
    m = load()
    assert hasattr(m, 'cycle_windows'), 'Causal complete-cycle windows missing'
    failures = np.array([100, 500, 900, 1300, 1700, 2100])
    windows = m.cycle_windows(failures, 2300, 0, 1500)
    assert set(windows.previous_failure) == {100, 500, 900}
    assert (windows.next_failure < 1500).all()
    assert ((windows['index']-windows.previous_failure) >= 256).all()
    assert ((windows.next_failure-windows['index']) >= 8).all()
    assert (windows['index'] % 64 == 0).all()
    late = m.cycle_windows(failures, 2300, 1500, 2300)
    assert set(late.previous_failure) == {1700}
    period = m.past_period(failures, np.array([100, 500, 900]), prior=999.)
    assert period.tolist() == [999., .4, .4]


def test_acoustic_summaries_are_past_only_and_match_direct_statistics(tmp_path):
    import h5py
    import numpy as np
    m = load()
    assert hasattr(m, 'acoustic_features'), 'Chunked acoustic features missing'
    rng = np.random.default_rng(9)
    raw = rng.normal(size=(64, 8, 1)).astype('float32')
    path = tmp_path/'wave.hdf5'
    with h5py.File(path, 'w') as f:
        f.create_dataset('wf_ae', data=raw)
    indices = np.array([16, 24, 32])
    features = m.acoustic_features(path, indices, history=16)
    first = raw[:16].astype(float).ravel()
    assert np.isclose(features.loc[0, 'ae_log_rms'], np.log(np.sqrt(np.mean(first**2))))
    assert np.isclose(features.loc[0, 'ae_log_mean_abs'], np.log(np.mean(np.abs(first))))
    direct = np.mean((first-first.mean())**4)/np.var(first)**2-3
    assert np.isclose(features.loc[0, 'ae_kurtosis'], direct)
    with h5py.File(path, 'r+') as f:
        f['wf_ae'][32:] = 1e5
    changed = m.acoustic_features(path, indices, history=16)
    np.testing.assert_array_equal(features.to_numpy(), changed.to_numpy())


def test_mechanical_features_and_cycle_scores_do_not_weight_long_cycles_more():
    import numpy as np
    import pandas as pd
    m = load()
    assert hasattr(m, 'mechanical_frame'), 'Mechanical controls missing'
    mu = np.arange(2300, dtype=float)/10000.
    failures = np.array([100, 500, 900, 1300, 1700, 2100])
    windows = m.cycle_windows(failures, len(mu), 0, 1500)
    frame = m.mechanical_frame(mu, failures, windows, prior=.4)
    assert np.allclose(frame.mu_slope, .1)
    assert np.allclose(frame.mu_change, frame.elapsed_s*.1)
    changed = mu.copy()
    changed[int(windows['index'].max())+1:] = 1e10
    pd.testing.assert_frame_equal(frame, m.mechanical_frame(changed, failures, windows, .4))
    assert hasattr(m, 'score_cycles'), 'Cycle-weighted uncertainty missing'
    sample = pd.DataFrame(dict(cycle_id=[0, 0, 1, 1, 1, 1], ttf_s=np.zeros(6)))
    report, errors = m.score_cycles(sample, {'loading': np.ones(6), 'joint': np.array([1., 1., 0., 0., 0., 0.])})
    assert report['model_mae_s']['joint'] == .5
    assert report['cycles'] == 2
    assert len(errors) == 2


def test_fixed_cross_run_benchmark_recovers_planted_acoustic_information(tmp_path):
    import numpy as np
    import pandas as pd
    m = load()
    assert hasattr(m, 'benchmark_tables'), 'Executable lab benchmark missing'
    rng = np.random.default_rng(17)
    def fixture(n):
        target = rng.uniform(1., 10., n)
        return pd.DataFrame(dict(cycle_id=np.arange(n)//50, ttf_s=target,
            elapsed_s=np.ones(n), mu=np.ones(n), mu_slope=np.zeros(n), mu_change=np.zeros(n),
            past_period_s=np.full(n, 10.), renewal_fixed=np.full(n, 5.), renewal_online=np.full(n, 5.),
            ae_log_mean_abs=target, ae_log_rms=target, ae_kurtosis=rng.normal(size=n),
            ae_log_energy_change=np.zeros(n), ae_peak_rms=np.ones(n)))
    report = m.benchmark_tables(fixture(1000), fixture(500), fixture(500), tmp_path)
    assert report['cross_run_test']['joint_vs_loading']['relative_mae_improvement'] > .5
    assert report['cross_run_test']['cycles'] == 10
    assert (tmp_path/'models.joblib').exists()
    assert (tmp_path/'cross_run_test_predictions.parquet').exists()
    assert report['natural_earthquake_prediction_tested'] is False


def test_bounded_http_ranges_resume_without_losing_partial_bytes(tmp_path):
    import threading
    from http.server import HTTPServer, BaseHTTPRequestHandler
    m = load()
    assert hasattr(m, 'download_ranges'), 'Bounded range downloader missing'
    original = bytes(range(256))*8
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = map(int, self.headers['Range'].removeprefix('bytes=').split('-'))
            requests.append((start, end))
            data = original[start:end+1]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(original)}')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, format, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        target = tmp_path/'wave.hdf5'
        target.with_suffix('.hdf5.part').write_bytes(original[:300])
        m.download_ranges(f'http://127.0.0.1:{server.server_port}/file', target,
                           len(original), hashlib.md5(original).hexdigest(), chunk_bytes=512)
        assert target.read_bytes() == original
        assert requests[0][0] == 300
        assert all(b-a+1 <= 512 for a,b in requests)
        assert list(tmp_path.glob('*.ranges/*.bin'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_preparation_aligns_validation_indices_and_keeps_cycles_separate(tmp_path):
    import h5py
    import numpy as np
    m = load()
    assert hasattr(m, 'prepare_tables'), 'Release alignment and frame preparation missing'
    raw = tmp_path/'raw'
    raw.mkdir()
    source_failures = np.array([300, 1000, 2000, 3000])
    valid_failures = np.array([400, 1400, 2200])
    test_failures = np.array([300, 1100, 1900, 2700])
    np.save(raw/'p4677_train_fail_index.npy', source_failures)
    np.save(raw/'p4677_valid_fail_index.npy', valid_failures)
    np.save(raw/'p4581_3mpa_stepup_fail_index.npy', test_failures)
    rng = np.random.default_rng(8)
    for exp, n, suffix, failures in [('p4677',6000,'2MPa',np.r_[source_failures,valid_failures+3600]),
                                     ('p4581',3000,'3mpa_stepup',test_failures)]:
        time = 2000.+np.arange(n)/1000.
        mu = .6+np.arange(n)*1e-5-.1*np.searchsorted(failures,np.arange(n),side='right')
        with h5py.File(raw/f'{exp}_shear_data_{suffix}.hdf5','w') as f:
            f.create_dataset('time',data=time)
            f.create_dataset('mu',data=mu)
        with h5py.File(raw/f'{exp}_seismic_data_{suffix}.hdf5','w') as f:
            f.create_dataset('time',data=time.astype('float32'))
            f.create_dataset('wf_ae',data=rng.normal(size=(n,8,1)).astype('float32'))
    frames, info = m.prepare_tables(raw,tmp_path/'prepared',expected_ae_samples=8)
    assert frames['train'].cycle_id.nunique() == 3
    assert frames['validation'].cycle_id.nunique() == 2
    assert frames['cross_run_test'].cycle_id.nunique() == 3
    assert frames['validation'].previous_failure.min() == 4000
    assert 'ae_log_rms' in frames['train']
    assert (tmp_path/'prepared'/'frames_ready.json').exists()
    import subprocess
    import sys
    import json
    script = Path(__file__).resolve().parents[1]/'scripts/research/lab_transfer.py'
    result = subprocess.run([sys.executable,str(script),'--raw',str(raw),'--out',str(tmp_path/'cli'),
                             '--mechanical-only'],capture_output=True,text=True)
    assert result.returncode == 0, result.stderr
    control = json.loads((tmp_path/'cli'/'benchmark'/'results.json').read_text())
    assert control['acoustic_included'] is False
    assert set(control['cross_run_test']['model_mae_s']) == {'loading','renewal_fixed','renewal_online'}


def test_cli_supports_real_release_and_baseline_only_mode():
    import subprocess
    import sys
    path = Path(__file__).resolve().parents[1]/'scripts/research/lab_transfer.py'
    result = subprocess.run([sys.executable,str(path),'--help'],capture_output=True,text=True)
    assert result.returncode == 0
    assert '--out' in result.stdout and '--mechanical-only' in result.stdout
