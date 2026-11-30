"""Paired comparisons for the post-hoc waveform robustness audit."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd


def load():
    path = Path(__file__).resolve().parents[1]/'scripts/research/raw_waveform_audit.py'
    assert path.exists(), 'Matched waveform audit missing'
    spec = importlib.util.spec_from_file_location('wave_audit', path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_models_use_identical_train_and_exam_rows():
    m = load()
    rng = np.random.default_rng(2)
    control = rng.normal(size=(500, 1))
    wave = rng.normal(size=(500, 1))
    y = (wave[:, 0] > 0).astype(float)
    base = np.full(len(y), .5)
    wave[3] = np.nan
    wave[400] = np.nan
    training = np.arange(500) < 300
    exam = ~training
    result = m.matched_compare(wave, control, y, base, training, exam)
    assert result['train_rows'] == 299
    assert result['waveform_vs_catalog']['n'] == 199
    assert result['control_vs_catalog']['n'] == 199
    assert result['waveform_vs_control']['n'] == 199
    assert result['waveform_vs_control']['brier_skill'] > .7
    assert np.isnan(result['waveform_predictions'][400])
    assert 'waveform' in result['fitted_models']
    assert np.isfinite(result['fitted_models']['waveform']['beta']).all()


def test_coda_uses_actual_window_time_distance_and_publication():
    m = load()
    assert hasattr(m, 'window_context'), 'Selected-window provenance missing'
    days = pd.date_range('2018-01-08', periods=2, tz='UTC')
    rows = pd.DataFrame([dict(station='BFZ', status='ok', period='night',
        start='2018-01-01T11:00:00Z', window_end='2018-01-01T11:05:00Z',
        available_at_assumed='2018-01-08T11:05:00Z', response_start='2017-01-01T00:00:00Z')])
    context = m.window_context(rows, days)
    assert pd.isna(context.loc[0, 'BFZ_window_end'])
    assert context.loc[1, 'BFZ_window_end'] == pd.Timestamp('2018-01-01T11:05:00Z')
    catalog = pd.DataFrame([dict(observed_at='2017-12-31T12:00:00Z',
        available_at='2018-01-02T12:00:00Z', magnitude=5., lat=0., lon=0.)])
    assert hasattr(m, 'coda_at_windows'), 'Timing-correct coda check missing'
    assert m.coda_at_windows(context, catalog, {'BFZ': (0., 0.)}).tolist() == [False, True]
    future = catalog.assign(observed_at='2018-01-01T12:00:00Z')
    assert not m.coda_at_windows(context, future, {'BFZ': (0., 0.)}).any()
    unpublished = catalog.assign(available_at='2018-01-10T00:00:00Z')
    assert not m.coda_at_windows(context, unpublished, {'BFZ': (0., 0.)}).any()
    distant = catalog.assign(lat=50., lon=50.)
    assert not m.coda_at_windows(context, distant, {'BFZ': (0., 0.)}).any()


def test_weather_is_for_recorded_day_and_known_by_issue():
    m = load()
    assert hasattr(m, 'weather_controls'), 'Weather availability join missing'
    context = pd.DataFrame(dict(issue_time=pd.to_datetime(['2018-01-09T00:00:00Z']),
        BFZ_window_start=pd.to_datetime(['2018-01-01T11:00:00Z']),
        PUZ_window_start=pd.to_datetime(['2018-01-01T11:00:00Z'])))
    weather = pd.DataFrame([dict(observed_at='2018-01-01T00:00:00Z',
        available_at='2018-01-06T00:00:00Z', era5_sp_pa=100000., era5_swvl1=.2)])
    result = m.weather_controls(context, weather)
    assert result.loc[0, 'era5_sp_pa'] == 100000.
    assert result.loc[0, 'era5_swvl1'] == .2
    unavailable = weather.assign(available_at='2018-01-10T00:00:00Z')
    assert m.weather_controls(context, unavailable).isna().all().all()
    different_day = weather.assign(observed_at='2018-01-02T00:00:00Z')
    assert m.weather_controls(context, different_day).isna().all().all()


def test_uncertainty_uses_fixed_nonoverlap_grid_and_paired_differences():
    m = load()
    assert hasattr(m, 'robust_summary'), 'Blocked score uncertainty missing'
    days = pd.date_range('2014-01-01', periods=100, tz='UTC')
    y, candidate, control = np.ones(100), np.full(100, .8), np.full(100, .5)
    candidate[5] = np.nan
    summary = m.robust_summary(days, y, candidate, control)
    assert summary['daily']['n'] == 99
    assert summary['nonoverlap_31day']['n'] == 4
    assert np.isclose(summary['brier_improvement_ci95'][0], .25-.04)
    assert np.isclose(summary['brier_improvement_ci95'][1], .25-.04)
    identical = m.robust_summary(days, y, control, control)
    assert identical['brier_improvement_ci95'] == [0., 0.]
    assert identical['log_gain_ci95'] == [0., 0.]


def test_executable_evaluation_saves_matched_predictions_and_models(tmp_path):
    m = load()
    assert hasattr(m, 'evaluate'), 'Executable matched evaluation missing'
    rng = np.random.default_rng(11)
    days = pd.date_range('2014-01-01', '2024-12-31', tz='UTC')
    wave = pd.DataFrame(rng.normal(size=(len(days), 8)))
    calendar = pd.DataFrame({'season': np.sin(np.arange(len(days))/365.)})
    weather = pd.DataFrame({'pressure': rng.normal(size=len(days)), 'soil': rng.normal(size=len(days))})
    y = (wave.iloc[:, 0].to_numpy() > 0).astype(float)
    report = m.evaluate(tmp_path, days, wave, calendar, weather, np.zeros(len(days), bool),
                        {2: y}, {2: np.full(len(days), .5)})
    result = report['label_v2']['calendar/all']['historical_check']
    assert result['paired']['daily']['brier_skill'] > .7
    assert result['waveform_vs_catalog']['n'] == result['control_vs_catalog']['n']
    assert (tmp_path/'scores.json').exists()
    assert list((tmp_path/'predictions').glob('*.csv'))
    assert list((tmp_path/'models').glob('*.json'))


def test_audit_cli_exposes_reproducible_output_location():
    import subprocess
    import sys
    path = Path(__file__).resolve().parents[1]/'scripts/research/raw_waveform_audit.py'
    result = subprocess.run([sys.executable, str(path), '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    assert '--out' in result.stdout
