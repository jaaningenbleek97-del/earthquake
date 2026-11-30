"""Leakage controls for the experimental waveform scoring harness."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd


def load():
    path = Path(__file__).resolve().parents[1]/'scripts/research/raw_waveform_score.py'
    assert path.exists(), 'Waveform scorer missing'
    spec = importlib.util.spec_from_file_location('wave_score', path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(start, value):
    start = pd.Timestamp(start, tz='UTC')
    return dict(station='BFZ', start=start.isoformat(), period='night', status='ok',
                window_end=(start+pd.Timedelta(minutes=5)).isoformat(),
                available_at_assumed=(start+pd.Timedelta(days=7, minutes=5)).isoformat(),
                fraction_0p2_0p5=.8, fraction_0p5_2=.15, fraction_2_8=.05,
                rms_m_per_s=value, excess_kurtosis=0.)


def test_asof_join_does_not_use_future_or_stale_windows():
    m = load()
    days = pd.date_range('2018-01-08', periods=4, tz='UTC')
    rows = pd.DataFrame([record('2018-01-01T11:00:00', 1.), record('2018-01-02T11:00:00', 2.)])
    result = m.asof_waveforms(rows, days)
    assert np.isnan(result.loc[0, 'BFZ_log_rms'])
    assert result.loc[1, 'BFZ_log_rms'] == np.log(1.)
    assert result.loc[2, 'BFZ_log_rms'] == np.log(2.)
    assert np.isnan(result.loc[3, 'BFZ_log_rms'])
    before = m.asof_waveforms(rows.iloc[:1], days[:2])
    pd.testing.assert_frame_equal(result.iloc[:2].reset_index(drop=True), before)


def test_offset_model_recovers_injected_signal_without_scaling_on_future():
    from scipy.special import expit
    m = load()
    assert hasattr(m, 'fit_offset'), 'Fixed baseline-offset scorer missing'
    rng = np.random.default_rng(19)
    x = rng.normal(size=(4000, 1))
    y = rng.binomial(1, expit(3*x[:, 0]))
    base = np.full(len(y), .5)
    fitted = m.fit_offset(x[:2000], y[:2000], base[:2000])
    assert np.allclose(fitted['means'][:1], x[:2000].mean(axis=0))
    probabilities = m.predict_offset(fitted, x[2000:], base[2000:])
    scores = m.paired_scores(y[2000:], probabilities, base[2000:])
    assert scores['brier_skill'] > .3
    assert scores['mean_log_gain'] > .15
    future = x[2000:].copy()
    future[-1] = 1e12
    predictions = m.predict_offset(fitted, future, base[2000:])
    assert np.allclose(probabilities[:-1], predictions[:-1])
    no_signal = m.fit_offset(np.empty((2000, 0)), y[:2000], base[:2000])
    control = m.predict_offset(no_signal, np.empty((2000, 0)), base[2000:])
    assert abs(m.paired_scores(y[2000:], control, base[2000:])['brier_skill']) < .02


def test_splits_purge_outcomes_crossing_era_boundaries():
    m = load()
    assert hasattr(m, 'era_masks'), 'Purged era splitter missing'
    days = pd.date_range('2018-11-01', '2019-01-15', tz='UTC')
    masks = m.era_masks(days)
    assert np.all(days[masks['train']]+pd.Timedelta(days=30) < pd.Timestamp('2019-01-01', tz='UTC'))
    assert not any(masks['train'] & masks['development'])
    assert masks['development'][days.get_loc('2019-01-01')]
    assert not masks['train'][days.get_loc('2018-12-15')]


def test_harness_self_test_rejects_weather_proxy_as_new_information(tmp_path):
    m = load()
    assert hasattr(m, 'self_test'), 'Executable scorer audit missing'
    report = m.self_test(tmp_path)
    assert report['status'] == 'passed'
    assert report['injected_signal']['brier_skill'] > .3
    assert abs(report['weather_proxy_increment']['brier_skill']) < .02
    assert abs(report['random_signal']['brier_skill']) < .02
    assert report['real_earthquake_scores_computed'] is False
    assert (tmp_path/'self_test.json').exists()
