"""Tests for the Hikurangi-7 inter-station ambient-noise feasibility gate (v1).

Hermetic: no network, no catalogue, no outcome.  The numeric core is exercised
with synthetic traces whose true dv/v is known, so a pass means the plumbing can
recover a velocity change -- never that a precursor exists.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "research" / "hikurangi7_ambient_noise_v1.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_ambient_noise_v1", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


an = _load()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _coda_like(n: int, fs: float, seed: int = 0) -> np.ndarray:
    """A deterministic, symmetric, coda-like correlation function.

    Real inter-station correlation functions are two-sided: the causal and
    acausal branches are mirror images.  The synthetic is built on the same lag
    grid the estimator uses, band-limited to 0.08-0.5 Hz with a ballistic
    arrival and an exponentially decaying coda, so windows well away from zero
    lag carry energy.
    """
    lags = an.cc_lags(n, fs)
    a = np.abs(lags)
    step = 0.05
    knots = np.arange(0.0, float(a.max()) + step, step)
    rng = np.random.default_rng(seed)
    vals = an._butter_band(rng.normal(size=knots.size), 1.0 / step, (0.08, 0.5))
    env = (1.0 - np.exp(-knots / 2.0)) * np.exp(-knots / 25.0)
    f = vals * env
    f += np.exp(-0.5 * ((knots - 15.0) / 2.5) ** 2) * np.sin(2 * np.pi * 0.15 * knots)
    return np.interp(a, knots, f)


def _stretch_trace(trace: np.ndarray, fs: float, delta: float) -> np.ndarray:
    """Stretch a two-sided correlation function about zero lag by (1+delta)."""
    lags = an.cc_lags(len(trace), fs)
    return np.interp(lags / (1.0 + delta), lags, trace, left=0.0, right=0.0)


# --------------------------------------------------------------------------
# completeness
# --------------------------------------------------------------------------


def test_completeness_full_coverage_is_one():
    fs = 20.0
    traces = [(0.0, np.zeros(int(3600 * fs))), (3600.0, np.zeros(int(3600 * fs)))]
    c = an.coverage(traces, requested_seconds=7200.0, fs=fs)
    assert c["duty"] == pytest.approx(1.0, abs=1e-9)
    assert c["n_gaps"] == 0


def test_completeness_missing_hour_shows_gap():
    fs = 20.0
    traces = [(0.0, np.zeros(int(3600 * fs))), (7200.0, np.zeros(int(3600 * fs)))]
    c = an.coverage(traces, requested_seconds=10800.0, fs=fs)
    assert c["duty"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert c["n_gaps"] == 1
    assert c["largest_gap_s"] == pytest.approx(3600.0, abs=1e-6)


def test_completeness_counts_short_trace_as_partial():
    fs = 20.0
    traces = [(0.0, np.zeros(int(1800 * fs)))]
    c = an.coverage(traces, requested_seconds=3600.0, fs=fs)
    assert c["duty"] == pytest.approx(0.5, abs=1e-6)


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------


def test_preprocess_removes_out_of_band_energy():
    fs = 20.0
    n = int(600 * fs)
    t = np.arange(n) / fs
    lo = np.sin(2 * np.pi * 0.2 * t)          # in band
    hi = np.sin(2 * np.pi * 5.0 * t)          # out of band
    x = lo + 5.0 * hi
    y = an.preprocess(x, fs, band=(0.08, 0.5))
    # correlation with the in-band component must dominate the out-of-band one
    c_lo = abs(np.dot(y, lo)) / (np.linalg.norm(y) * np.linalg.norm(lo))
    c_hi = abs(np.dot(y, hi)) / (np.linalg.norm(y) * np.linalg.norm(hi))
    assert c_lo > 10 * c_hi


def test_preprocess_is_unit_rms_after_clipping():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20000)
    x[::997] = 1e6  # spikes
    y = an.preprocess(x, 20.0, band=(0.08, 0.5))
    rms = float(np.sqrt(np.mean(y**2)))
    assert 0.5 < rms < 2.0  # clipping removes the spikes, whitening preserves scale


# --------------------------------------------------------------------------
# cross-correlation
# --------------------------------------------------------------------------


def test_cross_correlation_finds_known_lag():
    fs = 20.0
    n = int(600 * fs)
    rng = np.random.default_rng(2)
    common = rng.normal(size=n)
    common = np.convolve(common, np.ones(15) / 15.0, mode="same")
    lag_s = 12.0
    shift = int(lag_s * fs)
    a = common + 0.2 * rng.normal(size=n)
    b = np.concatenate([np.zeros(shift), common[: n - shift]]) + 0.2 * rng.normal(size=n)
    cc, lags = an.cross_correlate(a, b, fs, max_lag_s=60.0)
    peak = lags[int(np.argmax(np.abs(cc)))]
    assert peak == pytest.approx(lag_s, abs=1.0 / fs * 2)


def test_cross_correlation_peak_is_normalised():
    fs = 20.0
    rng = np.random.default_rng(3)
    x = rng.normal(size=int(300 * fs))
    y = rng.normal(size=int(300 * fs))
    cc, _ = an.cross_correlate(x, y, fs, max_lag_s=30.0)
    assert np.max(np.abs(cc)) <= 1.0 + 1e-9


# --------------------------------------------------------------------------
# dv/v estimator
# --------------------------------------------------------------------------


def test_stretch_dvv_zero_for_identical():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    dvv, err, n = an.stretch_dvv(ref, ref, fs, coda=(20.0, 90.0), eps_max=0.03)
    assert abs(dvv) < 1e-4
    assert n >= 3


def test_stretch_dvv_recovers_injected_velocity_drop():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    delta = 0.005  # 0.5 % slower -> dv/v = -0.5 %
    cur = _stretch_trace(ref, fs, delta)
    dvv, err, _ = an.stretch_dvv(cur, ref, fs, coda=(20.0, 90.0), eps_max=0.03)
    assert dvv == pytest.approx(-delta, abs=2e-4)
    assert err >= 0.0


def test_stretch_dvv_recovers_injected_velocity_rise():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    delta = -0.004
    cur = _stretch_trace(ref, fs, delta)
    dvv, _, _ = an.stretch_dvv(cur, ref, fs, coda=(20.0, 90.0), eps_max=0.03)
    assert dvv == pytest.approx(-delta, abs=2e-4)


def test_repeatability_of_identical_stacks_is_zero():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    stacks = [ref, ref, ref]
    out = an.repeatability(stacks, fs, coda=(20.0, 90.0))
    assert out["n_pairs"] == 3
    assert out["median_abs_dvv"] < 1e-5


# --------------------------------------------------------------------------
# SNR / symmetry
# --------------------------------------------------------------------------


def test_snr_high_for_clean_arrival():
    fs = 20.0
    n = int(400 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(4)
    burst = np.exp(-0.5 * ((t - 40.0) / 2.0) ** 2)
    x = burst + 0.3 * rng.normal(size=n)
    shift = int(40.0 * fs)
    y = np.concatenate([np.zeros(shift), burst[: n - shift]])
    y = y + 0.3 * rng.normal(size=n)
    cc, lags = an.cross_correlate(x, y, fs, max_lag_s=180.0)
    s = an.cc_snr(cc, lags, signal=(20.0, 70.0), noise=(120.0, 180.0))
    assert s > 5.0


def test_symmetry_one_for_symmetric_cc():
    fs = 10.0
    n = 2001
    lags = np.arange(-(n // 2), n // 2 + 1) / fs
    cc = np.exp(-np.abs(lags) / 20.0)
    assert an.cc_symmetry(cc, lags) == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------
# budget + blinding guards
# --------------------------------------------------------------------------


def test_budget_refuses_over_request_cap(tmp_path):
    b = an.Budget(tmp_path, max_requests=2, max_bytes=10_000)
    b.charge(100, "a")
    b.charge(100, "b")
    with pytest.raises(an.BudgetExceeded):
        b.charge(100, "c")


def test_budget_refuses_over_byte_cap(tmp_path):
    b = an.Budget(tmp_path, max_requests=10, max_bytes=1000)
    with pytest.raises(an.BudgetExceeded):
        b.charge(1001, "a")


def test_outcome_url_guard_rejects_catalogue_endpoints():
    for bad in (
        "https://service.geonet.org.nz/fdsnws/event/1/query?minmagnitude=5",
        "https://earthquake.usgs.gov/fdsnws/event/1/query",
        "https://example.org/label_v2.parquet",
    ):
        with pytest.raises(an.OutcomeAccess):
            an.assert_outcome_blind(bad)


def test_outcome_url_guard_allows_waveform_endpoints():
    for ok in (
        "https://service.geonet.org.nz/fdsnws/dataselect/1/query?station=BFZ",
        "https://service.geonet.org.nz/fdsnws/station/1/query?level=channel",
        "https://geonet-open-data.s3.ap-southeast-2.amazonaws.com/waveforms/miniseed",
    ):
        an.assert_outcome_blind(ok)


# --------------------------------------------------------------------------
# pair selection
# --------------------------------------------------------------------------


def test_pair_selection_respects_distance_band_and_epochs():
    stations = [
        {"sta": "AAA", "lat": -41.0, "lon": 175.0, "start": "2010-01-01T00:00:00", "end": ""},
        {"sta": "BBB", "lat": -40.2, "lon": 176.0, "start": "2010-01-01T00:00:00", "end": ""},
        {"sta": "CCC", "lat": -41.05, "lon": 175.05, "start": "2010-01-01T00:00:00", "end": ""},
        {"sta": "DDD", "lat": -45.0, "lon": 170.0, "start": "2010-01-01T00:00:00", "end": ""},
    ]
    pairs = an.select_pairs(stations, min_km=50.0, max_km=250.0)
    names = {(p["a"], p["b"]) for p in pairs}
    assert ("AAA", "BBB") in names
    assert ("AAA", "CCC") not in names  # ~7 km apart
    assert all("DDD" not in n for n in names)


def test_pair_selection_drops_pair_without_overlapping_epochs():
    stations = [
        {"sta": "AAA", "lat": -41.0, "lon": 175.0, "start": "2010-01-01T00:00:00", "end": "2015-01-01T00:00:00"},
        {"sta": "BBB", "lat": -40.2, "lon": 176.0, "start": "2020-01-01T00:00:00", "end": ""},
    ]
    assert an.select_pairs(stations, min_km=50.0, max_km=250.0) == []


# --------------------------------------------------------------------------
# plumbing: end-to-end synthetic recovery through the real pipeline
# --------------------------------------------------------------------------


def test_pipeline_preserves_a_known_coda_delay():
    """preprocess -> cross_correlate -> stack must keep a known 8 s delay.

    Plumbing only: a constant lag is a station-clock/geometry check, not a
    velocity change and not a precursor test.
    """
    from scipy.signal import fftconvolve

    fs = 20.0
    n = int(600 * fs)
    rng = np.random.default_rng(11)
    src = rng.normal(size=n)
    h = an._butter_band(rng.normal(size=int(60 * fs)), fs, (0.08, 0.5))
    h = h * np.exp(-np.arange(h.size) / fs / 25.0)
    delay = int(8.0 * fs)
    h_delayed = np.concatenate([np.zeros(delay), h[: h.size - delay]])

    def station(seed: int, resp: np.ndarray) -> np.ndarray:
        r = np.random.default_rng(seed)
        x = fftconvolve(src, resp, mode="same") + 0.7 * r.normal(size=n)
        return an.preprocess(x, fs, band=(0.08, 0.5))

    a = station(100, h)
    ccs = [an.cross_correlate(a, station(200 + k, h_delayed), fs, max_lag_s=40.0)[0]
           for k in range(4)]
    st = an.stack(ccs)
    lags = an.cc_lags(len(st), fs, 40.0)
    peak = float(lags[int(np.argmax(np.abs(st)))])
    assert peak == pytest.approx(8.0, abs=1.0)


def test_pipeline_stack_of_stretched_ccs_recovers_dvv():
    """Stack + estimator recover a known stretch applied to synthetic CCs."""
    fs = 20.0
    ref = _coda_like(int(120 * fs), fs)
    delta = 0.006
    cur = _stretch_trace(ref, fs, delta)
    rng = np.random.default_rng(21)
    refs = [ref + 0.02 * rng.normal(size=ref.size) for _ in range(4)]
    curs = [cur + 0.02 * rng.normal(size=cur.size) for _ in range(4)]
    dvv, err, nwin = an.stretch_dvv(an.stack(curs), an.stack(refs), fs,
                                    coda=(20.0, 60.0), eps_max=0.03)
    assert nwin >= 3
    assert dvv == pytest.approx(-delta, abs=5e-4)
