"""Tests for the Hikurangi-7 continuous ambient-noise dv/v measurement (v2).

Hermetic: no network, no catalogue, no outcome.  The numeric core is exercised on
synthetic correlation functions whose true dv/v is known, so a pass proves the
plumbing can recover a velocity change and that the acquisition bookkeeping is
honest -- never that a precursor exists.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "scripts" / "research" / "hikurangi7_ambient_noise_v2.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_ambient_noise_v2", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


an = _load()


# --------------------------------------------------------------------------
# synthetic helpers
# --------------------------------------------------------------------------


def _coda_like(n: int, fs: float, seed: int = 0) -> np.ndarray:
    """Deterministic two-sided coda-like correlation function."""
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
    lags = an.cc_lags(len(trace), fs)
    return np.interp(lags / (1.0 + delta), lags, trace, left=0.0, right=0.0)


# --------------------------------------------------------------------------
# completeness
# --------------------------------------------------------------------------


def test_coverage_full_day_is_one():
    fs = 20.0
    traces = [(0.0, np.zeros(int(12 * 3600 * fs))), (12 * 3600.0, np.zeros(int(12 * 3600 * fs)))]
    c = an.coverage(traces, requested_seconds=86400.0, fs=fs)
    assert c["duty"] == pytest.approx(1.0, abs=1e-9)
    assert c["n_gaps"] == 0


def test_coverage_missing_block_shows_gap():
    fs = 20.0
    traces = [(0.0, np.zeros(int(3600 * fs))), (7200.0, np.zeros(int(3600 * fs)))]
    c = an.coverage(traces, requested_seconds=10800.0, fs=fs)
    assert c["duty"] == pytest.approx(7200.0 / 10800.0, abs=1e-6)
    assert c["n_gaps"] == 1
    assert c["largest_gap_s"] == pytest.approx(3600.0, abs=0.1)


# --------------------------------------------------------------------------
# outcome blindness + budget
# --------------------------------------------------------------------------


def test_outcome_guard_rejects_catalogue_endpoints():
    with pytest.raises(an.OutcomeAccess):
        an.assert_outcome_blind("https://service.geonet.org.nz/fdsnws/event/1/query?x=1")
    with pytest.raises(an.OutcomeAccess):
        an.assert_outcome_blind("https://example.org/comcat/label/2026")


def test_outcome_guard_allows_waveform_endpoints():
    an.assert_outcome_blind("https://geonet-open-data.s3.ap-southeast-2.amazonaws.com/waveforms/miniseed/2026/2026.324/PUZ.NZ/2026.324.PUZ.10-HHZ.NZ.D")
    an.assert_outcome_blind("https://service.geonet.org.nz/fdsnws/dataselect/1/query?station=PUZ")


def test_budget_refuses_over_request_cap(tmp_path):
    b = an.Budget(max_requests=2, max_bytes=10**9, free_floor_bytes=0, ledger_dir=tmp_path)
    b.charge(1, "a")
    b.charge(1, "b")
    with pytest.raises(an.BudgetExceeded):
        b.charge(1, "c")


def test_budget_refuses_over_byte_cap(tmp_path):
    b = an.Budget(max_requests=100, max_bytes=100, free_floor_bytes=0, ledger_dir=tmp_path)
    b.charge(60, "a")
    with pytest.raises(an.BudgetExceeded):
        b.charge(60, "b")


def test_budget_counts_prior_receipts(tmp_path):
    ledger = tmp_path / "run.jsonl"
    an.append_receipt(ledger, {"event": "request_start", "id": "a", "ts": an.utcnow()})
    an.append_receipt(ledger, {"event": "request_end", "id": "a", "status": 200,
                               "bytes": 10, "ts": an.utcnow()})
    b = an.Budget(max_requests=1800, max_bytes=10**9, free_floor_bytes=0,
                  ledger_dir=tmp_path, ledger_path=ledger)
    assert b.requests == 1
    assert b.bytes == 10


# --------------------------------------------------------------------------
# planning: window, contiguity, trailing disjoint reference
# --------------------------------------------------------------------------


def _sizes_for(days, stubs=()):
    out = {}
    for d in days:
        s = {sta: 10_800_000 for sta in an.STATIONS}
        if d.isoformat() in stubs:
            s = {sta: 56_832 // len(an.STATIONS) for sta in an.STATIONS}
        out[d.isoformat()] = s
    return out


def test_resolve_window_picks_latest_complete_day():
    today = date(2026, 12, 3)
    days = [today - timedelta(days=k) for k in range(0, 36)]
    sizes = _sizes_for(days, stubs={(today - timedelta(days=3)).isoformat()})
    w = an.resolve_window(sizes, today)
    assert w["end_day"] == (today - timedelta(days=4)).isoformat()
    assert len(w["days"]) == 28
    assert len(w["reference"]) == 21
    assert len(w["current"]) == 7
    # contiguous, reference strictly before current, no overlap
    ds = [date.fromisoformat(d) for d in w["days"]]
    assert all((ds[i + 1] - ds[i]).days == 1 for i in range(len(ds) - 1))
    assert date.fromisoformat(w["reference"][-1]) + timedelta(days=1) == date.fromisoformat(w["current"][0])
    assert not set(w["reference"]) & set(w["current"])


def test_build_plan_is_6_stations_x_28_days():
    today = date(2026, 12, 3)
    days = [today - timedelta(days=k) for k in range(0, 36)]
    sizes = _sizes_for(days)
    w = an.resolve_window(sizes, today)
    plan = an.build_plan(w)
    assert len(plan["objects"]) == 6 * 28
    ids = {o["id"] for o in plan["objects"]}
    assert len(ids) == 6 * 28
    assert {o["station"] for o in plan["objects"]} == set(an.STATIONS)
    ref = [o for o in plan["objects"] if o["role"] == "reference"]
    cur = [o for o in plan["objects"] if o["role"] == "current"]
    assert len(ref) == 6 * 21 and len(cur) == 6 * 7
    assert all(o["url"].startswith("https://") for o in plan["objects"])
    assert an.plan_sha(plan) == an.plan_sha(plan)


def test_resolve_window_refuses_missing_day():
    today = date(2026, 12, 3)
    days = [today - timedelta(days=k) for k in range(0, 36)]
    sizes = _sizes_for(days)
    del sizes[(today - timedelta(days=10)).isoformat()]
    with pytest.raises(an.WindowUnavailable):
        an.resolve_window(sizes, today)


# --------------------------------------------------------------------------
# epochs
# --------------------------------------------------------------------------


def test_epoch_for_day_picks_covering_epoch():
    eps = [
        {"start": "2013-08-07T00:00:01", "end": "2021-11-01T22:11:00", "cha": "HHZ", "loc": "10"},
        {"start": "2021-11-02T03:28:00", "end": "", "cha": "HHZ", "loc": "10"},
    ]
    e = an.epoch_for_day(eps, "2026-09-08")
    assert e is not None and e["start"].startswith("2021")
    assert an.epoch_for_day(eps, "2021-11-02") is None


def test_epoch_stability_flags_a_change():
    rows = [{"sta": "PUZ", "day": d, "loc": "10", "cha": "HHZ", "fs": 100.0}
            for d in ("2026-11-01", "2026-11-02", "2026-11-03")]
    assert an.epoch_stability(rows)["stable"] is True
    rows[2] = {"sta": "PUZ", "day": "2026-11-03", "loc": "00", "cha": "HHZ", "fs": 100.0}
    out = an.epoch_stability(rows)
    assert out["stable"] is False
    assert any(c["sta"] == "PUZ" for c in out["changes"])


# --------------------------------------------------------------------------
# dv/v estimators
# --------------------------------------------------------------------------


def test_stretch_dvv_recovers_injected_drop():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    delta = 0.005
    cur = _stretch_trace(ref, fs, delta)
    dvv, err, used = an.stretch_dvv(cur, ref, fs, coda=(20.0, 90.0), eps_max=0.03)
    assert dvv == pytest.approx(-delta, abs=2e-4)
    assert used >= 3


def test_mwcs_zero_for_identical():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    out = an.mwcs_dvv(ref, ref, fs, coda=(20.0, 90.0))
    assert abs(out["dvv"]) < 5e-4
    assert out["n_windows"] >= 2


def test_mwcs_agrees_with_stretch_on_injected_change():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    delta = 0.006
    cur = _stretch_trace(ref, fs, delta)
    st, _, _ = an.stretch_dvv(cur, ref, fs, coda=(20.0, 90.0), eps_max=0.03)
    mw = an.mwcs_dvv(cur, ref, fs, coda=(20.0, 90.0))
    assert mw["dvv"] == pytest.approx(-delta, abs=1.5e-3)
    assert abs(mw["dvv"] - st) <= 1.5e-3


def test_correlation_coefficient_identical_is_one():
    fs = 20.0
    ref = _coda_like(int(200 * fs), fs)
    r = an.correlation_coefficient(ref, ref, coda=(20.0, 90.0))
    assert r == pytest.approx(1.0, abs=1e-6)


def test_correlation_coefficient_drops_for_unrelated():
    fs = 20.0
    n = int(200 * fs)
    rng = np.random.default_rng(12)
    a = an._butter_band(rng.normal(size=n), fs, (0.08, 0.5))
    b = an._butter_band(np.random.default_rng(13).normal(size=n), fs, (0.08, 0.5))
    r = an.correlation_coefficient(a, b, coda=(20.0, 90.0))
    assert abs(r) < 0.3


# --------------------------------------------------------------------------
# precision under dependence
# --------------------------------------------------------------------------


def test_precision_naive_and_adjusted_for_white_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(size=400)
    out = an.precision_under_dependence(x)
    assert out["n_eff"] > 100
    assert out["se_adjusted"] == pytest.approx(out["se_naive"], rel=0.5)


def test_precision_is_inflated_for_autocorrelated_series():
    rng = np.random.default_rng(4)
    n = 2000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + rng.normal(scale=1.0)
    out = an.precision_under_dependence(x)
    assert out["lag1"] > 0.8
    assert out["n_eff"] < out["n"] / 5
    assert out["se_adjusted"] > 2.0 * out["se_naive"]


def test_block_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(5)
    x = rng.normal(loc=1.0, size=300)
    ci = an.block_bootstrap_ci(x, block=7, n_boot=300, seed=1)
    assert ci["lo"] < ci["mean"] < ci["hi"]


# --------------------------------------------------------------------------
# resampling / compression invariance
# --------------------------------------------------------------------------


def test_decimate_to_preserves_band_limited_signal():
    fs = 100.0
    rng = np.random.default_rng(6)
    t = np.arange(int(600 * fs)) / fs
    x = (np.sin(2 * np.pi * 0.15 * t) + 0.5 * np.sin(2 * np.pi * 0.3 * t)
         + 0.2 * rng.normal(size=t.size))
    y, fs2 = an.decimate_to(x, fs, 20.0)
    assert fs2 == pytest.approx(20.0)
    assert y.size == pytest.approx(x.size / 5, rel=0.01)
    # the 0.15 Hz line survives
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    freqs = np.fft.rfftfreq(y.size, 1 / fs2)
    peak = freqs[int(np.argmax(spec))]
    assert abs(peak - 0.15) < 0.02


# --------------------------------------------------------------------------
# receipts and verification
# --------------------------------------------------------------------------


def test_receipts_are_append_only(tmp_path):
    p = tmp_path / "run.jsonl"
    an.append_receipt(p, {"event": "request_start", "id": "a", "ts": "t0"})
    an.append_receipt(p, {"event": "request_end", "id": "a", "status": 200, "bytes": 3, "ts": "t1"})
    rows = an.read_receipts(p)
    assert len(rows) == 2
    assert rows[0]["event"] == "request_start"
    assert rows[1]["bytes"] == 3


def test_verify_detects_hash_mismatch(tmp_path):
    raw = tmp_path / "raw"
    rec = tmp_path / "receipts" / "objects"
    raw.mkdir(parents=True)
    rec.mkdir(parents=True)
    body = b"0123456789"
    (raw / "PUZ.2026.324.D").write_bytes(body)
    plan = {"objects": [{"id": "PUZ.2026.324", "station": "PUZ",
                         "url": "https://x/y", "file": "PUZ.2026.324.D"}]}
    (rec / "PUZ.2026.324.json").write_text(json.dumps(
        {"ok": True, "bytes": len(body), "sha256": "deadbeef"}), encoding="utf-8")
    out = an.verify_objects(plan, rec, raw)
    assert out["n_mismatch"] == 1
    assert out["ok"] is False


def test_verify_detects_missing_file(tmp_path):
    raw = tmp_path / "raw"
    rec = tmp_path / "receipts" / "objects"
    raw.mkdir(parents=True)
    rec.mkdir(parents=True)
    plan = {"objects": [{"id": "PUZ.2026.324", "station": "PUZ",
                         "url": "https://x/y", "file": "PUZ.2026.324.D"}]}
    out = an.verify_objects(plan, rec, raw)
    assert out["n_missing"] == 1
    assert out["ok"] is False
