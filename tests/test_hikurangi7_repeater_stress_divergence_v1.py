"""Tests for hikurangi7 repeater stress-divergence v1 (hermetic, no network).

Run: .venv/Scripts/python.exe -m pytest tests/test_hikurangi7_repeater_stress_divergence_v1.py -q
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_repeater_stress_divergence_v1.py"


def load_module():
    spec = importlib.util.spec_from_file_location("hikurangi7_rsd_v1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_module_exists():
    assert SCRIPT.exists(), f"missing {SCRIPT}"


def test_brune_ratio_shape():
    m = load_module()
    f = np.logspace(math.log10(2), math.log10(35), 60)
    r = m.brune_ratio_model(f, fc_ref=8.0, fc_ratio=1.6, amp_ratio=2.5)
    assert r.shape == f.shape
    assert np.all(np.isfinite(r))
    # low-frequency plateau equals amp_ratio
    assert r[0] == pytest.approx(2.5, rel=0.06)
    # a source with the higher corner frequency carries relatively more
    # high-frequency energy, so the ratio rises above the plateau
    assert r[-1] > r[0]


def test_fit_recovers_synthetic_ratio():
    m = load_module()
    rng = np.random.default_rng(7)
    f = np.logspace(math.log10(1.5), math.log10(40), 80)
    truth = m.brune_ratio_model(f, fc_ref=7.0, fc_ratio=1.45, amp_ratio=1.8)
    noisy = truth * (1.0 + 0.01 * rng.standard_normal(f.size))
    fit = m.fit_spectral_ratio(f, noisy)
    assert fit["ok"]
    assert fit["fc_ratio"] == pytest.approx(1.45, rel=0.05)
    assert fit["amp_ratio"] == pytest.approx(1.8, rel=0.05)
    assert fit["r2"] > 0.98


def test_stress_drop_proxy_scaling():
    m = load_module()
    # 10x moment and 2x corner -> 80x stress drop
    assert m.log10_stress_drop_ratio(math.log10(10.0), math.log10(2.0)) == pytest.approx(
        math.log10(80.0)
    )


def test_cc_align_recovers_shift():
    m = load_module()
    fs = 100.0
    rng = np.random.default_rng(3)
    x = rng.standard_normal(2000)
    y = np.zeros_like(x)
    shift = 37
    y[shift:] = x[:-shift]
    y += 0.01 * rng.standard_normal(x.size)
    cc, lag = m.cc_align(x, y, fs=fs, max_lag_s=1.0)
    assert cc > 0.95
    assert lag == pytest.approx(-shift / fs, abs=0.02)


def test_snr_gate_rejects_noise_and_accepts_signal():
    m = load_module()
    fs = 100.0
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(2000)
    sig = noise.copy()
    sig[1000:1200] *= 20.0
    assert m.window_snr(noise, fs, 1.0, 5.0, 9.0, 11.0) < 5.0
    sig2 = noise.copy()
    sig2[1000:1200] *= 20.0
    assert m.window_snr(sig2, fs, 1.0, 5.0, 9.0, 11.0) > 5.0


def test_protocol_guard_rejects_mutation(tmp_path):
    m = load_module()
    p = tmp_path / "protocol.json"
    m.write_protocol(p, {"a": 1, "b": [1, 2]})
    assert m.verify_protocol(p)
    p.write_text(json.dumps({"a": 2, "b": [1, 2]}), encoding="utf-8")
    assert not m.verify_protocol(p)


def test_power_arithmetic_flags_sparse_design():
    m = load_module()
    # 61 families, 347 events, 17 years, 3.65 target events/yr, 7-day horizon
    out = m.pair_window_expectation(
        n_events=347, n_families=61, n_years=17.0, target_per_year=3.85,
        horizon_days=7.0, close_pairs=30,
    )
    assert out["events_in_case_windows"] < 60
    assert out["expected_double_family_windows"] < 1.0


def test_outcome_guard_refuses_without_gate():
    m = load_module()
    with pytest.raises(RuntimeError, match="outcome"):
        m.associate_outcomes({}, {"gate_passed": False})


def test_parsed_family_table_is_consistent():
    m = load_module()
    fams = m.load_family_table()
    assert len(fams) >= 60
    assert sum(len(v) for v in fams.values()) >= 150
    assert len(fams["TT17"]) == 4
    assert len(fams["TT18"]) >= 4
