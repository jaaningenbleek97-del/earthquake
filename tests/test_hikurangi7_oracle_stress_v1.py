"""Tests for the independent Hikurangi M5+ / 7-day synthetic-detection stress test.

Pure-function tests are hermetic.  Integration tests use the checkout tapes and
are skipped when the archive is absent.

TDD note: this file was written before
``scripts/research/hikurangi7_oracle_stress_v1.py`` existed; the red receipt is
``data/eval/research/hikurangi7_oracle_stress_v1/tests_red.log``.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_oracle_stress_v1.py"
TAPE = ROOT / "data" / "eval" / "strategy_tape_2008_v2" / "tape.npz"


def _load_module():
    assert SCRIPT.exists(), f"missing implementation: {SCRIPT}"
    spec = importlib.util.spec_from_file_location("hikurangi7_oracle_stress_v1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ strict prefix
def test_causal_z_is_strict_prefix_invariant():
    mod = _load_module()
    rng = np.random.default_rng(3)
    x = rng.standard_normal(400)
    full = mod.causal_z(x, window=7)
    for k in (1, 2, 7, 8, 50, 200, 399):
        assert abs(mod.causal_z(x[: k + 1], window=7)[k] - full[k]) <= 1e-12


def test_causal_z_ignores_future_values():
    mod = _load_module()
    rng = np.random.default_rng(4)
    x = rng.standard_normal(300)
    base = mod.causal_z(x, window=7)
    for cut in (20, 100, 250):
        y = x.copy()
        y[cut + 1:] += 25.0
        assert np.allclose(mod.causal_z(y, window=7)[: cut + 1], base[: cut + 1], atol=0.0)


def test_causal_z_first_score_is_zero_for_constant_series():
    mod = _load_module()
    z = mod.causal_z(np.ones(30), window=7)
    assert np.all(z == 0.0)


# ------------------------------------------------------------------- injection
def test_injection_never_reaches_event_day():
    mod = _load_module()
    n = 200
    for e in (50, 100, 150):
        x = mod.inject_events(
            n, np.array([e]),
            leads=np.array([6.0]), fwhms=np.array([3.0]),
            signs=np.ones(1), present=np.ones(1, bool), amp=3.0,
        )
        assert np.all(x[e:] == 0.0)


def test_injection_does_not_wrap_at_boundaries():
    mod = _load_module()
    n = 80
    x = mod.inject_events(
        n, np.array([3]),
        leads=np.array([1.0]), fwhms=np.array([2.0]),
        signs=np.ones(1), present=np.ones(1, bool), amp=4.0,
    )
    assert x[:5].sum() > 0
    assert np.all(x[-20:] == 0.0)


def test_injection_scales_linearly_with_amplitude():
    mod = _load_module()
    n = 150
    anchors = np.array([80])
    args = dict(leads=np.array([5.0]), fwhms=np.array([3.0]),
                signs=np.ones(1), present=np.ones(1, bool))
    a = mod.inject_events(n, anchors, amp=1.0, **args)
    b = mod.inject_events(n, anchors, amp=2.5, **args)
    assert np.allclose(b, 2.5 * a)


def test_negative_polarity_is_the_mirror_image():
    mod = _load_module()
    n = 150
    anchors = np.array([80])
    pos = mod.inject_events(n, anchors, leads=np.array([5.0]), fwhms=np.array([3.0]),
                            signs=np.ones(1), present=np.ones(1, bool), amp=2.0)
    neg = mod.inject_events(n, anchors, leads=np.array([5.0]), fwhms=np.array([3.0]),
                            signs=-np.ones(1), present=np.ones(1, bool), amp=2.0)
    assert np.allclose(neg, -pos)


def test_missing_coverage_only_removes_events():
    mod = _load_module()
    n = 240
    anchors = np.array([40, 90, 140, 190])
    full = mod.inject_events(n, anchors, leads=np.full(4, 6.0), fwhms=np.full(4, 3.0),
                             signs=np.ones(4), present=np.ones(4, bool), amp=2.0)
    part = mod.inject_events(n, anchors, leads=np.full(4, 6.0), fwhms=np.full(4, 3.0),
                             signs=np.ones(4), present=np.array([True, False, True, False]),
                             amp=2.0)
    assert not np.allclose(full, part)
    assert np.all(part <= full)  # positive precursor, subset of bumps


def test_cap_policy_bounds_superposition():
    mod = _load_module()
    n = 300
    anchors = np.array([100, 101, 102, 150])
    args = dict(leads=np.zeros(4), fwhms=np.full(4, 2.0),
                signs=np.ones(4), present=np.ones(4, bool), amp=10.0)
    raw = mod.inject_events(n, anchors, policy="superpose", **args)
    capped = mod.inject_events(n, anchors, policy="cap", cap=5.0, **args)
    assert raw.max() > 5.0
    assert capped.max() <= 5.0 + 1e-12
    assert np.allclose(capped, np.clip(raw, -5.0, 5.0))


def test_drop_policy_keeps_pairwise_disjoint_supports():
    mod = _load_module()
    n = 400
    anchors = np.array([100, 104, 108, 200])
    args = dict(leads=np.zeros(4), fwhms=np.full(4, 3.0),
                signs=np.ones(4), present=np.ones(4, bool), amp=2.0)
    dropped = mod.inject_events(n, anchors, policy="drop", **args)
    # earliest-first: only the first of the 100/104/108 cluster survives
    assert dropped[:130].sum() < mod.inject_events(n, anchors, policy="superpose", **args)[:130].sum()
    assert dropped[190:230].sum() > 0


# --------------------------------------------------------------- overlap geometry
def test_overlap_drop_fraction_grows_with_support_width():
    mod = _load_module()
    rng = np.random.default_rng(5)
    anchors = np.sort(rng.choice(np.arange(300, 4000), size=120, replace=False))
    vals = [mod.overlap_drop_fraction(anchors, mod.support_half_width(mod.gaussian_sigma(f)))
            for f in (2.0, 3.0, 5.0, 7.0)]
    assert vals == sorted(vals)
    assert vals[0] < vals[-1]


def test_overlap_fraction_is_invariant_to_a_common_lead_shift():
    mod = _load_module()
    rng = np.random.default_rng(6)
    anchors = np.sort(rng.choice(np.arange(300, 4000), size=100, replace=False))
    half = mod.support_half_width(mod.gaussian_sigma(3.0))
    a = mod.overlap_drop_fraction(anchors, half)
    b = mod.overlap_drop_fraction(anchors - 14, half)
    assert a == b


# --------------------------------------------------------------------- scoring
def test_auc_and_ci_are_sane():
    mod = _load_module()
    y = np.array([0] * 10 + [1] * 10)
    perfect = np.concatenate([np.linspace(0.1, 0.4, 10), np.linspace(0.6, 0.9, 10)])
    inverted = -perfect
    assert mod.auc_ci(y, perfect)["auc"] == 1.0
    assert mod.auc_ci(y, inverted)["auc"] == 0.0
    lo, hi = mod.auc_ci(y, perfect)["ci95"]
    assert lo <= 1.0 <= hi


def test_sign_constrained_intercept_matches_base_rate():
    mod = _load_module()
    rng = np.random.default_rng(7)
    z = rng.standard_normal(5000)
    base = 0.08
    a = mod.fit_sign_constrained_intercept(z, slope=1.0, base_rate=base)
    p = 1.0 / (1.0 + np.exp(-(a + 1.0 * z)))
    assert abs(p.mean() - base) < 1e-3


def test_negative_polarity_gets_negative_brier_skill_when_sign_is_assumed_positive():
    mod = _load_module()
    rng = np.random.default_rng(8)
    n = 6000
    z = rng.standard_normal(n)
    # events are more likely when z is LOW: a negative-polarity precursor
    y = (rng.random(n) < np.clip(0.10 - 0.03 * z, 1e-4, 1.0)).astype(int)
    out = mod.proper_scores(y, z, cal_mask=np.arange(n) < n // 2,
                            eval_mask=np.arange(n) >= n // 2, slope=1.0)
    assert out["brier_skill"] < 0.0


def test_shift_pvalue_is_null_for_independent_scores_and_small_for_signal():
    mod = _load_module()
    rng = np.random.default_rng(9)
    n = 4000
    y = (rng.random(n) < 0.08).astype(int)
    null = rng.standard_normal(n)
    signal = y + 0.5 * rng.standard_normal(n)
    assert mod.shift_pvalue(y, null, n_shifts=99)["shift_p"] > 0.05
    assert mod.shift_pvalue(y, signal, n_shifts=99)["shift_p"] <= 0.05


def test_month_pool_excludes_actual_event_days():
    mod = _load_module()
    days = pd.date_range("2000-01-01", periods=4000, freq="D", tz="UTC")
    dev = np.array([10, 40, 300])
    pools = mod._month_day_pool(dev, days)
    for m, vals in pools.items():
        assert not set(dev.tolist()) & set(vals.tolist())
        assert len(vals) > 0


def test_control_is_null_handles_both_clean_and_by_amp_shapes():
    mod = _load_module()
    clean_shape = {"signed": {"auc_develop": 0.47, "shift_p": 0.95}}
    by_amp_shape = {"by_amp": {"2.0": {"signed": {"auc_develop": 0.54, "shift_p": 0.40}}}}
    bad = {"by_amp": {"2.0": {"signed": {"auc_develop": 0.70, "shift_p": 0.001}}}}
    assert mod.control_is_null(clean_shape) is True
    assert mod.control_is_null(by_amp_shape) is True
    assert mod.control_is_null(bad) is False


# ---------------------------------------------------------------- protocol I/O
def test_anchor_frame_round_trip(tmp_path):
    mod = _load_module()
    frame = pd.DataFrame({
        "event_day": ["2000-01-01", "2000-02-01"],
        "event_index": [10, 41],
        "observed_at": ["2000-01-01T03:00:00+00:00", "2000-02-01T04:00:00+00:00"],
        "era": ["develop", "develop"],
    })
    path = tmp_path / "anchors.csv"
    mod.write_frame(path, frame)
    back = mod.read_frame(path)
    pd.testing.assert_frame_equal(frame, back)
    assert mod.sha256_file(path)
