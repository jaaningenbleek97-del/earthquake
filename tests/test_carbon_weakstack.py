"""Tests for the frozen Carbon weak-driver stack (research-only).

The scoring path must never let an evaluation-period value set a mean, a sign or
a coefficient, and the non-overlap mask must never fall back to overlapping
days. These tests pin those invariants plus the small statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))

import carbon_weakstack as cw  # noqa: E402


def test_standardise_uses_fit_block_only_and_sits_missing_out():
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 2.0, 500)
    fit = np.zeros(500, dtype=bool)
    fit[:300] = True
    x[400:410] = np.nan
    z, meta = cw.standardise_sitout(x, fit)
    assert abs(meta["mu"] - np.mean(x[fit])) < 1e-9
    assert abs(meta["sd"] - np.std(x[fit])) < 1e-9
    assert np.all(z[400:410] == 0.0)  # missing sits out, not imputed to a clock
    assert np.nanmax(np.abs(z)) <= cw.PROTOCOL["clip_z"] + 1e-12
    assert abs(float(np.mean(z[fit])) ) < 1e-9


def test_standardise_ignores_evaluation_values():
    x = np.arange(400, dtype=float)
    fit = np.zeros(400, dtype=bool)
    fit[:200] = True
    z1, m1 = cw.standardise_sitout(x, fit)
    y = x.copy()
    y[200:] += 1e6  # a huge shift only in the evaluation block
    z2, m2 = cw.standardise_sitout(y, fit)
    assert m1 == m2
    assert np.allclose(z1[:200], z2[:200])


def test_orientation_planted_positive_and_noise_sits_out():
    rng = np.random.default_rng(3)
    n = 4000
    y = (rng.random(n) < 0.2).astype(float)
    climate = np.full(n, 0.2)
    planted = np.where(y > 0, 1.0, -1.0) + rng.normal(0, 0.1, n)
    noise = rng.normal(0, 1, n)
    z = {"amr": planted, "polar": noise, "solar": noise[::-1].copy()}
    fit = np.ones(n, dtype=bool)
    out = cw.orient_drivers(z, y, climate, fit)
    assert out["amr"]["sign"] == 1 and out["amr"]["rule"] == "predeclared_plus"
    assert abs(out["polar"]["sign"]) <= 1


def test_amr_strong_negative_flips_but_never_reads_eval():
    rng = np.random.default_rng(4)
    n = 3000
    y = (rng.random(n) < 0.25).astype(float)
    climate = np.full(n, 0.25)
    amr = np.where(y > 0, -1.0, 1.0) + rng.normal(0, 0.05, n)
    fit = np.zeros(n, dtype=bool)
    fit[:2000] = True
    out = cw.orient_drivers({"amr": amr, "polar": np.zeros(n), "solar": np.zeros(n)}, y, climate, fit)
    assert out["amr"]["sign"] == -1
    assert out["amr"]["rule"] == "data_flip"


def test_orientation_does_not_use_evaluation_rows():
    rng = np.random.default_rng(5)
    n = 2000
    y = np.zeros(n)
    y[:1000] = rng.random(1000) < 0.2
    y[1000:] = rng.random(1000) < 0.2
    climate = np.full(n, 0.2)
    amr = rng.normal(0, 1, n)
    fit = np.zeros(n, dtype=bool)
    fit[:1000] = True
    base = cw.orient_drivers({"amr": amr, "polar": amr, "solar": amr}, y, climate, fit)
    y2 = y.copy()
    y2[1000:] = 1.0
    after = cw.orient_drivers({"amr": amr, "polar": amr, "solar": amr}, y2, climate, fit)
    assert base["amr"]["sign"] == after["amr"]["sign"]
    assert base["polar"]["sign"] == after["polar"]["sign"]


def test_ridge_recovers_planted_stack_and_shrinks_with_c():
    rng = np.random.default_rng(6)
    n = 8000
    stack = rng.normal(0, 1, n)
    climate = np.full(n, 0.2)
    zc = cw._logit(climate)
    p = cw._expit(zc + 0.9 * stack)
    y = (rng.random(n) < p).astype(float)
    fit = np.ones(n, dtype=bool)
    strong = cw.fit_ridge_logit(zc, stack, y, fit, C=1.0)
    weak = cw.fit_ridge_logit(zc, stack, y, fit, C=0.01)
    assert strong["ok"] and weak["ok"]
    assert strong["theta"]["s"] > 0.4
    assert abs(weak["theta"]["s"]) < strong["theta"]["s"]


def test_calibration_only_has_no_stack_coefficient():
    n = 500
    zc = np.zeros(n)
    y = np.zeros(n)
    out = cw.fit_ridge_logit(zc, None, y, np.ones(n, dtype=bool), C=0.05)
    assert "s" not in out["theta"]
    pred = cw.apply_ridge_logit(out, zc, np.ones(n))
    assert np.allclose(pred, cw._expit(zc + out["theta"]["a"]), atol=1e-12)


def test_ridge_refuses_thin_fit():
    out = cw.fit_ridge_logit(np.zeros(30), np.zeros(30), np.zeros(30), np.ones(30, dtype=bool))
    assert not out["ok"] and out["reason"] == "too_few_rows"


def test_nonoverlap_mask_never_falls_back():
    mask = np.zeros(400, dtype=bool)
    mask[10:200] = True
    out = cw.eval_nonoverlap(mask, 30)
    idx = np.flatnonzero(out)
    assert idx.size == len(range(10, 200, 30))
    assert np.all(np.diff(idx) >= 30)
    assert np.all(mask[idx])


def test_nonoverlap_mask_short_block_stays_strict():
    mask = np.zeros(100, dtype=bool)
    mask[5:15] = True  # only 10 closed days, fewer than min_keep
    out = cw.eval_nonoverlap(mask, 30)
    idx = np.flatnonzero(out)
    assert idx.tolist() == [5]


def test_block_bootstrap_detects_positive_and_noise():
    rng = np.random.default_rng(7)
    pos = np.full(500, 0.01)
    out = cw.block_bootstrap_ci(pos, block=30, n_boot=400)
    assert out["lo"] > 0 and out["p_le_zero"] < 0.01
    noise = rng.normal(0, 0.1, 500)
    out_noise = cw.block_bootstrap_ci(noise, block=30, n_boot=400)
    assert out_noise["lo"] <= out_noise["mean"] <= out_noise["hi"]
    assert out_noise["hi"] - out_noise["lo"] > 0.0


def test_cluster_bootstrap_widths():
    rng = np.random.default_rng(8)
    d = rng.normal(0.01, 0.1, 120)
    out = cw.cluster_bootstrap_ci(d, n_boot=400)
    assert out["lo"] <= out["mean"] <= out["hi"]
    assert out["n"] == 120


def test_wilson_and_holm():
    w = cw.wilson(20, 100)
    assert abs(w["p"] - 0.2) < 1e-12 and w["lo"] < 0.2 < w["hi"]
    assert cw.wilson(0, 0)["p"] is None
    adj = cw.holm([0.01, 0.04, None, 0.03])
    assert adj[2] is None
    assert adj[0] <= adj[3] <= adj[1]
    assert adj[1] <= 0.12 + 1e-12


def test_stack_is_equal_weight_mean():
    z = {"amr": np.array([1.0, -1.0]), "polar": np.array([1.0, 1.0]), "solar": np.array([-1.0, 1.0])}
    s = cw.stack_series(z, {"amr": 1, "polar": 1, "solar": 0})
    assert np.allclose(s, [(1 + 1 + 0) / 3, (-1 + 1 + 0) / 3])
    two = cw.stack_series(z, {"amr": 1, "polar": -1, "solar": 1}, ("amr", "polar"))
    assert np.allclose(two, [0.0, -1.0])


def test_log_score_matches_manual():
    p = np.array([0.2, 0.8])
    y = np.array([0.0, 1.0])
    ls = cw.log_score(p, y)
    assert np.allclose(ls, [np.log(0.8), np.log(0.8)])


def test_phase_offsets_exposes_stride_luck():
    n = 700
    idx = np.arange(n)
    y = (idx % 2 == 0).astype(float)  # a hit on every even day
    p0 = np.full(n, 0.5)
    # Correct on even days, no better than climate on odd days.
    p = np.where(idx % 2 == 0, 0.9, 0.5)
    out = cw.phase_offsets([y], [p], [p0], 8)
    assert out["n_offsets"] == 8
    assert out["min"] < 1e-9
    assert out["max"] > 0.5
    assert out["max"] - out["min"] > 0.5


def test_information_gain_decomposition_is_additive():
    rng = np.random.default_rng(10)
    y = (rng.random(400) < 0.2).astype(float)
    p0 = np.clip(rng.normal(0.2, 0.03, 400), 1e-3, 0.9)
    p1 = np.clip(rng.normal(0.21, 0.03, 400), 1e-3, 0.9)
    p2 = np.clip(rng.normal(0.23, 0.03, 400), 1e-3, 0.9)
    pc = np.full(400, 0.2)
    ig = cw.information_gains(p0, p1, p2, pc, y)
    assert abs(ig["calibrated_vs_climate"] + ig["stack_vs_calibrated"] - ig["stack_vs_climate"]) < 1e-12
    assert abs(ig["constant_vs_climate"] + ig["calibrated_vs_constant"] - ig["calibrated_vs_climate"]) < 1e-12
    # A stack identical to the calibrated model must contribute exactly zero.
    same = cw.information_gains(p0, p1, p1, pc, y)
    assert abs(same["stack_vs_calibrated"]) < 1e-15
    assert abs(same["stack_vs_climate"] - same["calibrated_vs_climate"]) < 1e-15


def test_protocol_pins_primary_choices():
    assert cw.PROTOCOL["ridge_C"] == 0.05
    assert cw.PROTOCOL["regions"] == {"hikurangi": 5.0, "kermadec": 6.0}
    assert cw.PROTOCOL["primary_horizon"] == 30
    assert cw.PROTOCOL["drivers"]["amr"].endswith("{region}")


def test_decide_requires_every_gate():
    good = {
        "status": "scored",
        "nonoverlap": {"stack": {"ig_vs_climate": 0.01}},
        "bss_stack_vs_climate": 0.02,
        "declared_orientation_beats_median": True,
    }
    assert cw.decide(good, 0.01) == "supported"
    assert cw.decide(good, 0.2) == "not_supported"
    assert cw.decide({**good, "bss_stack_vs_climate": -0.01}, 0.01) == "not_supported"
    assert cw.decide({**good, "declared_orientation_beats_median": False}, 0.01) == "not_supported"
    assert cw.decide({"status": "no_supported_folds"}, 0.01) == "unsupported_no_folds"
