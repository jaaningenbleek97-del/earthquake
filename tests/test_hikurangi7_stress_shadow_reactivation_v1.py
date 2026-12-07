"""Hermetic tests for the Hikurangi-7 stress-shadow reactivation feasibility audit.

Run: .venv/Scripts/python.exe -m pytest tests/test_hikurangi7_stress_shadow_reactivation_v1.py -q
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_stress_shadow_reactivation_v1.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_stress_shadow_reactivation_v1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def m():
    return _load()


# ---------------------------------------------------------------- moment tensor
def test_moment_tensor_is_symmetric_and_traceless(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 6.5)
    assert np.allclose(mt, mt.T)
    assert abs(np.trace(mt)) < 1e-6 * np.abs(mt).max()


def test_nodal_plane_swap_leaves_moment_tensor_unchanged(m):
    n, s = m.unit_vectors(45.0, 12.0, 90.0)
    mt_a = m.moment_tensor_from_vectors(n, s, 6.5)
    mt_b = m.moment_tensor_from_vectors(s, n, 6.5)
    assert np.allclose(mt_a, mt_b)


def test_moment_tensor_scales_with_moment_magnitude(m):
    m0_a = m.scalar_moment(6.0)
    m0_b = m.scalar_moment(7.0)
    assert m0_b / m0_a == pytest.approx(10 ** 1.5, rel=1e-12)
    mt_a = m.moment_tensor(45.0, 12.0, 90.0, 6.0)
    mt_b = m.moment_tensor(45.0, 12.0, 90.0, 7.0)
    assert np.linalg.norm(mt_b) / np.linalg.norm(mt_a) == pytest.approx(10 ** 1.5, rel=1e-12)


# ------------------------------------------------------------------- static CFS
def test_static_cfs_decays_as_inverse_cube(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 7.0)
    src = np.array([0.0, 0.0, 15000.0])
    plane = (45.0, 12.0, 90.0)
    values = []
    for r_km in (20.0, 40.0, 80.0):
        rec = np.array([r_km * 1000.0, 0.0, 15000.0])
        values.append(m.static_cfs(mt, src, rec, plane)["cfs_bar"] * (r_km * 1000.0) ** 3)
    assert max(values) / min(values) == pytest.approx(1.0, rel=2e-2)


def test_reversing_receiver_slip_flips_shear_sign(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 6.8)
    src = np.array([0.0, 0.0, 12000.0])
    rec = np.array([25000.0, 0.0, 12000.0])
    a = m.static_cfs(mt, src, rec, (45.0, 12.0, 90.0))
    b = m.static_cfs(mt, src, rec, (45.0, 12.0, 270.0))
    assert a["tau_bar"] * b["tau_bar"] < 0


def test_static_cfs_is_finite_and_small_at_30km_for_m65(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 6.5)
    out = m.static_cfs(mt, np.array([0.0, 0.0, 15000.0]),
                       np.array([30000.0, 0.0, 15000.0]), (45.0, 12.0, 90.0))
    assert np.isfinite(out["cfs_bar"])
    assert 0.01 < abs(out["cfs_bar"]) < 10.0


def test_vertical_rotation_preserves_moment_norm(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 6.8)
    rot = m.rotate_moment_vertical(mt, 90.0)
    assert np.allclose(rot, rot.T)
    assert abs(np.trace(rot)) < 1e-6 * np.abs(rot).max()
    assert np.linalg.norm(rot) == pytest.approx(np.linalg.norm(mt), rel=1e-12)


def test_vertical_rotation_changes_cfs(m):
    mt = m.moment_tensor(45.0, 12.0, 90.0, 6.8)
    src = np.array([0.0, 0.0, 12000.0])
    rec = np.array([20000.0, 0.0, 12000.0])
    a = m.static_cfs(mt, src, rec, (45.0, 12.0, 90.0))["cfs_bar"]
    b = m.static_cfs(m.rotate_moment_vertical(mt, 90.0), src, rec, (45.0, 12.0, 90.0))["cfs_bar"]
    assert abs(a - b) > 1e-6


# --------------------------------------------------------------------- geometry
def test_haversine_known_distance(m):
    # 1 degree of latitude is ~111.19 km
    assert m.haversine_km(-38.0, 178.0, -37.0, 178.0) == pytest.approx(111.19, abs=0.2)


def test_cell_assignment_covers_fixed_box(m):
    edges = m.CELL_EDGES
    assert edges[0] == -42.4 and edges[-1] == -37.0
    assert m.cell_index(-42.4) == 0
    assert m.cell_index(-37.0) == len(edges) - 2
    assert m.cell_index(-39.7) in (1, 2)


def test_decluster_is_causal(m):
    t = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    lat = np.array([-38.0, -38.0, -38.0])
    lon = np.array([178.0, 178.0, 178.0])
    mag = np.array([5.0, 5.0, 5.0])
    keep = m.causal_declutter_mask(t, lat, lon, mag, space_km=30.0, time_days=10.0)
    # The first event can never be dropped by a later event.
    assert keep[0]
    assert not keep[1] and not keep[2]


# --------------------------------------------------------------- audit helpers
def test_mechanism_completeness_detects_missing_tensor(m):
    import pandas as pd
    frame = pd.DataFrame({
        "cmt_id": ["a", "b"],
        "rake": [90.0, 45.0],
    })
    out = m.mechanism_completeness(frame)
    assert out["n"] == 2
    assert out["has_rake"] == 2
    assert out["has_strike_dip"] == 0
    assert out["full_tensor_share"] == 0.0


def test_availability_lag_quantiles(m):
    import pandas as pd
    frame = pd.DataFrame({
        "observed_at": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01"], utc=True),
        "available_at": pd.to_datetime(["2020-01-08", "2020-01-15", "2020-02-01"], utc=True),
    })
    out = m.availability_lag_days(frame)
    assert out["median"] == pytest.approx(14.0)
    assert out["share_le_7d"] == pytest.approx(1 / 3)


def test_suppression_requires_both_negative_cfs_and_low_rate(m):
    # Negative CFS alone is not "demonstrably suppressed".
    assert not m.is_suppressed(cfs_bar=-0.2, observed=10, baseline_rate_per_day=1.0,
                               days=14.0, min_expected=3.0)
    # Low rate alone is not "demonstrably suppressed".
    assert not m.is_suppressed(cfs_bar=0.0, observed=1, baseline_rate_per_day=1.0,
                               days=14.0, min_expected=3.0)
    assert m.is_suppressed(cfs_bar=-0.2, observed=1, baseline_rate_per_day=1.0,
                           days=14.0, min_expected=3.0)


def test_reopening_requires_negative_cfs_and_high_rate(m):
    assert not m.is_reopened(cfs_bar=0.2, observed=10, suppressed_rate_per_day=0.1, days=7.0)
    assert not m.is_reopened(cfs_bar=-0.2, observed=1, suppressed_rate_per_day=0.1, days=7.0)
    assert m.is_reopened(cfs_bar=-0.2, observed=10, suppressed_rate_per_day=0.1, days=7.0)


def test_gate_evaluation_fails_closed_without_tensors(m):
    audit = {
        "mechanism": {"full_tensor_share": 0.0},
        "availability": {"observed_vintage_share": 0.0},
        "sign": {"evaluable_pairs": 0, "stable_share": None},
        "suppression": {"observed_episodes": 0},
        "comparison": {"evaluable_share": 0.0},
        "sample": {"eligible_windows": 0},
    }
    gates = m.evaluate_gates(audit)
    assert gates["all_pass"] is False
    assert gates["association_allowed"] is False
    assert gates["first_failed"] in {"G1_mechanism", "G2_availability", "G3_sign_precision",
                                     "G4_suppression", "G5_comparison", "G6_sample"}


def test_association_is_blocked_when_any_gate_fails(m):
    gates = {"G1_mechanism": {"passed": False}, "G2_availability": {"passed": True}}
    assert m.association_allowed(gates) is False
    gates = {"G1_mechanism": {"passed": True}, "G2_availability": {"passed": True}}
    assert m.association_allowed(gates) is True


def test_evaluate_gates_all_pass_is_go(m):
    audit = {
        "mechanism": {"full_tensor_share": 0.95},
        "availability": {"observed_vintage_share": 0.95, "median_lag_days": 5.0},
        "sign": {"evaluable_pairs": 200, "stable_share": 0.95},
        "suppression": {"observed_episodes": 40},
        "comparison": {"evaluable_share": 0.95},
        "sample": {"eligible_windows": 40},
    }
    gates = m.evaluate_gates(audit)
    assert gates["all_pass"] is True
    assert gates["association_allowed"] is True
    assert gates["first_failed"] is None


def test_evaluate_gates_reports_g1_first(m):
    audit = {
        "mechanism": {"full_tensor_share": 0.0},
        "availability": {"observed_vintage_share": 0.0},
        "sign": {"evaluable_pairs": 0, "stable_share": None},
        "suppression": {"observed_episodes": 0},
        "comparison": {"evaluable_share": 0.0},
        "sample": {"eligible_windows": 0},
    }
    gates = m.evaluate_gates(audit)
    assert gates["first_failed"] == "G1_mechanism"
    assert gates["association_allowed"] is False


def test_source_radius_increases_with_magnitude(m):
    assert m.source_radius_km(5.5) < m.source_radius_km(6.5) < m.source_radius_km(7.5)


def test_poisson_cdf_known_values(m):
    assert m.poisson_cdf(0, 1.0) == pytest.approx(math.exp(-1.0))
    assert m.poisson_cdf(3, 3.0) == pytest.approx(0.6472318888, rel=1e-6)
    assert m.poisson_cdf(0, 14.0) < 1e-5


def test_mechanism_completeness_with_full_tensor(m):
    import pandas as pd
    frame = pd.DataFrame({"strike": [45.0, None], "dip": [12.0, 20.0],
                          "rake": [90.0, 45.0]})
    out = m.mechanism_completeness(frame)
    assert out["n"] == 2
    assert out["has_strike_dip"] == 1
    assert out["full_tensor"] == 1
    assert out["full_tensor_share"] == 0.5


def test_availability_empty_is_zero(m):
    import pandas as pd
    out = m.availability_lag_days(pd.DataFrame())
    assert out["n"] == 0 and out["median"] is None and out["share_le_7d"] == 0.0


def test_earlier_event_is_not_dropped_by_a_later_larger_parent(m):
    t = np.array(["2020-01-01", "2020-01-05"], dtype="datetime64[ns]")
    lat = np.array([-38.0, -38.0]); lon = np.array([178.0, 178.0])
    mag = np.array([4.0, 6.0])
    keep = m.causal_declutter_mask(t, lat, lon, mag, space_km=30.0, time_days=10.0)
    assert keep[0]
    assert keep[1]


def test_cell_index_clamps_outside_values(m):
    assert m.cell_index(-50.0) == 0
    assert m.cell_index(0.0) == len(m.CELL_EDGES) - 2


def test_declaration_hash_is_order_independent(m):
    a = {"x": 1, "y": [2, 3]}
    b = {"y": [2, 3], "x": 1}
    assert m.declaration_hash(a) == m.declaration_hash(b)


def test_write_protocol_refuses_a_mutated_declaration(m, tmp_path):
    decl = {"audit_version": "test", "declaration_sha256": "abc"}
    (tmp_path / "protocol.json").write_text('{"audit_version": "test", "declaration_sha256": "abc"}',
                                            encoding="utf-8")
    with pytest.raises(SystemExit):
        m.write_protocol(tmp_path, {"audit_version": "other", "declaration_sha256": "def"})
