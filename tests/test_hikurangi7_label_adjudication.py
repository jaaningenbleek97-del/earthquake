"""Tests for the Hikurangi-7 event-by-event label adjudication (v1).

Pure-function tests are hermetic (no parquet). The module is loaded by path so the
research script stays standalone.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "research" / "hikurangi7_label_adjudication.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("hikurangi7_label_adjudication", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


hk = _load_module()


def _ev(rows):
    """rows: (id, iso, lon, lat, mag, type)"""
    df = pd.DataFrame(rows, columns=["event_id", "observed_at", "lon", "lat", "magnitude", "magnitude_type"])
    df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True)
    df["available_at"] = df["observed_at"] + pd.Timedelta(hours=48)
    df["depth_km"] = 10.0
    return df


# ------------------------------------------------------------------ geometry
def test_in_box_handles_antimeridian_and_excludes_far_lons():
    df = _ev([
        ("east", "2020-01-01T00:00:00Z", -179.9, -37.6, 6.5, "GNS"),
        ("inside", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "GNS"),
        ("greenwich", "2020-01-01T00:00:00Z", 0.0, -40.0, 5.0, "GNS"),
        ("west", "2020-01-01T00:00:00Z", 173.7, -40.0, 5.0, "GNS"),
    ])
    assert hk.in_box(df, 1.0).tolist() == [True, True, False, True]
    assert hk.in_box(df, 0.0).tolist() == [False, True, False, False]


# --------------------------------------------------------------------- dedup
def test_dedup_groups_near_coincident_rows_only():
    df = _ev([
        ("a1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.5, "GNS"),
        ("a2", "2020-01-01T00:00:20Z", 176.02, -40.01, 4.7, "GNS"),
        ("a3", "2020-01-01T00:10:00Z", 176.0, -40.0, 4.0, "GNS"),
    ])
    comp = hk.dedup_components(df)
    assert comp[0] == comp[1]
    assert comp[2] == -1
    out, stats = hk.dedup_apply(df, "keep_max_magnitude")
    assert len(out) == 2 and stats["removed"] == 1
    assert set(out["event_id"]) == {"a1", "a3"}


def test_dedup_policies_differ_on_coincident_pair():
    df = _ev([
        ("first", "2020-01-01T00:00:00Z", 176.0, -40.0, 4.2, "GNS"),
        ("later", "2020-01-01T00:00:15Z", 176.0, -40.0, 5.1, "GNS"),
    ])
    mx, _ = hk.dedup_apply(df, "keep_max_magnitude")
    mn, _ = hk.dedup_apply(df, "keep_min_magnitude")
    fi, _ = hk.dedup_apply(df, "keep_first_id")
    assert mx["event_id"].tolist() == ["later"]
    assert mn["event_id"].tolist() == ["first"]
    assert fi["event_id"].tolist() == ["first"]


def test_dedup_is_magnitude_blind():
    """A big and a small solution 5 s apart are still one component."""
    df = _ev([
        ("x", "2020-01-01T00:00:00Z", 176.0, -40.0, 3.6, "GNS"),
        ("y", "2020-01-01T00:00:05Z", 176.0, -40.0, 5.8, "GNS"),
    ])
    comp = hk.dedup_components(df)
    assert comp[0] == comp[1] >= 0


# ------------------------------------------------------------------ associate
def test_associate_prefers_tight_tier_and_is_one_to_one():
    a = _ev([("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "mww")])
    b = _ev([
        ("near", "2020-01-01T00:00:10Z", 176.05, -40.0, 4.9, "GNS"),
        ("far", "2020-01-01T00:00:20Z", 177.0, -40.0, 5.2, "GNS"),
    ])
    p = hk.associate(a, b)
    assert len(p) == 1
    assert p.iloc[0]["tier"] == "A"
    assert int(p.iloc[0]["j"]) == 0


def test_associate_does_not_assign_one_b_to_two_a():
    a = _ev([
        ("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "mww"),
        ("c2", "2020-01-01T00:00:05Z", 176.01, -40.0, 4.9, "mww"),
    ])
    b = _ev([("g1", "2020-01-01T00:00:03Z", 176.0, -40.0, 5.1, "GNS")])
    p = hk.associate(a, b)
    assert len(p) == 1
    assert len(set(p["j"])) == len(p)


def test_associate_tier_c_for_bad_location():
    a = _ev([("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "mww")])
    b = _ev([("g1", "2020-01-01T00:02:00Z", 177.5, -40.0, 5.0, "GNS")])  # ~128 km, 120 s
    p = hk.associate(a, b)
    assert len(p) == 1 and p.iloc[0]["tier"] in {"B", "C"}


def test_associate_no_match_beyond_gates():
    a = _ev([("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "mww")])
    b = _ev([("g1", "2020-01-01T03:00:00Z", 176.0, -40.0, 5.0, "GNS")])
    assert hk.associate(a, b).empty


def test_associate_marks_ambiguous_two_equal_candidates():
    a = _ev([("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.0, "mww")])
    b = _ev([
        ("g1", "2020-01-01T00:00:10Z", 176.02, -40.0, 5.0, "GNS"),
        ("g2", "2020-01-01T00:00:11Z", 176.02, -40.01, 5.0, "GNS"),
    ])
    p = hk.associate(a, b)
    assert len(p) == 1 and bool(p.iloc[0]["ambiguous"])


# ------------------------------------------------------------------ magnitudes
def test_mag_offset_stats_reports_median_and_spread():
    a = _ev([
        ("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.2, "mb"),
        ("c2", "2020-02-01T00:00:00Z", 176.0, -40.0, 5.4, "mb"),
        ("c3", "2020-03-01T00:00:00Z", 176.0, -40.0, 5.0, "mww"),
    ])
    b = _ev([
        ("g1", "2020-01-01T00:00:05Z", 176.0, -40.0, 5.0, "GNS"),
        ("g2", "2020-02-01T00:00:05Z", 176.0, -40.0, 5.2, "GNS"),
        ("g3", "2020-03-01T00:00:05Z", 176.0, -40.0, 5.0, "GNS"),
    ])
    p = hk.associate(a, b)
    t = hk.mag_offset_stats(p, a, b).set_index("comcat_type")
    assert t.loc["mb", "n"] == 2
    assert t.loc["mb", "median_delta"] == pytest.approx(0.2)
    assert t.loc["mww", "median_delta"] == pytest.approx(0.0)


def test_robust_spread_ignores_outlier_tail():
    s = hk.robust_spread([0.0] * 20 + [3.0])
    assert s["median"] == pytest.approx(0.0)
    assert s["p95"] < 3.0


# ---------------------------------------------------------------------- label
def test_wilson_matches_known_values():
    assert hk.wilson_interval(5, 10)[0] == pytest.approx(0.2366, abs=5e-4)
    assert hk.wilson_interval(0, 10)[1] == pytest.approx(0.2775, abs=5e-4)


def test_window_hits_and_groups():
    starts = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2020-01-08"], utc=True))
    mains = pd.DataFrame({
        "observed_at": pd.to_datetime(["2020-01-03T00:00:00Z"], utc=True),
        "group_id": ["G1"],
    })
    assert hk.window_hits_from_mains(mains, starts).tolist() == [True, False]
    assert hk.window_groups(mains, starts[0]) == ["G1"]
    assert hk.window_groups(mains, starts[1]) == []


def test_v2_prehistory_changes_modern_labels():
    """A 2011 parent inside 200 km / 10 d suppresses a 2012 child; truncation loses that."""
    frame = _ev([
        ("p", "2011-12-28T00:00:00Z", 176.0, -40.0, 6.0, "mww"),
        ("c", "2012-01-02T00:00:00Z", 177.4, -40.0, 5.2, "mww"),
    ])
    full = hk.mainshocks(frame, prehistory_start="1964-01-01")
    trunc = hk.mainshocks(frame, prehistory_start="2012-01-01")
    assert len(full) == 1 and full.iloc[0]["event_id"] == "p"
    assert len(trunc) == 1 and trunc.iloc[0]["event_id"] == "c"


# ------------------------------------------------------------------- protocol
def test_declaration_hash_ignores_declared_at():
    d = hk.declaration()
    h1 = hk.declaration_hash(d)
    d2 = dict(d, declared_at="1999-01-01T00:00:00+00:00")
    assert hk.declaration_hash(d2) == h1


def test_declaration_hash_changes_with_rules():
    d = hk.declaration()
    d2 = json.loads(json.dumps(d))
    d2["association"]["tiers"]["A"]["max_km"] = 60.0
    assert hk.declaration_hash(d2) != hk.declaration_hash(d)


def test_declaration_keeps_target_frozen():
    d = hk.declaration()
    t = d["target_unchanged"]
    assert t["primary_catalogue"] == "usgs.comcat"
    assert t["magnitude_floor"] == 5.0
    assert t["horizon_days"] == 7
    assert d["magnitude_reconciliation"]["rescaling_applied_to_target"] is False


# --------------------------------------------------------------------- groups
def test_assign_groups_merges_only_matched_rows():
    c = _ev([
        ("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.1, "mb"),
        ("c2", "2020-02-01T00:00:00Z", 176.0, -40.0, 5.0, "mww"),
    ])
    g = _ev([("g1", "2020-01-01T00:00:05Z", 176.0, -40.0, 4.9, "GNS")])
    pairs = hk.associate(c, g)
    c["group_id"], g["group_id"] = hk.assign_groups(c, g, pairs)
    assert c.loc[0, "group_id"] == g.loc[0, "group_id"]
    assert c.loc[1, "group_id"] != c.loc[0, "group_id"]
    tab = hk.group_table(c, g, pairs)
    states = dict(zip(tab["group_id"], tab["state"]))
    assert states[c.loc[0, "group_id"]] == "comcat_ge5_geonet_lt5"
    assert states[c.loc[1, "group_id"]] == "comcat_only"


def test_group_table_flags_boundary_and_outside():
    c = _ev([
        ("c_in", "2020-01-01T00:00:00Z", 179.7, -40.0, 5.2, "mww"),
        ("c_out", "2020-03-01T00:00:00Z", 180.4, -40.0, 5.3, "mww"),
    ])
    g = _ev([
        ("g_out", "2020-01-01T00:00:10Z", 180.3, -40.0, 5.0, "GNS"),
        ("g_in", "2020-03-01T00:00:10Z", 179.5, -40.0, 5.1, "GNS"),
    ])
    pairs = hk.associate(c, g)
    c["group_id"], g["group_id"] = hk.assign_groups(c, g, pairs)
    tab = hk.group_table(c, g, pairs).set_index("group_id")
    assert tab.loc[c.loc[0, "group_id"], "state"] == "boundary"
    assert tab.loc[c.loc[1, "group_id"], "state"] == "boundary"
    dec = hk.decompose_m5(tab.reset_index(), "comcat")
    assert dec["in_box_m5"] == 1
    assert dec["counterpart_outside_box"] == 1
    dec_g = hk.decompose_m5(tab.reset_index(), "geonet")
    assert dec_g["in_box_m5"] == 1
    assert dec_g["counterpart_outside_box"] == 1


def test_decompose_m5_splits_concordant_disagreement_absence():
    c = _ev([
        ("c1", "2020-01-01T00:00:00Z", 176.0, -40.0, 5.1, "mww"),
        ("c2", "2020-02-01T00:00:00Z", 176.0, -40.0, 5.2, "mww"),
        ("c3", "2020-03-01T00:00:00Z", 176.0, -40.0, 5.3, "mww"),
        ("c4", "2020-04-01T00:00:00Z", 176.0, -40.0, 4.9, "mww"),
    ])
    g = _ev([
        ("g1", "2020-01-01T00:00:05Z", 176.0, -40.0, 5.0, "GNS"),
        ("g2", "2020-02-01T00:00:05Z", 176.0, -40.0, 4.8, "GNS"),
        ("g4", "2020-04-01T00:00:05Z", 176.0, -40.0, 5.1, "GNS"),
        ("g5", "2020-05-01T00:00:05Z", 176.0, -40.0, 5.4, "GNS"),
    ])
    pairs = hk.associate(c, g)
    c["group_id"], g["group_id"] = hk.assign_groups(c, g, pairs)
    tab = hk.group_table(c, g, pairs)
    dec = hk.decompose_m5(tab, "comcat")
    assert dec["in_box_m5"] == 3
    assert dec["concordant_m5"] == 1
    assert dec["magnitude_disagreement"] == 1
    assert dec["catalogue_absence"] == 1


def test_flip_cause_attributes_driving_group():
    tab = pd.DataFrame([
        {"group_id": "G1", "state": "concordant_m5", "comcat_in_box": True, "geonet_in_box": True},
        {"group_id": "G2", "state": "geonet_ge5_comcat_lt5", "comcat_in_box": True, "geonet_in_box": True},
        {"group_id": "G3", "state": "comcat_only", "comcat_in_box": True, "geonet_in_box": False},
    ])
    flips = hk.flip_table(np.array([True, False]), np.array([False, True]),
                          [["G3"], []], [[], ["G2"]], tab, pd.DatetimeIndex(
                              pd.to_datetime(["2020-01-01", "2020-01-08"], utc=True)))
    assert len(flips) == 2
    assert flips.loc[0, "direction"] == "comcat_only"
    assert flips.loc[0, "driving_groups"] == ["G3"]
    assert flips.loc[1, "direction"] == "geonet_only"
    assert flips.loc[1, "driving_groups"] == ["G2"]
