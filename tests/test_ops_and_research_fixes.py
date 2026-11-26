"""Regression tests for quiet-day feature calendars, skip-existing card issuance,
runnable idea-bench registry integrity, and v2 research script NaN/shift semantics."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_research_module(filename: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / "research" / filename
    spec = importlib.util.spec_from_file_location(f"research_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_features_keeps_quiet_earthquake_days_and_honors_through(tmp_path):
    from eqpred.features.build import build_features

    raw = tmp_path / "data" / "raw"
    for name in ("usgs.comcat", "nasa.omni", "wilcox.spf", "sidc.silso", "computed.geometry"):
        (raw / name).mkdir(parents=True, exist_ok=True)

    # Last earthquake is on Jan 3, while geometry runs through Jan 6 and --through asks for Jan 7.
    quakes = pd.DataFrame(
        [
            {
                "event_id": "q1",
                "observed_at": "2020-01-02T06:00:00Z",
                "available_at": "2020-01-02T12:00:00Z",
                "magnitude": 5.2,
                "lat": -41.0,
                "lon": 175.0,
                "depth_km": 20.0,
            },
            {
                "event_id": "q2",
                "observed_at": "2020-01-03T08:00:00Z",
                "available_at": "2020-01-05T08:00:00Z",
                "magnitude": 4.8,
                "lat": -42.0,
                "lon": 174.0,
                "depth_km": 15.0,
            },
        ]
    )
    quakes.to_parquet(raw / "usgs.comcat" / "run.parquet", index=False)

    omni_days = pd.date_range("2020-01-01", "2020-01-05", freq="D", tz="UTC")
    omni = pd.DataFrame(
        {
            "observed_at": omni_days,
            "available_at": omni_days + pd.Timedelta(days=1),
            "proton_density_cm3": [4.0, 5.0, 6.0, 7.0, 8.0],
            "solar_wind_speed_kms": [400.0] * 5,
            "imf_bz_nt": [-1.0, -2.0, 1.0, -3.0, 0.5],
            "kp": [2.0] * 5,
            "dst_nt": [-10.0] * 5,
            "f107": [75.0] * 5,
        }
    )
    omni.to_parquet(raw / "nasa.omni" / "run.parquet", index=False)

    spf = pd.DataFrame(
        {
            "observed_at": pd.date_range("2019-10-01", periods=5, freq="10D", tz="UTC"),
            "available_at": pd.date_range("2019-11-10", periods=5, freq="10D", tz="UTC"),
            "spf_north_ut": [50.0] * 5,
            "spf_south_ut": [-50.0] * 5,
            "spf_average_ut": [50.0] * 5,
        }
    )
    spf.to_parquet(raw / "wilcox.spf" / "run.parquet", index=False)

    silso_days = pd.date_range("2020-01-01", "2020-01-06", freq="D", tz="UTC")
    silso = pd.DataFrame(
        {
            "observed_at": silso_days,
            "available_at": silso_days + pd.Timedelta(days=1),
            "sunspot_number": [10.0] * 6,
            "sunspot_north": [5.0] * 6,
            "sunspot_south": [5.0] * 6,
        }
    )
    silso.to_parquet(raw / "sidc.silso" / "run.parquet", index=False)

    geom_days = pd.date_range("2020-01-01", "2020-01-06", freq="D", tz="UTC")
    geom = pd.DataFrame(
        {
            "observed_at": geom_days,
            "available_at": geom_days,
            "lunar_phase_deg": np.linspace(0.0, 60.0, 6),
            "lunar_distance_re": [60.0] * 6,
            "lunar_declination_deg": [10.0] * 6,
            "tidal_strain": [1e-8] * 6,
            "near_new_or_full": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    geom.to_parquet(raw / "computed.geometry" / "run.parquet", index=False)

    feat_default = build_features(train_end="2018-12-31", root=tmp_path)
    assert pd.Timestamp(feat_default["issue_time"].max()) == pd.Timestamp("2020-01-06T00:00:00Z")

    feat_through = build_features(train_end="2018-12-31", root=tmp_path, through="2020-01-07")
    assert pd.Timestamp(feat_through["issue_time"].max()) == pd.Timestamp("2020-01-07T00:00:00Z")
    # Point-in-time check: q2 (available_at Jan 5 08:00Z) is invisible on Jan 5 00:00Z and visible on Jan 6 00:00Z.
    c_jan5 = int(feat_through.loc[feat_through["issue_time"] == pd.Timestamp("2020-01-05T00:00:00Z"), "n_m45_7d"].iloc[0])
    c_jan6 = int(feat_through.loc[feat_through["issue_time"] == pd.Timestamp("2020-01-06T00:00:00Z"), "n_m45_7d"].iloc[0])
    assert c_jan5 == 1
    assert c_jan6 == 2


def test_issue_predictions_skip_existing_preserves_frozen_cards(tmp_path, monkeypatch):
    from eqpred.models.predict import issue_predictions, load_batch_cards

    days = pd.date_range("2020-01-01", periods=2, freq="D", tz="UTC")
    features = pd.DataFrame(
        {
            "issue_time": days,
            "spf_significant_window": [0.0, 0.0],
            "proton_density_cm3": [5.0, 6.0],
        }
    )
    (tmp_path / "data" / "features").mkdir(parents=True)
    features.to_parquet(tmp_path / "data" / "features" / "global_daily.parquet")
    p = pd.Series([0.11, 0.22], index=days)
    daily = {
        rid: {"p": p, "climatology_p": 0.04, "connections": []}
        for rid in ("global", "hikurangi", "alpine", "kermadec")
    }

    monkeypatch.setattr("eqpred.models.predict.load_comcat", lambda root=None: pd.DataFrame())
    monkeypatch.setattr("eqpred.models.predict.ensure_can_issue", lambda times, root=None: list(times))
    monkeypatch.setattr(
        "eqpred.models.predict.ensure_registered",
        lambda root=None: {"id": "reg", "code_hash": "abc", "brain_hash": "def"},
    )
    monkeypatch.setattr("eqpred.models.predict.write_batch_meta", lambda *a, **k: None)
    monkeypatch.setattr("eqpred.models.predict.stamp_cards", lambda cards, registry: cards)
    monkeypatch.setattr("eqpred.eval.mainshock.issued_fresh_daily", lambda **kw: (features, daily))

    first = issue_predictions(
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
        root=tmp_path,
    )
    assert len(first) == 4
    first_ids = {c["prediction_id"] for c in first}

    # Asking for [Jan 1, Jan 3) with skip_existing=True must keep Jan 1 untouched and only issue Jan 2.
    second = issue_predictions(
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 3, tzinfo=timezone.utc),
        root=tmp_path,
        skip_existing=True,
    )
    assert len(second) == 4
    assert all(c["issued_at"].startswith("2020-01-02") for c in second)

    all_on_disk = load_batch_cards(tmp_path / "data" / "predictions")
    assert len(all_on_disk) == 8
    assert first_ids.issubset({c["prediction_id"] for c in all_on_disk})

    # Re-running [Jan 1, Jan 3) with skip_existing=True is a clean no-op.
    third = issue_predictions(
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 3, tzinfo=timezone.utc),
        root=tmp_path,
        skip_existing=True,
    )
    assert third == []
    assert len(load_batch_cards(tmp_path / "data" / "predictions")) == 8


def test_all_runnable_ideas_have_signal_builders_and_unknown_raises():
    from eqpred.eval.idea_bench import IDEAS, STANDALONE_RESEARCH_SWEEPS, _signals_for
    from eqpred.models.etas import EtasParams

    assert len(IDEAS) == 30
    standalone_names = {name for name, _l, _s in STANDALONE_RESEARCH_SWEEPS}
    assert {"southward_bz", "southward_bz_storm_state"}.issubset(standalone_names)
    assert standalone_names.isdisjoint({name for name, _l, _s in IDEAS})

    with pytest.raises(KeyError):
        _signals_for(
            "southward_bz",
            "hikurangi",
            {"start": pd.Timestamp("2000-01-01", tz="UTC"), "n": 10, "early_end": 5, "place_catalogs": {"hikurangi": pd.DataFrame()}, "etas": EtasParams()},
        )


def test_research_v2_nan_propagation_and_wrap_free_forward_shift():
    bz_mod = _load_research_module("bz_south_sweep.py")
    storm_mod = _load_research_module("bz_south_storm_sweep.py")
    conj_mod = _load_research_module("alignment_conjunction.py")
    delay_mod = _load_research_module("alignment_delay.py")
    polar_mod = _load_research_module("polar_sector_sweep.py")

    assert 5 in conj_mod.HORIZONS and 30 in conj_mod.HORIZONS
    assert 5 in delay_mod.HORIZONS and 30 in delay_mod.HORIZONS

    # Forward shift must NOT wrap index 0/1 onto the final rows.
    arr = np.array([100.0, 200.0, 3.0, 4.0, 5.0])
    s1 = storm_mod._forward_shift(arr, 1)
    s2 = storm_mod._forward_shift(arr, 2)
    assert np.isnan(s1[-1]) and s1[0] == 200.0
    assert np.all(np.isnan(s2[-2:])) and s2[0] == 3.0

    # Missing inputs must remain NaN instead of becoming 0.0 / False flags.
    feat = pd.DataFrame(
        {
            "imf_bz_nt": [np.nan] * 6 + [-8.0, -6.0, 1.0, 2.0],
            "imf_by_nt": [np.nan] * 6 + [2.0, 3.0, 1.0, -1.0],
            "imf_bx_nt": [np.nan] * 6 + [3.0, -3.0, -2.0, 2.5],
            "solar_wind_speed_kms": [np.nan] * 6 + [500.0, 520.0, 400.0, 380.0],
            "kp": [np.nan] * 6 + [6.0, 5.0, 2.0, 1.0],
            "dst_nt": [np.nan] * 6 + [-60.0, -20.0, -5.0, 0.0],
            "ae_nt": [np.nan] * 6 + [500.0, 200.0, 100.0, 80.0],
            "f107": [np.nan] * 6 + [150.0, 140.0, 80.0, 75.0],
            "lunar_distance_re": [60.0] * 10,
            "eop_pmx_arcsec": np.linspace(0.05, 0.15, 10),
            "eop_pmy_arcsec": np.linspace(0.20, 0.30, 10),
        }
    )
    bz_vars = bz_mod._build_variants(feat)
    assert np.all(np.isnan(bz_vars["south_days5_3d"].iloc[:5]))
    assert np.all(np.isnan(bz_vars["south_sum_neg_3d"].iloc[:5]))
    assert np.all(np.isnan(bz_vars["south_onset5"].iloc[:6]))

    storm_vars, retro = storm_mod._build_variants(feat)
    assert "dst_intensification_1d" in storm_vars.columns
    assert "ssc_1d" not in storm_vars.columns
    assert np.all(np.isnan(storm_vars["dst_storm_flag"].iloc[:6]))
    assert np.isnan(storm_vars["bz_south_leads_dst_intens1"].iloc[-1])
    assert "bz_south_leads_dst_intens1" in retro

    flags = conj_mod._build_flags(feat)
    assert np.all(np.isnan(flags["bz_south"].iloc[:6]))
    assert np.all(np.isnan(flags["storm"].iloc[:6]))
    assert np.all(np.isnan(flags["n_aligned"].iloc[:6]))
    assert np.all(np.isnan(flags["all_aligned"].iloc[:6]))

    bench_empty = conj_mod._bench(
        np.ones(10, dtype=bool),
        np.zeros(10, dtype=float),
        np.array([0.0, 1.0] * 5),
        "rare",
    )
    assert bench_empty["n_on"] == 0
    assert bench_empty["insufficient_sample"] is True

    polar_drv = polar_mod._build_drivers(feat)
    assert np.all(np.isnan(polar_drv["pm_stability_low"]))  # <365 days -> rank is NaN -> stays NaN
    assert np.all(np.isnan(polar_drv["phi_trans_gap1"].iloc[:6]))


def test_score_saved_calls_grades_3d_7d_30d_prospective_tracks_and_excludes_late(tmp_path):
    from eqpred.eval.vote_freeze import append_entries, score_saved_calls

    entries_on_time = [
        {
            "model_id": "open.3d",
            "region": "hikurangi",
            "label": "Hikurangi",
            "magnitude_min": 4.5,
            "horizon_days": 3,
            "p": 0.05,
            "climatology_p": 0.15,
            "issue_day": "2026-10-01",
        },
        {
            "model_id": "card.7d",
            "region": "hikurangi",
            "label": "Hikurangi",
            "magnitude_min": 5.0,
            "horizon_days": 7,
            "p": 0.04,
            "climatology_p": 0.12,
            "issue_day": "2026-10-01",
        },
    ]
    append_entries(entries_on_time, root=tmp_path, written_at=datetime(2026, 10, 1, 2, tzinfo=timezone.utc))
    # Late-written row must not enter prospective track rollups.
    append_entries(
        [
            {
                "model_id": "card.7d",
                "region": "hikurangi",
                "label": "Hikurangi",
                "magnitude_min": 5.0,
                "horizon_days": 7,
                "p": 0.99,
                "climatology_p": 0.12,
                "issue_day": "2026-10-02",
            }
        ],
        root=tmp_path,
        written_at=datetime(2026, 10, 15, tzinfo=timezone.utc),
    )

    quakes = pd.DataFrame(
        {
            "observed_at": [pd.Timestamp("2026-10-20T00:00:00Z")],
            "magnitude": [4.0],
            "latitude": [0.0],
            "longitude": [0.0],
            "lat": [0.0],
            "lon": [0.0],
        }
    )
    report = score_saved_calls(quakes, root=tmp_path)
    assert (tmp_path / "data" / "eval" / "saved_calls_score.json").exists()
    assert report["n_not_forecasts"] == 1
    by_h = {row["horizon_days"]: row for row in report["tracks"]}
    assert set(by_h) == {3, 7}
    assert by_h[3]["n_closed"] == 1 and by_h[3]["beats_usual"] is True
    assert by_h[7]["n_closed"] == 1 and by_h[7]["n_prospective"] == 1 and by_h[7]["beats_usual"] is True

