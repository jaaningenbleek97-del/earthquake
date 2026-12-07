"""Phase 2 (P1.1-P1.6) tests for causal SPF, catalog separation, calibration/ETAS math, grading, schema, and registry."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_davidson_prefix_invariance_causal_cuts():
    from eqpred.features.davidson import significant_windows

    rng = np.random.default_rng(19)
    days = pd.date_range("2015-01-01", periods=600, freq="D", tz="UTC")
    vals = np.sin(np.linspace(0, 12 * np.pi, len(days))) * 80.0 + rng.normal(scale=4.0, size=len(days))
    spf = pd.DataFrame(
        {
            "observed_at": days,
            "spf_north_ut": vals,
            "spf_south_ut": -vals,
            "spf_average_ut": 0.9 * vals,
        }
    )
    quakes = pd.DataFrame(
        {
            "observed_at": [pd.Timestamp("2016-06-15T12:00:00Z")],
            "available_at": [pd.Timestamp("2016-06-15T18:00:00Z")],
            "magnitude": [8.1],
            "lat": [0.0],
            "lon": [0.0],
        }
    )
    full = significant_windows(spf, quakes, version="v2", train_end="2016-01-01")
    for cut in pd.date_range("2016-03-01", "2016-08-01", freq="14D", tz="UTC"):
        sub_spf = spf.loc[spf["observed_at"] <= cut].copy()
        sub_q = quakes.loc[quakes["available_at"] <= cut].copy()
        part = significant_windows(sub_spf, sub_q, version="v2", train_end="2016-01-01")
        common = full.index.intersection(part.index)
        assert bool((full.loc[common].to_numpy() == part.loc[common].to_numpy()).all())


def test_brain_and_mainshock_exclude_catalog_derived_families():
    from eqpred.eval.brain import _driver_columns
    from eqpred.eval.mainshock import SHARED_FAMILIES

    df = pd.DataFrame(
        {
            "issue_time": pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC"),
            "n_m6_7d": [1.0] * 5,
            "n_fresh_m4_30d": [2.0] * 5,
            "n_iface_30d": [3.0] * 5,
            "n_slab_30d": [4.0] * 5,
            "cmt_strike_slip": [0.1] * 5,
            "rupture_area_km2": [5.0] * 5,
            "mig_along_slope": [0.2] * 5,
            "graph_degree": [1.0] * 5,
            "analog_rate": [0.3] * 5,
            "nied_tremor": [1.0] * 5,
            "obs_rate": [0.5] * 5,
            "proton_density_cm3": [6.0] * 5,
            "spf_north_ut": [10.0] * 5,
        }
    )
    kept = _driver_columns(df, unconventional_only=True)
    assert set(kept) == {"proton_density_cm3", "spf_north_ut"}
    for forbidden in (
        "catalog",
        "fresh_catalog",
        "interface",
        "slab",
        "mechanism",
        "rupture",
        "migration",
        "graph",
        "analog",
        "slowslip",
        "offshore",
    ):
        assert forbidden not in SHARED_FAMILIES


def test_etas_fit_thinned_recovers_uninflated_k(monkeypatch):
    from eqpred.models import etas

    monkeypatch.setattr(etas, "ETAS_MLE_MAX_EVENTS", 300)
    rng = np.random.default_rng(77)
    t0 = datetime(2016, 1, 1, tzinfo=timezone.utc)
    end = datetime(2020, 1, 1, tzinfo=timezone.utc)
    # Build 900 events (>300 cap) so independent thinning triggers (pi = 1/3), with low clustering.
    n_events = 900
    offsets = np.sort(rng.uniform(0.0, (end - t0).total_seconds() / 86400.0, size=n_events))
    stamps = [t0 + timedelta(days=float(d)) for d in offsets]
    mags = 4.6 + rng.exponential(scale=0.5, size=n_events)
    events = pd.DataFrame({"observed_at": stamps, "magnitude": np.clip(mags, 4.5, 6.2)})
    fitted = etas.fit_etas(events, t0, end, m0=4.5)
    assert fitted.k < 0.25


def test_saved_calls_reporting_lag_maturity_gate(tmp_path):
    from eqpred.eval.vote_freeze import append_entries, saved_call_rows

    append_entries(
        [
            {
                "model_id": "v2.3d",
                "region": "alpine_fault",
                "label": "Alpine Fault",
                "magnitude_min": 5.0,
                "horizon_days": 3,
                "p": 0.1,
                "climatology_p": 0.1,
                "issue_day": "2026-10-01",
            }
        ],
        root=tmp_path,
        written_at=datetime(2026, 10, 1, 1, tzinfo=timezone.utc),
    )
    # Window closes 2026-10-04 00:00Z; catalog at 2026-10-04 00:30Z is inside 24h reporting lag -> waiting.
    immature = pd.DataFrame(
        {
            "observed_at": [pd.Timestamp("2026-10-04T00:30:00Z")],
            "magnitude": [4.6],
            "latitude": [-43.0],
            "longitude": [170.0],
            "lat": [-43.0],
            "lon": [170.0],
        }
    )
    res_wait = saved_call_rows(immature, tmp_path)
    assert res_wait["rows"][0]["status"] == "waiting"

    mature = pd.DataFrame(
        {
            "observed_at": [pd.Timestamp("2026-10-05T01:00:00Z")],
            "magnitude": [4.6],
            "latitude": [-43.0],
            "longitude": [170.0],
            "lat": [-43.0],
            "lon": [170.0],
        }
    )
    res_done = saved_call_rows(mature, tmp_path)
    assert res_done["rows"][0]["status"] == "miss"
    assert res_done["rows"][0]["region_key"] == "alpine"


def test_quiet_masks_purge_horizon_gap():
    from eqpred.models.quiet import ready_train_mask

    days = pd.date_range("2015-01-01", "2019-01-15", freq="D", tz="UTC")
    mask = ready_train_mask(pd.Series(days), "2018-12-31", spinup_days=30, horizon_days=30)
    assert days[mask].max() + pd.Timedelta(days=30) <= pd.Timestamp("2018-12-31", tz="UTC")


def test_b_value_floor_and_registry_and_schema(tmp_path):
    from eqpred.models.gr import fit_b_value
    from eqpred.models.registry import pin_unpinned_batches, read_brain

    rng = np.random.default_rng(11)
    sample = 5.0 + rng.exponential(scale=1.0 / (1.0 * np.log(10.0)), size=4000)
    assert abs(fit_b_value(sample, 5.0) - 1.0) < 0.1

    schema = json.loads(Path("schemas/prediction.schema.json").read_text(encoding="utf-8"))
    assert "written_at" in schema["properties"]
    assert "card_kind" in schema["properties"]

    (tmp_path / "data" / "models").mkdir(parents=True)
    (tmp_path / "data" / "eval" / "frozen").mkdir(parents=True)
    (tmp_path / "data" / "models" / "etas.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "eval" / "frozen" / "global.joblib").write_bytes(b"joblib-v1")
    brain_a = read_brain(tmp_path)
    (tmp_path / "data" / "eval" / "frozen" / "global.joblib").write_bytes(b"joblib-v2")
    brain_b = read_brain(tmp_path)
    assert brain_a != brain_b

    bdir = tmp_path / "data" / "predictions"
    bdir.mkdir(parents=True)
    batch = bdir / "batch-20200101T000000Z.json"
    batch.write_text("[]", encoding="utf-8")
    pin_unpinned_batches(tmp_path)
    meta = json.loads(batch.with_name(batch.stem + ".meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "legacy_unpinned"
