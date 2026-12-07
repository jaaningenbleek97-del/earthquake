"""Tests for causal crust_physics features and clean per-box log-odds mainshock_v2."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from eqpred.eval.mainshock_v2 import (
    _fit_standardize_sitout,
    fit_box_v2,
    is_clean_v2_column,
    is_region_relevant,
)
from eqpred.features.crust_physics import crust_physics_frame


def test_crust_physics_is_strictly_prefix_invariant_and_obeys_available_at():
    rng = np.random.default_rng(42)
    days_full = pd.date_range("2015-01-01", periods=1500, freq="D", tz="UTC")
    n_ev = 450
    t_days = np.sort(rng.uniform(0.0, 1490.0, n_ev))
    obs = days_full[0] + pd.to_timedelta(t_days, unit="D")
    # 2-day reporting delay so origin time != available_at.
    avail = obs + pd.Timedelta(days=2)
    mags = 4.5 + rng.exponential(0.7, n_ev)
    # Inject a massive shock late in the catalog to verify zero backward leakage.
    mags[-5:] = 8.2
    quakes = pd.DataFrame(
        {
            "event_id": [f"ev{i}" for i in range(n_ev)],
            "observed_at": obs,
            "available_at": avail,
            "magnitude": mags,
            "lat": -32.0 + rng.uniform(-2.0, 2.0, n_ev),
            "lon": -178.0 + rng.uniform(-1.0, 1.0, n_ev),
            "depth_km": rng.uniform(10.0, 200.0, n_ev),
        }
    )

    cut = 1200
    days_part = days_full[:cut]
    quakes_part = quakes.loc[quakes["available_at"] <= days_part[-1]].copy()

    full_df = crust_physics_frame(days_full, quakes, root=None, train_end="2017-12-31")
    part_df = crust_physics_frame(days_part, quakes_part, root=None, train_end="2017-12-31")

    check_cols = [c for c in full_df.columns if c != "issue_time" and "kermadec" in c]
    assert check_cols
    assert "crust_slab_pulse_90d_lag180_kermadec" in check_cols
    assert "crust_slab_deep_shallow_90d_kermadec" in check_cols
    assert np.isfinite(part_df["crust_slab_deep_shallow_90d_kermadec"]).any()
    for col in check_cols:
        a = full_df[col].to_numpy(dtype=float)[:cut]
        b = part_df[col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in {col}"
        ok = np.isfinite(a)
        if ok.any():
            assert np.max(np.abs(a[ok] - b[ok])) < 1e-10, f"prefix leakage in {col}"


def test_v2_column_hygiene_quarantines_clocks_foils_and_foreign_sites():
    for bad in (
        "planet_neptune_lon_deg",
        "planet_mars_lon_deg__lag3",
        "neutron_domc_uncorrected",
        "neutron_oulu_pressure_mbar",
        "dust_fireball_7d",
        "wiki_eq_views",
        "haarp_on",
        "cal_weekday",
        "cal_payday",
        "solar_bartels",
        "f107_trend_90d",
        "earth_state_recon",
        "n_m45_7d_origin",
        "rate_roll_5y_hikurangi",
    ):
        assert is_clean_v2_column(bad) is False, f"{bad} should be quarantined"

    for good in (
        "gnss_raul_east_mm",
        "gnss_north_mm",
        "coulomb_hikurangi",
        "crust_coulomb_lurr_ben_hikurangi_90d",
        "crust_amr_accel_1095d_kermadec",
        "dart_range_m",
        "imf_bz_nt",
    ):
        assert is_clean_v2_column(good) is True, f"{good} should be kept"

    assert is_region_relevant("gnss_usud_north_mm", "hikurangi") is False
    assert is_region_relevant("gnss_raul_east_mm", "hikurangi") is True
    assert is_region_relevant("crust_amr_accel_1095d_alpine", "hikurangi") is False
    assert is_region_relevant("crust_amr_accel_1095d_kermadec", "hikurangi") is True

    # Sit-out standardization must emit zero missing-indicator columns and map NaN -> 0.0.
    x = np.column_stack([np.concatenate([np.full(50, np.nan), np.linspace(-1.0, 1.0, 270)])])
    fit = np.zeros(320, dtype=bool)
    val = np.zeros(320, dtype=bool)
    fit[:240] = True
    val[240:] = True
    z, kept, stats = _fit_standardize_sitout(x, fit, val)
    assert z.shape == (320, 1)
    assert kept == [0] and len(stats) == 1
    assert np.all(z[:50, 0] == 0.0)


def test_fit_box_v2_stays_on_usual_for_noise_and_adopts_real_signal():
    rng = np.random.default_rng(7)
    n = 3300
    days = pd.date_range("2012-01-01", periods=n, freq="D", tz="UTC")
    train_mask = np.asarray(days <= pd.Timestamp("2018-12-31", tz="UTC"))
    hold_mask = np.asarray(days >= pd.Timestamp("2019-01-01", tz="UTC"))

    # 1. Pure noise -> validation stay-gate must lock shrink == 0.0.
    noise_x = rng.normal(size=(n, 6))
    noise_names = [f"gnss_test_{i}" for i in range(6)]
    noise_y = (rng.random(n) < 0.15).astype(bool)
    res_noise = fit_box_v2(
        region_id="hikurangi",
        mag=5.0,
        horizon=7,
        raw_x=noise_x,
        names=noise_names,
        days=days,
        hits_v2=noise_y,
        train_mask=train_mask,
        hold_mask=hold_mask,
    )
    assert res_noise["shrink"] == 0.0
    assert res_noise["mode"] == "stay_usual"

    # 2. Genuine causal driver -> validation gate adopts shrink > 0 and beats usual rate on holdout.
    sig = rng.normal(size=n)
    prob = 1.0 / (1.0 + np.exp(-(-1.7 + 0.9 * sig)))
    real_y = rng.random(n) < prob
    sig_x = np.column_stack([sig, rng.normal(size=n)])
    sig_names = ["crust_amr_accel_1095d_kermadec", "gnss_raul_east_mm"]
    res_sig = fit_box_v2(
        region_id="kermadec",
        mag=6.0,
        horizon=7,
        raw_x=sig_x,
        names=sig_names,
        days=days,
        hits_v2=real_y,
        train_mask=train_mask,
        hold_mask=hold_mask,
    )
    assert res_sig["shrink"] > 0.0
    assert res_sig["beats_climatology"] is True
    assert res_sig["brier"] < res_sig["climatology_brier"]


def test_saved_call_rows_grades_v2_entries_with_label_v2(tmp_path):
    from eqpred.eval.vote_freeze import append_entries, saved_call_rows

    # Parent M7.2 just OUTSIDE the Alpine box 15 days before an M5.1 inside the Alpine box:
    # Under LABEL_V1 (>10 days and parent outside box), the M5.1 counts as a hit.
    # Under LABEL_V2 (Uhrhammer window of M7.2 reaches >15 days & across box boundary), it is an aftershock (miss).
    quakes = pd.DataFrame(
        [
            {
                "observed_at": pd.Timestamp("2026-10-01T00:00:00Z"),
                "available_at": pd.Timestamp("2026-10-01T02:00:00Z"),
                "magnitude": 7.2,
                "lat": -45.0,
                "lon": 165.8,  # just west of Alpine min_lon (166.2), <100 km from child
            },
            {
                "observed_at": pd.Timestamp("2026-10-16T12:00:00Z"),
                "available_at": pd.Timestamp("2026-10-16T14:00:00Z"),
                "magnitude": 5.1,
                "lat": -45.0,
                "lon": 166.5,  # inside Alpine box
            },
            {
                "observed_at": pd.Timestamp("2026-11-25T00:00:00Z"),
                "available_at": pd.Timestamp("2026-11-25T02:00:00Z"),
                "magnitude": 4.5,
                "lat": 0.0,
                "lon": 0.0,
            },
        ]
    )

    append_entries(
        [
            {
                "model_id": "card.7d",
                "region": "alpine",
                "label": "Alpine Fault",
                "magnitude_min": 5.0,
                "horizon_days": 7,
                "p": 0.02,
                "climatology_p": 0.02,
                "issue_day": "2026-10-15",
            },
            {
                "model_id": "v2.7d",
                "region": "alpine",
                "label": "Alpine Fault",
                "magnitude_min": 5.0,
                "horizon_days": 7,
                "p": 0.02,
                "climatology_p": 0.02,
                "issue_day": "2026-10-15",
            },
        ],
        root=tmp_path,
        written_at=datetime(2026, 10, 15, 1, tzinfo=timezone.utc),
    )

    pack = saved_call_rows(quakes, tmp_path)
    by_mid = {r["model_id"]: r for r in pack["rows"]}
    assert by_mid["card.7d"]["hit_first_shock_v1"] is True
    assert by_mid["card.7d"]["hit_first_shock_v2"] is False
    assert by_mid["card.7d"]["status"] == "miss"
    assert by_mid["v2.7d"]["hit_first_shock_v2"] is False
    assert by_mid["v2.7d"]["status"] == "miss"
    assert by_mid["v2.7d"]["model"] == "Clean v2 (7-day)"
