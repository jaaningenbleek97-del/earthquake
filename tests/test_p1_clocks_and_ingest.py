"""Phase 2 (P1.5 & P1.6) tests for ingest clocks, missingness, offline GNSS, dedup, and watchdog."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def test_donki_all_endpoints_fail_returns_empty_not_zeros(monkeypatch):
    from eqpred.ingest import donki

    def fail(*args, **kwargs):
        raise RuntimeError("timeout")

    monkeypatch.setattr(donki, "fetch_json", fail)
    out = donki.pull_donki(
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 5, tzinfo=timezone.utc),
        "run-test",
    )
    assert out.empty


def test_merge_daily_and_cme_haarp_eop_clocks():
    from eqpred.ingest.cme import LATENCY as CME_LATENCY, _daily_flags
    from eqpred.ingest.eop import parse_eop_finals
    from eqpred.ingest.haarp import LATENCY as HAARP_LATENCY, windows_to_daily
    from eqpred.stamp import merge_daily

    left = pd.DataFrame({"observed_at": ["2026-01-01T00:00:00Z"], "a": [1.0]})
    right = pd.DataFrame(
        {
            "observed_at": ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"],
            "available_at": ["2026-01-03T00:00:00Z", "2026-01-04T00:00:00Z"],
            "b": [2.0, 3.0],
        }
    )
    merged = merge_daily(left, right, ["b"])
    assert merged["available_at"].notna().all()

    cme_df = _daily_flags(
        pd.DataFrame(
            {
                "observed_at": ["2026-01-01T00:00:00Z"],
                "cme_count": [1.0],
                "cme_halo": [1.0],
                "cme_speed_kms": [800.0],
            }
        ),
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    assert pd.Timestamp(cme_df["available_at"].iloc[0]) == pd.Timestamp("2026-01-01", tz="UTC") + CME_LATENCY

    haarp_df = windows_to_daily(
        [],
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    assert pd.Timestamp(haarp_df["available_at"].iloc[0]) == pd.Timestamp("2026-01-01", tz="UTC") + HAARP_LATENCY

    finals = (
        "26 1 1 61041.00 I  0.100000 0.001000  0.200000 0.001000  0.0001000 0.0000100  0.000200 0.000010\n"
        "26 1 2 61042.00 P  0.110000 0.001000  0.210000 0.001000  0.0001100 0.0000100  0.000210 0.000010\n"
    )
    eop_df = parse_eop_finals(finals)
    assert len(eop_df) == 1
    assert eop_df["observed_at"].iloc[0].startswith("2026-01-01")


def test_dvv_and_deep_counts_are_strictly_causal():
    from eqpred.features.deep_counts import window_counts
    from eqpred.ingest.dvv import traces_to_dvv

    fs = 40.0
    t = np.arange(0, 20.0, 1.0 / fs)
    base_windows = [
        (datetime(2024, 2, 1 + i, 11, tzinfo=timezone.utc), fs, np.sin(2.0 * np.pi * (1.0 + 0.05 * i) * t))
        for i in range(6)
    ]
    out_a = traces_to_dvv(base_windows)
    # Earlier days (<3 prior) stay NaN; adding future nights does not change earlier days.
    assert np.isnan(out_a["dvv"].iloc[:3]).all()
    more_windows = base_windows + [
        (datetime(2024, 2, 7, 11, tzinfo=timezone.utc), fs, np.sin(2.0 * np.pi * 2.5 * t))
    ]
    out_b = traces_to_dvv(more_windows)
    np.testing.assert_allclose(out_a["dvv"].iloc[3:].to_numpy(), out_b["dvv"].iloc[3:6].to_numpy())

    days = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    # Event observed Jan 1 at 12Z, available Jan 2 at 18Z -> not visible on Jan 2 00Z, visible Jan 3 00Z.
    counts = window_counts(
        pd.Series(["2024-01-01T12:00:00Z"]),
        pd.Series(["2024-01-02T18:00:00Z"]),
        pd.Series(days),
        window_days=30,
    )
    assert counts[1] == 0.0
    assert counts[2] == 1.0


def test_gnss_slip_offline_no_network_and_flat_station_nan(monkeypatch, tmp_path):
    import urllib.request
    from eqpred.features.gnss_slip import extra_slip, gnss_slip_frame

    def no_net(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("network call during offline feature build")

    monkeypatch.setattr(urllib.request, "urlopen", no_net)
    days = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    frame = gnss_slip_frame(days, root=tmp_path)
    assert not frame.empty

    stale = extra_slip(np.full(50, 10.0), np.full(50, 36.525), 30)
    assert np.isnan(stale).all()


def test_crust_physics_dedup_and_asof_tolerance_and_watchdog_future():
    from eqpred.features.build import _asof_available
    from eqpred.features.crust_physics import _place_catalog
    from eqpred.ingest.watchdog import SourceSpec, _inspect
    from datetime import timedelta

    q = pd.DataFrame(
        [
            {
                "event_id": "us1000",
                "observed_at": "2024-05-01T00:00:00Z",
                "magnitude": 5.2,
                "lat": -39.5,
                "lon": 177.5,
            }
        ]
    )
    geo = pd.DataFrame(
        [
            {
                "event_id": "2024p999999",
                "observed_at": "2024-05-01T00:00:10Z",
                "magnitude": 5.1,
                "lat": -39.52,
                "lon": 177.52,
            }
        ]
    )
    merged = _place_catalog(q, geo, "hikurangi")
    assert len(merged) == 1

    days = pd.date_range("2020-01-01", "2021-01-01", freq="D", tz="UTC")
    raw = pd.DataFrame({"available_at": ["2020-01-01T00:00:00Z"], "x": [42.0]})
    aligned = _asof_available(raw, days, ["x"], tolerance=pd.Timedelta(days=90))
    assert aligned["x"].iloc[10] == 42.0
    assert np.isnan(aligned["x"].iloc[-1])

    now = pd.Timestamp(datetime.now(timezone.utc))
    spec = SourceSpec("test.feed", timedelta(days=1), timedelta(days=5), True, "test")
    clocks = {"test.feed": {"observed_at": now, "available_at": now + timedelta(days=5)}}
    report = _inspect(spec, now, clocks)
    assert report["status"] == "future_clock"
    assert report["blocking"] is True
