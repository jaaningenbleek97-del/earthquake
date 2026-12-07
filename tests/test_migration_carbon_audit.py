"""Tests for the read-only migration Carbon audit helpers.

These cover the clustered-selector trap, timed availability, and the
scoring primitives. They do not touch frozen cards, models or the ledger.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from migration_carbon_audit import (  # noqa: E402
    asof_events,
    block_bootstrap_ci,
    brier,
    connected_components,
    logloss,
    migrate_features,
    newest_supported_cluster,
    score_rows,
    selector_clusters,
)
from eqpred.features.migration import active_cluster  # noqa: E402


def _event(day: float, lon: float, lat: float, depth: float = 20.0, mag: float = 4.0,
           delay_hours: float = 0.0, event_id: str | None = None) -> dict:
    observed = datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
    return {
        "observed_at": observed,
        "available_at": observed + timedelta(hours=delay_hours),
        "lon": lon,
        "lat": lat,
        "depth_km": depth,
        "magnitude": mag,
        "event_id": event_id or f"e{day}-{lon}-{lat}",
    }


def _swarm(lon: float = 178.0, lat: float = -39.5) -> list[dict]:
    return [
        _event(0.0, lon, lat, mag=4.0),
        _event(0.5, lon + 0.05, lat + 0.02, mag=4.1),
        _event(1.0, lon + 0.10, lat + 0.04, mag=4.2),
        _event(1.5, lon + 0.15, lat + 0.06, mag=4.3),
    ]


def test_newest_supported_cluster_skips_isolated_latest_event():
    """The old selector seeds from the newest row, so one stray event hides a real swarm."""
    frame = pd.DataFrame(_swarm() + [_event(2.0, 172.0, -44.0, mag=5.8, event_id="stray")])
    old = active_cluster(frame)
    fixed = newest_supported_cluster(frame, min_events=4)
    assert len(old) == 1
    assert len(fixed) == 4
    assert "stray" not in set(fixed["event_id"])


def test_newest_supported_cluster_matches_old_when_latest_is_in_sequence():
    frame = pd.DataFrame(_swarm())
    old = active_cluster(frame)
    fixed = newest_supported_cluster(frame, min_events=4)
    assert len(old) == 4
    assert len(fixed) == 4
    assert set(fixed["event_id"]) == set(old["event_id"])


def test_newest_supported_picks_latest_component_when_older_component_exists():
    """A newer admissible component must win even when an older one starts at row 0."""
    older = [
        _event(-5.0, 178.0, -39.5, mag=4.0),
        _event(-4.5, 178.05, -39.45, mag=4.1),
        _event(-4.0, 178.10, -39.40, mag=4.2),
    ]
    newer = [
        _event(-2.0, 172.0, -44.0, mag=4.0),
        _event(-1.5, 172.05, -44.05, mag=4.1),
        _event(-1.0, 172.10, -44.10, mag=4.2),
        _event(-0.5, 172.15, -44.15, mag=4.3),
    ]
    fixed = newest_supported_cluster(pd.DataFrame(older + newer), min_events=4)
    assert len(fixed) == 4
    assert float(fixed["lon"].min()) > 171.0


def test_newest_supported_prefers_newest_when_two_components_have_equal_size():
    older = [
        _event(-5.0, 178.0, -39.5, mag=4.0),
        _event(-4.5, 178.05, -39.45, mag=4.1),
        _event(-4.0, 178.10, -39.40, mag=4.2),
        _event(-3.5, 178.15, -39.35, mag=4.3),
    ]
    newer = [
        _event(-2.0, 172.0, -44.0, mag=4.0),
        _event(-1.5, 172.05, -44.05, mag=4.1),
        _event(-1.0, 172.10, -44.10, mag=4.2),
        _event(-0.5, 172.15, -44.15, mag=4.3),
    ]
    fixed = newest_supported_cluster(pd.DataFrame(older + newer), min_events=4)
    assert len(fixed) == 4
    assert float(fixed["lon"].min()) > 171.0


def test_selector_clusters_matches_active_cluster_for_old(tmp_path):
    frame = pd.DataFrame(_swarm() + [_event(2.0, 178.2, -39.3, mag=4.1)])
    parts = connected_components(frame)
    old, fixed = selector_clusters(parts, len(frame))
    direct = active_cluster(frame)
    assert len(old) == len(direct) == 5
    assert set(old["event_id"]) == set(direct["event_id"])
    assert len(fixed) == 5


def test_selector_clusters_reports_empty_old_when_newest_is_stray():
    frame = pd.DataFrame(_swarm() + [_event(2.0, 172.0, -44.0, mag=5.8, event_id="stray")])
    parts = connected_components(frame)
    old, fixed = selector_clusters(parts, len(frame))
    assert len(old) == 0
    assert len(fixed) == 4


def test_connected_components_split_on_space_gap():
    frame = pd.DataFrame(
        _swarm(lon=178.0, lat=-39.5)
        + [_event(0.2, 172.0, -44.0), _event(0.4, 172.1, -44.1), _event(0.6, 172.2, -44.2)]
    )
    parts = connected_components(frame)
    assert sorted(len(p) for p in parts) == [3, 4]


def test_asof_events_respects_availability_and_lookback():
    frame = pd.DataFrame(
        [
            _event(-1.0, 178.0, -39.5, delay_hours=1.0, event_id="visible"),
            _event(-1.0, 178.1, -39.4, delay_hours=72.0, event_id="late"),
            _event(-20.0, 178.2, -39.3, event_id="old"),
        ]
    )
    issue = datetime(2020, 1, 1, tzinfo=timezone.utc)
    out = asof_events(frame, issue)
    assert list(out["event_id"]) == ["visible"]


def test_migrate_features_zero_when_no_catalog_no_fallback():
    issue = datetime(2020, 1, 1, tzinfo=timezone.utc)
    out = migrate_features(pd.DataFrame(), "hikurangi", issue, selector="fixed")
    assert out["active"] == 0
    assert out["n"] == 0
    assert out["along"] == 0.0
    assert out["updip"] == 0.0
    assert out["swarm"] == 0.0


def test_brier_and_logloss_known_values():
    p = np.array([0.2, 0.8])
    y = np.array([0.0, 1.0])
    assert abs(brier(p, y) - 0.04) < 1e-12
    assert abs(logloss(p, y) - (-np.log(0.8))) < 1e-12


def test_block_bootstrap_ci_is_deterministic_and_brackets_mean():
    delta = np.linspace(-0.4, 0.6, 60)
    lo1, hi1 = block_bootstrap_ci(delta, block=6, reps=300, seed=7)
    lo2, hi2 = block_bootstrap_ci(delta, block=6, reps=300, seed=7)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= float(np.mean(delta)) <= hi1


def test_score_rows_counts_positive_runs():
    rows = pd.DataFrame({"p": [0.1, 0.2, 0.1, 0.3], "y": [0, 1, 1, 1]})
    out = score_rows(rows, "p", "y")
    assert out["n_rows"] == 4
    assert out["positives"] == 3
    assert out["positive_runs"] == 1
    assert out["brier"] is not None
