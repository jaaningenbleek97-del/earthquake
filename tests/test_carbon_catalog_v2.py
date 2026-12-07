"""RED tests for the catalog-card scoring comparator (split-span IDs, b floor).

Synthetic catalogues only; no live catalogue, card or model is read or written.
The repaired comparator must:

* give every grid cell a unique ID when a date-line box is split;
* fit b on the same sample (train cut) and at the same source floor the rate uses;
* keep the b estimate unchanged when the fit floor already equals M0, and show
  the global floor-5.0 bias explicitly;
* never mutate its input frame.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _module():
    path = REPO / "scripts" / "research" / "carbon_catalog_v2.py"
    spec = importlib.util.spec_from_file_location("carbon_catalog_v2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CATALOG = _module()


def _gr_sample(n: int = 4000, mc: float = 5.0, b: float = 1.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    return mc - np.log10(1.0 - u) / b


def _frame(magnitudes: np.ndarray, days: np.ndarray | None = None) -> pd.DataFrame:
    mag = np.asarray(magnitudes, dtype=float)
    if days is None:
        days = np.arange(len(mag), dtype=float)
    return pd.DataFrame(
        {
            "observed_at": pd.to_datetime("2000-01-01", utc=True) + pd.to_timedelta(np.asarray(days), unit="D"),
            "magnitude": mag,
            "lat": np.zeros(len(mag)),
            "lon": np.zeros(len(mag)),
        }
    )


# ---------------------------------------------------------------------------
# Source floor and fitting sample
# ---------------------------------------------------------------------------


def test_source_floor_matches_the_scoring_rule():
    assert CATALOG.source_floor_for(7.0) == 5.0
    assert CATALOG.source_floor_for(6.0) == 4.5
    assert CATALOG.source_floor_for(5.0) == 4.5


def test_fit_at_floor_recovers_b_on_a_truncated_sample():
    mag = _gr_sample()
    b_at_45 = CATALOG.fit_b_for_floor(mag, 4.5, 4.5)
    b_at_50 = CATALOG.fit_b_for_floor(mag, 4.5, 5.0)
    assert b_at_45 <= 0.61, "fitting a floor-5 sample at 4.5 must bias b low"
    assert 0.85 < b_at_50 <= 1.0


def test_b_floor_row_equal_floor_is_algebraically_identical():
    mag = _gr_sample()
    row = CATALOG.b_floor_row(mag, np.arange(len(mag)), len(mag), target=5.0)
    assert row["source_floor"] == 4.5
    assert row["fit_floor"] == 4.5
    assert row["b_current"] == row["b_floor"]
    assert row["equal_floor"] is True
    assert row["floor_changes_b"] is False


def test_b_floor_row_global_floor_five_exposes_the_bias():
    mag = _gr_sample()
    row = CATALOG.b_floor_row(mag, np.arange(len(mag)), len(mag), target=7.0)
    assert row["source_floor"] == 5.0
    assert row["b_current"] <= 0.61
    assert row["b_floor"] > row["b_current"] + 0.2
    assert row["equal_floor"] is False
    assert row["floor_changes_b"] is True


def test_b_floor_row_uses_only_the_training_clock():
    mag = _gr_sample()
    day = np.arange(len(mag), dtype=float)
    # A post-cut cluster with a very different b must not move the estimate.
    later = np.concatenate([mag, np.full(800, 8.5)])
    day_later = np.concatenate([day, np.arange(len(mag), len(mag) + 800, dtype=float) + 10000])
    cut = len(mag)
    row_a = CATALOG.b_floor_row(mag, day, cut, target=7.0)
    row_b = CATALOG.b_floor_row(later, day_later, cut, target=7.0)
    assert row_a["b_floor"] == row_b["b_floor"]
    assert row_a["n_fit"] == row_b["n_fit"]


def test_b_floor_row_records_the_clock_and_rejects_unknown_ones():
    mag = _gr_sample(200)
    row = CATALOG.b_floor_row(mag, np.arange(200), 200, target=7.0, clock="observed_at")
    assert row["clock"] == "observed_at"
    with pytest.raises(ValueError):
        CATALOG.b_floor_row(mag, np.arange(200), 200, target=7.0, clock="invented")


def test_b_floor_row_does_not_mutate_the_frame():
    frame = _frame(_gr_sample(200))
    before = frame.copy(deep=True)
    CATALOG.b_floor_row(frame["magnitude"].to_numpy(), np.arange(200), 200, target=7.0)
    pd.testing.assert_frame_equal(frame, before)


# ---------------------------------------------------------------------------
# Grid IDs
# ---------------------------------------------------------------------------


def test_split_span_grid_names_are_unique():
    from eqpred.regions import REGIONS

    cells = CATALOG.grid_cells_v2(REGIONS["kermadec"])
    names = [c["name"] for c in cells]
    assert len(cells) == 8
    assert len(set(names)) == 8
    assert all(n.startswith(("kermadec_e", "kermadec_w")) for n in names)


def test_unsplit_regions_keep_the_existing_names():
    from eqpred.regions import REGIONS

    old = CATALOG.legacy_grid_cells(REGIONS["hikurangi"])
    new = CATALOG.grid_cells_v2(REGIONS["hikurangi"])
    assert [c["name"] for c in new] == [c["name"] for c in old]
    assert len(new) == 4


def test_legacy_collision_is_exposed_and_unique_assertion_fails():
    from eqpred.regions import REGIONS

    old = CATALOG.legacy_grid_cells(REGIONS["kermadec"])
    groups = CATALOG.legacy_key_groups(old)
    assert len(groups) == 4
    assert all(len(ids) == 2 for ids in groups.values())
    with pytest.raises(ValueError):
        CATALOG.assert_unique_names(old)
    CATALOG.assert_unique_names(CATALOG.grid_cells_v2(REGIONS["kermadec"]))


def test_legacy_and_fixed_cells_cover_the_same_boxes():
    from eqpred.regions import REGIONS

    old = CATALOG.legacy_grid_cells(REGIONS["kermadec"])
    new = CATALOG.grid_cells_v2(REGIONS["kermadec"])
    boxes_old = {(round(c["min_lat"], 9), round(c["max_lat"], 9), round(c["min_lon"], 9), round(c["max_lon"], 9)) for c in old}
    boxes_new = {(round(c["min_lat"], 9), round(c["max_lat"], 9), round(c["min_lon"], 9), round(c["max_lon"], 9)) for c in new}
    assert boxes_old == boxes_new


# ---------------------------------------------------------------------------
# The audit claim: equal floors cannot move b
# ---------------------------------------------------------------------------


def test_equal_floor_audit_claim_is_not_supported_on_the_scoring_sample():
    mag = _gr_sample()
    day = np.arange(len(mag))
    row = CATALOG.b_floor_row(mag, day, len(mag), target=6.0)
    verdict = CATALOG.equal_floor_verdict(row)
    assert verdict["claim_supported"] is False
    assert "identical" in verdict["reason"].lower()


def test_all_history_variant_reproduces_the_audit_number_shape():
    mag = _gr_sample()
    day = np.arange(len(mag), dtype=float)
    cut = len(mag) // 2
    later = np.concatenate([mag, np.full(800, 8.5)])
    day_later = np.concatenate([day, np.arange(len(mag), len(mag) + 800, dtype=float) + 10000])
    row = CATALOG.b_floor_row(later, day_later, cut, target=7.0)
    assert row["b_floor_all_history"] != row["b_floor"]
