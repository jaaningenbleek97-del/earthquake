"""The How-page data-source inventory must cover every registered source and
every feature family, derived programmatically rather than hand-counted.

These tests compare sets produced by the same canonical functions the page
uses, so a source or group that is added to the code but missing from the
plain-English labels fails here instead of silently dropping off the page.
"""

import pandas as pd
import pytest

from eqpred.eval.hunt import _driver_columns, hunt_family
from eqpred.ingest.run import (
    WAVE1_SOURCES,
    WAVE2_SOURCES,
    WAVE3_SOURCES,
    WAVE4_SOURCES,
)
from eqpred.ingest.watchdog import SPECS, REQUIRED
from eqpred.paths import feature_dir
from eqpred.ui.sources import (
    GROUP_META,
    SOURCE_META,
    WAVES,
    build_sources_inventory,
)


def _all_wave_sources() -> set[str]:
    return set(WAVE1_SOURCES) | set(WAVE2_SOURCES) | set(WAVE3_SOURCES) | set(WAVE4_SOURCES)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_parquet(feature_dir() / "global_daily.parquet")


@pytest.fixture(scope="module")
def inventory() -> dict:
    return build_sources_inventory()


def test_every_registered_source_has_plain_english_meta():
    wave_sources = _all_wave_sources()
    assert set(SOURCE_META) == wave_sources, (
        "SOURCE_META must cover exactly the registered wave connectors; "
        "missing: %r, extra: %r"
        % (sorted(wave_sources - set(SOURCE_META)), sorted(set(SOURCE_META) - wave_sources))
    )


def test_every_watchdog_spec_source_is_in_meta():
    spec_sources = {spec.source for spec in SPECS}
    assert spec_sources <= set(SOURCE_META), (
        "every freshness spec must have a plain-English entry: %r"
        % sorted(spec_sources - set(SOURCE_META))
    )


def test_waves_partition_without_overlap_or_duplication():
    wave_sources = _all_wave_sources()
    assert len(wave_sources) == sum(len(m) for m in WAVES.values()), "no source in two waves"
    assert set(WAVES) == {"wave1", "wave2", "wave3", "wave4"}


def test_every_meta_entry_has_provider_and_what():
    for sid, meta in SOURCE_META.items():
        assert meta.get("provider"), f"{sid} missing provider"
        assert meta.get("what"), f"{sid} missing what"


def test_every_feature_family_has_a_group_label(frame):
    families = {hunt_family(c) for c in _driver_columns(frame)}
    missing = sorted(families - set(GROUP_META))
    assert not missing, f"families without a label: {missing}"


def test_inventory_group_counts_match_driver_columns_programmatically(frame, inventory):
    expected = len(_driver_columns(frame))
    assert inventory["basis"]["driver_columns"] == expected
    assert sum(g["n_columns"] for g in inventory["groups"]["groups"]) == expected
    # family set must match exactly (no silently dropped/added group)
    inv_families = {g["family"] for g in inventory["groups"]["groups"]}
    assert inv_families == {hunt_family(c) for c in _driver_columns(frame)}


def test_inventory_counts_registered_connectors(inventory):
    assert inventory["basis"]["registered_connectors"] == len(_all_wave_sources())
    assert inventory["basis"]["freshness_specs"] == len(SPECS)
    assert inventory["basis"]["required_sources"] == len(REQUIRED)


def test_required_sources_are_named(inventory):
    assert set(inventory["sources"]["required"]) == set(REQUIRED)


def test_off_spec_sources_report_data_presence_not_missing(inventory):
    spec = {s.source for s in SPECS}
    for wave in inventory["sources"]["waves"].values():
        for src in wave["sources"]:
            if src["source"] in spec:
                continue
            # A wave-only source (no freshness spec) with data on disk must not
            # be reported "missing".
            if src["verdict"] == "complete":
                assert src["n_rows"] > 0
            else:
                assert src["verdict"] == "missing"
                assert src["n_rows"] == 0


def test_every_registered_source_appears_in_inventory(inventory):
    listed = {
        s["source"]
        for wave in inventory["sources"]["waves"].values()
        for s in wave["sources"]
    }
    assert listed == _all_wave_sources()


def test_scoring_explainer_is_complete(inventory):
    scoring = inventory["scoring"]
    for key in ("issued_card", "selection_scan", "first_shock", "missingness", "caution"):
        assert key in scoring, f"scoring explainer missing {key}"
    assert "Brier" in scoring["issued_card"]["what"] + " ".join(scoring["issued_card"]["score"])
    assert "Information gain" in " ".join(scoring["issued_card"]["score"])
    assert "Spearman" in scoring["selection_scan"]["what"]


def test_source_meta_exact_ids_are_stable():
    # Exact source IDs must never be rewritten or normalised away.
    assert "usgs.comcat" in SOURCE_META
    assert "nasa.omni" in SOURCE_META
    assert "computed.geometry" in SOURCE_META
