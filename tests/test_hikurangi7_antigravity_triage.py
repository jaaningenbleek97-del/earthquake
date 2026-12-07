"""Hermetic checks for the Antigravity triage fixtures (research-only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "scripts" / "research" / "hikurangi7_antigravity_triage.py"


def _load():
    spec = importlib.util.spec_from_file_location("hikurangi7_antigravity_triage", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tri = _load()


def test_one_window_has_three_clock_answers():
    out = tri.clock_fixture()
    assert out["as_of_at_window_close_grading"] == "miss"
    assert out["run_wide_as_of_after_publication"] == "hit"
    assert out["correct_certified_verdict"] == "unknown"
    assert out["three_way_disagreement"] is True


def test_late_version_is_a_false_miss_under_a_fixed_as_of():
    out = tri.late_version_miss_fixture()
    assert out["maturity_reason"] == "closed"
    assert out["verdict_when_graded_before_publication"] == "miss"
    assert out["false_miss"] is True


def test_maturity_proxy_cancels_to_last_observation():
    out = tri.maturity_proxy_fixture()
    assert out["cancels_to_max_observed"] is True
    assert out["buffer_before_max_observed_hours"] == pytest.approx(0.0)
    assert out["false_mature_starts"] >= 1


def test_davidson_raw_prefix_exceeds_two_days():
    # Live davidson.significant_windows has been repaired to 0-day raw prefix lookahead.
    out = tri.davidson_prefix_fixture()
    assert out["raw_max_lookahead_days"] == 0
    assert out["review_bound_2d_refuted"] is False
    assert out["issued_shift_absorbs_raw_lookahead"] is True


def test_negative_polarity_precursor_gets_zero_recovery():
    out = tri.sign_fixture()
    assert out["results"]["positive"]["verdict"] == "SURVIVED"
    assert out["results"]["negative"]["verdict"] != "SURVIVED"
    assert out["negative_polarity_zero_recovery"] is True


def test_oracle_isolation_drops_clustered_events():
    out = tri.selection_fixture()
    assert out["dropped"] > 0
    assert out["drop_share"] > 0.5


def test_oracle_auroc_dilutes_with_prevalence():
    out = tri.prevalence_fixture()
    assert out["auroc_falls_with_prevalence"] is True
