"""Tests for ``scripts/research/carbon_grading_v2.py``.

Hermetic: every fixture is synthetic or ``tmp_path``-based. Nothing here reads
or writes a live ledger, batch, model or schedule. The point of the suite is the
four Carbon High scoring repairs:

* finding 1 — region display names resolve to one canonical key, fail closed;
* finding 2 — the answer key is explicit (v1 and v2 side by side), never taken
  from a model-name prefix or from ambient context;
* findings 11/12 — the tolerance grader and the first-shock graders are three
  separately named verdicts, and every comparison is on matched, mature rows;
* strict maturity — an unknown outcome is ``unknown``, never ``miss``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _module():
    path = REPO / "scripts" / "research" / "carbon_grading_v2.py"
    spec = importlib.util.spec_from_file_location("carbon_grading_v2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _module()
from eqpred.eval.decluster import LABEL_V1, LABEL_V2, use_label_version  # noqa: E402
from eqpred.stamp import parse_utc  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _quakes(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["observed_at"] = parse_utc(frame["observed_at"])
    frame["available_at"] = parse_utc(frame.get("available_at", frame["observed_at"]))
    frame["lat"] = frame["latitude"]
    frame["lon"] = frame["longitude"]
    if "event_id" not in frame.columns:
        frame["event_id"] = [f"e{i}" for i in range(len(frame))]
    return frame


# A quiet remote event that extends the catalog's observed extent past the
# windows under test. It is far from every box and below every target magnitude.
TAIL = {"observed_at": "2020-12-15T00:00:00Z", "latitude": -60.0, "longitude": 0.0, "magnitude": 4.5}


def _call(**kwargs) -> dict:
    base = {
        "original_id": "call-1",
        "source": "test",
        "region": "global",
        "issue_day": "2020-01-01",
        "horizon_days": 30,
        "magnitude_min": 7.0,
        "model_id": "test.30d",
    }
    base.update(kwargs)
    return base


def _coverage(quakes: pd.DataFrame, queried_through=None) -> dict:
    return G.catalog_coverage(quakes, queried_through=queried_through)


# ---------------------------------------------------------------------------
# Finding 1: canonical region resolution, fail closed
# ---------------------------------------------------------------------------


def test_canonical_region_accepts_key_and_display_name():
    assert G.canonical_region_key("alpine") == "alpine"
    assert G.canonical_region_key("alpine_fault") == "alpine"
    assert G.canonical_region_key({"name": "alpine_fault", "kind": "bbox"}) == "alpine"
    assert G.canonical_region_key("  kermadec ") == "kermadec"
    for key in ("global", "hikurangi", "alpine", "kermadec", "japan", "chile"):
        assert G.canonical_region_key(key) == key


@pytest.mark.parametrize("bad", ["", "   ", None, "alpine fault", "alpinefault", "ALPINE", "atlantis"])
def test_canonical_region_fails_closed_on_unknown(bad):
    with pytest.raises(G.UnknownRegionError):
        G.canonical_region_key(bad)


def test_region_index_rejects_ambiguous_display_names():
    regions = {
        "a": {"kind": "named", "name": "shared"},
        "b": {"kind": "named", "name": "shared"},
    }
    with pytest.raises(G.GradingBlocked):
        G.build_region_index(regions)


def test_region_spec_comes_from_the_canonical_key():
    spec = G.region_spec("alpine_fault")
    assert spec is G.REGIONS["alpine"]
    assert spec["min_lat"] == G.REGIONS["alpine"]["min_lat"]


def test_alias_and_key_grade_identically():
    quakes = _quakes(
        [
            {"observed_at": "2020-03-05T00:00:00Z", "latitude": -43.0, "longitude": 170.0, "magnitude": 5.5},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-12-31T00:00:00Z")
    rows = G.grade_calls(
        [
            _call(original_id="key", region="alpine", magnitude_min=5.0, issue_day="2020-03-01"),
            _call(original_id="alias", region="alpine_fault", magnitude_min=5.0, issue_day="2020-03-01"),
        ],
        quakes,
        cov,
    )["rows"]
    assert [row["region_key"] for row in rows] == ["alpine", "alpine"]
    assert {row["first_shock_v1"] for row in rows} == {"hit"}
    assert [row["original_id"] for row in rows] == ["key", "alias"]


def test_unknown_region_aborts_the_whole_grade():
    quakes = _quakes(
        [
            {"observed_at": "2020-03-05T00:00:00Z", "latitude": -43.0, "longitude": 170.0, "magnitude": 5.5},
            TAIL,
        ]
    )
    with pytest.raises(G.UnknownRegionError):
        G.grade_calls([_call(region="atlantis")], quakes, _coverage(quakes, "2020-12-31T00:00:00Z"))


# ---------------------------------------------------------------------------
# Finding 2: explicit answer key, separate v1/v2 verdicts
# ---------------------------------------------------------------------------


def test_call_window_is_issue_plus_horizon_in_utc():
    start, end = G.call_window("2020-01-01", 30)
    assert start == pd.Timestamp("2020-01-01", tz="UTC")
    assert end == pd.Timestamp("2020-01-31", tz="UTC")


def test_same_call_gets_separate_v1_and_v2_verdicts():
    """M8, then an M7 60 days later ~200 km away: v1 sees a first shock, v2 does not."""
    quakes = _quakes(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 8.0},
            {"observed_at": "2020-03-01T00:00:00Z", "latitude": 0.0, "longitude": 1.8, "magnitude": 7.0},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-06-30T00:00:00Z")
    row = G.grade_calls([_call(issue_day="2020-03-01", magnitude_min=7.0)], quakes, cov)["rows"][0]
    assert row["first_shock_v1"] == "hit"
    assert row["first_shock_v2"] == "miss"
    assert row["tolerance"] == "hit"


def test_answer_key_is_explicit_not_ambient_context():
    quakes = _quakes(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 8.0},
            {"observed_at": "2020-03-01T00:00:00Z", "latitude": 0.0, "longitude": 1.8, "magnitude": 7.0},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-06-30T00:00:00Z")
    calls = [_call(issue_day="2020-03-01", magnitude_min=7.0)]
    baseline = G.grade_calls(calls, quakes, cov)["rows"][0]
    with use_label_version(LABEL_V2):
        inside = G.grade_calls(calls, quakes, cov)["rows"][0]
    assert inside["first_shock_v1"] == baseline["first_shock_v1"] == "hit"
    assert inside["first_shock_v2"] == baseline["first_shock_v2"] == "miss"


# ---------------------------------------------------------------------------
# Findings 11/12: tolerance vs first-shock, separately named
# ---------------------------------------------------------------------------


def test_tolerance_hit_is_not_a_first_shock_hit():
    """A nearby M7 three days after an M8 is a tolerance hit but an aftershock."""
    quakes = _quakes(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 8.0},
            {"observed_at": "2020-01-04T00:00:00Z", "latitude": 0.0, "longitude": 0.5, "magnitude": 7.0},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-06-30T00:00:00Z")
    row = G.grade_calls([_call(issue_day="2020-01-03", magnitude_min=7.0)], quakes, cov)["rows"][0]
    assert row["tolerance"] == "hit"
    assert row["first_shock_v1"] == "miss"
    assert row["first_shock_v2"] == "miss"


def test_verdict_semantics_are_distinct_and_named():
    assert set(G.VERDICT_SEMANTICS) == {"first_shock_v1", "first_shock_v2", "tolerance"}
    assert len(set(G.VERDICT_SEMANTICS.values())) == 3


# ---------------------------------------------------------------------------
# Strict maturity: unknown is not a miss
# ---------------------------------------------------------------------------


def test_immature_window_is_unknown_not_miss():
    quakes = _quakes(
        [{"observed_at": "2020-01-10T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 5.0}]
    )
    cov = _coverage(quakes, queried_through="2020-01-10T00:00:00Z")
    row = G.grade_calls([_call(horizon_days=30, magnitude_min=7.0)], quakes, cov)["rows"][0]
    assert row["first_shock_v1"] == "unknown"
    assert row["first_shock_v2"] == "unknown"
    assert row["tolerance"] == "unknown"


def test_closure_requires_the_reporting_lag():
    coverage = {"coverage_end": pd.Timestamp("2020-02-01T00:00:00Z"), "sources": ["observed_at_max", "queried_through"]}
    too_early = G.window_maturity(pd.Timestamp("2020-01-31T23:00:00Z"), coverage, magnitude_min=7.0)
    assert too_early["mature"] is False
    assert too_early["reason"] == "reporting_lag"
    ok = G.window_maturity(pd.Timestamp("2020-01-31T23:00:00Z"), coverage, magnitude_min=7.0, lag_hours_override=0.0)
    assert ok["mature"] is True


def test_closure_is_the_min_of_two_independent_extents():
    quakes = _quakes(
        [{"observed_at": "2021-01-05T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 5.0}]
    )
    stale = G.catalog_coverage(quakes, queried_through="2020-12-20T00:00:00Z")
    assert stale["coverage_end"] == pd.Timestamp("2020-12-20T00:00:00Z")
    assert stale["independently_confirmed"] is True
    fresh = G.catalog_coverage(quakes, queried_through="2021-01-06T00:00:00Z")
    assert fresh["coverage_end"] == pd.Timestamp("2021-01-05T00:00:00Z")


def test_no_coverage_means_unknown_not_miss():
    coverage = {"coverage_end": None, "sources": []}
    assert G.window_maturity(pd.Timestamp("2020-01-31T00:00:00Z"), coverage, 7.0)["mature"] is False


# ---------------------------------------------------------------------------
# Point-in-time outcomes
# ---------------------------------------------------------------------------


def test_late_available_event_is_not_used_as_a_hit():
    quakes = _quakes(
        [
            {
                "observed_at": "2020-01-05T00:00:00Z",
                "available_at": "2021-01-01T00:00:00Z",
                "latitude": 0.0,
                "longitude": 0.0,
                "magnitude": 7.5,
            },
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-12-31T00:00:00Z")
    pack = G.grade_calls([_call(magnitude_min=7.0, issue_day="2020-01-01")], quakes, cov)
    row = pack["rows"][0]
    assert row["first_shock_v1"] == "miss"
    assert row["tolerance"] == "miss"
    assert pack["excluded_unavailable"] == 1


def test_known_catalog_applies_the_as_of_cut():
    quakes = _quakes(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "available_at": "2020-01-02T00:00:00Z", "latitude": 0, "longitude": 0, "magnitude": 5.0},
            {"observed_at": "2020-02-01T00:00:00Z", "available_at": "2020-02-03T00:00:00Z", "latitude": 0, "longitude": 0, "magnitude": 5.0},
        ]
    )
    kept = G.known_catalog(quakes, pd.Timestamp("2020-01-31T00:00:00Z"))
    assert list(kept["event_id"]) == ["e0"]


# ---------------------------------------------------------------------------
# Provenance: original ids/content preserved, frozen input untouched
# ---------------------------------------------------------------------------


def test_rows_preserve_original_id_and_record_digest():
    quakes = _quakes(
        [
            {"observed_at": "2020-01-05T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 7.5},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-12-31T00:00:00Z")
    record = _call(original_id="frozen-abc", issue_day="2020-01-01")
    snapshot = json.loads(json.dumps(record))
    row = G.grade_calls([record], quakes, cov)["rows"][0]
    assert row["original_id"] == "frozen-abc"
    assert row["record_sha256"] == G.record_digest(snapshot)
    assert record == snapshot  # the caller's record is not mutated


def test_loading_the_frozen_ledger_does_not_write_it(tmp_path):
    root = tmp_path
    path = root / "data" / "eval" / "frozen" / "ledger.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"entries": [{"region": "alpine_fault", "issue_day": "2020-01-01",
                                             "horizon_days": 30, "magnitude_min": 5.0}]}), encoding="utf-8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    calls = G.load_frozen_calls(root)
    quakes = _quakes(
        [{"observed_at": "2020-01-05T00:00:00Z", "latitude": -43.0, "longitude": 170.0, "magnitude": 5.5}]
    )
    G.grade_calls(calls["calls"], quakes, _coverage(quakes, "2020-12-31T00:00:00Z"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert calls["calls"][0]["region"] == "alpine_fault"  # raw value kept for provenance
    assert calls["calls"][0]["original_id"].startswith("2020-01-01|alpine_fault|30|")


# ---------------------------------------------------------------------------
# Independent verification of the graded outcome
# ---------------------------------------------------------------------------


def test_independent_scan_agrees_with_fresh_hits_on_a_first_shock():
    quakes = _quakes(
        [
            {"observed_at": "2020-01-05T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 7.5},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-12-31T00:00:00Z")
    pack = G.grade_calls([_call(magnitude_min=7.0, issue_day="2020-01-01")], quakes, cov)
    assert pack["rows"][0]["first_shock_v1"] == "hit"
    assert pack["verification"]["checked"] == 1
    assert pack["verification"]["agrees"] is True
    assert pack["verification"]["disagreements"] == []


def test_independent_scan_also_suppresses_aftershocks():
    quakes = _quakes(
        [
            {"observed_at": "2020-01-01T00:00:00Z", "latitude": 0.0, "longitude": 0.0, "magnitude": 8.0},
            {"observed_at": "2020-01-04T00:00:00Z", "latitude": 0.0, "longitude": 0.5, "magnitude": 7.0},
            TAIL,
        ]
    )
    cov = _coverage(quakes, queried_through="2020-06-30T00:00:00Z")
    pack = G.grade_calls([_call(issue_day="2020-01-03", magnitude_min=7.0)], quakes, cov)
    assert pack["rows"][0]["first_shock_v1"] == "miss"
    assert pack["verification"]["agrees"] is True


# ---------------------------------------------------------------------------
# Matched-row summary
# ---------------------------------------------------------------------------


def test_summary_counts_only_matched_mature_rows():
    rows = [
        {"original_id": "a", "first_shock_v1": "hit", "first_shock_v2": "miss", "tolerance": "hit"},
        {"original_id": "b", "first_shock_v1": "miss", "first_shock_v2": "miss", "tolerance": "miss"},
        {"original_id": "c", "first_shock_v1": "unknown", "first_shock_v2": "unknown", "tolerance": "unknown"},
    ]
    summary = G.summarize(rows, label="unit")
    assert summary["n_rows"] == 3
    assert summary["n_matched"] == 2
    assert summary["n_unknown"]["first_shock_v1"] == 1
    assert summary["hit_rate"]["first_shock_v1"] == 0.5
    assert summary["hit_rate"]["tolerance"] == 0.5
    assert summary["disagreement"]["v1_vs_v2"] == 1
    assert summary["prospective_skill"] is False


def test_summary_reports_an_empty_sample_honestly():
    summary = G.summarize([], label="empty")
    assert summary["n_matched"] == 0
    assert summary["hit_rate"]["first_shock_v1"] is None


# ---------------------------------------------------------------------------
# Append-only output
# ---------------------------------------------------------------------------


def test_write_json_exclusive_refuses_to_overwrite(tmp_path):
    path = tmp_path / "runs" / "run.json"
    G.write_json_exclusive(path, {"i": 1})
    with pytest.raises(FileExistsError):
        G.write_json_exclusive(path, {"i": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"i": 1}


def test_unique_run_dir_never_reuses_a_name(tmp_path):
    first = G.unique_run_dir(tmp_path, "20261203T000000Z-abcdef12")
    second = G.unique_run_dir(tmp_path, "20261203T000000Z-abcdef12")
    assert first != second
    assert first.is_dir() and second.is_dir()
    assert second.name.endswith("-01")


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    assert G.sha256_file(path) == hashlib.sha256(b"abc").hexdigest()
