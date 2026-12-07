"""Regression diagnostics for the Carbon High scoring/provenance findings.

Two kinds of test live here:

* pins — assert the *current* semantics so an accidental change is caught;
* xfail(strict=True) — assert the *repaired* behaviour. They fail today and
  will start failing the suite (as XPASS) the moment a repair lands, which is
  the signal to delete the marker.

All fixtures are synthetic or tmp_path-based; nothing here reads or writes a
live ledger, batch, model or schedule.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _audit_module():
    path = REPO / "scripts" / "research" / "carbon_high_audit_v1.py"
    spec = importlib.util.spec_from_file_location("carbon_high_audit_v1", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AUDIT = _audit_module()


# ---------------------------------------------------------------------------
# week_mask: silent overlap fallback
# ---------------------------------------------------------------------------


def test_week_mask_short_era_keeps_strict_default():
    """Repaired: default week_mask keeps strided non-overlapping mornings."""
    kept = AUDIT.week_mask_fallback_synthetic()
    assert kept["fallback_fired"] is False
    assert kept["default_kept"] == 4
    assert kept["fallback_false_kept"] == 4


def test_week_mask_short_era_keeps_stride():
    assert AUDIT.week_mask_fallback_synthetic()["default_kept"] == 4


# ---------------------------------------------------------------------------
# Batch pruning: unchanged-file rewrite and non-atomic writes
# ---------------------------------------------------------------------------


def test_prune_never_rewrites_a_batch_file(tmp_path):
    """Repaired: reading covered issue days opens batches read-only."""
    probe = AUDIT.prune_rewrite_probe(tmp_path)
    assert probe["removed"] == 0
    assert probe["covered_days"] == ["2020-01-01", "2020-01-02"]
    assert probe["rewrites_unchanged_file"] is False
    assert probe["files_rewritten"] == []
    assert probe["mtime_changed"] == []


def test_prune_skips_unchanged_batch_file(tmp_path):
    assert AUDIT.prune_rewrite_probe(tmp_path)["files_rewritten"] == []


def test_prune_never_deletes_a_frozen_batch(tmp_path):
    """Repaired: a covered morning is skipped, never unlinked or rewritten."""
    probe = AUDIT.prune_delete_probe(tmp_path)
    assert probe == {
        "removed": 0,
        "file_exists_after": True,
        "bytes_unchanged": True,
        "covered_days": ["2020-01-01"],
    }


def test_new_batch_writer_is_atomic_no_clobber():
    """Repaired: predict.py publishes through safe_io instead of write_text."""
    probe = AUDIT.new_batch_write_path()
    assert probe["uses_write_text"] is False
    assert probe["uses_safe_io"] is True
    assert probe["uses_publish_batch"] is True


def test_safe_io_write_json_leaves_old_file_intact(tmp_path):
    probe = AUDIT.safe_io_atomicity_probe(tmp_path)
    assert probe["destination_intact"] is True
    assert probe["error"] == "TypeError"


# ---------------------------------------------------------------------------
# insar_verify manifest parsing
# ---------------------------------------------------------------------------


def test_insar_midfile_corruption_is_rejected(tmp_path):
    """Repaired: an interior bad line raises ValueError instead of disappearing."""
    probe = AUDIT.insar_manifest_probe(tmp_path)
    assert probe["mid_corruption_raised"] is True


def test_insar_trailing_partial_line_is_tolerated(tmp_path):
    probe = AUDIT.insar_manifest_probe(tmp_path)
    assert probe["trailing_partial_parsed"] == 3


def test_insar_midfile_corruption_raises(tmp_path):
    module = AUDIT._load_insar_verify()
    manifest = tmp_path / "insar" / "_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"url": "u1", "local": "a", "bytes": 1, "sha256": "x"}),
        '{"url": "u2", "local": "b"',
        json.dumps({"url": "u3", "local": "c", "bytes": 1, "sha256": "z"}),
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    module.MANIFEST = manifest
    with pytest.raises(ValueError):
        module._recs()


# ---------------------------------------------------------------------------
# Answer-key selection
# ---------------------------------------------------------------------------


def test_default_answer_key_is_v1():
    from eqpred.eval.decluster import LABEL_V1, current_label_version

    assert current_label_version() == LABEL_V1


def test_saved_call_answer_key_is_uniform_v2(tmp_path):
    """Repaired: identical calls receive the same explicit v2 verdict regardless of model id."""
    probe = AUDIT.label_version_of_identical_calls(tmp_path)
    assert probe["label_v1_hit"] is True
    assert probe["label_v2_hit"] is False
    assert probe["status_by_model_id"] == {"plain.30d": "miss", "v2.30d": "miss"}


def test_saved_calls_all_use_v2_answer_key(tmp_path):
    probe = AUDIT.label_version_of_identical_calls(tmp_path)
    assert probe["status_by_model_id"] == {"plain.30d": "miss", "v2.30d": "miss"}


def test_csep_passes_explicit_answer_key():
    text = (REPO / "src" / "eqpred" / "eval" / "csep.py").read_text(encoding="utf-8")
    idx = text.find("fresh_hits(")
    assert idx != -1
    call = text[idx : text.find(")", idx) + 1]
    assert "label_version=" in call


# ---------------------------------------------------------------------------
# Region aliases
# ---------------------------------------------------------------------------


def test_alpine_display_name_is_not_a_region_key():
    from eqpred.regions import REGIONS

    assert REGIONS["alpine"]["name"] == "alpine_fault"
    assert "alpine_fault" not in REGIONS


def test_live_ledger_region_string_is_unresolvable():
    """The ledger stored by score.py keys 'alpine_fault', which REGIONS lacks."""
    from eqpred.paths import prediction_dir

    ledger = prediction_dir(REPO) / "ledger.parquet"
    if not ledger.exists():
        pytest.skip("ledger.parquet not present")
    frame = pd.read_parquet(ledger)
    from eqpred.regions import REGIONS

    assert "alpine_fault" in set(frame["region"].astype(str))
    assert "alpine_fault" not in REGIONS


def test_alias_region_grades_via_canonical_key(tmp_path):
    """Repaired: alias region strings ('alpine_fault') resolve cleanly and grade as 'hit'."""
    statuses = AUDIT.alias_grading_probe(tmp_path)
    assert statuses == {"alpine": "hit", "alpine_fault": "hit"}


# ---------------------------------------------------------------------------
# Catalog card: grid ids, b-value floor, mutation
# ---------------------------------------------------------------------------


def test_grid_cell_names_are_unique():
    for region_id in ("hikurangi", "alpine", "kermadec"):
        names = AUDIT.grid_id_probe()[region_id]["names"]
        assert len(names) == len(set(names)), region_id


def test_kermadec_grid_has_unique_names():
    """Repaired: the date-line split prefixes east/west spans for unique names."""
    probe = AUDIT.grid_id_probe()["kermadec"]
    assert probe["n_cells"] == 8
    assert probe["unique_names"] == 8
    assert probe["duplicates"] == []


def test_b_value_floor_bias_is_visible_on_synthetic_gr():
    """Pin: fitting at M0 on a sample truncated at 5.0 recovers b << 1."""
    from eqpred.models.gr import fit_b_value

    sample = AUDIT._synthetic_gr(b_true=1.0, m_min=5.0, n=4000)
    wrong = fit_b_value(sample, 4.5)
    right = fit_b_value(sample, 5.0)
    assert wrong < 0.7
    assert abs(right - 1.0) < 0.1


def test_catalog_card_does_not_mutate_its_input():
    probe = AUDIT.mutation_probe()
    assert probe["as_reported_mutated_caller"] is False
    assert probe["in_region_mutated_caller"] is False


# ---------------------------------------------------------------------------
# Prefix invariance of the frozen SPF recipe
# ---------------------------------------------------------------------------


def test_significant_windows_without_train_end_is_not_prefix_invariant():
    """Pin: calling significant_windows directly with train_end=None uses full-series quantiles."""
    probe = AUDIT.prefix_probe()
    assert probe["causal_truncation_matched_vintage"]["prefix_invariant_before_margin"] is True
    assert probe["holdout_threshold_vintage"]["differing_days_none_vs_locked"] > 0


def test_significant_windows_holdout_uses_locked_thresholds():
    """Repaired: battery.davidson_test locks train_end automatically before holdout_start."""
    from eqpred.eval.battery import davidson_test
    from eqpred.ingest.run import latest_raw

    spf = latest_raw("wilcox.spf")
    quakes = latest_raw("usgs.comcat")
    res = davidson_test(quakes, spf, holdout_start="2019-01-01", version="v2")
    assert res["train_end"] == "2018-12-31"
    assert res["shift_days"] == 40
