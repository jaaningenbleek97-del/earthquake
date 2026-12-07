"""Phase 3 (P2.3) tests for paths.data_dir guard and cli flags."""

from __future__ import annotations

import sys


def test_data_dir_prevents_double_data_nesting(tmp_path):
    from eqpred.paths import data_dir

    first = data_dir(tmp_path)
    second = data_dir(first)
    assert first == tmp_path / "data"
    assert second == first


def test_cli_hunt_no_fresh_and_csep_refresh_flags(monkeypatch):
    from eqpred import cli
    from eqpred.eval import csep, hunt

    seen_hunt = {}
    seen_csep = {}
    monkeypatch.setattr(hunt, "run_hunt", lambda **kw: seen_hunt.update(kw) or {
        "n_knobs": 0, "n_tests": 0, "n_discovered": 0, "n_confirmed": 0,
        "n_confirmed_unconventional": 0, "n_confirmed_sequence": 0, "sequence": False, "fresh": kw["fresh"],
        "family_counts": {}, "confirmed": [], "note": "",
    })
    monkeypatch.setattr(csep, "load_csep", lambda *a, **kw: {"boxes": [{"region": "global"}]})
    monkeypatch.setattr(csep, "run_csep", lambda **kw: seen_csep.update(kw) or {"boxes": [], "spatial": {}})

    monkeypatch.setattr(sys, "argv", ["eqpred", "hunt", "--no-fresh"])
    assert cli.main() == 0
    assert seen_hunt["fresh"] is False

    monkeypatch.setattr(sys, "argv", ["eqpred", "csep", "--refresh"])
    assert cli.main() == 0
    assert seen_csep["train_end"] == "2018-12-31"
