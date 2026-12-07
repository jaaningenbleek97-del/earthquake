"""Tests for all 144 Strategy Desk strategies, causal signal mapping, card issuance, scoring, and UI API."""

from __future__ import annotations

import json
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eqpred.eval.strategy_cards import issue_strategy_cards, score_strategy_cards
from eqpred.eval.strategy_desk import (
    STRATEGIES,
    STRATEGY_CATALOG,
    score_strategy,
)
from eqpred.eval.strategy_signals import (
    SIGNAL_STRATEGIES,
    apply_signal_strategy,
    clear_signal_cache,
    signals_path,
)


def test_catalog_has_all_146_unique_strategies_and_categories():
    ids = [sid for sid, _lbl in STRATEGIES]
    assert len(ids) == 146
    assert len(set(ids)) == 146
    assert len(SIGNAL_STRATEGIES) == 77
    cats = {row["category"] for row in STRATEGY_CATALOG}
    assert cats == {"core", "idea_bench", "feature_model", "recent_research"}


def test_apply_signal_strategy_strictly_causal_both_modes():
    n = 500
    rng = np.random.default_rng(7)
    sig_a = rng.normal(size=n)
    y_a = (rng.random(n) < np.where(sig_a > 0.5, 0.35, 0.12)).astype(float)
    c_a = np.full(n, 0.18, dtype=float)
    fit = np.zeros(n, dtype=bool)
    val = np.zeros(n, dtype=bool)
    fit[30:180] = True
    val[190:260] = True

    cut = 320
    sig_b = sig_a.copy()
    y_b = y_a.copy()
    c_b = c_a.copy()
    sig_b[cut + 1 :] = -999.0
    y_b[cut + 1 :] = 1.0 - y_b[cut + 1 :]
    c_b[cut + 1 :] = 0.91

    p_a1, m1 = apply_signal_strategy(sig_a, y_a, c_a, fit, val, horizon=3)
    p_b1, _ = apply_signal_strategy(sig_b, y_b, c_b, fit, val, horizon=3)
    assert m1 == "frozen_pre2009"
    np.testing.assert_array_equal(p_a1[: cut + 1], p_b1[: cut + 1])

    # Modern sensor mode (post-2008 only: fit empty on pre-2009).
    sig_mod_a = sig_a.copy()
    sig_mod_a[:220] = np.nan
    sig_mod_b = sig_mod_a.copy()
    sig_mod_b[cut + 1 :] = 100.0
    p_a2, m2 = apply_signal_strategy(sig_mod_a, y_a, c_a, fit, val, horizon=3)
    p_b2, _ = apply_signal_strategy(sig_mod_b, y_b, c_b, fit, val, horizon=3)
    assert m2 == "causal_walkforward"
    np.testing.assert_array_equal(p_a2[: cut + 1], p_b2[: cut + 1])


def _write_synthetic_tape_and_signals(root: Path, n_days: int = 360) -> pd.DatetimeIndex:
    clear_signal_cache()
    folder = root / "data" / "eval" / "strategy_tape_2008_v2"
    folder.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2025-12-01", tz="UTC")
    days = pd.date_range(start, periods=n_days, freq="D", tz="UTC")
    fit = np.zeros(n_days, dtype=bool)
    val = np.zeros(n_days, dtype=bool)
    exam = np.zeros(n_days, dtype=bool)
    fit[10:120] = True
    val[125:200] = True
    exam[205 : n_days - 5] = True

    rng = np.random.default_rng(11)
    y_glob = (rng.random(n_days) < 0.25).astype(np.float32)
    c_glob = np.full(n_days, 0.25, dtype=np.float32)
    m_glob = np.clip(c_glob + rng.normal(0.0, 0.05, n_days), 0.01, 0.99).astype(np.float32)

    arrays = {
        "matrix": rng.normal(size=(n_days, 4)).astype(np.float32),
        "3_fit": fit,
        "3_val": val,
        "3_exam": exam,
    }
    meta = {
        "start": "2025-12-01",
        "days": n_days,
        "train_end": "2026-04-01",
        "holdout_start": "2026-06-24",
        "label_version": 2,
        "built_at": "2026-12-01T00:00:00+00:00",
        "fit_hash": "synthhash12345678",
        "horizons": {
            "3": {
                "regions": ["global", "hikurangi", "alpine", "kermadec"],
                "mags": {"global": 7.0, "hikurangi": 4.5, "alpine": 4.5, "kermadec": 5.0},
                "groups": {r: ["g0", "g1"] for r in ("global", "hikurangi", "alpine", "kermadec")},
            }
        },
    }
    for r in ("global", "hikurangi", "alpine", "kermadec"):
        arrays[f"3_{r}_model"] = m_glob.copy()
        arrays[f"3_{r}_live"] = m_glob.copy()
        arrays[f"3_{r}_base"] = m_glob.copy()
        arrays[f"3_{r}_y"] = y_glob.copy()
        arrays[f"3_{r}_c"] = c_glob.copy()
        arrays[f"3_{r}_g0"] = rng.normal(0.0, 0.2, n_days).astype(np.float32)
        arrays[f"3_{r}_g1"] = rng.normal(0.0, 0.2, n_days).astype(np.float32)

    np.savez_compressed(folder / "tape.npz", __meta__=np.array(json.dumps(meta)), **arrays)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    sig_arrays = {}
    for sid, _lbl, _cat in SIGNAL_STRATEGIES:
        for r in ("global", "hikurangi", "alpine", "kermadec"):
            sig_arrays[f"{sid}__{r}"] = rng.normal(size=n_days).astype(np.float32)
    spath = signals_path(root)
    spath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(spath, **sig_arrays)
    clear_signal_cache()
    return days


def test_issue_score_and_replay_all_strategy_categories(tmp_path):
    days = _write_synthetic_tape_and_signals(tmp_path)

    # Replay one strategy from each category via score_strategy.
    for sid, expected_cat in (
        ("current", "core"),
        ("idea_tidal", "idea_bench"),
        ("feat_earth_state", "feature_model"),
        ("res_southward_bz", "recent_research"),
    ):
        res = score_strategy(horizon=3, region="global", strategy=sid, root=tmp_path, tape_name="strategy_tape_2008_v2", record=False)
        assert res["ready"] is True
        assert res["category"] == expected_cat
        assert len(res["rows"]) == 1

    # Issue 3d cards for a closed day and the final open day; append-only/idempotent.
    closed_day = days[-15].date().isoformat()
    open_day = days[-1].date().isoformat()
    p1 = issue_strategy_cards(horizon=3, strategies=["current", "idea_tidal", "feat_earth_state", "res_southward_bz"], issue_day=closed_day, root=tmp_path)
    assert p1["n_cards"] == 16
    assert p1["n_appended"] == 16
    p1_again = issue_strategy_cards(horizon=3, strategies=["current", "idea_tidal", "feat_earth_state", "res_southward_bz"], issue_day=closed_day, root=tmp_path)
    assert p1_again["n_appended"] == 0
    too_soon = (days[-14]).date().isoformat()
    skipped = issue_strategy_cards(
        horizon=3,
        strategies=["current", "idea_tidal", "feat_earth_state", "res_southward_bz"],
        issue_day=too_soon,
        root=tmp_path,
        min_gap_days=3,
    )
    assert skipped.get("skipped_gap") is True
    assert skipped["n_appended"] == 0
    p2 = issue_strategy_cards(
        horizon=3,
        strategies=["current", "idea_tidal", "feat_earth_state", "res_southward_bz"],
        issue_day=open_day,
        root=tmp_path,
        min_gap_days=3,
    )
    assert p2["n_appended"] == 16

    # Write synthetic usgs.comcat covering up to days[-2].
    raw_dir = tmp_path / "data" / "raw" / "usgs.comcat"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "event_id": "ev_closed",
                "observed_at": (days[-14]).isoformat(),
                "available_at": (days[-13]).isoformat(),
                "magnitude": 7.2,
                "lat": 0.0,
                "lon": 0.0,
            },
            {
                "event_id": "ev_frontier",
                "observed_at": (days[-2]).isoformat(),
                "available_at": (days[-1]).isoformat(),
                "magnitude": 4.5,
                "lat": 0.0,
                "lon": 0.0,
            },
        ]
    ).to_parquet(raw_dir / "cat.parquet", index=False)

    scored = score_strategy_cards(root=tmp_path)
    assert scored["n"] == 32
    assert scored["n_closed"] == 16
    assert scored["n_waiting"] == 16
    assert scored["n_hits"] >= 4


def test_api_strategies_endpoint_returns_146_strategies(monkeypatch):
    from http.server import ThreadingHTTPServer
    from eqpred.ui import server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.LabHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/strategies", headers={"Host": f"127.0.0.1:{port}"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["count"] == len(payload["strategies"])
        base_strats = [s for s in payload["strategies"] if s.get("category") != "ai_evolved"]
        assert len(base_strats) == 146
        assert any(s.get("id") == "ai_meta_hedge" for s in payload["strategies"])
    finally:
        httpd.shutdown()
        httpd.server_close()
