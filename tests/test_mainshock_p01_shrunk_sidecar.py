"""P0.1 — the optional ``shrunk`` research sidecar must never block daily issuance.

Audit finding F-01: ``scripts/daily_cards.ps1`` runs ``eqpred mainshock --reuse-sidecars``,
but ``run_mainshock`` recomputed the research-only ``shrunk`` block anyway and died with a
2.04 GiB ``_ArrayMemoryError`` (``data/logs/daily_cards_20261206_0700.log``). The sidecar
does not write issued p, so it is allowed to abstain — but it is not allowed to abort the
card run or to perturb the issued probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eqpred.eval import mainshock as ms
from eqpred.eval.mainshock import run_mainshock, shrink_columns


def _synthetic(days: int = 1500):
    rng = np.random.default_rng(7)
    index = pd.date_range("2016-01-01", periods=days, freq="D", tz="UTC")
    signal = (rng.random(len(index)) > 0.82).astype(float)
    features = pd.DataFrame(
        {
            "issue_time": index,
            "proton_density_cm3": signal * 20 + rng.normal(6, 1, len(index)),
            "dst_nt": rng.normal(-10, 8, len(index)),
            "tidal_strain": rng.normal(1.6, 0.2, len(index)),
            "n_m6_7d": rng.integers(0, 8, len(index)),
        }
    )
    quake_days = index[signal > 0.5][::3]
    quakes = pd.DataFrame(
        {
            "observed_at": quake_days + pd.Timedelta(days=2),
            "magnitude": np.full(len(quake_days), 7.2),
            "lon": np.full(len(quake_days), 180.0),
            "lat": np.full(len(quake_days), 0.0),
        }
    )
    return features, quakes


def _root(tmp_path):
    (tmp_path / "data" / "features").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "eval").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _run(root, features, quakes, **kwargs):
    return run_mainshock(root=root, features=features, quakes=quakes, **kwargs)


def _p_by_region(report):
    return {row["region"]: row["this_week"]["p"] for row in report.get("regions") or []}


def _forbid_recompute(monkeypatch):
    """Any touch of the shrink model or its wide design is a regression."""

    def boom(*args, **kwargs):  # pragma: no cover - only reached on regression
        raise AssertionError("shrunk sidecar was recomputed despite reuse_sidecars=True")

    monkeypatch.setattr(ms, "_pick_shrunk", boom)
    monkeypatch.setattr(ms, "shrink_columns", boom)


def _out_of_memory(*args, **kwargs):
    # numpy's real failure is numpy._core._exceptions._ArrayMemoryError, a MemoryError subclass.
    raise MemoryError(
        "Unable to allocate 2.04 GiB for an array with shape (20060, 13664) and data type float64"
    )


def test_sidecar_guard_reuses_without_touching_the_shrink_design():
    prior = {
        "scanned_at": "2026-12-05T07:00:00+00:00",
        "shrunk": {"regions": [{"region": "global"}], "week": [{"region": "global", "p": 0.25}]},
    }

    def compute():  # pragma: no cover - only reached on regression
        raise AssertionError("compute ran even though a prior sidecar existed")

    side = ms._shrunk_sidecar(compute, prior=prior, reuse_sidecars=True)

    assert side["reused"] is True
    assert side["computed_at"] == "2026-12-05T07:00:00+00:00"
    assert side["week"] == [{"region": "global", "p": 0.25}]


def test_sidecar_guard_absorbs_a_memory_failure():
    side = ms._shrunk_sidecar(_out_of_memory)

    assert side["available"] is False
    assert side["skipped"] == "memory"
    assert side["regions"] == [] and side["week"] == []


def test_prior_skip_is_carried_forward_without_retrying_the_allocation():
    prior = {
        "scanned_at": "2026-12-06T07:00:00+00:00",
        "shrunk": ms._shrunk_unavailable("memory"),
    }

    def compute():  # pragma: no cover - only reached on regression
        raise AssertionError("a known memory skip was retried on the daily path")

    side = ms._shrunk_sidecar(compute, prior=prior, reuse_sidecars=True)

    assert side["available"] is False
    assert side["skipped"] == "memory"
    assert side["reused"] is True
    assert side["computed_at"] == "2026-12-06T07:00:00+00:00"


def test_default_research_run_still_computes_the_sidecar(tmp_path):
    features, quakes = _synthetic()
    report = _run(_root(tmp_path), features, quakes)  # offline default: reuse_sidecars=False

    side = report["shrunk"]
    assert side.get("available") is not False
    assert side.get("skipped") is None
    assert side.get("reused") is None
    assert side["regions"] and side["week"]
    assert side["writes_issued_p"] is False


def test_daily_reuse_keeps_the_prior_sidecar_without_recomputing(tmp_path, monkeypatch):
    features, quakes = _synthetic()
    first = _run(_root(tmp_path), features, quakes)
    assert first["shrunk"]["regions"]

    _forbid_recompute(monkeypatch)
    second = _run(_root(tmp_path), features, quakes, reuse_sidecars=True)

    assert second["shrunk"]["reused"] is True
    assert [r["region"] for r in second["shrunk"]["regions"]] == [
        r["region"] for r in first["shrunk"]["regions"]
    ]
    assert [w["p"] for w in second["shrunk"]["week"]] == [
        w["p"] for w in first["shrunk"]["week"]
    ]


def test_reused_sidecar_keeps_its_original_timestamp(tmp_path, monkeypatch):
    features, quakes = _synthetic()
    first = _run(_root(tmp_path), features, quakes)

    _forbid_recompute(monkeypatch)
    second = _run(_root(tmp_path), features, quakes, reuse_sidecars=True)

    side = second["shrunk"]
    assert side["computed_at"] == first["scanned_at"]
    assert side["computed_at"] != second["scanned_at"]
    assert [w["issue_day"] for w in side["week"]] == [
        w["issue_day"] for w in first["shrunk"]["week"]
    ]


def test_memory_error_in_the_sidecar_does_not_block_issuance(tmp_path, monkeypatch):
    features, quakes = _synthetic()
    monkeypatch.setattr(ms, "_pick_shrunk", _out_of_memory)

    report = _run(_root(tmp_path), features, quakes)  # cold start: no prior sidecar to reuse

    assert (tmp_path / "data" / "eval" / "mainshock.json").exists()
    assert len(report["regions"]) == 4
    assert report["week"]
    side = report["shrunk"]
    assert side["available"] is False
    assert side["skipped"] == "memory"
    assert side["regions"] == []
    assert side["week"] == []
    assert side["writes_issued_p"] is False


def test_sidecar_memory_failure_leaves_issued_probabilities_unchanged(tmp_path, monkeypatch):
    features, quakes = _synthetic()
    baseline = _run(_root(tmp_path / "baseline"), features, quakes)

    monkeypatch.setattr(ms, "_pick_shrunk", _out_of_memory)
    degraded = _run(_root(tmp_path / "degraded"), features, quakes)

    assert _p_by_region(degraded) == _p_by_region(baseline)
    assert [w["p"] for w in degraded["week"]] == [w["p"] for w in baseline["week"]]
    assert degraded["n_features"] == baseline["n_features"]


def test_unavailable_sidecar_is_safe_for_ui_consumers():
    stub = ms._shrunk_unavailable("memory")
    sealed = ms._seal_report(
        {"regions": [], "week": [], "experiments": [], "shrunk": dict(stub)}
    )
    side = sealed["shrunk"]
    assert side["week"] == [] and side["regions"] == []
    assert "memory" in (side["note"] or "").lower()

    from eqpred.ui.data import _attach_shrunk

    card = {"region": "global", "region_name": "Earth-wide"}
    assert _attach_shrunk(card, {"shrunk": stub}) == card


def test_chunked_top_columns_matches_dense_pearson():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(400, 310))
    # Inject NaNs, infs, constant columns, and an all-NaN column
    x[10:25, 0] = np.nan
    x[5, 7] = np.inf
    x[:, 15] = 3.14
    x[:, 200] = np.nan
    y = (0.7 * np.nan_to_num(x[:, 3], nan=0.0) + rng.normal(scale=0.3, size=400) > 0.2).astype(float)
    names = [f"c{i}" for i in range(x.shape[1])]

    filled, _ = ms._impute_pair(x, x) if hasattr(ms, "_impute_pair") else (None, None)
    if filled is None:
        from eqpred.eval.brain import _impute

        filled, _ = _impute(x, x)
    yf = y.astype(float) - float(y.mean())
    ys = float(yf.std())
    xs = filled.std(axis=0)
    xc = filled - filled.mean(axis=0)
    dense_scores = np.abs(xc.T @ yf) / (xs * ys * float(filled.shape[0]) + 1e-15)
    dense_scores = np.where(xs < 1e-12, 0.0, np.where(np.isfinite(dense_scores), dense_scores, 0.0))
    expected = [int(i) for i in np.argsort(-dense_scores)[:24]]

    got = ms._top_columns(x, y, names, k=24)
    assert got == expected

    pool = list(range(5, 305))
    mask = np.arange(400) < 320
    sub_filled, _ = _impute(x[np.ix_(mask, pool)], x[np.ix_(mask, pool)])
    y_sub = y[mask].astype(float)
    y_sub = y_sub - float(y_sub.mean())
    xs_sub = sub_filled.std(axis=0)
    xc_sub = sub_filled - sub_filled.mean(axis=0)
    sub_scores = np.abs(xc_sub.T @ y_sub) / (xs_sub * float(y_sub.std()) * float(sub_filled.shape[0]) + 1e-15)
    sub_scores = np.where(xs_sub < 1e-12, 0.0, np.where(np.isfinite(sub_scores), sub_scores, 0.0))
    expected_pool = [pool[int(i)] for i in np.argsort(-sub_scores)[:20]]
    assert ms._pool_top(x, y, mask, pool, k=20) == expected_pool
