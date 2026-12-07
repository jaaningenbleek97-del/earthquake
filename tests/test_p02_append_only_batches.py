"""P0.2 — append-only prediction-batch integrity (Neon F08).

These tests pin the repaired contract:

* an existing ``batch-*.json`` is read-only to the issuer: re-running the same
  issue window adds no cards, rewrites nothing, and leaves bytes + mtime alone;
* new issue mornings still publish exactly one atomic, no-clobber batch;
* publication is deduplicated by ``prediction_id`` even if a caller bypasses
  the issue-day planner;
* ``safe_io.publish_batch`` never clobbers, never deletes, and leaves no temp
  residue when the write fails;
* ``safe_io.write_json`` is thread-safe, and ``file_lock`` never steals a lock
  that is younger than its own timeout.

All fixtures are synthetic ``tmp_path`` trees; nothing here reads or writes a
live ledger, batch, model or schedule.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from eqpred import safe_io


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(folder: Path) -> dict[str, tuple[str, int]]:
    return {
        path.name: (_sha(path), path.stat().st_mtime_ns)
        for path in sorted(folder.glob("*"))
        if path.is_file()
    }


def _issue_fixture(root: Path) -> pd.DataFrame:
    days = pd.date_range("2020-01-01", periods=2, freq="D", tz="UTC")
    features = pd.DataFrame(
        {
            "issue_time": days,
            "spf_significant_window": [0.0, 0.0],
            "proton_density_cm3": [5.0, 6.0],
        }
    )
    (root / "data" / "features").mkdir(parents=True)
    features.to_parquet(root / "data" / "features" / "global_daily.parquet")
    return features


def _patch_issuer(monkeypatch, features: pd.DataFrame) -> None:
    days = pd.DatetimeIndex(features["issue_time"])
    daily = {
        rid: {
            "p": pd.Series([0.11, 0.22], index=days),
            "climatology_p": 0.04,
            "connections": [],
        }
        for rid in ("global", "hikurangi", "alpine", "kermadec")
    }
    monkeypatch.setattr("eqpred.models.predict.load_comcat", lambda root=None: pd.DataFrame())
    monkeypatch.setattr(
        "eqpred.models.predict.ensure_can_issue", lambda times, root=None: list(times)
    )
    monkeypatch.setattr(
        "eqpred.models.predict.ensure_registered",
        lambda root=None: {"id": "reg", "code_hash": "abc", "brain_hash": "def"},
    )
    monkeypatch.setattr(
        "eqpred.models.predict.stamp_cards", lambda cards, registry: cards
    )
    monkeypatch.setattr(
        "eqpred.eval.mainshock.issued_fresh_daily", lambda **kw: (features, daily)
    )


def _issue(root: Path, start: datetime, end: datetime, **kwargs) -> list[dict]:
    from eqpred.models.predict import issue_predictions

    return issue_predictions(start, end, root=root, **kwargs)


# ---------------------------------------------------------------------------
# Issuer: repeat runs are no-ops on disk
# ---------------------------------------------------------------------------


def test_repeat_issue_run_leaves_every_batch_byte_and_mtime_identical(tmp_path, monkeypatch):
    features = _issue_fixture(tmp_path)
    _patch_issuer(monkeypatch, features)
    dest = tmp_path / "data" / "predictions"

    first = _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
    )
    assert len(first) == 4
    before = _snapshot(dest)
    assert len(before) == 2  # one card file + one meta sidecar

    second = _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
    )
    assert second == []
    assert _snapshot(dest) == before


def test_rerun_extends_with_new_mornings_only(tmp_path, monkeypatch):
    features = _issue_fixture(tmp_path)
    _patch_issuer(monkeypatch, features)
    dest = tmp_path / "data" / "predictions"

    _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
    )
    frozen = _snapshot(dest)

    extended = _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 3, tzinfo=timezone.utc),
    )
    assert len(extended) == 4
    assert {card["issued_at"][:10] for card in extended} == {"2020-01-02"}

    after = _snapshot(dest)
    for name, fingerprint in frozen.items():
        assert after[name] == fingerprint
    assert len(set(after) - set(frozen)) == 2  # new card file + new meta sidecar


def test_begin_issue_leaves_an_entirely_covered_window_on_disk(tmp_path, monkeypatch):
    from eqpred.models.predict import begin_issue

    monkeypatch.setattr(
        "eqpred.models.predict.ensure_can_issue", lambda times, root=None: list(times)
    )

    dest = tmp_path / "predictions"
    dest.mkdir()
    path = dest / "batch-20200101T000000Z.json"
    path.write_text(
        json.dumps(
            [
                {
                    "prediction_id": "frozen",
                    "issued_at": "2020-01-01T00:00:00Z",
                    "region": {"kind": "global", "name": "global"},
                }
            ]
        ),
        encoding="utf-8",
    )
    before = _snapshot(dest)

    issue = pd.Timestamp("2020-01-01T00:00:00Z")
    rates = pd.DataFrame({"issue_time": [issue]})
    gated = begin_issue(rates, pd.Series([True]), tmp_path, dest)

    assert bool(gated.any()) is False
    assert _snapshot(dest) == before
    assert [card["prediction_id"] for card in json.loads(path.read_text(encoding="utf-8"))] == [
        "frozen"
    ]


def test_publication_guard_drops_duplicate_days_when_planner_is_bypassed(tmp_path, monkeypatch):
    """Defence in depth: the publisher itself refuses a covered issue morning."""
    from eqpred.models.predict import issue_days_on_disk, load_batch_cards

    features = _issue_fixture(tmp_path)
    _patch_issuer(monkeypatch, features)
    dest = tmp_path / "data" / "predictions"

    _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 2, tzinfo=timezone.utc),
    )
    frozen = _snapshot(dest)
    assert issue_days_on_disk(dest) == {pd.Timestamp("2020-01-01T00:00:00Z")}

    monkeypatch.setattr(
        "eqpred.models.predict.begin_issue",
        lambda rates, window, root, dest: window,
    )
    fresh = _issue(
        tmp_path,
        datetime(2020, 1, 1, tzinfo=timezone.utc),
        datetime(2020, 1, 3, tzinfo=timezone.utc),
    )
    assert fresh and {card["issued_at"][:10] for card in fresh} == {"2020-01-02"}

    after = _snapshot(dest)
    for name, fingerprint in frozen.items():
        assert after[name] == fingerprint

    cards = load_batch_cards(dest)
    per_day: dict[str, int] = {}
    for card in cards:
        per_day[card["issued_at"][:10]] = per_day.get(card["issued_at"][:10], 0) + 1
    assert per_day == {"2020-01-01": 4, "2020-01-02": 4}
    assert len({card["prediction_id"] for card in cards}) == len(cards)


def test_concurrent_issue_runs_publish_the_morning_once(tmp_path, monkeypatch):
    """Two runs planning the same morning cannot both publish it."""
    from eqpred.models.predict import load_batch_cards

    features = _issue_fixture(tmp_path)
    _patch_issuer(monkeypatch, features)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda _: _issue(
                    tmp_path,
                    datetime(2020, 1, 1, tzinfo=timezone.utc),
                    datetime(2020, 1, 2, tzinfo=timezone.utc),
                ),
                range(2),
            )
        )

    cards = load_batch_cards(tmp_path / "data" / "predictions")
    assert len(cards) == 4
    assert len({card["prediction_id"] for card in cards}) == 4
    assert sorted(len(result) for result in results) == [0, 4]
    assert not list((tmp_path / "data" / "predictions").glob("*.lock"))


def test_concurrent_publish_batch_collision_keeps_both_files(tmp_path):
    out = tmp_path / "out"

    def publish(tag: str) -> str:
        return safe_io.publish_batch(
            out, [{"prediction_id": tag}], stem="batch-20200101T000000Z"
        )["path"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(publish, ("a", "b")))

    assert len(set(paths)) == 2
    assert sorted(Path(path).name for path in paths) == [
        "batch-20200101T000000Z-2.json",
        "batch-20200101T000000Z.json",
    ]
    assert {json.loads(Path(path).read_text(encoding="utf-8"))[0]["prediction_id"] for path in paths} == {
        "a",
        "b",
    }
    assert not list(out.glob("*.tmp"))


def test_downstream_card_enumeration_has_no_duplicate_grade_rows(tmp_path, monkeypatch):
    """score_predictions() iterates every card; one card per identity must exist."""
    from eqpred.models.predict import load_batch_cards

    features = _issue_fixture(tmp_path)
    _patch_issuer(monkeypatch, features)
    for _ in range(2):
        _issue(
            tmp_path,
            datetime(2020, 1, 1, tzinfo=timezone.utc),
            datetime(2020, 1, 3, tzinfo=timezone.utc),
        )

    cards = load_batch_cards(tmp_path / "data" / "predictions")
    identities = [
        (
            card["issued_at"],
            card["model_id"],
            card["region"].get("name"),
            card["magnitude_min"],
            card["kind"],
        )
        for card in cards
    ]
    assert len(identities) == 8
    assert len(set(identities)) == 8
    assert len({card["prediction_id"] for card in cards}) == 8


# ---------------------------------------------------------------------------
# safe_io.publish_batch: atomic, no-clobber, append-only
# ---------------------------------------------------------------------------


def test_publish_batch_is_idempotent_and_never_clobbers(tmp_path):
    first = safe_io.publish_batch(
        tmp_path / "out", [{"prediction_id": "a"}], stem="batch-20200101T000000Z",
        key_fields=("prediction_id",),
    )
    assert first["status"] == "written"
    target = Path(first["path"])
    before = (target.read_bytes(), target.stat().st_mtime_ns)

    again = safe_io.publish_batch(
        tmp_path / "out", [{"prediction_id": "a"}], stem="batch-20200101T000000Z",
        key_fields=("prediction_id",),
    )
    assert again["status"] == "identical_existing"
    assert again["path"] == first["path"]
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before

    other = safe_io.publish_batch(
        tmp_path / "out", [{"prediction_id": "b"}], stem="batch-20200101T000000Z",
        key_fields=("prediction_id",),
    )
    assert other["status"] == "written"
    assert other["path"] != first["path"]
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before
    assert not list((tmp_path / "out").glob("*.tmp"))


def test_publish_batch_dedupes_against_existing_batches(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    old = out / "batch-20200101.json"
    old.write_text(json.dumps([{"prediction_id": "a"}, {"prediction_id": "b"}]), encoding="utf-8")
    before = (old.read_bytes(), old.stat().st_mtime_ns)

    result = safe_io.publish_batch(
        out,
        [{"prediction_id": "b"}, {"prediction_id": "c"}],
        stem="batch-20200102",
        key_fields=("prediction_id",),
    )
    assert result["status"] == "written"
    assert result["n_duplicates"] == 1
    assert json.loads(Path(result["path"]).read_text(encoding="utf-8")) == [
        {"prediction_id": "c"}
    ]
    assert (old.read_bytes(), old.stat().st_mtime_ns) == before


def test_publish_batch_failure_leaves_no_target_and_no_temp(tmp_path, monkeypatch):
    out = tmp_path / "out"

    def boom(src, dest):
        raise RuntimeError("simulated link failure")

    monkeypatch.setattr(safe_io.os, "link", boom)
    with pytest.raises(RuntimeError):
        safe_io.publish_batch(out, [{"prediction_id": "a"}], stem="batch-20200101")
    assert not list(out.glob("batch-*"))
    assert not list(out.glob("*.tmp"))


def test_publish_batch_fails_closed_without_atomic_link(tmp_path, monkeypatch):
    def unsupported(src, dest):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(safe_io.os, "link", unsupported)
    with pytest.raises(OSError, match="hard links unavailable"):
        safe_io.publish_batch(tmp_path, [{"prediction_id": "a"}], stem="batch-20200101")
    assert not list(tmp_path.iterdir())


def test_publish_batch_refuses_paths_outside_the_directory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "elsewhere.json"
    outside.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        safe_io.publish_batch(
            out, [{"prediction_id": "a"}], stem="batch-1", existing_paths=[outside]
        )


# ---------------------------------------------------------------------------
# safe_io: thread-safe writes and honest locks
# ---------------------------------------------------------------------------


def test_write_json_is_thread_safe(tmp_path):
    path = tmp_path / "store.json"
    payloads = [{"writer": i, "blob": "x" * 4096} for i in range(40)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda payload: safe_io.write_json(path, payload), payloads))

    assert json.loads(path.read_text(encoding="utf-8")) in payloads
    assert not list(tmp_path.glob("*.tmp"))


def test_file_lock_does_not_steal_a_fresh_lock(tmp_path):
    target = tmp_path / "store.json"
    lock = target.with_name(target.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("other-owner", encoding="utf-8")

    with pytest.raises(TimeoutError):
        with safe_io.file_lock(target, timeout=0.3):
            pass
    assert lock.exists()


def test_file_lock_reclaims_only_a_lock_older_than_its_timeout(tmp_path):
    target = tmp_path / "store.json"
    lock = target.with_name(target.name + ".lock")
    lock.write_text("dead-owner", encoding="utf-8")
    old = time.time() - (max(safe_io.STALE_LOCK_SECONDS, 60.0) + 30.0)
    os.utime(lock, (old, old))

    with safe_io.file_lock(target, timeout=5.0):
        assert lock.read_text(encoding="utf-8") == str(os.getpid()) or lock.exists()
    assert not lock.exists()


def test_lock_release_never_deletes_a_successors_lock(tmp_path):
    target = tmp_path / "store.json"
    lock = target.with_name(target.name + ".lock")

    with safe_io.file_lock(target, timeout=5.0):
        lock.unlink()
        lock.write_text("successor", encoding="utf-8")

    assert lock.read_text(encoding="utf-8") == "successor"
    lock.unlink()
