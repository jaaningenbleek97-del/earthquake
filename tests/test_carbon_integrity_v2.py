"""RED tests for the corrected manifest verifier and append-only publication.

Everything here is synthetic and runs inside ``tmp_path``. No live manifest,
batch, card, ledger or model is read or written.

The repaired behaviour under test:

* an unparsable line in the interior is a hard error with its line number;
* an unparsable *last* line is only tolerated when the file does not end with
  a newline (an append in flight), and is reported as a skipped tail;
* a malformed last line that *is* newline-terminated is a hard error;
* publication never clobbers, never deletes, and reports duplicate records
  without asserting anything about the old batch files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _module():
    path = REPO / "scripts" / "research" / "carbon_integrity_v2.py"
    spec = importlib.util.spec_from_file_location("carbon_integrity_v2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INTEGRITY = _module()


def _write(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


def _rec(url: str) -> dict:
    return {"url": url, "local": f"data/{url}.tif", "bytes": 3, "sha256": "a" * 64}


# ---------------------------------------------------------------------------
# Manifest scan: interior vs tail failure
# ---------------------------------------------------------------------------


def test_clean_crlf_manifest_counts_records_and_lines(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\r\n" + json.dumps(_rec("u2")) + "\r\n",
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url", "local", "bytes", "sha256"))
    assert scan["ok"] is True
    assert scan["n_records"] == 2
    assert scan["n_errors"] == 0
    assert scan["n_blank"] == 0
    assert scan["ends_with_newline"] is True
    assert scan["newline_style"] == "crlf"


def test_interior_malformed_line_is_a_hard_error_with_line_number(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\n" + "{not json}\n" + json.dumps(_rec("u3")) + "\n",
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert scan["ok"] is False
    assert scan["n_records"] == 2
    assert [e["line"] for e in scan["errors"]] == [2]
    assert scan["errors"][0]["kind"] == "malformed_interior"
    assert scan["trailing_incomplete"] is None


def test_terminated_last_record_is_rejected_even_though_it_is_last(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\n" + "{broken last}\n",
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert scan["ok"] is False
    assert scan["n_records"] == 1
    assert scan["errors"][0]["line"] == 2
    assert scan["errors"][0]["kind"] == "malformed_terminated_last"


def test_unterminated_bad_tail_is_skipped_and_flagged_not_fatal(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\n" + '{"url": "u2", "loc',
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert scan["ok"] is True
    assert scan["n_records"] == 1
    assert scan["n_errors"] == 0
    assert scan["trailing_incomplete"] is not None
    assert scan["trailing_incomplete"]["line"] == 2
    assert scan["trailing_incomplete"]["skipped"] is True
    assert scan["physical_lines"] == 2


def test_valid_unterminated_last_record_is_parsed_but_flagged(tmp_path):
    path = _write(tmp_path / "_manifest.jsonl", json.dumps(_rec("u1")))
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert scan["ok"] is True
    assert scan["n_records"] == 1
    assert scan["ends_with_newline"] is False
    assert scan["warnings"] and "newline" in scan["warnings"][0]["message"].lower()


def test_blank_interior_line_is_reported_but_not_fatal(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\n\n" + json.dumps(_rec("u2")) + "\n",
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert scan["ok"] is True
    assert scan["n_records"] == 2
    assert scan["n_blank"] == 1
    assert scan["blank_lines"] == [2]


def test_strict_blank_mode_rejects_interior_blank(tmp_path):
    path = _write(
        tmp_path / "_manifest.jsonl",
        json.dumps(_rec("u1")) + "\n\n" + json.dumps(_rec("u2")) + "\n",
    )
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",), allow_interior_blank=False)
    assert scan["ok"] is False
    assert scan["errors"][0]["kind"] == "blank_interior"


def test_missing_required_field_is_a_schema_error(tmp_path):
    path = _write(tmp_path / "_manifest.jsonl", json.dumps({"url": "u1"}) + "\n")
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url", "sha256"))
    assert scan["ok"] is False
    assert scan["errors"][0]["kind"] == "schema"
    assert "sha256" in scan["errors"][0]["message"]


def test_records_are_not_returned_by_default_to_keep_reports_small(tmp_path):
    path = _write(tmp_path / "_manifest.jsonl", json.dumps(_rec("u1")) + "\n")
    scan = INTEGRITY.scan_jsonl(path, required_fields=("url",))
    assert "records" not in scan
    scan2 = INTEGRITY.scan_jsonl(path, required_fields=("url",), keep_records=True)
    assert scan2["records"][0]["url"] == "u1"


# ---------------------------------------------------------------------------
# Append-only publication
# ---------------------------------------------------------------------------


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_publish_creates_a_new_batch_without_touching_the_old_one(tmp_path):
    old = tmp_path / "batch-20200101.json"
    old.write_text(json.dumps([_rec("old")], indent=2) + "\n", encoding="utf-8")
    before = _digest(old)

    out = INTEGRITY.publish_batch(
        tmp_path,
        [_rec("new1"), _rec("new2")],
        stem="batch-20200102",
        key_fields=("url",),
    )

    assert out["status"] == "written"
    assert Path(out["path"]).exists()
    assert _digest(old) == before
    assert json.loads(Path(out["path"]).read_text(encoding="utf-8")) == [_rec("new1"), _rec("new2")]


def test_publishing_identical_content_does_not_rewrite_the_file(tmp_path):
    payload = [_rec("u1")]
    first = INTEGRITY.publish_batch(tmp_path, payload, stem="batch", key_fields=("url",))
    path = Path(first["path"])
    stamp = path.stat().st_mtime_ns
    before = _digest(path)

    second = INTEGRITY.publish_batch(tmp_path, payload, stem="batch", key_fields=("url",))

    assert second["status"] == "identical_existing"
    assert Path(second["path"]) == path
    assert path.stat().st_mtime_ns == stamp
    assert _digest(path) == before


def test_collision_with_different_content_gets_a_new_suffix(tmp_path):
    a = INTEGRITY.publish_batch(tmp_path, [_rec("u1")], stem="batch", key_fields=("url",))
    b = INTEGRITY.publish_batch(tmp_path, [_rec("u2")], stem="batch", key_fields=("url",))
    assert Path(b["path"]) != Path(a["path"])
    assert Path(b["path"]).name.startswith("batch-2")
    assert Path(a["path"]).exists()
    assert Path(b["path"]).exists()


def test_duplicate_filtering_leaves_old_batches_byte_identical(tmp_path):
    old = tmp_path / "batch-20200101.json"
    old.write_text(json.dumps([_rec("u1"), _rec("u2")], indent=2) + "\n", encoding="utf-8")
    before = _digest(old)

    out = INTEGRITY.publish_batch(
        tmp_path,
        [_rec("u2"), _rec("u3"), _rec("u2")],
        stem="batch-20200102",
        key_fields=("url",),
    )

    written = json.loads(Path(out["path"]).read_text(encoding="utf-8"))
    assert [r["url"] for r in written] == ["u3"]
    assert out["n_duplicates"] == 2
    assert out["n_records"] == 1
    assert _digest(old) == before


def test_duplicate_filtering_can_read_several_old_batches(tmp_path):
    one = tmp_path / "batch-1.json"
    two = tmp_path / "batch-2.json"
    one.write_text(json.dumps([_rec("u1")]), encoding="utf-8")
    two.write_text(json.dumps([_rec("u2")]), encoding="utf-8")
    hashes = {p.name: _digest(p) for p in (one, two)}

    out = INTEGRITY.publish_batch(
        tmp_path,
        [_rec("u1"), _rec("u2"), _rec("u3")],
        stem="batch-3",
        key_fields=("url",),
        existing_paths=[one, two],
    )

    written = json.loads(Path(out["path"]).read_text(encoding="utf-8"))
    assert [r["url"] for r in written] == ["u3"]
    assert out["n_duplicates"] == 2
    assert {p.name: _digest(p) for p in (one, two)} == hashes


def test_a_crash_during_link_never_leaves_a_partial_target(tmp_path, monkeypatch):
    payload = [_rec("u1")]

    def boom(*_a, **_k):
        raise OSError("simulated link failure")

    monkeypatch.setattr(INTEGRITY.os, "link", boom)
    with pytest.raises(OSError):
        INTEGRITY.publish_batch(tmp_path, payload, stem="batch", key_fields=("url",))

    assert not (tmp_path / "batch.json").exists()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_publish_refuses_a_non_list_payload_when_dedupe_is_requested(tmp_path):
    with pytest.raises(ValueError):
        INTEGRITY.publish_batch(tmp_path, {"rows": []}, stem="batch", key_fields=("url",))


def test_existing_paths_must_be_inside_the_publication_directory(tmp_path):
    pub = tmp_path / "pub"
    pub.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    foreign = outside / "batch.json"
    foreign.write_text(json.dumps([_rec("u1")]), encoding="utf-8")
    with pytest.raises(ValueError):
        INTEGRITY.publish_batch(
            pub,
            [_rec("u2")],
            stem="batch",
            key_fields=("url",),
            existing_paths=[foreign],
        )


def test_temp_name_is_unique_across_processes(tmp_path):
    a = INTEGRITY._temp_path(tmp_path / "batch.json")
    b = INTEGRITY._temp_path(tmp_path / "batch.json")
    assert a != b
    assert a.parent == tmp_path
    assert a.name.startswith(".batch.json.") and a.name.endswith(".tmp")


def test_publish_does_not_delete_anything_in_the_directory(tmp_path):
    keep = tmp_path / "notes.json"
    keep.write_text("{}", encoding="utf-8")
    before = {p.name: _digest(p) for p in tmp_path.iterdir()}
    INTEGRITY.publish_batch(tmp_path, [_rec("u1")], stem="batch", key_fields=("url",))
    after = {p.name: _digest(p) for p in tmp_path.iterdir() if p.name != "batch.json"}
    assert after == before


def test_publish_is_fsynced_before_publication(tmp_path, monkeypatch):
    seen = []
    real_fsync = os.fsync

    def spy(fd):
        seen.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(INTEGRITY.os, "fsync", spy)
    INTEGRITY.publish_batch(tmp_path, [_rec("u1")], stem="batch", key_fields=("url",))
    assert seen, "the content must be fsynced before the atomic link"


# ---------------------------------------------------------------------------
# File verification (hash sample must not claim full coverage)
# ---------------------------------------------------------------------------


def test_hash_sample_hashes_only_the_requested_number(tmp_path):
    records = []
    for i in range(3):
        p = tmp_path / f"f{i}.bin"
        p.write_bytes(b"x" * (i + 1))
        records.append(
            {
                "url": f"u{i}",
                "local": str(p),
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if i < 2 else "0" * 64,
            }
        )
    out = INTEGRITY.verify_manifest_files(records, check_hash=True, hash_limit=2)
    assert out["hash_mode"] == "sample"
    assert out["hash_checked"] == 2
    assert out["hash_mismatch"] == 0
    assert out["verified"] == 3

    full = INTEGRITY.verify_manifest_files(records, check_hash=True)
    assert full["hash_mode"] == "full"
    assert full["hash_mismatch"] == 1
    assert full["verified"] == 2


def test_unhashed_run_reports_no_hash_coverage(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    rec = {"url": "u", "local": str(p), "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    out = INTEGRITY.verify_manifest_files([rec], check_hash=False)
    assert out["hash_mode"] == "none"
    assert out["hash_checked"] == 0
    assert out["verified"] == 1
