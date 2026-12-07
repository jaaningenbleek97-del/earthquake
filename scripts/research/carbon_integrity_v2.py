"""Corrected, standalone manifest verifier and append-only research publication.

This is the research-only repair for Carbon High findings 4 and 5. It does not
import or edit ``insar_verify.py`` (a separately owned file), and it never
touches a live card, batch, ledger, model or schedule.

Two independently testable pieces:

``scan_jsonl``
    A strict JSONL reader.  A malformed line in the interior, or a malformed
    final line that is newline-terminated, is a hard error with its line
    number.  Only an *unterminated* final fragment is treated as an append in
    flight: it is skipped, counted and reported, never silently dropped.
    ``raw``/terminated/physical line counts and parser counts are reported
    separately so a lost record cannot masquerade as a short file.

``publish_batch``
    Atomic, no-clobber publication for a *new* research batch.  The payload is
    written to a unique temp file, fsynced, then hard-linked into place (link
    fails rather than overwrite).  Existing files are never removed, rewritten
    or re-serialised.  Colliding names get a new ordinal; identical content is
    reported as already present; duplicate records can be filtered against
    existing batch files that are opened read-only.

Usage:
  .venv/Scripts/python.exe scripts/research/carbon_integrity_v2.py
  .venv/Scripts/python.exe scripts/research/carbon_integrity_v2.py --hash
  .venv/Scripts/python.exe scripts/research/carbon_integrity_v2.py --manifest PATH --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / "data" / "eval" / "research" / "insar_raw" / "_manifest.jsonl"
DEFAULT_OUT = REPO / "data" / "eval" / "research" / "carbon_integrity_v2"
REQUIRED_MANIFEST_FIELDS = ("url", "local", "bytes", "sha256")

RESULT_FILES = (
    "manifest_report.json",
    "publication_probe.json",
    "summary.json",
    "execution.log",
)


# ---------------------------------------------------------------------------
# JSONL scan
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scan_jsonl(
    path: str | Path,
    *,
    required_fields: Sequence[str] | None = None,
    allow_interior_blank: bool = True,
    keep_records: bool = False,
) -> dict[str, Any]:
    """Read a JSONL file strictly and report every physical line.

    Returns a JSON-serialisable report. ``ok`` is false only for a structural
    error (malformed interior line, malformed terminated last line, schema
    violation, disallowed blank line). An unterminated bad tail is a warning
    and is *not* an error: that is the only state a concurrent append can
    legitimately produce.
    """
    path = Path(path)
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
        "n_records": 0,
        "physical_lines": 0,
        "terminated_lines": 0,
        "n_blank": 0,
        "blank_lines": [],
        "n_errors": 0,
        "errors": [],
        "warnings": [],
        "trailing_incomplete": None,
        "ends_with_newline": False,
        "newline_style": "none",
        "bytes": 0,
        "sha256": None,
    }
    if not path.exists():
        report["errors"].append({"line": 0, "kind": "missing_file", "message": f"{path} does not exist"})
        report["n_errors"] = 1
        return report

    data = path.read_bytes()
    report["bytes"] = len(data)
    report["sha256"] = _sha256_bytes(data)
    report["ends_with_newline"] = data.endswith(b"\n")

    n_crlf = data.count(b"\r\n")
    n_lf = data.count(b"\n")
    if n_lf == 0:
        style = "none"
    elif n_crlf == n_lf:
        style = "crlf"
    elif n_crlf == 0:
        style = "lf"
    else:
        style = "mixed"
    report["newline_style"] = style

    if not data:
        report["ok"] = True
        return report

    parts = data.split(b"\n")
    ends = report["ends_with_newline"]
    if ends:
        parts = parts[:-1]  # the empty fragment after the final newline
    physical = len(parts)
    report["physical_lines"] = physical
    report["terminated_lines"] = physical if ends else physical - 1

    records: list[dict[str, Any]] = []
    for idx, raw in enumerate(parts, start=1):
        terminated = idx < physical or ends
        body = raw[:-1] if raw.endswith(b"\r") else raw
        if idx == 1 and body.startswith(b"\xef\xbb\xbf"):
            body = body[3:]

        if not body.strip():
            report["n_blank"] += 1
            report["blank_lines"].append(idx)
            if allow_interior_blank:
                report["warnings"].append(
                    {
                        "line": idx,
                        "kind": "blank",
                        "message": f"blank line {idx} is not a record",
                    }
                )
            else:
                kind = "blank_interior" if terminated and idx < physical else "blank"
                report["errors"].append(
                    {"line": idx, "kind": kind, "message": f"blank line {idx} is not allowed"}
                )
            continue

        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            _classify_parse_failure(report, idx, terminated, ends, physical, f"utf-8 decode error: {exc}")
            continue

        try:
            rec = json.loads(text)
        except json.JSONDecodeError as exc:
            _classify_parse_failure(report, idx, terminated, ends, physical, f"invalid JSON: {exc.msg} (col {exc.colno})")
            continue

        if not isinstance(rec, dict):
            report["errors"].append(
                {
                    "line": idx,
                    "kind": "schema",
                    "message": f"line {idx} is a {type(rec).__name__}, not an object",
                }
            )
            continue

        if required_fields:
            missing = [name for name in required_fields if name not in rec]
            if missing:
                report["errors"].append(
                    {
                        "line": idx,
                        "kind": "schema",
                        "message": f"line {idx} is missing required field(s): {', '.join(missing)}",
                    }
                )
                continue

        records.append(rec)
        report["n_records"] += 1

    report["n_errors"] = len(report["errors"])
    report["ok"] = report["n_errors"] == 0

    # A valid but unterminated final record is parsed; it is only a write-side
    # warning, not data loss.
    if not ends and report["trailing_incomplete"] is None and report["n_records"]:
        report["warnings"].append(
            {
                "line": physical,
                "kind": "no_final_newline",
                "message": "the file does not end with a newline; the last record parsed correctly",
            }
        )

    if keep_records:
        report["records"] = records
    return report


def _classify_parse_failure(
    report: dict[str, Any],
    line: int,
    terminated: bool,
    ends_with_newline: bool,
    physical: int,
    message: str,
) -> None:
    if not terminated:
        # Only the final physical line can be unterminated.
        report["trailing_incomplete"] = {
            "line": line,
            "skipped": True,
            "message": f"unterminated final fragment treated as an in-flight append: {message}",
        }
        report["warnings"].append(
            {
                "line": line,
                "kind": "trailing_incomplete",
                "message": report["trailing_incomplete"]["message"],
            }
        )
        return
    kind = "malformed_terminated_last" if line == physical and ends_with_newline else "malformed_interior"
    report["errors"].append({"line": line, "kind": kind, "message": f"line {line}: {message}"})


def verify_manifest_files(
    records: Iterable[dict[str, Any]],
    *,
    root: Path | None = None,
    check_hash: bool = False,
    hash_limit: int | None = None,
    limit_examples: int = 20,
) -> dict[str, Any]:
    """Check recorded local files (existence, size, optionally sha256). Read-only.

    ``hash_limit`` caps how many files are hashed: a spot check on a manifest
    whose bytes are too large for a full pass, never a claim of full coverage.
    """
    root = REPO if root is None else Path(root)
    n = 0
    hash_checked = 0
    missing: list[dict[str, Any]] = []
    size_bad: list[dict[str, Any]] = []
    hash_bad: list[dict[str, Any]] = []
    verified = 0

    for rec in records:
        n += 1
        local = Path(str(rec.get("local", "")))
        target = local if local.is_absolute() else root / local
        if not target.exists():
            missing.append({"url": rec.get("url"), "local": str(target), "why": "missing"})
            continue
        size = target.stat().st_size
        if "bytes" in rec and int(rec["bytes"]) != size:
            size_bad.append(
                {"url": rec.get("url"), "local": str(target), "why": f"size {size} != {rec['bytes']}"}
            )
            continue
        if check_hash and (hash_limit is None or hash_checked < hash_limit):
            hash_checked += 1
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != rec.get("sha256"):
                hash_bad.append(
                    {"url": rec.get("url"), "local": str(target), "why": "sha256 mismatch"}
                )
                continue
        verified += 1

    bad = missing + size_bad + hash_bad
    if not check_hash:
        hash_mode = "none"
    elif hash_limit is not None and hash_limit < n:
        hash_mode = "sample"
    else:
        hash_mode = "full"
    return {
        "checked": n,
        "hash_mode": hash_mode,
        "hash_checked": hash_checked,
        "verified": verified,
        "bad": len(bad),
        "missing": len(missing),
        "size_mismatch": len(size_bad),
        "hash_mismatch": len(hash_bad),
        "examples": bad[:limit_examples],
    }


# ---------------------------------------------------------------------------
# Append-only publication
# ---------------------------------------------------------------------------


def _canonical_bytes(payload: Any) -> bytes:
    if isinstance(payload, bytes):
        return payload
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _temp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _candidate(directory: Path, stem: str, suffix: str, ordinal: int) -> Path:
    base = stem[:-5] if stem.endswith(".json") else stem
    if ordinal == 1:
        return directory / f"{base}{suffix}"
    return directory / f"{base}-{ordinal}{suffix}"


def _key_of(rec: Any, key_fields: Sequence[str] | Any) -> Any:
    if callable(key_fields):
        return key_fields(rec)
    if isinstance(rec, dict):
        return tuple(rec.get(field) for field in key_fields)
    return rec


def _read_existing_batch(path: Path) -> list[Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} is not a JSON list; refusing to dedupe against it")
    return payload


def publish_batch(
    directory: str | Path,
    payload: Any,
    *,
    stem: str,
    key_fields: Sequence[str] | Any | None = None,
    existing_paths: Iterable[str | Path] | None = None,
    suffix: str = ".json",
) -> dict[str, Any]:
    """Publish ``payload`` once, atomically, without overwriting or deleting.

    A list payload with ``key_fields`` is deduplicated against existing batches
    (opened read-only) and against the payload itself.  ``existing_paths=None``
    auto-discovers the JSON-list batches already in the directory; pass an
    explicit sequence to bound the scan.  Existing files are never modified;
    nothing is ever unlinked except this call's own temp file.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    if key_fields is not None and not isinstance(payload, list):
        raise ValueError("key_fields requires a list payload; refusing to guess how to dedupe a mapping")

    if existing_paths is None:
        explicit: list[Path] = []
        for candidate in sorted(directory.glob(f"*{suffix}")):
            if candidate.is_file():
                explicit.append(candidate)
    else:
        explicit = [Path(p) for p in existing_paths]
    for path in explicit:
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"{path} is outside the publication directory {directory}")

    # Exact-content idempotency comes before dedupe: publishing the same batch
    # twice must report the existing file, not "all duplicates".
    original = _canonical_bytes(payload)
    original_digest = _sha256_bytes(original)
    ordinal = 1
    while True:
        target = _candidate(directory, stem, suffix, ordinal)
        if not target.exists():
            break
        if _sha256_bytes(target.read_bytes()) == original_digest:
            return {
                "status": "identical_existing",
                "path": str(target),
                "sha256": original_digest,
                "bytes": len(original),
                "n_records": len(payload) if isinstance(payload, list) else 1,
                "n_duplicates": 0,
                "duplicate_keys": [],
                "existing_touched": False,
            }
        ordinal += 1
        if ordinal > 500:
            raise RuntimeError(f"too many collisions for {stem}{suffix} in {directory}")

    n_duplicates = 0
    duplicate_keys: list[Any] = []
    filtered = payload
    if isinstance(payload, list) and key_fields is not None:
        seen: set[Any] = set()
        for path in explicit:
            try:
                previous = _read_existing_batch(path)
            except (json.JSONDecodeError, ValueError):
                continue  # not a batch (e.g. a notes/report JSON); never our concern
            for rec in previous:
                seen.add(_key_of(rec, key_fields))
        kept: list[Any] = []
        for rec in payload:
            key = _key_of(rec, key_fields)
            if key in seen:
                n_duplicates += 1
                if key not in duplicate_keys:
                    duplicate_keys.append(key)
                continue
            seen.add(key)
            kept.append(rec)
        filtered = kept
        if not filtered:
            return {
                "status": "all_duplicates",
                "path": None,
                "n_records": 0,
                "n_duplicates": n_duplicates,
                "duplicate_keys": duplicate_keys,
                "existing_touched": False,
            }

    content = _canonical_bytes(filtered)
    digest = _sha256_bytes(content)

    while True:
        target = _candidate(directory, stem, suffix, ordinal)
        if not target.exists():
            break
        if _sha256_bytes(target.read_bytes()) == digest:
            return {
                "status": "identical_existing",
                "path": str(target),
                "sha256": digest,
                "bytes": len(content),
                "n_records": len(filtered) if isinstance(filtered, list) else 1,
                "n_duplicates": n_duplicates,
                "duplicate_keys": duplicate_keys,
                "existing_touched": False,
            }
        ordinal += 1
        if ordinal > 500:
            raise RuntimeError(f"too many collisions for {stem}{suffix} in {directory}")

    tmp = _temp_path(target)
    try:
        with open(tmp, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, target)  # atomic, and fails if the target exists
        except FileExistsError:
            # A competing writer won the name between the check and the link.
            # Retry from the name scan rather than clobbering.
            os.unlink(tmp)
            return publish_batch(
                directory,
                payload,
                stem=stem,
                key_fields=key_fields,
                existing_paths=existing_paths,
                suffix=suffix,
            )
    finally:
        if tmp.exists():
            os.unlink(tmp)

    return {
        "status": "written",
        "path": str(target),
        "sha256": digest,
        "bytes": len(content),
        "n_records": len(filtered) if isinstance(filtered, list) else 1,
        "n_duplicates": n_duplicates,
        "duplicate_keys": duplicate_keys,
        "existing_touched": False,
        "collision_resolved": ordinal > 1,
    }


# ---------------------------------------------------------------------------
# Synthetic write probe (isolated temp directory, deleted afterwards)
# ---------------------------------------------------------------------------


def run_publication_probe(base: Path | None = None) -> dict[str, Any]:
    work = Path(tempfile.mkdtemp(prefix="carbon_integrity_v2_", dir=str(base) if base else None))
    checks: dict[str, Any] = {}
    try:
        old = work / "batch-20200101.json"
        old_payload = [
            {"url": "u1", "local": "a", "bytes": 1, "sha256": "x" * 64},
            {"url": "u2", "local": "b", "bytes": 1, "sha256": "y" * 64},
        ]
        old.write_text(json.dumps(old_payload, indent=2) + "\n", encoding="utf-8")
        old_hash = _sha256_bytes(old.read_bytes())
        old_stat = old.stat().st_mtime_ns

        new_payload = [
            {"url": "u2", "local": "b", "bytes": 1, "sha256": "y" * 64},
            {"url": "u3", "local": "c", "bytes": 1, "sha256": "z" * 64},
            {"url": "u3", "local": "c", "bytes": 1, "sha256": "z" * 64},
        ]
        pub = publish_batch(
            work,
            new_payload,
            stem="batch-20200102",
            key_fields=("url",),
            existing_paths=[old],
        )
        written = json.loads(Path(pub["path"]).read_text(encoding="utf-8"))
        checks["dedupe_kept_only_new"] = [r["url"] for r in written] == ["u3"]
        checks["dedupe_count"] = pub["n_duplicates"] == 2
        checks["old_bytes_unchanged"] = _sha256_bytes(old.read_bytes()) == old_hash
        checks["old_mtime_unchanged"] = old.stat().st_mtime_ns == old_stat

        again = publish_batch(work, written, stem="batch-20200102", key_fields=("url",))
        checks["identical_content_not_rewritten"] = again["status"] == "identical_existing"
        checks["identical_path_same"] = again["path"] == pub["path"]

        collision = publish_batch(
            work,
            [{"url": "u4", "local": "d", "bytes": 1, "sha256": "w" * 64}],
            stem="batch-20200102",
            key_fields=("url",),
        )
        checks["collision_gets_new_name"] = Path(collision["path"]).name.startswith("batch-20200102-2")
        checks["both_batches_exist"] = Path(collision["path"]).exists() and Path(pub["path"]).exists()
        checks["old_still_unchanged_after_collision"] = _sha256_bytes(old.read_bytes()) == old_hash

        checks["no_temp_files_left"] = not [p for p in work.iterdir() if p.name.endswith(".tmp")]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"ok": all(bool(v) for v in checks.values()), "checks": checks}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _env() -> dict[str, Any]:
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": str(Path.cwd()),
        "repo": str(REPO),
        "git_branch": _git("branch", "--show-current"),
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_short": _git("status", "--short"),
    }


def _file_sha(path: Path) -> str | None:
    return _sha256_bytes(path.read_bytes()) if path.exists() else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Corrected manifest verifier + append-only publication probe.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--hash", action="store_true", help="also recompute sha256 of every recorded file")
    parser.add_argument(
        "--hash-sample",
        type=int,
        default=None,
        metavar="N",
        help="recompute sha256 for the first N files only (spot check; not full coverage)",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="only for a deliberate rerun in the same directory; existing result files are never removed",
    )
    args = parser.parse_args(argv)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    clash = [name for name in RESULT_FILES if (out / name).exists()]
    if clash and not args.allow_overwrite:
        print(f"refusing to overwrite existing result files in {out}: {', '.join(clash)}")
        print("choose a new --out directory (results are append-only)")
        return 3

    log_path = out / "execution.log"
    log = open(log_path, "w", encoding="utf-8")

    def say(message: str) -> None:
        print(message)
        log.write(message + "\n")
        log.flush()

    try:
        say(f"carbon_integrity_v2 run {datetime.now(timezone.utc).isoformat()}")
        say(f"manifest: {args.manifest}")

        scan = scan_jsonl(
            args.manifest,
            required_fields=REQUIRED_MANIFEST_FIELDS,
            keep_records=True,
        )
        records = scan.pop("records", [])
        say(
            "manifest: physical_lines={physical_lines} terminated={terminated_lines} "
            "records={n_records} blank={n_blank} errors={n_errors} trailing_incomplete={tail}".format(
                tail=bool(scan["trailing_incomplete"]), **scan
            )
        )
        for err in scan["errors"][:20]:
            say(f"  ERROR line {err['line']} [{err['kind']}] {err['message']}")
        for warn in scan["warnings"][:10]:
            say(f"  warn line {warn['line']} [{warn['kind']}] {warn['message']}")

        files = verify_manifest_files(
            records,
            check_hash=bool(args.hash or args.hash_sample is not None),
            hash_limit=args.hash_sample,
        )
        say(
            "files: checked={checked} verified={verified} missing={missing} "
            "size_mismatch={size_mismatch} hash_mismatch={hash_mismatch} "
            "(hash_mode={hash_mode}, hash_checked={hash_checked})".format(**files)
        )
        for example in files["examples"][:10]:
            say(f"  BAD {example['why']}: {example.get('local')}")
        scan["file_verification"] = files

        probe = run_publication_probe()
        say(f"publication probe: ok={probe['ok']} checks={json.dumps(probe['checks'], sort_keys=True)}")

        summary = {
            "tool": "carbon_integrity_v2",
            "findings": ["4 (atomic append-only publication)", "5 (strict manifest parse)"],
            "status": {
                "manifest_structural_ok": scan["ok"],
                "manifest_files_ok": files["bad"] == 0,
                "publication_probe_ok": probe["ok"],
            },
            "manifest": {k: v for k, v in scan.items() if k != "file_verification"},
            "environment": _env(),
            "scope": (
                "research-only; no live card, batch, ledger, model or schedule read or written; "
                "write probe ran in a deleted temp directory"
            ),
        }

        (out / "manifest_report.json").write_text(json.dumps(scan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "publication_probe.json").write_text(json.dumps(probe, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        hashes = {
            "manifest": scan["sha256"],
            "tool": _file_sha(Path(__file__)),
            "test": _file_sha(REPO / "tests" / "test_carbon_integrity_v2.py"),
            "outputs": {
                name: _file_sha(out / name)
                for name in ("manifest_report.json", "publication_probe.json", "summary.json")
            },
        }
        (out / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        say(f"hashes: {json.dumps({k: v for k, v in hashes.items() if k != 'outputs'}, sort_keys=True)}")
        say(f"wrote {out}")
        rc = 0 if (scan["ok"] and files["bad"] == 0 and probe["ok"]) else 1
        say(f"EXIT={rc}")
        return rc
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
