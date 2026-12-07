"""Write JSON stores so a crash or a second run cannot leave them half-written.

Two publication modes live here:

* :func:`write_json` — replace-in-place stores (indexes, state) where the newest
  payload wins. Readers see the old file or the new one, never a torn write.
* :func:`publish_batch` — append-only evidence (prediction batches, research
  receipts) where an existing file is never modified or deleted. Collisions are
  resolved with a new ordinal name; identical content is reported, not rewritten.

Every write goes through a private ``<pid>.<uuid>.tmp`` file on the same volume,
is fsynced, and only then becomes visible, so a failed call leaves at most a
temp file that this call removes itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from uuid import uuid4

STALE_LOCK_SECONDS = 120.0
_MAX_BATCH_COLLISIONS = 500


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")


def write_json(path: Path, payload: Any, *, indent: int | None = 2, backup: bool = False, default=None) -> None:
    """Write a temporary file, then swap it in. A reader sees the old file or the new one, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=indent, default=default))
            handle.flush()
            os.fsync(handle.fileno())
        if backup and path.exists():
            shutil.copy2(path, path.with_name(path.name + ".bak"))
        replace_file(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def replace_file(src: Path, dest: Path, tries: int = 40) -> None:
    for attempt in range(tries):
        try:
            os.replace(src, dest)
            return
        except PermissionError:
            # Windows refuses while a reader holds the file open for a moment.
            if attempt == tries - 1:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> Any:
    """Read a JSON store, naming the backup if the file is damaged."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        backup = path.with_name(path.name + ".bak")
        hint = f" The previous copy is {backup.name}." if backup.exists() else ""
        raise ValueError(f"{path.name} is damaged ({exc}).{hint}") from exc


# ---------------------------------------------------------------------------
# Append-only publication
# ---------------------------------------------------------------------------


def _canonical_bytes(payload: Any) -> bytes:
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, (str, bytearray)):
        raise TypeError("publish_batch takes Python objects; pass bytes via a pre-encoded payload")
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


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


def _link_no_clobber(src: Path, dest: Path) -> None:
    """Give ``src`` the name ``dest`` only if ``dest`` is free. Raises FileExistsError otherwise."""
    # Fail closed on volumes without hard links. An exclusive-create copy
    # makes a partial JSON file visible to readers and can leave it on disk.
    os.link(src, dest)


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
        explicit = [path for path in sorted(directory.glob(f"*{suffix}")) if path.is_file()]
    else:
        explicit = [Path(p) for p in existing_paths]
    root = directory.resolve()
    for path in explicit:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"{path} is outside the publication directory {directory}")

    # Exact-content idempotency comes before dedupe: publishing the same batch
    # twice must report the existing file, not "all duplicates".
    original = _canonical_bytes(payload)
    original_digest = hashlib.sha256(original).hexdigest()
    ordinal = 1
    while True:
        target = _candidate(directory, stem, suffix, ordinal)
        if not target.exists():
            break
        if hashlib.sha256(target.read_bytes()).hexdigest() == original_digest:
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
        if ordinal > _MAX_BATCH_COLLISIONS:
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
    digest = hashlib.sha256(content).hexdigest()

    while True:
        target = _candidate(directory, stem, suffix, ordinal)
        if not target.exists():
            break
        if hashlib.sha256(target.read_bytes()).hexdigest() == digest:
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
        if ordinal > _MAX_BATCH_COLLISIONS:
            raise RuntimeError(f"too many collisions for {stem}{suffix} in {directory}")

    tmp = _temp_path(target)
    try:
        with open(tmp, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            _link_no_clobber(tmp, target)
        except FileExistsError:
            # A competing writer won the name between the check and the link.
            # Retry from the name scan rather than clobbering.
            tmp.unlink()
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
            tmp.unlink()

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
# Cross-process lock
# ---------------------------------------------------------------------------


@contextmanager
def file_lock(target: Path, timeout: float = 180.0) -> Iterator[None]:
    """One writer at a time across processes.

    A lock is only reclaimable once it is older than *this waiter's* timeout, so
    a live holder can never be evicted by a run that is still waiting on it.
    Ownership is recorded in the lock body; release and reclaim both re-check
    the body so a successor's lock is never deleted.
    """
    lock = Path(target).with_name(Path(target).name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}:{uuid4().hex}"
    stale_after = max(STALE_LOCK_SECONDS, float(timeout))
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stamp = lock.stat()
            except FileNotFoundError:
                continue
            age = time.time() - stamp.st_mtime
            if age > stale_after:
                try:
                    lock.read_text(encoding="utf-8")
                    again = lock.stat()
                except FileNotFoundError:
                    continue
                # Re-check after the read: a holder that refreshed content or
                # mtime between our stat and now is still alive.
                if again.st_mtime_ns == stamp.st_mtime_ns and time.time() - again.st_mtime > stale_after:
                    try:
                        lock.unlink()
                    except FileNotFoundError:
                        pass
                    continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lock.name} is held by another run")
            time.sleep(0.1)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        break
    try:
        yield
    finally:
        try:
            if lock.read_text(encoding="utf-8") == token:
                lock.unlink()
        except FileNotFoundError:
            pass
