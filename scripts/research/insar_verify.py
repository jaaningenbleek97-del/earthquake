"""Verify the InSAR archive: manifest integrity, cache completeness, and inversion self-test.

This is the audit tool Jaan asked for — it independently checks that every downloaded
file is present, byte-for-byte intact (sha256 vs the download manifest), and that the
inversion recovers a known synthetic signal.

Usage:
  python scripts/research/insar_verify.py                 # full integrity check
  python scripts/research/insar_verify.py --summary       # counts + bytes per frame
  python scripts/research/insar_verify.py --self-test     # synthetic inversion validation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insar_stage_a import RAW_DIR  # noqa: E402
from insar_invert import invert_component  # noqa: E402

MANIFEST = RAW_DIR / "_manifest.jsonl"


def _recs() -> list[dict]:
    if not MANIFEST.exists():
        return []
    raw = MANIFEST.read_bytes()
    ends_with_nl = raw.endswith(b"\n")
    lines = raw.decode("utf-8").splitlines()
    out: list[dict] = []
    n_lines = len(lines)
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        terminated = (idx < n_lines) or ends_with_nl
        try:
            out.append(json.loads(s))
        except json.JSONDecodeError as exc:
            if not terminated:
                continue  # in-flight partial final line while another process is appending
            raise ValueError(f"malformed JSONL at line {idx}: {exc}") from exc
    return out


def check_integrity() -> int:
    recs = _recs()
    if not recs:
        print("NO MANIFEST — nothing has been downloaded with the audit trail yet.")
        return 1
    bad: list[tuple[str, str]] = []
    for rec in recs:
        p = Path(rec["local"])
        if not p.exists():
            bad.append((rec["url"], "missing"))
            continue
        if p.stat().st_size != rec["bytes"]:
            bad.append((rec["url"], f"size {p.stat().st_size} != {rec['bytes']}"))
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
            bad.append((rec["url"], "sha256 mismatch"))
    print(f"manifest lines:  {len(recs)}")
    print(f"verified OK:     {len(recs) - len(bad)}")
    if bad:
        print(f"CORRUPT/MISSING: {len(bad)}")
        for url, why in bad[:20]:
            print(f"  {why}: {url}")
        return 1
    print("ALL FILES VERIFIED — every sha256 matches the manifest.")
    return 0


def summary() -> None:
    recs = _recs()
    if not recs:
        print("NO MANIFEST.")
        return
    total = sum(r["bytes"] for r in recs)
    print(f"files: {len(recs)}")
    print(f"bytes: {total / 1e9:.2f} GB")
    by_frame = Counter(Path(r["local"]).parts[-2] for r in recs)
    for frame, n in sorted(by_frame.items()):
        print(f"  {frame}: {n} files")


def self_test() -> int:
    """Invert a synthetic network with known per-epoch displacement; error must be ~0."""
    epochs = [f"2020{i:02d}01" for i in range(1, 9)]
    true = np.arange(len(epochs), dtype=float) * 5.0  # 5 mm per epoch
    incs: dict[str, float] = {}
    for i in range(len(epochs)):
        for j in range(i + 1, len(epochs)):
            incs[f"{epochs[i]}_{epochs[j]}"] = true[j] - true[i]
    _, d = invert_component(epochs, incs)
    err = float(np.abs(d - true).max())
    print(f"synthetic inversion: max error {err:.4f} mm (should be ~0)")
    ok = err < 0.1
    print("SELF-TEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
        return 0
    if args.self_test:
        return self_test()
    return check_integrity()


if __name__ == "__main__":
    raise SystemExit(main())
