"""P0.5 — verify frozen protocol hash and InSAR manifest integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def test_gravity_shadow_v1_protocol_sha256_matches_issue():
    issue_path = REPO / "data" / "eval" / "research" / "gravity_shadow_v1" / "issues" / "2026-12.json"
    doc_path = REPO / "docs" / "gravity-shadow-v1.md"
    issue = json.loads(issue_path.read_text(encoding="utf-8"))
    actual = hashlib.sha256(doc_path.read_bytes()).hexdigest()
    assert actual == issue["locked_protocol_sha256"]
