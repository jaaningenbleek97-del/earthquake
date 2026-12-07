"""Tests for DeepSeek support in the Red Queen LLM researcher (ai_lab._propose_via_llm)."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import pytest

from eqpred.eval.ai_lab import _propose_via_llm, _read_env_keys


class _FakeResp:
    def __init__(self, payload: str):
        self._payload = payload.encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_read_env_keys_picks_up_deepseek(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-test\n", encoding="utf-8")
    keys = _read_env_keys(tmp_path)
    assert keys.get("DEEPSEEK_API_KEY") == "sk-test"


def test_propose_via_llm_uses_deepseek_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-test\n", encoding="utf-8")
    captured: dict = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["model"] = json.loads(req.data.decode("utf-8"))["model"]
        payload = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                [{"label": "t", "rationale": "r", "ast": {"op": "sig", "name": "foo"}}]
                            )
                        }
                    }
                ]
            }
        )
        return _FakeResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = _propose_via_llm(
        digest={"live": {}},
        base_ids=["foo"],
        parents=[],
        n_proposals=2,
        root=tmp_path,
    )
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["model"] == "deepseek-chat"
    assert len(out) == 1
    assert out[0]["ast"] == {"op": "sig", "name": "foo"}
    assert out[0]["source"] == "llm_researcher"
