"""Tests for e-BH FDR luck filtering, DeepSeek hardening, NZ tectonic signals, consensus card, ops health, and notify."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd

from eqpred.eval.ai_lab import _propose_via_llm, build_consensus_card
from eqpred.eval.evalues import ebh_adjust
from eqpred.eval.strategy_signals import _nz_micro_depth_shift_signal, _nz_sse_gnss_burst_signal
from eqpred.ops.health import collect_ops_health
from eqpred.ops.notify import send_digest
from eqpred.ui.server import LabHandler


class _FakeHttpResp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_ebh_adjust_filters_single_lucky_spike():
    # Single moderate spike E=200 among 200 tests stays Bonferroni-neutral (e_adj=1.0, not e-BH discovery).
    vals = [200.0] + [1.0] * 199
    res = ebh_adjust(vals, alpha=0.05)
    assert len(res) == 200
    assert res[0]["e_adj"] == 1.0
    assert res[0]["ebh_discovery"] is False

    # 3 strong simultaneous discoveries above n / (alpha * 3) = 1333.33 pass e-BH FDR.
    strong = [1500.0, 1400.0, 1350.0] + [0.8] * 197
    res2 = ebh_adjust(strong, alpha=0.05)
    assert [r["ebh_discovery"] for r in res2[:4]] == [True, True, True, False]


def test_deepseek_wrapped_json_proposals_and_diag_out(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-wrap\n", encoding="utf-8")

    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        seen["body"] = json.loads(req.data.decode("utf-8"))
        content = json.dumps(
            {"proposals": [{"label": "wrapped", "rationale": "physics", "ast": {"op": "sig", "name": "foo"}}]}
        )
        return _FakeHttpResp(json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    diag: dict = {}
    out = _propose_via_llm({"live": {}}, ["foo"], [], 2, root=tmp_path, diag_out=diag)
    assert seen["timeout"] >= 60
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert len(out) == 1
    assert diag == {"llm_provider": "deepseek", "llm_n_proposed": 1, "llm_error": None}


def test_build_consensus_card_early_and_live_e_modes(tmp_path):
    sc_dir = tmp_path / "data" / "eval" / "strategy_cards"
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / "latest_3d.json").write_text(
        json.dumps(
            {
                "issue_day": "2026-12-08",
                "n_strategies": 2,
                "n_cards": 2,
                "cards": [
                    {
                        "strategy": "ai_meta_hedge",
                        "label": "Meta-Hedge",
                        "region": "global",
                        "p": 0.25,
                        "climatology_p": 0.15,
                        "delta_p": 0.10,
                        "rehearsal_gain": 0.001,
                    },
                    {
                        "strategy": "sig_a",
                        "label": "Sig A",
                        "region": "global",
                        "p": 0.35,
                        "climatology_p": 0.15,
                        "delta_p": 0.20,
                        "rehearsal_gain": 0.01,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    early = build_consensus_card(tmp_path)
    assert early["mode"] == "early_rehearsal"
    assert early["regions"][0]["mean_p"] == 0.30

    (sc_dir / "score.json").write_text(
        json.dumps(
            {
                "n_ebh_discoveries": 1,
                "by_strategy": [
                    {"strategy": "sig_a", "horizon_days": 3, "n_closed": 12, "e_value": 4.5, "ebh_discovery": True}
                ],
            }
        ),
        encoding="utf-8",
    )
    live = build_consensus_card(tmp_path)
    assert live["mode"] == "live_e_leaders"
    assert live["n_live_leaders"] == 1
    assert live["n_ebh_discoveries"] == 1


def test_collect_ops_health_and_notify_webhooks(tmp_path, monkeypatch):
    logs_dir = tmp_path / "data" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "strategy_cards_3d_20261208_0500.log").write_text(
        "=== ingest finished with exit code 0 at 2026-12-08T05:01:00Z\n"
        "=== score finished with exit code 0 at 2026-12-08T05:05:00Z\n",
        encoding="utf-8",
    )
    (logs_dir / "daily_cards_20261208_0700.log").write_text(
        "=== predict finished with exit code 1 at 2026-12-08T07:02:00Z\n",
        encoding="utf-8",
    )
    nb_dir = tmp_path / "data" / "eval" / "ai_lab" / "colab_bundle"
    nb_dir.mkdir(parents=True, exist_ok=True)
    (nb_dir / "eqpred_ai_lab_colab.ipynb").write_text("{}", encoding="utf-8")

    health = collect_ops_health(tmp_path)
    assert health["overall"] == "warn"
    by_id = {j["id"]: j for j in health["jobs"]}
    assert by_id["strategy_cards_3d"]["status"] == "ok"
    assert by_id["daily_cards"]["status"] == "warn"
    assert health["colab_bundle"]["ready"] is True

    # Test offline markdown/json write + mocked Discord & Telegram webhooks.
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.invalid/api/webhooks/1/a")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "456")
    sent_urls: list[str] = []

    def fake_urlopen(req, timeout=None):
        sent_urls.append(req.full_url)
        return _FakeHttpResp(b'{"ok":true}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    res = send_digest(tmp_path, reason="test-check")
    assert set(res["channels_sent"]) == {"discord", "telegram"}
    assert res["errors"] == []
    assert (tmp_path / "data" / "eval" / "ai_lab" / "digest_latest.md").exists()
    assert (tmp_path / "data" / "eval" / "ai_lab" / "digest_latest.json").exists()
    assert any("discord.invalid" in u for u in sent_urls)
    assert any("api.telegram.org" in u for u in sent_urls)


def test_nz_tectonic_signals_strict_prefix_causality():
    n = 250
    days = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    rng = np.random.default_rng(42)

    gnss_a = pd.DataFrame(
        {
            "observed_at": days,
            "available_at": days,
            "site": np.where(np.arange(n) % 2 == 0, "GISB", "NPLY"),
            "east_mm": np.cumsum(rng.normal(0.0, 1.5, size=n)),
            "north_mm": np.cumsum(rng.normal(0.0, 1.5, size=n)),
        }
    )
    sse_a = pd.DataFrame(
        {
            "observed_at": days,
            "sse_hikurangi": rng.uniform(0.0, 1.0, size=n),
            "sse_alpine": rng.uniform(0.0, 0.5, size=n),
            "sse_kermadec": rng.uniform(0.0, 0.5, size=n),
        }
    )
    fdsn_a = pd.DataFrame(
        {
            "observed_at": days,
            "available_at": days,
            "magnitude": rng.uniform(2.6, 4.4, size=n),
            "depth_km": np.where(np.arange(n) % 3 == 0, 50.0, 12.0),
            "lat": np.full(n, -40.0),
            "lon": np.full(n, 177.0),
        }
    )

    cut = 150
    gnss_b = gnss_a.copy()
    gnss_b.loc[cut:, "east_mm"] += 500.0
    sse_b = sse_a.copy()
    sse_b.loc[cut:, "sse_hikurangi"] = 999.0
    fdsn_b = fdsn_a.copy()
    fdsn_b.loc[cut:, "depth_km"] = 120.0

    sig_g_a = _nz_sse_gnss_burst_signal(days, "hikurangi", gnss_df=gnss_a, sse_df=sse_a)
    sig_g_b = _nz_sse_gnss_burst_signal(days, "hikurangi", gnss_df=gnss_b, sse_df=sse_b)
    np.testing.assert_array_equal(sig_g_a[: cut + 1], sig_g_b[: cut + 1])

    sig_d_a = _nz_micro_depth_shift_signal(days, "hikurangi", fdsn_df=fdsn_a)
    sig_d_b = _nz_micro_depth_shift_signal(days, "hikurangi", fdsn_df=fdsn_b)
    np.testing.assert_array_equal(sig_d_a[: cut + 1], sig_d_b[: cut + 1])


def test_ops_health_http_endpoint():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), LabHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ops-health", headers={"Host": f"127.0.0.1:{port}"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert {"checked_at", "overall", "jobs", "colab_bundle"} <= set(data.keys())
    finally:
        httpd.shutdown()
        httpd.server_close()
