"""Invalid browser requests must return readable errors, not crash the server."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from eqpred.ui.server import LabHandler


@pytest.fixture()
def base_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), LabHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_invalid_utf8_body_returns_bad_request(base_url):
    request = urllib.request.Request(
        base_url + "/api/saved-strategies",
        data=b"\xff",
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=10)
    assert caught.value.code == 400
    assert json.loads(caught.value.read())["error"] == "Request body must be valid UTF-8 JSON."


def test_server_validation_and_get_read_only_and_trainer_lock(base_url, monkeypatch):
    import http.client
    from eqpred.eval import backtest as bt, strategy_desk as sd
    from eqpred.ui import server as srv

    # 1. GET /api/backtest and GET /api/strategy must pass record=False (never mutate attempts/).
    seen_bt = []
    seen_sd = []
    monkeypatch.setattr(srv, "paper_trade", lambda *a, **kw: seen_bt.append(kw.get("record")) or {"ok": True})
    monkeypatch.setattr(sd, "score_strategy", lambda *a, **kw: seen_sd.append(kw.get("record")) or {"ready": True})

    with urllib.request.urlopen(f"{base_url}/api/backtest?driver=proton_density_cm3") as resp:
        assert resp.status == 200
    with urllib.request.urlopen(f"{base_url}/api/strategy?strategy=alarm_rarity&horizon=3") as resp:
        assert resp.status == 200
    assert seen_bt == [False]
    assert seen_sd == [False]

    # 2. Invalid tape traversal returns 400.
    with pytest.raises(urllib.error.HTTPError) as bad_tape:
        urllib.request.urlopen(f"{base_url}/api/strategy?tape=../secret", timeout=10)
    assert bad_tape.value.code == 400

    # 3. Negative offset returns 400.
    with pytest.raises(urllib.error.HTTPError) as bad_offset:
        urllib.request.urlopen(f"{base_url}/api/ledger?offset=-5", timeout=10)
    assert bad_offset.value.code == 400

    # 4. Non-numeric Content-Length -> 400; oversized Content-Length -> 413.
    port = int(base_url.rsplit(":", 1)[1])
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/api/saved-strategies", body=b"{}", headers={"Content-Type": "application/json", "Content-Length": "abc"})
    assert conn.getresponse().status == 400
    conn.close()

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/api/saved-strategies", body=b"{}", headers={"Content-Type": "application/json", "Content-Length": str(2 * 1024 * 1024)})
    assert conn.getresponse().status == 413
    conn.close()

    # 5. Concurrent trainer POST returns 409 when lock is held.
    assert srv._TRAINER_LOCK.acquire(blocking=False)
    try:
        req = urllib.request.Request(
            f"{base_url}/api/learn",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as busy:
            urllib.request.urlopen(req, timeout=10)
        assert busy.value.code == 409
    finally:
        srv._TRAINER_LOCK.release()

    # 6. Sanitizer strips NaN/Inf from JSON.
    assert srv._sanitize_json_value({"a": float("nan"), "b": [1.0, float("inf")]}) == {"a": None, "b": [1.0, None]}
    _ = bt
