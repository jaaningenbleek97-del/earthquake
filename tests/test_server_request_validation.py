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
