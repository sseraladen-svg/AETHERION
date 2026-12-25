import json
import threading
import urllib.error
import urllib.request

import pytest

from aetherion.agi.web import server


def call(url, token=None, body=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, headers)
    with urllib.request.urlopen(request) as response:
        return response.read()


def test_dashboard_needs_the_token_and_can_add_a_mission(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    httpd, token = server(tmp_path, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}"
    assert b"AETHERION" in call(url + "/")
    for wrong in (None, "nope"):
        with pytest.raises(urllib.error.HTTPError) as error:
            call(url + "/api/state", wrong)
        assert error.value.code == 401
    with pytest.raises(urllib.error.HTTPError):
        call(url + "/api/goal", None, {"mission": "x"})
    call(url + "/api/goal", token, {"mission": "build a thing"})
    with pytest.raises(urllib.error.HTTPError) as error:
        call(url + "/api/goal", token, [1])
    assert error.value.code == 400
    state = json.loads(call(url + "/api/state", token))
    httpd.shutdown()
    assert [g["text"] for g in state["goals"]] == ["build a thing"]
