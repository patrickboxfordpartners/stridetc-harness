"""Nasiko's router credential, exercised over a faked HTTP layer.

Nasiko mints a ten-minute bearer per agent instead of handing out a key, so the
things that can go wrong are subtler than a wrong key: a token cached past its
expiry, a token minted per step, an agent registered on every call, a cluster
that rejects the session token, and a token leaking into a log line or an error.
Each of those is pinned here against real request bytes.

No network and no credentials: the opener and the clock are both injected.
"""

from __future__ import annotations

import io
import json
import sys
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMError, NasikoLLM  # noqa: E402
from src.nasiko_auth import (  # noqa: E402
    ClusterCredentials,
    NasikoAuthError,
    NasikoTokenSource,
    _parse_expiry,
    cluster_credentials,
)

CLUSTER_TOKEN = "cluster-session-token-from-nasiko-login"
AGENT = "05d19c55-f1a7-45d8-9997-ac0e78b379f7"


class _Resp:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._raw = json.dumps(payload).encode()
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _opener(*responses):
    """An opener that answers with these in order and records every request."""
    queue = list(responses)
    seen: list = []

    def _open(req, timeout=None):
        seen.append(req)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    _open.requests = seen
    _open.queue = queue
    return _open


def _http_error(code: int, body: str = "") -> HTTPError:
    return HTTPError(
        "https://free.app.nasiko.com/api/agents", code, "error", Message(),
        io.BytesIO(body.encode()),
    )


def _source(opener, now=(lambda: 1000.0), **kwargs):
    clock = now if callable(now) else (lambda: now)
    return NasikoTokenSource(
        ClusterCredentials(url="https://free.app.nasiko.com", token=CLUSTER_TOKEN, cluster="free"),
        opener=opener,
        now=clock,
        timeout=5.0,
        **kwargs,
    )


def _agent_reply() -> _Resp:
    return _Resp({"id": AGENT, "name": "eval", "owner_id": "owner-1"})


def _token_reply(expires_at: str = "1970-01-01T00:30:00Z", token: str = "router-token-1") -> _Resp:
    return _Resp({"status_code": 200, "message": "ok",
                  "data": {"token": token, "expires_at": expires_at}})


def test_mints_once_and_reuses_the_token():
    opener = _opener(_agent_reply(), _token_reply(expires_at="1970-01-01T01:00:00Z"))
    source = _source(opener, now=1000.0)

    assert source.token() == "router-token-1"
    assert source.token() == "router-token-1"
    assert source.mints == 1
    # one registration plus one mint, not one of each per call
    assert len(opener.requests) == 2


def test_the_agent_is_registered_with_the_eval_integration():
    opener = _opener(_agent_reply(), _token_reply(expires_at="1970-01-01T01:00:00Z"))
    source = _source(opener, now=1000.0)

    assert source.agent_id == AGENT
    first = opener.requests[0]
    assert first.full_url.endswith("/api/agents/coding-integrations")
    assert json.loads(first.data) == {"integration_id": "eval"}


def test_mints_again_when_the_token_is_inside_the_refresh_margin():
    opener = _opener(
        _agent_reply(),
        _token_reply(expires_at="1970-01-01T00:20:00Z", token="first"),
        _token_reply(expires_at="1970-01-01T00:40:00Z", token="second"),
    )
    clock = [1000.0]
    source = _source(opener, now=lambda: clock[0])

    assert source.token() == "first"
    # 1000 + 60s margin passes the 20-minute expiry mark: mint before it dies
    clock[0] = 1000.0 + (20 * 60) - 30
    assert source.token() == "second"
    assert source.mints == 2


def test_a_token_far_from_expiry_is_not_reminted():
    opener = _opener(_agent_reply(), _token_reply(expires_at="1970-01-01T01:00:00Z"))
    clock = [1000.0]
    source = _source(opener, now=lambda: clock[0])

    source.token()
    clock[0] = 1000.0 + 600
    source.token()
    assert source.mints == 1


def test_nine_digit_fractions_parse():
    # The cluster sends 2026-12-11T22:51:15.111839153Z; Python wants 3 or 6 digits.
    # Epoch checked against `date -u -d '2026-12-11T22:51:15Z' +%s` = 1797029475
    assert _parse_expiry("2026-12-11T22:51:15.111839153Z", 0.0) == pytest.approx(
        1797029475.111839
    )


def test_an_unreadable_expiry_falls_back_to_nine_minutes():
    assert _parse_expiry("", 500.0) == pytest.approx(1040.0)
    assert _parse_expiry("not a date", 500.0) == pytest.approx(1040.0)


def test_a_rejected_session_token_names_the_login_command():
    opener = _opener(_http_error(401, '{"detail":"token expired"}'))
    source = _source(opener)

    with pytest.raises(NasikoAuthError) as caught:
        source.token()
    message = str(caught.value)
    assert "nasiko login" in message
    assert CLUSTER_TOKEN not in message


def test_a_missing_agent_id_is_an_error_not_a_silent_empty_token():
    opener = _opener(_Resp({"name": "eval"}), _token_reply())
    with pytest.raises(NasikoAuthError, match="no id"):
        _source(opener).token()


def test_a_reply_without_a_token_is_an_error():
    opener = _opener(_agent_reply(), _Resp({"data": {"expires_at": "1970-01-01T01:00:00Z"}}))
    with pytest.raises(NasikoAuthError, match="no router token"):
        _source(opener).token()


def test_network_failure_is_reported_without_the_credential():
    opener = _opener(URLError("connection refused"))
    with pytest.raises(NasikoAuthError) as caught:
        _source(opener).token()
    assert "URLError" in str(caught.value)
    assert CLUSTER_TOKEN not in str(caught.value)


def test_missing_credentials_name_the_variables_and_the_login_command(tmp_path):
    with pytest.raises(NasikoAuthError) as caught:
        cluster_credentials(environ={}, config_path=tmp_path / "absent.json")
    message = str(caught.value)
    assert "NASIKO_CLUSTER_URL" in message and "nasiko login" in message


def test_credentials_come_from_the_cli_config_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "active": "free",
        "clusters": {"free": {"url": "https://free.app.nasiko.com/", "token": CLUSTER_TOKEN}},
    }), encoding="utf-8")

    found = cluster_credentials(environ={}, config_path=path)
    assert found.url == "https://free.app.nasiko.com"
    assert found.token == CLUSTER_TOKEN
    assert found.cluster == "free"


def test_environment_wins_over_the_config_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"clusters": {}}), encoding="utf-8")

    found = cluster_credentials(
        environ={"NASIKO_CLUSTER_URL": "https://ci.example", "NASIKO_CLUSTER_TOKEN": "ci-token"},
        config_path=path,
    )
    assert found.url == "https://ci.example" and found.token == "ci-token"


def test_base_url_is_the_cluster_v1():
    source = _source(_opener())
    assert source.base_url == "https://free.app.nasiko.com/v1"


def test_the_client_mints_a_token_per_call_and_retries_once_on_401(monkeypatch):
    import urllib.request

    source = _source(
        _opener(
            _agent_reply(),
            _token_reply(expires_at="1970-01-01T01:00:00Z", token="token-a"),
            _token_reply(expires_at="1970-01-01T01:00:00Z", token="token-b"),
        ),
        now=1000.0,
    )
    gateway = _opener(
        _http_error(401, '{"detail":"token expired"}'),
        _Resp({
            "model": "claude-haiku-5-5",
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4},
        }),
    )
    monkeypatch.setattr(urllib.request, "urlopen", gateway)
    client = NasikoLLM(source, model="router")

    result = client.complete_json("analyze", "prompt", {})

    assert result.payload == {"ok": True}
    assert client.refreshed == 1
    assert source.mints == 2
    headers = [req.get_header("Authorization") for req in gateway.requests]
    assert headers == ["Bearer token-a", "Bearer token-b"]


def test_the_client_reports_a_missing_credential_as_an_llm_error():
    class _Broken:
        def token(self):
            raise NasikoAuthError("no Nasiko cluster credential: run `nasiko login`")

    client = NasikoLLM(_Broken(), model="router", base_url="https://free.app.nasiko.com/v1")
    with pytest.raises(LLMError, match="nasiko login"):
        client.complete_json("analyze", "prompt", {})
