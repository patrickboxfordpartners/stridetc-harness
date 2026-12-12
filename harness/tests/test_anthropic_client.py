"""The Anthropic client, exercised over a faked HTTP layer.

No key and no network: ``urllib.request.urlopen`` is replaced, so the request
path, the auth headers, the body shape, the content-block parse, the token
accounting and the retry policy are all asserted against real bytes.

Anthropic's Messages API differs from the OpenAI shape the harness already had
in ways that fail loudly if they are got wrong (401 without ``anthropic-version``,
400 without ``max_tokens``, empty text if the content blocks are read as a
string), so each of those is pinned here.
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
sys.path.insert(0, str(ROOT / "scripts"))

from src.config import load_settings  # noqa: E402
from src.llm.client import AnthropicLLM, LLMError, StubLLM, get_llm  # noqa: E402

import wire_check  # noqa: E402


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


def _answer(text: str = '{"ok": true}', stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 137, "output_tokens": 11},
    }


@pytest.fixture
def captured(monkeypatch):
    """Replace urlopen; records each Request, replays a queue of responses."""
    state = {"requests": [], "queue": []}

    def fake_urlopen(req, timeout=None):
        state["requests"].append(req)
        item = state["queue"].pop(0) if state["queue"] else _Resp(_answer())
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return state


def _http_error(status: int, headers: dict | None = None) -> HTTPError:
    msg = Message()
    for key, value in (headers or {}).items():
        msg[key] = value
    return HTTPError("https://api.anthropic.com/v1/messages", status, "error",
                     msg, io.BytesIO(b'{"type":"error","error":{"message":"nope"}}'))


def _client(**kwargs) -> AnthropicLLM:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("model", "claude-haiku-5-5")
    kwargs.setdefault("sleep", lambda _s: None)
    return AnthropicLLM(**kwargs)


def test_missing_key_is_an_explicit_error_not_a_network_call():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM(api_key="", model="claude-haiku-5-5")


def test_request_uses_the_native_messages_api(captured):
    result = _client().complete_json("extractor", "Extract the parties.", {"items": []})

    req = captured["requests"][0]
    assert req.full_url == "https://api.anthropic.com/v1/messages"
    assert req.get_header("X-api-key") == "test-key"
    assert req.get_header("Anthropic-version") == "2023-06-01"

    body = json.loads(req.data)
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] > 0
    # the current models reject temperature; the request must not send it
    assert "temperature" not in body
    # system is a top level field, not a message, and there is no response_format
    assert "You extract facts" in body["system"]
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert "response_format" not in body
    assert result.payload == {"ok": True}


def test_usage_and_latency_are_metered_from_the_reply(captured):
    result = _client().complete_json("extractor", "p", {})

    assert result.prompt_tokens == 137
    assert result.completion_tokens == 11
    assert result.total_tokens == 148
    assert result.model == "claude-haiku-5-5"
    assert result.gateway.startswith("https://api.anthropic.com")
    assert result.latency_ms >= 0


def test_a_fenced_reply_is_unwrapped(captured):
    captured["queue"] = [_Resp(_answer('```json\n{"ok": true}\n```'))]

    assert _client().complete_json("extractor", "p", {}).payload == {"ok": True}


def test_throttling_is_retried_and_the_retry_is_counted(captured):
    captured["queue"] = [_http_error(429, {"retry-after": "0"}), _Resp(_answer())]

    client = _client()
    result = client.complete_json("extractor", "p", {})

    assert result.payload == {"ok": True}
    assert client.retries == 1
    assert len(captured["requests"]) == 2


def test_retries_give_up_with_the_real_status(captured):
    captured["queue"] = [_http_error(529), _http_error(529), _http_error(529)]

    with pytest.raises(LLMError, match="HTTP 529"):
        _client(max_retries=2).complete_json("extractor", "p", {})
    assert len(captured["requests"]) == 3


def test_a_client_error_is_not_retried(captured):
    captured["queue"] = [_http_error(401)]

    with pytest.raises(LLMError, match="HTTP 401"):
        _client(max_retries=2).complete_json("extractor", "p", {})
    assert len(captured["requests"]) == 1


def test_a_timeout_is_retried(captured):
    captured["queue"] = [URLError("timed out"), _Resp(_answer())]

    client = _client()
    assert client.complete_json("extractor", "p", {}).payload == {"ok": True}
    assert client.retries == 1


def test_truncation_is_reported_rather_than_parsed_loosely(captured):
    captured["queue"] = [_Resp(_answer('{"items": [', stop_reason="max_tokens"))]

    with pytest.raises(LLMError, match="truncated"):
        _client().complete_json("extractor", "p", {})


def test_a_reply_with_no_text_block_is_an_error(captured):
    captured["queue"] = [_Resp({"content": [], "usage": {}})]

    with pytest.raises(LLMError, match="no text"):
        _client().complete_json("extractor", "p", {})


def test_non_json_text_names_the_parse_failure(captured):
    captured["queue"] = [_Resp(_answer("I cannot help with that."))]

    with pytest.raises(LLMError, match="no usable JSON"):
        _client().complete_json("extractor", "p", {})


def test_provider_choice_builds_the_anthropic_client(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)

    settings = load_settings()
    client = get_llm(settings)

    assert isinstance(client, AnthropicLLM)
    assert client.model == "claude-haiku-5-5"
    assert settings.describe()["llm_provider"] == "anthropic"


def test_openai_stays_the_default_provider(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "live")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("NASIKO_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("NASIKO_API_KEY", "k")
    monkeypatch.setenv("NASIKO_MODEL", "m")

    assert not isinstance(get_llm(load_settings()), AnthropicLLM)


def test_stub_mode_needs_no_provider(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "stub")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert isinstance(get_llm(load_settings()), StubLLM)


def test_wire_check_reports_a_missing_anthropic_key(monkeypatch):
    for name in ("NASIKO_BASE_URL", "NASIKO_API_KEY", "NASIKO_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    report = wire_check.check_gateway(5.0)

    assert report.status == wire_check.SKIP
    assert "ANTHROPIC_API_KEY" in report.detail


def test_wire_check_calls_anthropic_and_passes(captured, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    report = wire_check.check_gateway(5.0)

    assert report.status == wire_check.PASS
    assert "tokens=137+11" in report.detail
    assert captured["requests"][0].full_url == "https://api.anthropic.com/v1/messages"


def test_crewai_uses_the_anthropic_provider_prefix(monkeypatch):
    """An openai/ prefix against Anthropic 404s on /chat/completions."""
    from src.crew.runner import _llm_kwargs

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)

    kwargs = _llm_kwargs(load_settings())

    assert kwargs["model"] == "anthropic/claude-haiku-5-5"
    assert "base_url" not in kwargs
    assert "temperature" not in kwargs


def test_crewai_keeps_the_openai_path_for_other_gateways(monkeypatch):
    from src.crew.runner import _llm_kwargs

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("NASIKO_BASE_URL", "https://api.nasiko.ai/v1")
    monkeypatch.setenv("NASIKO_API_KEY", "k")
    monkeypatch.setenv("NASIKO_MODEL", "gpt-4o-mini")

    kwargs = _llm_kwargs(load_settings())

    assert kwargs["model"] == "openai/gpt-4o-mini"
    assert kwargs["base_url"] == "https://api.nasiko.ai/v1"
    assert kwargs["temperature"] == 0


def test_crewai_usage_comes_from_the_provider_not_a_length_estimate():
    from types import SimpleNamespace

    from src.crew.runner import _crewai_usage

    fake_llm = SimpleNamespace(
        get_token_usage_summary=lambda: SimpleNamespace(prompt_tokens=1397, completion_tokens=5849)
    )

    assert _crewai_usage(fake_llm, "short prompt", "short text") == (1397, 5849)


def test_crewai_usage_falls_back_when_the_provider_reports_nothing():
    from types import SimpleNamespace

    from src.crew.runner import _crewai_usage

    def boom():
        raise RuntimeError("no usage")

    fake_llm = SimpleNamespace(get_token_usage_summary=boom)

    prompt_tokens, completion_tokens = _crewai_usage(fake_llm, "x" * 40, "y" * 80)
    assert (prompt_tokens, completion_tokens) == (10, 20)


def test_every_live_role_call_is_logged_with_model_tokens_and_latency(caplog):
    """The trace keeps lifecycle events only, so the call itself must be in the log."""
    from src.crew import runner
    from src.llm.client import LLMResult

    class FakeLive:
        mode = "live"

        def complete_json(self, role, prompt, grounding):
            return LLMResult(
                payload={}, text="{}", prompt_tokens=315, completion_tokens=1097,
                model="claude-haiku-5-5", gateway="https://api.anthropic.com", latency_ms=4312.0,
            )

    settings = type("S", (), {"provider": "anthropic", "model": "claude-haiku-5-5",
                              "base_url": "https://api.anthropic.com", "api_key": "k"})()

    with caplog.at_level("INFO", logger="src.crew.runner"):
        runner.invoke("plan_tasks", "p", {}, FakeLive(), settings)

    line = next(r.message for r in caplog.records if "model call" in r.message)
    assert "role=plan_tasks" in line
    assert "claude-haiku-5-5" in line
    assert "tokens=315+1097" in line
    assert "latency_ms=4312" in line
    assert "anthropic" in line


def test_stub_calls_are_not_logged_as_model_calls(caplog):
    from src.crew import runner
    from src.llm.client import StubLLM

    with caplog.at_level("INFO", logger="src.crew.runner"):
        runner.invoke("extractor", "p", {"items": []}, StubLLM(), None)

    assert not [r for r in caplog.records if "model call" in r.message]
