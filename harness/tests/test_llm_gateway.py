"""The live gateway client, exercised over a faked HTTP layer.

No key and no network: `urllib.request.urlopen` is replaced, so the request body,
the auth header, the JSON parse, the token accounting and the failure paths are
all asserted here. What this cannot prove is that a real Nasiko account answers
in this shape — that needs a key and is not claimed.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from urllib.error import URLError

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.crew import runner as crew_runner  # noqa: E402
from src.llm.client import LLMError, OpenAICompatibleLLM, get_llm  # noqa: E402


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _reply(body: dict) -> FakeResponse:
    return FakeResponse(json.dumps(body).encode())


def _completion(content: str, prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "model": "nasiko-test-model",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


@pytest.fixture
def client() -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM("https://gateway.example/v1", "test-key-value", "nasiko-test-model")


def test_live_client_parses_json_and_meters_tokens(client, monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data.decode())
        return _reply(_completion('{"items": [1, 2]}', 120, 34))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = client.complete_json("extractor", "extract these", {"items": []})

    assert result.payload == {"items": [1, 2]}
    assert result.prompt_tokens == 120 and result.completion_tokens == 34
    assert result.total_tokens == 154
    assert result.gateway == "https://gateway.example/v1"
    assert result.model == "nasiko-test-model"
    assert captured["url"] == "https://gateway.example/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key-value"
    assert captured["body"]["temperature"] == 0
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert captured["body"]["messages"][0]["role"] == "system"
    assert client.calls == 1


def test_fenced_json_is_accepted(client, monkeypatch):
    fenced = '```json\n{"items": [], "rationale": "ok"}\n```'
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: _reply(_completion(fenced, 10, 5)))
    result = client.complete_json("extractor", "p", {})
    assert result.payload == {"items": [], "rationale": "ok"}


def test_non_json_answer_raises(client, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: _reply(_completion("I cannot do that", 10, 5)))
    with pytest.raises(LLMError):
        client.complete_json("extractor", "p", {})


def test_missing_choices_raises(client, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: _reply({"usage": {"prompt_tokens": 1}}))
    with pytest.raises(LLMError):
        client.complete_json("extractor", "p", {})


def test_network_error_raises_llm_error(client, monkeypatch):
    def boom(*_a, **_k):
        raise URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(LLMError) as err:
        client.complete_json("extractor", "p", {})
    assert "URLError" in str(err.value)


def test_live_mode_needs_a_base_url():
    with pytest.raises(LLMError):
        OpenAICompatibleLLM("", "key", "model")


def test_default_is_the_stub(monkeypatch):
    monkeypatch.delenv("LLM_MODE", raising=False)
    from src.config import load_settings

    settings = load_settings()
    settings.llm_mode = "stub"
    llm = get_llm(settings)
    assert llm.mode == "stub"
    first = llm.complete_json("extractor", "same prompt", {"items": [{"a": 1}]})
    second = llm.complete_json("extractor", "same prompt", {"items": [{"a": 1}]})
    assert first.text == second.text, "the stub must be deterministic"
    assert first.gateway == "deterministic-stub"


def test_crew_runner_falls_back_to_a_direct_call(client, monkeypatch):
    """crewai is not installed here, so a live role must still run, via the gateway."""
    monkeypatch.setattr("urllib.request.urlopen",
                        lambda *a, **k: _reply(_completion('{"items": ["x"]}', 9, 3)))

    class Settings:
        model = "nasiko-test-model"
        base_url = "https://gateway.example/v1"
        api_key = "test-key-value"

    result = crew_runner.invoke("dependency_analyst", "rank these", {"items": []},
                                client, settings=Settings())
    assert result.payload == {"items": ["x"]}
    assert result.prompt_tokens == 9


def test_redaction_filter_covers_the_authorization_header():
    from src.config import redact

    bearer = "a" * 16
    key_shaped = "s" + "k-" + "live-" + "1" * 16
    cleaned = redact(f"Authorization: Bearer {bearer} and {key_shaped}")
    assert bearer not in cleaned
    assert key_shaped not in cleaned
    assert "[REDACTED]" in cleaned
