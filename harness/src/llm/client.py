"""One place that talks to a model.

Stub mode (the default) makes no network call. It restates the deterministic
grounding the caller computed, so the durable pipeline can be exercised and
asserted with no keys at all.

Live mode has two clients, chosen by ``LLM_PROVIDER``:

* ``anthropic`` posts to ``/v1/messages`` (the native Messages API: ``x-api-key``
  and ``anthropic-version`` headers, ``system`` as a top level field, a required
  ``max_tokens``, text in ``content[0].text``, tokens in ``usage.input_tokens``).
* ``openai`` posts to ``NASIKO_BASE_URL/chat/completions`` with a bearer token,
  which is how Nasiko's router or any OpenAI-compatible endpoint is used.

Every call is metered either way: tokens come from the provider's own usage
block, latency is measured around the request.

Swapping the gateway means changing ``base_url``, ``api_key``, ``model`` and
which client ``get_llm`` builds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

SYSTEM_PROMPTS = {
    "extractor": (
        "You extract facts from residential real estate transaction documents. "
        "Return JSON only. Never invent a party, deadline or amount that is not "
        "in the source text."
    ),
    "dependency_analyst": (
        "You reason about transaction contingencies and blockers. Return JSON only. "
        "Rank blockers by whether they stop the closing date being met."
    ),
    "closing_coordinator": (
        "You plan the remaining work to close. Return JSON only, one task per "
        "unresolved contingency, each with an owner and a due date."
    ),
}

# Statuses worth a second attempt: throttling, transient upstream failure and
# Anthropic's own 529 "overloaded".
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    payload: dict
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    gateway: str
    calls: int = 1
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class StubLLM:
    """Deterministic: same role + prompt always yields byte-identical output."""

    mode = "stub"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, role: str, prompt: str, grounding: dict) -> LLMResult:
        self.calls += 1
        digest = hashlib.sha256(f"{role}|{prompt}".encode()).hexdigest()
        payload = dict(grounding)
        payload["rationale"] = (
            f"{role}: {len(grounding.get('items', grounding.get('flags', [])))} item(s) "
            f"confirmed against {len(prompt.split())} words of source; ref {digest[:8]}"
        )
        text = json.dumps(payload, sort_keys=True)
        return LLMResult(
            payload=payload,
            text=text,
            prompt_tokens=_tokens(SYSTEM_PROMPTS.get(role, "") + prompt),
            completion_tokens=_tokens(text),
            model="stub-v1",
            gateway="deterministic-stub",
        )


class OpenAICompatibleLLM:
    """Nasiko, or any OpenAI-compatible chat completion endpoint."""

    mode = "live"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 45.0) -> None:
        if not base_url:
            raise LLMError("LLM_MODE=live needs NASIKO_BASE_URL")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.calls = 0

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _reauthorize(self) -> bool:
        """Answer a 401 by replacing the credential. True if the call is worth retrying."""
        return False

    def _send(self, body: dict) -> tuple[dict, float]:
        """POST once, or twice when a refreshable credential was rejected."""
        for attempt in (1, 2):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(body).encode(),
                headers=self._headers(),
                method="POST",
            )
            started = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode()), (time.monotonic() - started) * 1000
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 1 and self._reauthorize():
                    log.warning("gateway answered 401, retrying with a fresh credential")
                    continue
                detail = ""
                try:
                    detail = exc.read().decode()[:300]
                except Exception:  # noqa: BLE001 - best effort, the status is the answer
                    detail = ""
                raise LLMError(
                    f"gateway call failed: HTTP {exc.code}" + (f" {detail}" if detail else "")
                ) from exc
            except urllib.error.URLError as exc:
                raise LLMError(f"gateway call failed: {type(exc).__name__}") from exc
        raise LLMError("gateway call failed: HTTPError")

    def complete_json(self, role: str, prompt: str, grounding: dict) -> LLMResult:
        self.calls += 1
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS.get(role, "Return JSON only.")},
                {
                    "role": "user",
                    "content": (
                        f"{prompt}\n\nGrounding computed by deterministic rules:\n"
                        f"{json.dumps(grounding, sort_keys=True)}\n"
                        "Return the same JSON structure with corrections."
                    ),
                },
            ],
        }
        data, latency_ms = self._send(body)
        try:
            text = data["choices"][0]["message"]["content"]
            payload = json.loads(_strip_fences(text))
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMError(f"gateway returned no usable JSON: {type(exc).__name__}") from exc
        usage = data.get("usage") or {}
        return LLMResult(
            payload=payload,
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", _tokens(prompt))),
            completion_tokens=int(usage.get("completion_tokens", _tokens(text))),
            model=data.get("model", self.model),
            gateway=self.base_url,
            latency_ms=latency_ms,
        )


class NasikoLLM(OpenAICompatibleLLM):
    """Nasiko's router, authorised with a token minted per run instead of a stored key.

    The router answers 401 when its ten-minute token has aged out mid-run, so a
    401 drops the cached token, mints a new one and retries the call once.
    """

    mode = "live"

    def __init__(self, tokens, model: str, base_url: str = "", timeout: float = 45.0) -> None:
        super().__init__(base_url=base_url or tokens.base_url, api_key="", model=model,
                         timeout=timeout)
        self.tokens = tokens
        self.refreshed = 0

    @property
    def retries(self) -> int:
        return self.refreshed

    def _headers(self) -> dict:
        from src.nasiko_auth import NasikoAuthError

        try:
            token = self.tokens.token()
        except NasikoAuthError as exc:
            raise LLMError(str(exc)) from exc
        return {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    def _reauthorize(self) -> bool:
        self.tokens.invalidate()
        self.refreshed += 1
        return True


class AnthropicLLM:
    """Anthropic's native Messages API.

    Not the OpenAI shim: the auth header is ``x-api-key``, ``anthropic-version``
    is required, ``max_tokens`` is mandatory, the system prompt is a top level
    field rather than a message, and there is no ``response_format``. The reply's
    text is the concatenation of its ``text`` content blocks.
    """

    mode = "live"
    api_version = "2023-06-01"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout: float = 60.0,
        max_tokens: int = 2048,
        max_retries: int = 2,
        backoff: float = 1.5,
        sleep=time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError(
                "LLM_MODE=live with LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY"
            )
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self.calls = 0
        self.retries = 0

    def _body(self, role: str, prompt: str, grounding: dict) -> dict:
        # No `temperature`: the current models reject it ("temperature is
        # deprecated for this model"), discovered against the live API.
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPTS.get(role, "Return JSON only."),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{prompt}\n\nGrounding computed by deterministic rules:\n"
                        f"{json.dumps(grounding, sort_keys=True)}\n"
                        "Return the same JSON structure with corrections. "
                        "Reply with the JSON object only, no prose and no code fence."
                    ),
                }
            ],
        }

    def _post(self, body: dict) -> tuple[dict, float]:
        """POST once, retrying throttling and transient failures. Returns (data, latency_ms)."""
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
            },
            method="POST",
        )
        attempt = 0
        while True:
            started = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode()), (time.monotonic() - started) * 1000
            except urllib.error.HTTPError as exc:
                status = getattr(exc, "code", None)
                if status not in RETRY_STATUS or attempt >= self.max_retries:
                    detail = ""
                    try:
                        detail = exc.read().decode()[:300]
                    except Exception:  # noqa: BLE001 - best effort, never masks the raise
                        detail = ""
                    raise LLMError(
                        f"anthropic call failed: HTTP {status}"
                        + (f" {detail}" if detail else "")
                    ) from exc
                attempt += 1
                self.retries += 1
                wait = self.backoff * attempt
                retry_after = exc.headers.get("retry-after") if exc.headers else None
                try:
                    wait = max(wait, float(retry_after))
                except (TypeError, ValueError):
                    pass
                log.warning(
                    "anthropic HTTP %s, retry %d/%d after %.1fs", status, attempt, self.max_retries, wait
                )
                self._sleep(wait)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.max_retries:
                    raise LLMError(f"anthropic call failed: {type(exc).__name__}") from exc
                attempt += 1
                self.retries += 1
                wait = self.backoff * attempt
                log.warning(
                    "anthropic %s, retry %d/%d after %.1fs", type(exc).__name__, attempt, self.max_retries, wait
                )
                self._sleep(wait)

    def complete_json(self, role: str, prompt: str, grounding: dict) -> LLMResult:
        self.calls += 1
        data, latency_ms = self._post(self._body(role, prompt, grounding))
        stop_reason = data.get("stop_reason")
        text = "".join(
            block.get("text", "")
            for block in data.get("content") or []
            if block.get("type") == "text"
        )
        if stop_reason == "max_tokens":
            raise LLMError(
                f"anthropic reply truncated at max_tokens={self.max_tokens}; JSON is incomplete"
            )
        if not text.strip():
            raise LLMError("anthropic returned no text content")
        try:
            payload = json.loads(_strip_fences(text))
        except json.JSONDecodeError as exc:
            raise LLMError(f"anthropic returned no usable JSON: {exc.msg}") from exc
        usage = data.get("usage") or {}
        return LLMResult(
            payload=payload,
            text=text,
            prompt_tokens=int(usage.get("input_tokens", _tokens(prompt))),
            completion_tokens=int(usage.get("output_tokens", _tokens(text))),
            model=data.get("model", self.model),
            gateway=f"{self.base_url} ({self.api_version})",
            latency_ms=latency_ms,
        )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def get_llm(settings) -> StubLLM | OpenAICompatibleLLM | AnthropicLLM | NasikoLLM:
    if settings.llm_mode == "live":
        if getattr(settings, "provider", "openai") == "anthropic":
            return AnthropicLLM(
                api_key=settings.api_key,
                model=settings.model,
                base_url=settings.base_url,
            )
        if getattr(settings, "provider", "openai") == "nasiko":
            from src.nasiko_auth import NasikoAuthError, NasikoTokenSource

            try:
                tokens = NasikoTokenSource.discover()
            except NasikoAuthError as exc:
                raise LLMError(str(exc)) from exc
            return NasikoLLM(tokens, model=settings.model, base_url=settings.base_url)
        return OpenAICompatibleLLM(settings.base_url, settings.api_key, settings.model)
    if settings.llm_mode != "stub":
        log.warning("unknown LLM_MODE=%s, using the stub", settings.llm_mode)
    return StubLLM()
