"""Crew execution, with a direct-call fallback.

With a live gateway and ``crewai`` installed, a role runs as a real CrewAI agent.
Otherwise the same role, prompt and JSON contract go straight to the gateway
(stub or live) — one code path the tests can assert, and no hidden progress when
the optional dependency is missing.
"""

from __future__ import annotations

import json
import logging
import time

from .agents import spec
from .tasks import describe

log = logging.getLogger(__name__)
_MISSING_CREWAI_LOGGED = False


def _crewai():
    global _MISSING_CREWAI_LOGGED
    try:
        from crewai import Agent, Crew, LLM, Process, Task  # noqa: PLC0415

        return Agent, Crew, LLM, Process, Task
    except Exception as exc:  # noqa: BLE001 -- optional dependency
        if not _MISSING_CREWAI_LOGGED:
            log.info("crewai unavailable (%s); roles run as direct gateway calls", type(exc).__name__)
            _MISSING_CREWAI_LOGGED = True
        return None


def invoke(role: str, prompt: str, grounding: dict, llm, settings=None):
    """Run one role, and log one line per live call: model, tokens, latency."""
    result = _invoke(role, prompt, grounding, llm, settings)
    if getattr(llm, "mode", "stub") == "live":
        log.info(
            "model call role=%s model=%s tokens=%d+%d latency_ms=%.0f provider=%s gateway=%s",
            role,
            result.model,
            result.prompt_tokens,
            result.completion_tokens,
            result.latency_ms,
            getattr(settings, "provider", "openai"),
            getattr(result, "gateway", "?"),
        )
    return result


def _invoke(role: str, prompt: str, grounding: dict, llm, settings=None):
    """Run one role. Returns the shared LLMResult shape either way."""
    if getattr(llm, "mode", "stub") == "live":
        crewai = _crewai()
        if crewai is not None:
            try:
                return _run_crewai(crewai, role, prompt, grounding, settings)
            except Exception as exc:  # noqa: BLE001 -- fall back, but say so
                log.warning("crewai run failed (%s: %s); falling back to a direct call",
                            type(exc).__name__, str(exc)[:200])
    return llm.complete_json(role, prompt, grounding)


def _llm_kwargs(settings) -> dict:
    """CrewAI's LLM arguments, matching the harness's provider.

    CrewAI picks the client from the model prefix, so an ``openai/`` prefix
    against Anthropic posts to ``/chat/completions`` and 404s. Anthropic also
    rejects ``temperature`` on the current models, so it is sent only on the
    OpenAI-compatible path.
    """
    if getattr(settings, "provider", "openai") == "anthropic":
        return {"model": f"anthropic/{settings.model}", "api_key": settings.api_key}
    return {
        "model": f"openai/{settings.model}",
        "base_url": settings.base_url,
        "api_key": settings.api_key,
        "temperature": 0,
    }


def _crewai_usage(llm_obj, prompt: str, text: str) -> tuple[int, int]:
    """Tokens as the provider reported them, not as this file estimates them.

    ``_run_crewai`` used to divide character counts by four, which understated a
    live run's input tokens by an order of magnitude. CrewAI keeps the real
    usage on the LLM instance; a fresh instance is built per role, so its
    lifetime totals are this call's totals.
    """
    summary = None
    try:
        summary = llm_obj.get_token_usage_summary()
    except Exception as exc:  # noqa: BLE001 -- usage is reporting, not control flow
        log.warning("crewai usage unavailable (%s); estimating", type(exc).__name__)
    prompt_tokens = getattr(summary, "prompt_tokens", None)
    completion_tokens = getattr(summary, "completion_tokens", None)
    return (
        int(prompt_tokens) if prompt_tokens else max(1, len(prompt) // 4),
        int(completion_tokens) if completion_tokens else max(1, len(text) // 4),
    )


def _run_crewai(crewai, role: str, prompt: str, grounding: dict, settings):
    Agent, Crew, LLM, Process, Task = crewai
    agent_spec = spec(role)
    llm_obj = LLM(**_llm_kwargs(settings))
    agent = Agent(role=agent_spec["role"], goal=agent_spec["goal"],
                  backstory=agent_spec["backstory"], llm=llm_obj, verbose=False)
    task = Task(
        description=f"{prompt}\n\nGrounding JSON:\n{json.dumps(grounding, sort_keys=True)}",
        expected_output="JSON object, no prose outside it",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    started = time.monotonic()
    text = str(crew.kickoff())
    latency_ms = (time.monotonic() - started) * 1000
    payload = json.loads(_strip_fences(text))
    from ..llm.client import LLMResult  # noqa: PLC0415

    prompt_tokens, completion_tokens = _crewai_usage(llm_obj, prompt, text)
    return LLMResult(
        payload=payload,
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=settings.model,
        gateway=f"{settings.base_url} (crewai)",
        latency_ms=latency_ms,
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()
