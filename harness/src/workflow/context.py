"""Per-run context, model-call accounting and the pause signal."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.client import LLMResult


class PauseForApproval(Exception):
    """Raised by a step that needs a human decision. Not an error."""

    def __init__(self, request: dict) -> None:
        super().__init__("awaiting human approval")
        self.request = request


def empty_usage() -> dict:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "gateways": []}


@dataclass
class Context:
    settings: object
    store: object
    graph: object
    fixture: dict
    facts: dict
    llm: object
    instance_id: str
    run_id: str
    auto_approve: bool = False
    results: dict = field(default_factory=dict)
    ledger: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    current_step: str = ""

    def result(self, step_name: str, key: str = None, default=None):
        payload = self.results.get(step_name) or {}
        return payload.get(key, default) if key else payload

    def agent(self, role: str, prompt: str, grounding: dict) -> LLMResult:
        """One model call, through the crew layer, metered to the current step."""
        from ..crew.runner import invoke  # noqa: PLC0415 -- avoids an import cycle

        result = invoke(role, prompt, grounding, self.llm, settings=self.settings)
        bucket = self.usage.setdefault(self.current_step, empty_usage())
        bucket["calls"] += result.calls
        bucket["prompt_tokens"] += result.prompt_tokens
        bucket["completion_tokens"] += result.completion_tokens
        gateway = getattr(result, "gateway", "")
        if gateway and gateway not in bucket.setdefault("gateways", []):
            bucket["gateways"].append(gateway)
        return result
