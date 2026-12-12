"""An optional CrewAI Flow over the three agent briefs, persisted per transaction.

Why this exists next to the step journal: the event guide asks for Flow
persistence (`@persist` + a fixed flow id), and this is the honest way to have
it without a second source of truth. The flow produces *drafts only* — the graph
is written by the workflow steps — so resuming a flow can never disagree with
the graph.

The flow id is `wf-<txn>`, passed as `kickoff(inputs={"id": ...})`; CrewAI stamps
that onto `state.id` and its persistence keys off it, one JSON file per
transaction under ``<STATE_DIR>/flows/``. Each stage returns early when the
persisted ``done`` list already holds it, which is what makes a resume visible.

    python -m src.crew.flow --txn txn_001

Verified against crewai 1.15.52: without crewai this module reports that and does
nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger(__name__)

try:
    from crewai.flow.flow import Flow, listen, persist, start
    from crewai.flow.persistence.base import FlowPersistence

    CREWAI_FLOW = True
except ImportError:  # pragma: no cover - depends on the optional dependency
    Flow = object  # type: ignore[assignment,misc]
    FlowPersistence = object  # type: ignore[assignment,misc]

    def _decorator(*_a, **_k):
        return lambda obj: obj

    start = listen = persist = _decorator  # type: ignore[assignment]
    CREWAI_FLOW = False

STAGES = ("extractor", "dependency_analyst", "closing_coordinator")


def flow_id_for(txn_id: str) -> str:
    return f"wf-{txn_id}"


class ReviewState(BaseModel):
    id: str = ""
    txn_id: str = ""
    drafts: dict[str, str] = {}
    done: list[str] = []


class JsonDirPersistence(FlowPersistence):
    """One JSON document per flow id. Small, inspectable, survives a restart."""

    persistence_type: str = "json_dir"
    directory: Path = Path(".")

    def __init__(self, directory: Path | str) -> None:
        super().__init__(persistence_type="json_dir", directory=Path(directory))
        self.init_db()

    def init_db(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, flow_uuid: str) -> Path:
        return self.directory / f"{flow_uuid}.json"

    def save_state(self, flow_uuid: str, method_name: str,
                   state_data: dict[str, Any] | BaseModel) -> None:
        payload = state_data.model_dump() if isinstance(state_data, BaseModel) else state_data
        self._path(flow_uuid).write_text(json.dumps(
            {"flow_uuid": flow_uuid, "method": method_name, "state": payload},
            indent=2, sort_keys=True,
        ) + "\n", encoding="utf-8")

    def load_state(self, flow_uuid: str) -> dict[str, Any] | None:
        path = self._path(flow_uuid)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8")).get("state")


def _draft(role: str, txn_id: str) -> str:
    """One agent brief through the shared gateway (stub or live)."""
    from ..config import load_settings
    from ..llm.client import get_llm
    from .runner import invoke

    settings = load_settings()
    call = invoke(role, f"Draft the {role} summary for {txn_id}", {"items": []},
                  get_llm(settings), settings=settings)
    return call.payload.get("rationale", "")


@persist()
class DraftFlow(Flow[ReviewState]):
    @start()
    def extractor(self):
        if "extractor" in self.state.done:
            log.info("extractor draft restored from disk")
            return self.state.drafts.get("extractor")
        self.state.drafts["extractor"] = _draft("extractor", self.state.txn_id)
        self.state.done.append("extractor")

    @listen(extractor)
    def dependency_analyst(self):
        if "dependency_analyst" in self.state.done:
            log.info("dependency_analyst draft restored from disk")
            return self.state.drafts.get("dependency_analyst")
        self.state.drafts["dependency_analyst"] = _draft("dependency_analyst", self.state.txn_id)
        self.state.done.append("dependency_analyst")

    @listen(dependency_analyst)
    def closing_coordinator(self):
        if "closing_coordinator" in self.state.done:
            log.info("closing_coordinator draft restored from disk")
            return self.state.drafts.get("closing_coordinator")
        self.state.drafts["closing_coordinator"] = _draft("closing_coordinator", self.state.txn_id)
        self.state.done.append("closing_coordinator")


def build_flow(directory: Path | str, txn_id: str) -> "DraftFlow":
    """A flow wired to its persistence backend, not yet kicked off."""
    if not CREWAI_FLOW:
        raise RuntimeError("crewai is not installed: `uv pip install \"diagrid[crewai]\"`")
    flow = DraftFlow(state=ReviewState(id=flow_id_for(txn_id), txn_id=txn_id))
    flow.install_persistence(JsonDirPersistence(directory))
    return flow


def run_flow(txn_id: str, state_dir: Path | str | None = None):
    """Run or resume the draft flow for one transaction."""
    from ..config import load_settings

    settings = load_settings()
    settings.ensure_dirs()
    directory = Path(state_dir) if state_dir else Path(settings.state_dir) / "flows"
    flow = build_flow(directory, txn_id)
    flow.kickoff(inputs={"id": flow_id_for(txn_id)})
    return flow.state


def main(argv: list[str] | None = None) -> int:
    from ..config import configure_logging, load_settings, write_json
    from ..state_store import instance_for

    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--txn", required=True)
    args = parser.parse_args(argv)

    state = run_flow(args.txn)
    settings = load_settings()
    path = Path(settings.runs_dir) / instance_for(args.txn) / "crew-drafts.json"
    write_json(path, state.model_dump() if hasattr(state, "model_dump") else dict(state))
    for role in STAGES:
        print(f"{role:<20} {'restored' if role in state.done else 'missing'}")
    print(f"artifact: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
