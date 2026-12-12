"""CrewAI Flow persistence, with the model call stubbed out.

What is measured is the persistence contract: a second flow instance with the
same flow id (`wf-<txn>`) must restore the drafts and make **zero** further stage
calls. Verified against crewai 1.15.52.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("crewai", reason="crewai is an optional dependency (uv pip install 'diagrid[crewai]')")

flow_mod = __import__("src.crew.flow", fromlist=["flow"])

assert flow_mod.CREWAI_FLOW, (
    "crewai is installed but the Flow is unavailable: check the pydantic version"
)

STAGES = ["extractor", "dependency_analyst", "closing_coordinator"]


@pytest.fixture
def counted(monkeypatch):
    calls: list[str] = []

    def fake_draft(role: str, txn_id: str) -> str:
        calls.append(role)
        return f"{role} draft for {txn_id}"

    monkeypatch.setattr(flow_mod, "_draft", fake_draft)
    return calls


def _kickoff(directory: Path, txn: str = "txn_001"):
    flow = flow_mod.build_flow(directory, txn)
    flow.kickoff(inputs={"id": flow_mod.flow_id_for(txn)})
    return flow


def test_first_pass_calls_every_stage(counted, tmp_path):
    flow = _kickoff(tmp_path)
    assert counted == STAGES
    assert flow.state.done == STAGES
    saved = json.loads((tmp_path / "wf-txn_001.json").read_text())["state"]
    assert saved["done"] == STAGES
    assert set(saved["drafts"]) == set(STAGES)


def test_second_instance_restores_and_makes_no_calls(counted, tmp_path):
    _kickoff(tmp_path)
    assert counted == STAGES

    resumed = _kickoff(tmp_path)
    assert counted == STAGES, "the resumed flow re-asked the model"
    assert resumed.state.done == STAGES
    assert resumed.state.drafts["extractor"].startswith("extractor draft")


def test_partial_state_resumes_only_the_missing_stages(counted, tmp_path):
    backend = flow_mod.JsonDirPersistence(tmp_path)
    backend.save_state("wf-txn_001", "extractor", {
        "id": "wf-txn_001", "txn_id": "txn_001",
        "drafts": {"extractor": "already done"}, "done": ["extractor"],
    })

    resumed = _kickoff(tmp_path)
    assert counted == ["dependency_analyst", "closing_coordinator"]
    assert resumed.state.drafts["extractor"] == "already done"
    assert resumed.state.done == STAGES


def test_persistence_is_scoped_per_transaction(counted, tmp_path):
    _kickoff(tmp_path, "txn_001")
    counted.clear()
    _kickoff(tmp_path, "txn_002")
    assert counted == STAGES, "a different transaction must not inherit drafts"
    assert (tmp_path / "wf-txn_001.json").is_file()
    assert (tmp_path / "wf-txn_002.json").is_file()
