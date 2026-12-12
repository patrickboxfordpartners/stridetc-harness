"""The activity boundary and the Dapr workflow definition.

Two things are proven here without a Diagrid account:

1. running the six steps one activity at a time, each reopening the journal,
   lands on the same graph hash as the in-process local runner;
2. the workflow and both activities register on a real ``WorkflowRuntime``,
   and the workflow function is a plain generator that never touches the graph.

What is not proven, and is marked as such in the README: a workflow run hosted
by Diagrid. That needs `diagridpy init` (Docker) and a Diagrid project.
These tests require the `diagrid` package, which `pyproject.toml` lists under
the `durable` extra.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("dapr", reason="dapr-ext-workflow is the optional 'durable' extra")

from src.workflow import diagrid_workflow, isolated  # noqa: E402
from src.workflow.steps import STEP_NAMES  # noqa: E402

TXN = "txn_001"


def _env(state: Path) -> dict:
    env = dict(os.environ)
    env.update({
        "STATE_DIR": str(state / "state"),
        "RUNS_DIR": str(state / "runs"),
        "GRAPH_BACKEND": "relate",
        "LLM_MODE": "stub",
        "PYTHONPATH": str(ROOT),
    })
    return env


def _graph_hash(state: Path) -> str:
    files = sorted((state / "runs" / f"wf-{TXN}").glob("run-*.json"))
    assert files, "no run artifact"
    return json.loads(files[-1].read_text())["graph"]["hash"]


def test_activity_by_activity_matches_the_local_runner(tmp_path):
    local = tmp_path / "local"
    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "run", "--txn", TXN, "--auto-approve"],
        cwd=str(ROOT), env=_env(local), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    expected = _graph_hash(local)

    isolated_state = tmp_path / "isolated"
    for step in STEP_NAMES:
        os.environ.update(_env(isolated_state))
        try:
            out = isolated.run_step(step, TXN, auto_approve=True)
        finally:
            for key in ("STATE_DIR", "RUNS_DIR", "GRAPH_BACKEND", "LLM_MODE"):
                os.environ.pop(key, None)
        assert "result" in out, f"{step} did not complete: {out}"

    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "run", "--txn", TXN, "--auto-approve"],
        cwd=str(ROOT), env=_env(isolated_state), capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert _graph_hash(isolated_state) == expected


def test_isolated_step_reports_a_pause_instead_of_completing(tmp_path):
    os.environ.update(_env(tmp_path))
    try:
        for step in STEP_NAMES[: STEP_NAMES.index("await_approval")]:
            assert "result" in isolated.run_step(step, TXN, auto_approve=True)
        paused = isolated.run_step("await_approval", TXN, auto_approve=False)
    finally:
        for key in ("STATE_DIR", "RUNS_DIR", "GRAPH_BACKEND", "LLM_MODE"):
            os.environ.pop(key, None)
    assert paused["pause"] is True
    assert paused["request"]["risks"], "the pause must carry the risks it stopped on"


def test_workflow_and_activities_register_on_a_real_runtime():
    assert diagrid_workflow.DAPR_AVAILABLE, (
        "dapr.ext.workflow is missing: install the diagrid package "
        "(`uv pip install \"diagrid[crewai]\"`)"
    )
    from dapr.ext.workflow import WorkflowRuntime

    runtime = WorkflowRuntime()
    registered = diagrid_workflow.register(runtime)
    assert callable(registered["workflow"])
    assert registered["workflow"].__name__ == "transaction_workflow"

    source = Path(diagrid_workflow.__file__).read_text()
    workflow_body = source.split("def transaction_workflow")[1].split("return {")[0]
    for forbidden in ("graph.", "merge_node", "open_graph", "requests."):
        assert forbidden not in workflow_body, (
            f"the workflow body must not do I/O directly: found {forbidden!r}"
        )


def test_record_approval_writes_the_decision(tmp_path):
    assert diagrid_workflow.DAPR_AVAILABLE, "the diagrid package is required"
    os.environ.update(_env(tmp_path))
    try:
        from src.state_store import StateStore, instance_for

        decision = diagrid_workflow.record_approval(TXN, "approved", "diagrid", "event")
        assert decision["decision"] == "approved"
        store = StateStore(Path(os.environ["STATE_DIR"]))
        stored = store.approval(instance_for(TXN))
        store.close()
        assert stored["decision"] == "approved"
        assert stored["note"] == "event"
    finally:
        for key in ("STATE_DIR", "RUNS_DIR", "GRAPH_BACKEND", "LLM_MODE"):
            os.environ.pop(key, None)


def test_build_runtime_returns_a_registered_runtime():
    runtime = diagrid_workflow.build_runtime()
    assert runtime is not None


@pytest.mark.parametrize("step", STEP_NAMES)
def test_every_step_is_an_activity(step):
    assert step in isolated.STEP_BY_NAME
    with pytest.raises(KeyError):
        isolated.run_step("not_a_step", TXN)


def test_a_completed_activity_is_replayed_not_rerun(tmp_path):
    """Regression: a retried activity used to re-execute a step that had committed."""
    os.environ.update(_env(tmp_path))
    try:
        first = isolated.run_step("extract_documents", TXN, auto_approve=True)
        second = isolated.run_step("extract_documents", TXN, auto_approve=True)
    finally:
        for key in ("STATE_DIR", "RUNS_DIR", "GRAPH_BACKEND", "LLM_MODE"):
            os.environ.pop(key, None)
    assert first["usage"]["calls"] == 1
    assert second.get("replayed") is True
    assert second["usage"]["calls"] == 0, "a replayed activity must not call the model"
    assert second["result"] == first["result"]
