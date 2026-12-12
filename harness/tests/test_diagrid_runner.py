"""The Diagrid runner: correct orchestration without a sidecar, honest failure with one missing.

The workflow itself is covered by tests/test_diagrid_workflow.py. What was never
tested is the runner that drives it - the call order against a Dapr runtime and
client, the ledger it reads back out of the journal, and what the CLI does when
`--runtime diagrid` is chosen but no runtime is reachable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.main as cli  # noqa: E402
from src.state_store import StateStore, instance_for  # noqa: E402
from src.workflow.context import Context  # noqa: E402
from src.workflow.durable_runner import DiagridNotConfigured, DiagridRunner  # noqa: E402
from src.workflow.steps import STEPS  # noqa: E402


class FakeRuntime:
    def __init__(self):
        self.calls: list = []

    def start(self):
        self.calls.append("start")

    def wait_for_worker_ready(self, timeout):
        self.calls.append(("wait_for_worker_ready", timeout))
        return True

    def shutdown(self):
        self.calls.append("shutdown")


class FakeState:
    def __init__(self, name="COMPLETED"):
        self.runtime_status = type("Status", (), {"name": name})()


class FakeClient:
    def __init__(self, state=None):
        self.calls: list = []
        self.state = state or FakeState()

    def schedule_new_workflow(self, *, workflow, input, instance_id):
        self.calls.append(("schedule", workflow, input, instance_id))
        return self.state

    def wait_for_workflow_completion(self, instance_id, timeout_in_seconds):
        self.calls.append(("wait", instance_id, timeout_in_seconds))
        return self.state


def _ctx(tmp_path, txn="txn_001"):
    fixture = {"transaction_id": txn}
    store = StateStore(tmp_path / "state")
    instance = instance_for(txn)
    store.ensure_run(instance, txn, )
    ctx = Context(settings=None, store=store, graph=None, fixture=fixture,
                  facts={"transaction": {"closing_date": "2026-03-02"}},
                  llm=None, instance_id=instance, run_id="20261211T150000Z",
                  auto_approve=True)
    return ctx, store, instance


def test_runs_the_workflow_in_order_and_shuts_the_runtime_down(tmp_path):
    ctx, store, instance = _ctx(tmp_path)
    runtime, client = FakeRuntime(), FakeClient()

    outcome = DiagridRunner(ctx, runtime=runtime, client=client, timeout=42).execute()

    assert runtime.calls == ["start", ("wait_for_worker_ready", 42.0), "shutdown"]
    assert client.calls == [
        ("schedule", "transaction_workflow",
         {"txn_id": "txn_001", "auto_approve": True}, instance),
        ("wait", instance, 42),
    ]
    assert outcome.status == "completed"


def test_shuts_the_runtime_down_even_when_the_workflow_times_out(tmp_path):
    ctx, _, _ = _ctx(tmp_path)
    runtime = FakeRuntime()

    class ExplodingClient(FakeClient):
        def wait_for_workflow_completion(self, instance_id, timeout_in_seconds):
            raise TimeoutError("no completion")

    with pytest.raises(TimeoutError):
        DiagridRunner(ctx, runtime=runtime, client=ExplodingClient()).execute()

    assert runtime.calls[-1] == "shutdown"


def test_ledger_is_read_back_from_the_journal(tmp_path):
    ctx, store, instance = _ctx(tmp_path)
    for idx, step in enumerate(STEPS[:3]):
        store.start_step(instance, idx, step.name)
        store.complete_step(instance, step.name, {"ok": True}, llm_calls=idx)

    outcome = DiagridRunner(ctx, runtime=FakeRuntime(), client=FakeClient()).execute()

    assert [e["name"] for e in outcome.ledger] == [s.name for s in STEPS[:3]]
    assert [e["status"] for e in outcome.ledger] == ["executed"] * 3
    assert outcome.totals["llm_calls"] == 3


def test_a_step_that_ran_twice_is_marked_re_executed(tmp_path):
    ctx, store, instance = _ctx(tmp_path)
    store.start_step(instance, 0, STEPS[0].name)
    store.complete_step(instance, STEPS[0].name, {"ok": True})
    store.start_step(instance, 0, STEPS[0].name)
    store.complete_step(instance, STEPS[0].name, {"ok": True})

    outcome = DiagridRunner(ctx, runtime=FakeRuntime(), client=FakeClient()).execute()

    assert outcome.ledger[0]["status"] == "re-executed"
    assert outcome.ledger[0]["attempts"] == 2


def test_a_running_workflow_is_reported_as_paused_not_completed(tmp_path):
    ctx, store, instance = _ctx(tmp_path)
    store.start_step(instance, 0, STEPS[0].name)

    outcome = DiagridRunner(ctx, runtime=FakeRuntime(),
                            client=FakeClient(FakeState("RUNNING"))).execute()

    assert outcome.status == "paused"
    assert outcome.ledger[0]["status"] == "running"


def test_without_a_runtime_it_refuses_instead_of_pretending(tmp_path, monkeypatch):
    ctx, _, _ = _ctx(tmp_path)
    import src.workflow.diagrid_workflow as diagrid_workflow

    monkeypatch.setattr(diagrid_workflow, "DAPR_AVAILABLE", False)

    with pytest.raises(DiagridNotConfigured):
        DiagridRunner(ctx)._open_runtime()


def test_cli_says_so_and_exits_5_when_no_runtime_is_reachable(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "DiagridRunner", _UnreachableRunner)

    code = cli.main(["run", "--txn", "txn_001", "--auto-approve", "--runtime", "diagrid"])

    assert code == 5
    assert "diagrid runtime unavailable" in capsys.readouterr().err


def test_cli_writes_the_runner_name_and_trace_report_into_the_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("GRAPH_BACKEND", "memory")
    monkeypatch.delenv("NASIKO_TRACE_URL", raising=False)

    code = cli.main(["run", "--txn", "txn_001", "--auto-approve"])

    assert code == 0
    artifact = next((tmp_path / "runs").rglob("run-*.json"))
    import json
    body = json.loads(artifact.read_text())
    assert body["runner"] == "local-checkpoint"
    assert body["trace"]["exporter"] == "local-artifact-only"
    assert body["trace"]["exported"] is False


class _UnreachableRunner(DiagridRunner):
    def execute(self):
        raise DiagridNotConfigured("no sidecar")


def test_a_rejected_approval_is_reported_as_rejected(tmp_path):
    """The workflow itself only returns COMPLETED; the journal holds the decision."""
    ctx, store, instance = _ctx(tmp_path)
    store.ensure_run(instance, "txn_001")
    store.start_step(instance, 3, "await_approval")
    store.complete_step(instance, "await_approval",
                        {"request": {"open_risks": []}, "decision": "rejected",
                         "approver": "reviewer", "note": "roof is not fixed"})
    ctx.auto_approve = False

    outcome = DiagridRunner(ctx, runtime=FakeRuntime(), client=FakeClient(),
                            timeout=42).execute()

    assert outcome.status == "rejected"
    assert ctx.results["await_approval"]["decision"] == "rejected"
