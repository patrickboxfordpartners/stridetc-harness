"""The crash matrix.

For every step index N: run clean in one state directory, then in a second one
SIGKILL the process around step N, resume, and require that the graph is
byte-identical to the clean run, that completed steps were replayed rather than
repeated, and that no model call was made for a replayed step.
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

from src.workflow.steps import STEP_NAMES  # noqa: E402

TXN = "txn_001"


def _env(state: Path, backend: str = "relate") -> dict:
    env = dict(os.environ)
    env.update({
        "STATE_DIR": str(state / "state"),
        "RUNS_DIR": str(state / "runs"),
        "GRAPH_BACKEND": backend,
        "LLM_MODE": "stub",
        "PYTHONPATH": str(ROOT),
        "NO_COLOR": "1",
    })
    return env


def _run(state: Path, *args: str, backend: str = "relate") -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.main", *args],
        cwd=str(ROOT), env=_env(state, backend), capture_output=True, text=True, timeout=120,
    )


def _artifacts(state: Path) -> list[Path]:
    return sorted((state / "runs" / f"wf-{TXN}").glob("run-*.json"))


def _latest(state: Path) -> dict:
    files = _artifacts(state)
    assert files, f"no run artifact under {state}"
    return json.loads(files[-1].read_text())


def _steps(artifact: dict) -> dict[str, dict]:
    return {entry["name"]: entry for entry in artifact["steps"]}


@pytest.fixture(scope="module")
def clean(tmp_path_factory) -> dict:
    state = tmp_path_factory.mktemp("clean")
    proc = _run(state, "run", "--txn", TXN, "--auto-approve")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    artifact = _latest(state)
    assert artifact["status"] == "completed"
    return {"state": state, "artifact": artifact}


def test_clean_run_reaches_a_complete_graph(clean):
    artifact = clean["artifact"]
    summary = artifact["graph"]["summary"]
    assert summary["transactions"] == 1
    assert summary["documents"] == 3
    assert summary["contingencies"] >= 4
    assert summary["open_risks"] >= 5
    assert summary["decisions"] == 1
    assert summary["tasks"] == summary["contingencies"]
    assert len(summary["dependency_chain"]) >= 2
    assert summary["nodes"] == artifact["graph"]["nodes"]


@pytest.mark.parametrize("index", range(len(STEP_NAMES)))
def test_crash_at_every_step_resumes_to_the_same_graph(clean, tmp_path, index):
    baseline = clean["artifact"]
    crash = _run(tmp_path, "run", "--txn", TXN, "--auto-approve",
                 "--crash-at-step", str(index), "--crash-mode", "after")
    assert crash.returncode == -9, f"step {index} did not die by SIGKILL: {crash.stderr}"

    resume = _run(tmp_path, "run", "--txn", TXN, "--auto-approve")
    assert resume.returncode == 0, resume.stderr + resume.stdout
    resumed = _latest(tmp_path)

    assert resumed["graph"]["hash"] == baseline["graph"]["hash"], (
        f"graph differs after a crash at step {index} ({STEP_NAMES[index]})"
    )
    steps = _steps(resumed)
    for name in STEP_NAMES[:index]:
        assert steps[name]["status"] == "replayed", f"{name} should have been replayed"
        assert steps[name]["llm_calls"] == 0, f"{name} replayed but made a model call"
    assert steps[STEP_NAMES[index]]["status"] == "re-executed"
    for name in STEP_NAMES[index + 1:]:
        assert steps[name]["status"] == "executed"

    baseline_calls = _steps(baseline)
    expected_calls = sum(baseline_calls[n]["llm_calls"] for n in STEP_NAMES[index:])
    assert resumed["totals"]["llm_calls"] == expected_calls, (
        f"resume spent {resumed['totals']['llm_calls']} model calls, "
        f"expected only the {expected_calls} belonging to steps {index}+"
    )


def test_crash_before_a_step_also_resumes(clean, tmp_path):
    crash = _run(tmp_path, "run", "--txn", TXN, "--auto-approve",
                 "--crash-at-step", "1", "--crash-mode", "before")
    assert crash.returncode == -9
    resume = _run(tmp_path, "run", "--txn", TXN, "--auto-approve")
    assert resume.returncode == 0, resume.stderr
    assert _latest(tmp_path)["graph"]["hash"] == clean["artifact"]["graph"]["hash"]


def test_rerunning_a_finished_instance_writes_nothing(clean, tmp_path):
    """A second pass over a completed instance re-merges everything and creates nothing."""
    first = _run(tmp_path, "run", "--txn", TXN, "--auto-approve")
    assert first.returncode == 0
    hash_before = _latest(tmp_path)["graph"]["hash"]

    second = _run(tmp_path, "run", "--txn", TXN, "--auto-approve")
    assert second.returncode == 0, second.stderr
    artifact = _latest(tmp_path)
    assert artifact["totals"]["llm_calls"] == 0
    assert artifact["totals"]["steps_replayed"] == len(STEP_NAMES)
    assert artifact["graph"]["hash"] == hash_before
    assert artifact["graph"]["hash"] == clean["artifact"]["graph"]["hash"]


def test_sqlite_backend_matches_relate(clean, tmp_path):
    proc = _run(tmp_path, "run", "--txn", TXN, "--auto-approve", backend="sqlite")
    assert proc.returncode == 0, proc.stderr
    artifact = _latest(tmp_path)
    assert artifact["graph_backend"] == "sqlite"
    assert artifact["graph"]["hash"] == clean["artifact"]["graph"]["hash"]


def test_approval_gate_pauses_then_resumes(tmp_path):
    paused = _run(tmp_path, "run", "--txn", TXN)
    assert paused.returncode == 3, paused.stdout + paused.stderr
    assert "human decision" in paused.stdout.lower()

    status = _run(tmp_path, "status", "--txn", TXN)
    assert "awaiting" in status.stdout
    assert "paused" in status.stdout

    approved = _run(tmp_path, "approve", "--txn", TXN, "--decision", "approved",
                    "--note", "roof credit negotiated")
    assert approved.returncode == 0, approved.stderr
    assert "recorded approved" in approved.stdout

    resumed = _run(tmp_path, "run", "--txn", TXN)
    assert resumed.returncode == 0, resumed.stderr + resumed.stdout
    artifact = _latest(tmp_path)
    assert artifact["status"] == "completed"
    assert artifact["approval"]["decision"] == "approved"
    assert artifact["approval"]["note"] == "roof credit negotiated"
    assert artifact["graph"]["summary"]["decisions"] == 1


def test_rejection_stops_without_tasks(tmp_path):
    assert _run(tmp_path, "run", "--txn", TXN).returncode == 3
    assert _run(tmp_path, "approve", "--txn", TXN, "--decision", "rejected").returncode == 0
    resumed = _run(tmp_path, "run", "--txn", TXN)
    assert resumed.returncode == 4, resumed.stdout
    artifact = _latest(tmp_path)
    assert artifact["graph"]["summary"]["tasks"] == 0
    assert artifact["graph"]["summary"]["decisions"] == 1


def test_approve_without_a_paused_run_is_refused(tmp_path):
    _run(tmp_path, "run", "--txn", TXN, "--auto-approve")
    proc = _run(tmp_path, "approve", "--txn", TXN, "--decision", "approved")
    assert proc.returncode == 5
    assert "not waiting for approval" in proc.stderr


def test_artifact_carries_a_trace_worth_sending(tmp_path):
    """What an observability exporter needs: a trace id, the events, what retried."""
    _run(tmp_path, "run", "--txn", TXN, "--auto-approve",
         "--crash-at-step", "2", "--crash-mode", "after")
    assert _run(tmp_path, "run", "--txn", TXN, "--auto-approve").returncode == 0

    trace = _latest(tmp_path)["trace"]
    assert trace["trace_id"] == _latest(tmp_path)["run_id"]
    kinds = {event["kind"] for event in trace["events"]}
    assert "crash_injected" in kinds
    assert "run_started" in kinds
    assert trace["retried_steps"] == ["analyze_blockers"]
    assert trace["exporter"] == "local-artifact-only"


def test_secrets_never_reach_the_artifact(tmp_path):
    secret = "nasiko-" + "token-" + "should-not-appear-" + "1234567890"
    env = _env(tmp_path)
    env["NASIKO_API_KEY"] = secret
    proc = subprocess.run(
        [sys.executable, "-m", "src.main", "run", "--txn", TXN, "--auto-approve"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert secret not in proc.stdout + proc.stderr
    for path in _artifacts(tmp_path):
        assert secret not in path.read_text()
