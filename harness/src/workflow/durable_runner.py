"""Durable execution.

``LocalCheckpointRunner`` journals every step's result in SQLite before moving
on, and replays completed steps from that journal instead of re-running them.
A step that was interrupted (its journal row still says ``running``) is
re-executed, and its MERGE-only writes make that safe.

``DiagridRunner`` drives the same six steps through a Dapr workflow on the
runtime, when one is available; without a sidecar it raises
``DiagridNotConfigured`` rather than pretending.
"""

from __future__ import annotations

import json
import logging
import os
import signal
from dataclasses import dataclass, field

from .context import Context, PauseForApproval, empty_usage
from .steps import STEPS

log = logging.getLogger(__name__)


class DiagridNotConfigured(RuntimeError):
    pass


@dataclass
class RunOutcome:
    status: str            # completed | paused
    run_id: str
    ledger: list = field(default_factory=list)
    totals: dict = field(default_factory=dict)


def _totals(ledger: list) -> dict:
    return {
        "steps_executed": sum(1 for e in ledger if e["status"] == "executed"),
        "steps_re_executed": sum(1 for e in ledger if e["status"] == "re-executed"),
        "steps_replayed": sum(1 for e in ledger if e["status"] == "replayed"),
        "llm_calls": sum(e.get("llm_calls", 0) for e in ledger),
        "prompt_tokens": sum(e.get("prompt_tokens", 0) for e in ledger),
        "completion_tokens": sum(e.get("completion_tokens", 0) for e in ledger),
    }


class LocalCheckpointRunner:
    name = "local-checkpoint"

    def __init__(self, ctx: Context, steps=STEPS, crash_at: int | None = None,
                 crash_mode: str = "after") -> None:
        self.ctx = ctx
        self.steps = steps
        self.crash_at = crash_at
        self.crash_mode = crash_mode

    def execute(self) -> RunOutcome:
        ctx = self.ctx
        store = ctx.store
        instance = ctx.instance_id
        ledger: list[dict] = []

        for idx, step in enumerate(self.steps):
            row = store.steps(instance).get(step.name)

            if row and row["status"] == "completed":
                ctx.results[step.name] = json.loads(row["result"] or "{}")
                ledger.append({
                    "idx": idx, "name": step.name, "status": "replayed",
                    "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "attempts": row["attempts"],
                })
                log.info("step %d %-20s replayed from journal (0 model calls)", idx, step.name)
                continue

            interrupted = bool(row and row["status"] in ("running", "awaiting"))
            attempts = store.start_step(instance, idx, step.name)
            ctx.current_step = step.name

            if self.crash_at == idx and self.crash_mode == "before":
                self._crash(instance, idx, step.name, "before")

            try:
                result = step.run(ctx)
            except PauseForApproval as pause:
                store.mark_awaiting(instance, step.name, pause.request)
                ledger.append({"idx": idx, "name": step.name, "status": "awaiting",
                               "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                               "attempts": attempts, "request": pause.request})
                log.info("step %d %-20s paused for human approval", idx, step.name)
                return RunOutcome(status="paused", run_id=ctx.run_id, ledger=ledger,
                                  totals=_totals(ledger))

            if self.crash_at == idx and self.crash_mode == "after":
                self._crash(instance, idx, step.name, "after")

            usage = ctx.usage.pop(step.name, empty_usage())
            store.complete_step(instance, step.name, result,
                                prompt_tokens=usage["prompt_tokens"],
                                completion_tokens=usage["completion_tokens"],
                                llm_calls=usage["calls"])
            store.add_llm_calls(instance, usage["calls"])
            ctx.results[step.name] = result
            status = "re-executed" if interrupted else "executed"
            ledger.append({
                "idx": idx, "name": step.name, "status": status,
                "llm_calls": usage["calls"],
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "gateways": usage.get("gateways", []),
                "attempts": attempts,
            })
            log.info("step %d %-20s %s (%d model call(s))", idx, step.name, status, usage["calls"])

        return RunOutcome(status="completed", run_id=ctx.run_id, ledger=ledger,
                          totals=_totals(ledger))

    def _crash(self, instance: str, idx: int, step_name: str, mode: str) -> None:
        self.ctx.store.event(instance, self.ctx.run_id, "crash_injected",
                             {"step_idx": idx, "step": step_name, "mode": mode})
        log.warning("CRASH injected: step %d %s (%s) -- SIGKILL", idx, step_name, mode)
        os.kill(os.getpid(), signal.SIGKILL)


class DiagridRunner:
    """Runs the six steps as a Dapr workflow on a Dapr-compatible runtime.

    The orchestrator and the client are injected, so the routing can be tested
    without a sidecar; in production they are built from ``dapr.ext.workflow``.
    The journal is still the source of truth for the ledger: the workflow
    sequences, the activities write, and the artifact is read back from SQLite.
    """

    name = "diagrid"

    WORKFLOW = "transaction_workflow"

    def __init__(self, ctx: Context, *, runtime=None, client=None,
                 timeout: float = 300.0) -> None:
        self.ctx = ctx
        self._runtime = runtime
        self._client = client
        self.timeout = timeout

    def _open_runtime(self):
        try:
            from .diagrid_workflow import DAPR_AVAILABLE, build_runtime
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise DiagridNotConfigured(f"Diagrid runtime import failed: {exc}") from exc
        if not DAPR_AVAILABLE:
            raise DiagridNotConfigured(
                "The Diagrid runner needs the dapr-ext-workflow package and a Dapr "
                "runtime (DAPR_HOST). Journaled steps still work: run without "
                "--runtime diagrid."
            )
        return build_runtime()

    def _open_client(self):
        try:
            from dapr.ext.workflow import DaprWorkflowClient
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise DiagridNotConfigured(f"Dapr workflow client unavailable: {exc}") from exc
        return DaprWorkflowClient()

    def execute(self) -> RunOutcome:
        ctx = self.ctx
        runtime = self._runtime or self._open_runtime()
        client = self._client or self._open_client()
        transaction_id = (ctx.fixture or {}).get("transaction_id", "")

        runtime.start()
        try:
            runtime.wait_for_worker_ready(self.timeout)
            client.schedule_new_workflow(
                workflow=self.WORKFLOW,
                input={"txn_id": transaction_id, "auto_approve": bool(ctx.auto_approve)},
                instance_id=ctx.instance_id,
            )
            state = client.wait_for_workflow_completion(
                ctx.instance_id, timeout_in_seconds=int(self.timeout),
            )
        finally:
            runtime.shutdown()

        status = self._status(state)
        ledger = self._ledger_from_journal()
        # The workflow returns a status, not the step results: the journal is the
        # record of what each step produced, so restore it before status is read.
        self._restore_results()
        if ctx.result("await_approval", "decision") == "rejected":
            status = "rejected"
        log.info("diagrid workflow %s finished: %s", ctx.instance_id, status)
        return RunOutcome(status=status, run_id=ctx.run_id, ledger=ledger,
                          totals=_totals(ledger))

    def _restore_results(self) -> None:
        store = getattr(self.ctx, "store", None)
        if store is not None:
            for name, row in store.steps(self.ctx.instance_id).items():
                if row["status"] == "completed":
                    self.ctx.results[name] = json.loads(row["result"] or "{}")
            return

        from ..state_store import StateStore  # noqa: PLC0415 - avoids an import cycle

        store = StateStore(self.ctx.settings.state_dir)
        try:
            for name, row in store.steps(self.ctx.instance_id).items():
                if row["status"] == "completed":
                    self.ctx.results[name] = json.loads(row["result"] or "{}")
        finally:
            store.close()

    @staticmethod
    def _status(state) -> str:
        raw = getattr(getattr(state, "runtime_status", None), "name", None)
        name = (raw or getattr(state, "runtime_status", "") or "").upper()
        if name in ("FAILED", "TERMINATED"):
            raise RuntimeError(f"diagrid workflow ended {name.lower()}")
        if name in ("", "RUNNING", "PENDING", "SUSPENDED", "STALLED"):
            return "paused"
        return "completed"

    def _ledger_from_journal(self) -> list[dict]:
        rows = self.ctx.store.steps(self.ctx.instance_id)
        ledger: list[dict] = []
        for idx, step in enumerate(STEPS):
            row = rows.get(step.name)
            if not row:
                continue
            if row["status"] == "completed":
                status = "re-executed" if row["attempts"] > 1 else "executed"
            else:
                status = row["status"]
            entry = {
                "idx": idx, "name": step.name, "status": status,
                "llm_calls": row["llm_calls"], "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"], "attempts": row["attempts"],
            }
            ledger.append(entry)
        return ledger
