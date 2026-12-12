"""The same six steps as a Dapr workflow — the runtime the event judges.

Determinism rule, enforced by this split: the workflow function only sequences.
Every side effect (model call, graph write, journal write) happens inside an
activity, through ``run_step``, so replaying the workflow never repeats one.

    from src.workflow.diagrid_workflow import serve
    serve(port=5001)

That needs `diagrid[crewai]` installed and a Diagrid/Dapr runtime to host it:
`diagridpy init` builds a local kind cluster (Docker required) and
`diagridpy deploy` pushes to a Diagrid project (account required). Neither is
present on this machine, so the module is importable and testable here, and
runnable only where that runtime exists.
"""

from __future__ import annotations

import logging

from .isolated import run_step
from .steps import STEP_NAMES

log = logging.getLogger(__name__)

APPROVAL_EVENT = "approval"

try:  # the runtime ships with the diagrid package; absent in a bare venv
    from dapr.ext.workflow import WorkflowRuntime  # noqa: F401

    DAPR_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by the skip path of the tests
    WorkflowRuntime = None  # type: ignore[assignment]
    DAPR_AVAILABLE = False


def record_approval(txn_id: str, decision: str, approver: str = "diagrid",
                    note: str = "") -> dict:
    """Activity body: persist a human decision so a resumed run finds it."""
    from ..config import load_settings
    from ..state_store import StateStore, instance_for

    settings = load_settings()
    store = StateStore(settings.state_dir)
    instance = instance_for(txn_id)
    store.ensure_run(instance, txn_id)
    store.record_approval(instance, decision, approver, note)
    store.event(instance, "diagrid", "approval_recorded",
                {"decision": decision, "approver": approver})
    store.close()
    return {"decision": decision, "approver": approver}


def register(runtime) -> dict:
    """Register the activity and the workflow on a ``WorkflowRuntime``."""

    @runtime.activity(name="transaction_step")
    def transaction_step(activity_context, payload=None, **_kwargs) -> dict:
        # The runtime calls ``activity(context, input)`` with the input dict as the
        # single positional argument, whatever shape it was scheduled with.
        data = payload if isinstance(payload, dict) else {}
        return run_step(
            data.get("step"),
            data.get("txn") or data.get("txn_id"),
            auto_approve=bool(data.get("auto_approve", False)),
            run_id=data.get("run_id", "diagrid"),
        )

    @runtime.activity(name="record_approval")
    def record_approval_activity(activity_context, payload=None, **_kwargs) -> dict:
        data = payload if isinstance(payload, dict) else {}
        return record_approval(data.get("txn"), data.get("decision", "approved"),
                               data.get("approver", "diagrid"), data.get("note", ""))

    @runtime.workflow(name="transaction_workflow")
    def transaction_workflow(ctx, payload=None, **_kwargs):
        # Same convention as an activity: the start payload arrives as one dict.
        data = payload if isinstance(payload, dict) else {}
        if not isinstance(payload, dict) and payload is not None:
            data = {"txn_id": payload}
        txn_id = data.get("txn_id") or data.get("txn")
        auto_approve = bool(data.get("auto_approve", False))
        for step_name in STEP_NAMES:
            outcome = yield ctx.call_activity(
                "transaction_step",
                input={"step": step_name, "txn": txn_id, "auto_approve": auto_approve},
            )
            if isinstance(outcome, dict) and outcome.get("pause"):
                decision = yield ctx.wait_for_external_event(APPROVAL_EVENT)
                decision = decision or {"decision": "approved"}
                yield ctx.call_activity("record_approval", input={
                    "txn": txn_id,
                    "decision": decision.get("decision", "approved"),
                    "approver": decision.get("approver", "diagrid"),
                    "note": decision.get("note", ""),
                })
                # re-run the paused step; it now finds the decision and completes
                yield ctx.call_activity("transaction_step", input={
                    "step": step_name, "txn": txn_id, "auto_approve": True,
                })
        return {"txn": txn_id, "status": "completed"}

    return {"activity": transaction_step, "approval": record_approval_activity,
            "workflow": transaction_workflow}


def build_runtime(auto_approve: bool = False):
    """A started ``WorkflowRuntime`` with the workflow registered."""
    if not DAPR_AVAILABLE:
        raise RuntimeError(
            "dapr.ext.workflow is not installed. Install the Diagrid package "
            "(`uv pip install \"diagrid[crewai]\"`) and run this where a Dapr sidecar exists."
        )
    runtime = WorkflowRuntime()
    register(runtime)
    log.info("registered transaction_workflow and transaction_step")
    return runtime


def serve(port: int = 5001) -> None:  # pragma: no cover - needs a real runtime
    runtime = build_runtime()
    runtime.start()
    log.info("workflow runtime started; worker port %s", port)
    runtime.wait_for_worker_ready()
