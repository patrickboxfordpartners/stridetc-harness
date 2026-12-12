"""Run one step as a self-contained unit.

A durable activity cannot hold Python objects between calls: it is invoked with
plain data, does its work and returns JSON. This module is that boundary — it
reopens the journal, replays what is already recorded into the context, runs the
named step, and closes everything. The local runner uses the same step functions
in-process; the Diagrid workflow calls this through an activity.

Idempotency does not depend on which one ran: every graph write is a MERGE on a
natural key, and prior step results come from the journal either way.
"""

from __future__ import annotations

import json

from ..config import load_settings
from ..graph.client import open_graph
from ..llm.client import get_llm
from ..state_store import StateStore, instance_for
from ..tools.extract import extract, load_fixture
from .context import Context, PauseForApproval
from .steps import STEPS

STEP_BY_NAME = {step.name: step for step in STEPS}


def load_results(store, instance_id: str) -> dict:
    return {
        name: json.loads(row["result"] or "{}")
        for name, row in store.steps(instance_id).items()
        if row["status"] == "completed"
    }


def run_step(step_name: str, txn_id: str, auto_approve: bool = False,
             run_id: str = "activity") -> dict:
    """Execute one step and return {"result", "usage"}, or {"pause", "request"}."""
    if step_name not in STEP_BY_NAME:
        raise KeyError(f"unknown step {step_name!r}")

    settings = load_settings()
    settings.ensure_dirs()
    fixture = load_fixture(settings.fixtures_dir, txn_id)
    facts = extract(fixture)
    instance = instance_for(txn_id)
    store = StateStore(settings.state_dir)
    store.ensure_run(instance, txn_id)

    # A completed step is replayed from the journal, never re-executed: that is the
    # whole point of the activity boundary, and it is what keeps model calls at zero
    # when the runtime retries an activity it already committed.
    existing = store.steps(instance).get(step_name)
    if existing and existing["status"] == "completed":
        store.close()
        return {
            "result": json.loads(existing["result"] or "{}"),
            "usage": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0},
            "replayed": True,
        }

    graph = open_graph(settings, instance)

    idx = [s.name for s in STEPS].index(step_name)
    store.start_step(instance, idx, step_name)
    try:
        ctx = Context(
            settings=settings, store=store, graph=graph, fixture=fixture, facts=facts,
            llm=get_llm(settings), instance_id=instance, run_id=run_id,
            auto_approve=auto_approve, results=load_results(store, instance),
        )
        ctx.current_step = step_name

        try:
            result = STEP_BY_NAME[step_name].run(ctx)
        except PauseForApproval as pause:
            store.mark_awaiting(instance, step_name, pause.request)
            return {"pause": True, "request": pause.request}

        usage = ctx.usage.get(step_name, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        store.complete_step(instance, step_name, result,
                            prompt_tokens=usage["prompt_tokens"],
                            completion_tokens=usage["completion_tokens"],
                            llm_calls=usage["calls"])
        store.add_llm_calls(instance, usage["calls"])
        return {"result": result, "usage": usage}
    finally:
        # A model error, an unparseable reply or a graph failure lands here too:
        # the Dapr worker is long-lived, so its connections cannot wait on the GC.
        graph.close()
        store.close()
