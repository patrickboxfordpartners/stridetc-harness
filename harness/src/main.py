"""Command line: run, approve, status, inspect-graph.

    python -m src.main run --txn txn_001
    python -m src.main approve --txn txn_001 --decision approved --note "..."
    python -m src.main status --txn txn_001
    python -m src.main inspect-graph --txn txn_001 [--cypher "MATCH ..."]

Exit codes: 0 completed, 3 paused for approval, 4 rejected, 5 setup error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import configure_logging, load_settings, write_json
from .graph import queries
from .graph.client import open_graph
from .llm.client import get_llm
from .state_store import StateStore, instance_for
from .tools.extract import extract, load_fixture
from .trace import export_trace
from .workflow.context import Context
from .workflow.durable_runner import DiagridNotConfigured, DiagridRunner, LocalCheckpointRunner

log = logging.getLogger("stridetc_harness")


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _next_artifact(settings, instance: str, run_id: str) -> Path:
    directory = Path(settings.runs_dir) / instance
    directory.mkdir(parents=True, exist_ok=True)
    seq = len(list(directory.glob("run-*.json"))) + 1
    return directory / f"run-{seq:02d}-{run_id}.json"


def _bootstrap(settings, txn: str):
    fixture = load_fixture(settings.fixtures_dir, txn)
    facts = extract(fixture)
    store = StateStore(settings.state_dir)
    instance = instance_for(txn)
    try:
        store.lock_instance(instance)
    except InstanceLocked as exc:
        store.close()
        raise SystemExit(f"{instance}: {exc}") from exc
    return fixture, facts, store, instance


def cmd_run(args) -> int:
    settings = load_settings()
    settings.ensure_dirs()
    fixture, facts, store, instance = _bootstrap(settings, args.txn)
    graph = open_graph(settings, instance)
    llm = get_llm(settings)
    run_id = _run_id()

    store.ensure_run(instance, args.txn)
    store.set_status(instance, "running")
    store.event(instance, run_id, "run_started", {
        "auto_approve": args.auto_approve,
        "crash_at_step": args.crash_at_step,
        "crash_mode": args.crash_mode,
    })

    runtime_choice = getattr(args, "runtime", "local") or "local"
    if runtime_choice == "diagrid":
        store.event(instance, run_id, "runtime_selected", {"runtime": "diagrid"})
    elif settings.dapr_host:
        log.warning("DAPR_HOST is set; pass --runtime diagrid to run on it. "
                    "Using the local checkpoint runner")

    ctx = Context(
        settings=settings, store=store, graph=graph, fixture=fixture, facts=facts,
        llm=llm, instance_id=instance, run_id=run_id, auto_approve=args.auto_approve,
    )
    if runtime_choice == "diagrid":
        try:
            runner = DiagridRunner(ctx)
            outcome = runner.execute()
        except DiagridNotConfigured as exc:
            print(f"diagrid runtime unavailable: {exc}", file=sys.stderr)
            store.set_status(instance, "failed")
            graph.close()
            store.close()
            return 5
    else:
        runner = LocalCheckpointRunner(ctx, crash_at=args.crash_at_step,
                                       crash_mode=args.crash_mode)
        outcome = runner.execute()
    graph_snap = graph.snapshot()
    graph_hash = hashlib.sha256(json.dumps(graph_snap, sort_keys=True).encode()).hexdigest()
    summary = queries.summary(graph_snap)

    if outcome.status == "paused":
        store.set_status(instance, "paused")
    elif ctx.result("await_approval", "decision") == "rejected":
        store.set_status(instance, "rejected")
    else:
        store.set_status(instance, "completed")

    store.event(instance, run_id, f"run_{outcome.status}", {"totals": outcome.totals})
    events = store.events(instance)
    trace_block = {
        "trace_id": run_id,
        "instance_id": instance,
        "transaction_id": args.txn,
        "status": outcome.status,
        "events": events[-40:],
        "retried_steps": [entry["name"] for entry in outcome.ledger
                          if entry.get("attempts", 1) > 1],
        "failed_steps": [entry["name"] for entry in outcome.ledger
                         if entry.get("status") == "awaiting"],
    }
    trace_report = export_trace(trace_block)
    artifact = {
        "run_id": run_id,
        "instance_id": instance,
        "transaction_id": args.txn,
        "status": outcome.status,
        "runtime": settings.describe(),
        "runner": runner.name,
        "graph_backend": graph.backend,
        "steps": outcome.ledger,
        "totals": outcome.totals,
        "graph": {**graph.stats(), "hash": graph_hash, "summary": summary},
        "approval": store.approval(instance),
        "closing_date": facts["transaction"]["closing_date"],
        "trace": {**trace_block, "exporter": trace_report["exporter"],
                  "exported": trace_report["delivered"],
                  "export_error": trace_report["error"]},
    }
    path = _next_artifact(settings, instance, run_id)
    write_json(path, artifact)
    graph.close()
    store.close()

    print(f"run {run_id} on {instance}: {outcome.status}")
    for entry in outcome.ledger:
        calls = entry.get("llm_calls", 0)
        print(f"  [{entry['idx']}] {entry['name']:<20} {entry['status']:<12} model calls: {calls}")
    print(f"  totals: {outcome.totals}")
    print(f"  graph: {summary['nodes']} nodes, {summary['edges']} edges, "
          f"{summary['open_risks']} open risk(s), backend={graph.backend}")
    print(f"  artifact: {path}")

    if outcome.status == "paused":
        print("\nNeeds a human decision:")
        for risk in (outcome.ledger[-1].get("request") or {}).get("risks", []):
            print(f"  - {risk['severity']:<8} {risk['code']}: {risk['title']}")
        print("\n  " + (outcome.ledger[-1].get("request") or {}).get("how_to_approve", ""))
        return 3
    if ctx.result("await_approval", "decision") == "rejected":
        print("\nDecision recorded: rejected. No clearance issued, no tasks planned.")
        return 4
    return 0


def cmd_approve(args) -> int:
    settings = load_settings()
    store = StateStore(settings.state_dir)
    instance = instance_for(args.txn)
    run = store.run(instance)
    if not run:
        print(f"no run for {args.txn} ({instance}); run it first", file=sys.stderr)
        store.close()
        return 5
    step = store.steps(instance).get("await_approval")
    if not step or step["status"] != "awaiting":
        print(f"{instance} is not waiting for approval (status={run['status']}, "
              f"await_approval={step['status'] if step else 'never reached'})", file=sys.stderr)
        store.close()
        return 5
    store.record_approval(instance, args.decision, args.approver, args.note)
    store.event(instance, _run_id(), "approval_recorded", {
        "decision": args.decision, "approver": args.approver,
    })
    request = json.loads(step["result"] or "{}")
    print(f"recorded {args.decision} for {instance} by {args.approver}")
    if args.decision == "rejected":
        print("resume with: python -m src.main run --txn " + args.txn)
        store.close()
        return 0
    for risk in request.get("risks", []):
        print(f"  approved over: {risk['severity']:<8} {risk['code']}")
    print("resume with: python -m src.main run --txn " + args.txn)
    store.close()
    return 0


def cmd_status(args) -> int:
    settings = load_settings()
    store = StateStore(settings.state_dir)
    txn_list = [args.txn] if args.txn else store.transactions()
    if not txn_list:
        print("no runs yet")
        return 0
    for txn in txn_list:
        instance = instance_for(txn)
        run = store.run(instance)
        if not run:
            print(f"{txn}: no run")
            continue
        print(f"{instance}: {run['status']}  model calls so far: {run['llm_calls']}  "
              f"updated {run['updated_at']}")
        for name, row in store.steps(instance).items():
            print(f"  {name:<20} {row['status']:<10} attempts={row['attempts']} "
                  f"calls={row['llm_calls']}")
        approval = store.approval(instance)
        if approval:
            print(f"  approval: {approval['decision']} by {approval['approver']} "
                  f"({approval['decided_at']})")
    store.close()
    return 0


def cmd_inspect(args) -> int:
    settings = load_settings()
    instance = instance_for(args.txn)
    graph = open_graph(settings, instance)
    if args.cypher:
        if graph.backend not in ("neo4j", "relate"):
            print("--cypher needs a Cypher backend (GRAPH_BACKEND=neo4j with NEO4J_URI, "
                  "or GRAPH_BACKEND=relate)", file=sys.stderr)
            return 5
        for row in graph.cypher(args.cypher):
            print(json.dumps(row, default=str, sort_keys=True))
        graph.close()
        return 0
    snapshot = graph.snapshot()
    print(json.dumps({"backend": graph.backend, **queries.summary(snapshot)}, indent=2,
                      sort_keys=True))
    graph.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stridetc-harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run or resume a transaction workflow")
    run.add_argument("--txn", required=True)
    run.add_argument("--auto-approve", action="store_true",
                     help="record the approval without a human, for tests and demos")
    run.add_argument("--crash-at-step", type=int, default=None,
                     help="SIGKILL the process around this step index")
    run.add_argument("--crash-mode", choices=("before", "after"), default="after",
                     help="after: once the step's writes are done but before its result is journaled")
    run.add_argument("--runtime", choices=("local", "diagrid"), default="local",
                     help="local: SQLite journal (default). diagrid: the same six steps as a "
                          "Dapr workflow on a running Dapr/Diagrid runtime")
    run.set_defaults(func=cmd_run)

    approve = sub.add_parser("approve", help="record a human decision for a paused run")
    approve.add_argument("--txn", required=True)
    approve.add_argument("--decision", choices=("approved", "rejected"), required=True)
    approve.add_argument("--approver", default="human")
    approve.add_argument("--note", default="")
    approve.set_defaults(func=cmd_approve)

    status = sub.add_parser("status", help="show journal and approval state")
    status.add_argument("--txn", default=None)
    status.set_defaults(func=cmd_status)

    inspect = sub.add_parser("inspect-graph", help="print the graph summary, or run Cypher")
    inspect.add_argument("--txn", required=True)
    inspect.add_argument("--cypher", default=None)
    inspect.set_defaults(func=cmd_inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
