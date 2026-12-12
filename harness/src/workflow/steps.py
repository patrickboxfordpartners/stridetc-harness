"""The six workflow steps.

Each step is plain code that calls one agent where a model is warranted, then
writes through MERGE on natural keys only. That is what lets an interrupted step
be re-executed: re-running it cannot create a second copy of any node or edge.
Nothing here reads the clock, a random number or the network outside the model
call, because the runner replays these functions' *results*, not their side
effects.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta

from ..graph import queries
from ..graph.schema import decision_id, severity_rank, task_id
from ..tools.extract import OWNER_BY_KIND
from ..crew.tasks import describe
from .context import Context, PauseForApproval

# Which contingency has to clear first. Referenced only when both ends exist.
DEPENDENCY_RULES = (("financing", "appraisal"), ("appraisal", "inspection"))


@dataclass
class Step:
    name: str
    run: callable
    agent: str = ""


def _closing_date(ctx: Context) -> str:
    return ctx.facts["transaction"].get("closing_date") or ""


def extract_documents(ctx: Context) -> dict:
    txn = ctx.facts["transaction"]
    ctx.graph.merge_node("Transaction", txn["transaction_id"], {
        "address": txn["address"],
        "property_type": txn["property_type"],
        "agreed_price": txn["agreed_price"],
        "earnest_money": txn["earnest_money"],
        "closing_date": txn["closing_date"],
    })
    for party in ctx.facts["parties"]:
        ctx.graph.merge_node("Party", party["party_id"], {
            "role": party["role"],
            "name": party["name"],
            "email": party["email"],
            "brokerage": party["brokerage"],
        })
        ctx.graph.merge_edge("HAS_PARTY", "Transaction", txn["transaction_id"],
                             "Party", party["party_id"])
    for doc in ctx.facts["documents"]:
        ctx.graph.merge_node("Document", doc["document_id"], {
            "kind": doc["kind"],
            "title": doc["title"],
            "received": doc["received"],
            "digest": doc["digest"],
        })
        ctx.graph.merge_edge("HAS_DOCUMENT", "Transaction", txn["transaction_id"],
                             "Document", doc["document_id"])

    task_spec = describe("extract_documents", transaction_id=txn["transaction_id"])
    grounding = {"items": [
        {"kind": d["kind"], "title": d["title"], "received": d["received"]}
        for d in ctx.facts["documents"]
    ] + [{"closing_date": txn["closing_date"], "agreed_price": txn["agreed_price"]}]}
    call = ctx.agent("extractor", task_spec["description"], grounding)
    return {
        "documents": len(ctx.facts["documents"]),
        "parties": len(ctx.facts["parties"]),
        "facts_digest": hashlib.sha256(
            json.dumps(ctx.facts, sort_keys=True).encode()
        ).hexdigest()[:12],
        "rationale": call.payload.get("rationale", ""),
    }


def map_contingencies(ctx: Context) -> dict:
    txn_id = ctx.facts["transaction"]["transaction_id"]
    for cont in ctx.facts["contingencies"]:
        ctx.graph.merge_node("Contingency", cont["contingency_id"], {
            "kind": cont["kind"],
            "description": cont["description"],
            "due_date": cont["due_date"],
            "due_basis": cont["due_basis"],
            "status": cont["status"],
        })
        ctx.graph.merge_edge("HAS_CONTINGENCY", "Transaction", txn_id,
                             "Contingency", cont["contingency_id"])
        for doc_id in cont["evidence_document_ids"]:
            ctx.graph.merge_edge("EVIDENCED_BY", "Contingency", cont["contingency_id"],
                                 "Document", doc_id)

    task_spec = describe("map_contingencies", transaction_id=txn_id)
    grounding = {"items": [
        {"contingency_id": c["contingency_id"], "kind": c["kind"], "due_date": c["due_date"]}
        for c in ctx.facts["contingencies"]
    ]}
    call = ctx.agent("dependency_analyst", task_spec["description"], grounding)
    return {
        "contingencies": len(ctx.facts["contingencies"]),
        "kinds": sorted({c["kind"] for c in ctx.facts["contingencies"]}),
        "rationale": call.payload.get("rationale", ""),
    }


def analyze_blockers(ctx: Context) -> dict:
    txn_id = ctx.facts["transaction"]["transaction_id"]
    for finding in ctx.facts["findings"]:
        ctx.graph.merge_node("RiskFlag", finding["risk_id"], {
            "code": finding["code"],
            "title": finding["title"],
            "severity": finding["severity"],
            "status": finding["status"],
            "evidence": finding["evidence"],
            "source_document_id": finding["source_document_id"],
        })
        ctx.graph.merge_edge("BLOCKS", "RiskFlag", finding["risk_id"],
                             "Contingency", finding["contingency_id"])

    present = {c["kind"] for c in ctx.facts["contingencies"]}
    for upstream, downstream in DEPENDENCY_RULES:
        if upstream in present and downstream in present and upstream != downstream:
            ctx.graph.merge_edge(
                "DEPENDS_ON", "Contingency", f"{txn_id}:cont:{upstream}",
                "Contingency", f"{txn_id}:cont:{downstream}",
            )

    snapshot = ctx.graph.snapshot()
    blocked = queries.blocked_contingencies(snapshot)
    risks = queries.open_risks(snapshot)
    task_spec = describe("analyze_blockers", transaction_id=txn_id,
                         closing_date=_closing_date(ctx))
    call = ctx.agent("dependency_analyst", task_spec["description"], {"items": blocked})
    return {
        "open_risks": len(risks),
        "critical": [r["code"] for r in risks if r.get("severity") == "critical"],
        "worst_severity": risks[0]["severity"] if risks else "none",
        "blocked": blocked,
        "dependency_chain": queries.dependency_chain(snapshot),
        "rationale": call.payload.get("rationale", ""),
    }


def await_approval(ctx: Context) -> dict:
    threshold = getattr(ctx.settings, "approval_min_severity", "high")
    risks = queries.open_risks(ctx.graph.snapshot())
    needed = [r for r in risks if severity_rank(r.get("severity", "")) <= severity_rank(threshold)]
    if not needed:
        return {"required": False, "decision": "not_required", "approver": "", "note": ""}

    recorded = ctx.store.approval(ctx.instance_id)
    if recorded:
        return {"required": True, "decision": recorded["decision"],
                "approver": recorded["approver"], "note": recorded["note"]}
    if ctx.auto_approve:
        ctx.store.record_approval(ctx.instance_id, "approved", "auto-approve",
                                  "recorded by --auto-approve")
        return {"required": True, "decision": "approved", "approver": "auto-approve",
                "note": "recorded by --auto-approve"}

    raise PauseForApproval({
        "reason": f"{len(needed)} open risk(s) at or above severity {threshold}",
        "risks": [{"code": r["code"], "severity": r["severity"], "title": r["title"]}
                  for r in needed],
        "how_to_approve": f"stridetc-harness approve --txn {ctx.fixture['transaction_id']} "
                          f"--decision approved --note \"...\"",
    })


def plan_tasks(ctx: Context) -> dict:
    txn_id = ctx.facts["transaction"]["transaction_id"]
    decision = ctx.result("await_approval", "decision")
    if decision == "rejected":
        return {"tasks": 0, "skipped": "approval was rejected"}

    closing = _closing_date(ctx)
    closing_date = date.fromisoformat(closing) if closing else None
    created: list[str] = []
    for cont in ctx.facts["contingencies"]:
        tid = task_id(txn_id, cont["kind"])
        due = cont["due_date"]
        if not due and closing_date:
            due = (closing_date - timedelta(days=5)).isoformat()
        ctx.graph.merge_node("Task", tid, {
            "title": f"Clear {cont['kind']} contingency",
            "contingency_kind": cont["kind"],
            "owner": OWNER_BY_KIND.get(cont["kind"], "buyer_agent"),
            "due_date": due,
            "status": "open",
        })
        ctx.graph.merge_edge("ASSIGNED_TO", "Task", tid,
                             "Party", f"{txn_id}:{OWNER_BY_KIND.get(cont['kind'], 'buyer_agent')}")
        created.append(tid)

    present = {c["kind"] for c in ctx.facts["contingencies"]}
    for upstream, downstream in DEPENDENCY_RULES:
        if upstream in present and downstream in present:
            ctx.graph.merge_edge(
                "DEPENDS_ON", "Task", task_id(txn_id, upstream),
                "Task", task_id(txn_id, downstream),
            )

    task_spec = describe("plan_tasks", transaction_id=txn_id, closing_date=closing)
    call = ctx.agent("closing_coordinator", task_spec["description"], {
        "items": [{"task_id": t, "contingency_kind": c["kind"]}
                  for t, c in zip(created, ctx.facts["contingencies"])]
    })
    return {"tasks": len(created), "rationale": call.payload.get("rationale", "")}


def issue_clearance(ctx: Context) -> dict:
    txn_id = ctx.facts["transaction"]["transaction_id"]
    approval = ctx.result("await_approval", {}) or {}
    decision = approval.get("decision", "not_required")
    snapshot = ctx.graph.snapshot()
    summary = queries.summary(snapshot)
    outcome = "rejected_by_human" if decision == "rejected" else "clearance_issued"
    ctx.graph.merge_node("Decision", decision_id(txn_id), {
        "decision": decision,
        "outcome": outcome,
        "approver": approval.get("approver", ""),
        "note": approval.get("note", ""),
        "open_risks": summary["open_risks"],
        "closing_date": _closing_date(ctx),
    })
    if decision != "rejected":
        for task in [t for t in snapshot["nodes"] if t["label"] == "Task"]:
            ctx.graph.merge_edge("RESOLVED_BY", "Decision", decision_id(txn_id),
                                 "Task", task["props"]["task_id"])
    return {
        "outcome": outcome,
        "summary": queries.summary(ctx.graph.snapshot()),
    }


STEPS = (
    Step("extract_documents", extract_documents, agent="extractor"),
    Step("map_contingencies", map_contingencies, agent="dependency_analyst"),
    Step("analyze_blockers", analyze_blockers, agent="dependency_analyst"),
    Step("await_approval", await_approval),
    Step("plan_tasks", plan_tasks, agent="closing_coordinator"),
    Step("issue_clearance", issue_clearance),
)

STEP_NAMES = tuple(step.name for step in STEPS)
