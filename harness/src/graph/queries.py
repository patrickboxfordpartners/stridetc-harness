"""Queries over a graph snapshot.

They read the portable ``snapshot()`` shape rather than Cypher, so the Relate
backend and the SQLite fallback answer identically. Cypher is still available
directly on the Relate backend through ``inspect-graph --cypher``.
"""

from __future__ import annotations

from .schema import severity_rank


def _props(snapshot: dict, label: str) -> list[dict]:
    return [n["props"] for n in snapshot["nodes"] if n["label"] == label]


def _edges(snapshot: dict, rel: str) -> list[dict]:
    return [e for e in snapshot["edges"] if e["type"] == rel]


def open_risks(snapshot: dict) -> list[dict]:
    risks = [r for r in _props(snapshot, "RiskFlag") if r.get("status") == "open"]
    return sorted(risks, key=lambda r: (severity_rank(r.get("severity", "")), r.get("risk_id", "")))


def risk_to_contingency(snapshot: dict) -> dict[str, str]:
    """BLOCKS edge: RiskFlag -> Contingency."""
    out = {}
    for edge in _edges(snapshot, "BLOCKS"):
        out[edge["from"].get("risk_id", "")] = edge["to"].get("contingency_id", "")
    return out


def blocked_contingencies(snapshot: dict) -> list[dict]:
    mapping = risk_to_contingency(snapshot)
    by_id = {c.get("contingency_id"): c for c in _props(snapshot, "Contingency")}
    seen: dict[str, dict] = {}
    for risk in open_risks(snapshot):
        cid = mapping.get(risk.get("risk_id", ""))
        if not cid:
            continue
        entry = seen.setdefault(cid, {
            "contingency_id": cid,
            "kind": by_id.get(cid, {}).get("kind", "unknown"),
            "risks": [],
            "worst_severity": "low",
        })
        entry["risks"].append({"code": risk.get("code"), "severity": risk.get("severity"),
                               "title": risk.get("title")})
        if severity_rank(risk.get("severity", "")) < severity_rank(entry["worst_severity"]):
            entry["worst_severity"] = risk.get("severity")
    return sorted(seen.values(), key=lambda c: (severity_rank(c["worst_severity"]), c["contingency_id"]))


def dependency_chain(snapshot: dict) -> list[str]:
    """Longest DEPENDS_ON chain of contingencies (a small BFS, no engine needed)."""
    graph: dict[str, list[str]] = {}
    for edge in _edges(snapshot, "DEPENDS_ON"):
        source = edge["from"].get("contingency_id")
        target = edge["to"].get("contingency_id")
        if not source or not target:
            continue  # a Task-to-Task edge is not a contingency chain
        graph.setdefault(source, []).append(target)
    best: list[str] = []

    def walk(node: str, path: list[str]) -> None:
        nonlocal best
        if len(path) > len(best):
            best = list(path)
        for nxt in graph.get(node, []):
            if nxt not in path:
                walk(nxt, path + [nxt])

    for start in sorted(graph):
        walk(start, [start])
    return best


def summary(snapshot: dict) -> dict:
    risks = open_risks(snapshot)
    return {
        "nodes": len(snapshot["nodes"]),
        "edges": len(snapshot["edges"]),
        "transactions": len(_props(snapshot, "Transaction")),
        "documents": len(_props(snapshot, "Document")),
        "contingencies": len(_props(snapshot, "Contingency")),
        "open_risks": len(risks),
        "critical_risks": [r["code"] for r in risks if r.get("severity") == "critical"],
        "blocked_contingencies": blocked_contingencies(snapshot),
        "dependency_chain": dependency_chain(snapshot),
        "tasks": len(_props(snapshot, "Task")),
        "decisions": len(_props(snapshot, "Decision")),
    }
