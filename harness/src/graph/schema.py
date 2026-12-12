"""The transaction graph: labels, relationship types and their natural keys.

Every write in this project goes through a MERGE on the natural key below, so a
replayed step can re-run its writes without creating a second copy of anything.
There are no timestamps or random ids in node properties: state has to be
byte-for-byte comparable between a clean run and a resumed one.
"""

from __future__ import annotations

LABELS = (
    "Transaction",
    "Party",
    "Document",
    "Contingency",
    "RiskFlag",
    "Task",
    "Decision",
)

RELATIONSHIPS = (
    "HAS_PARTY",
    "HAS_CONTINGENCY",
    "HAS_DOCUMENT",
    "EVIDENCED_BY",
    "BLOCKS",
    "DEPENDS_ON",
    "ASSIGNED_TO",
    "RESOLVED_BY",
)

KEY_FIELD = {
    "Transaction": "transaction_id",
    "Party": "party_id",
    "Document": "document_id",
    "Contingency": "contingency_id",
    "RiskFlag": "risk_id",
    "Task": "task_id",
    "Decision": "decision_id",
}

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def severity_rank(value: str) -> int:
    return _SEVERITY_ORDER.get(str(value).lower(), 9)


def party_id(transaction_id: str, role: str) -> str:
    return f"{transaction_id}:{role}"


def risk_id(transaction_id: str, contingency_id: str, code: str) -> str:
    return f"{transaction_id}:{contingency_id}:{code}"


def task_id(transaction_id: str, contingency_id: str) -> str:
    return f"{transaction_id}:task:{contingency_id}"


def decision_id(transaction_id: str, revision: int = 1) -> str:
    return f"{transaction_id}:decision:{revision}"
