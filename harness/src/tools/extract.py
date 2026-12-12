"""Fixture loading and the deterministic fact extraction the model is anchored to.

The rules here are deliberately plain: they find contingencies and risk
conditions in the document text with keyword and date patterns. Their output is
the "grounding" handed to the model, so stub mode restates real facts from the
fixture rather than inventing them, and live mode has something to correct.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

_MONTH_DATE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s+(\d{4})"
)
_CLAUSE = re.compile(r"\(([a-d])\)\s*(.*?)(?=;\s*\([a-d]\)|\.\s|$)", re.IGNORECASE)

_CONTINGENCY_KINDS = (
    ("financing", r"loan|financ|mortgage|lender"),
    ("inspection", r"inspection"),
    ("title", r"title commitment|clear title|title insurance"),
    ("appraisal", r"apprais"),
    ("hoa", r"condominium association|association budget|hoa"),
    ("septic", r"septic"),
)

_DOC_IMPLIES_KIND = {
    "inspection_report": "inspection",
    "title_commitment": "title",
    "hoa_disclosure": "hoa",
    "lender_conditions": "financing",
}

# (code, pattern, contingency kind, title, severity)
_RISK_RULES = (
    ("PANEL_FPE", r"Federal Pacific|Stab-Lok", "inspection",
     "Federal Pacific panel has a known failure-to-trip risk", "critical"),
    ("TITLE_LIEN", r"judgment lien|lien against", "title",
     "Judgment lien against the seller must be satisfied or bonded", "critical"),
    ("SEPTIC_FAILURE", r"septic evaluation|replacement is likely required", "septic",
     "Septic system is likely to fail underwriting and need replacement", "critical"),
    ("ROOF_EOL", r"roof covering is at end of service life|recommend replacement", "inspection",
     "Roof is at end of service life", "high"),
    ("FLUE_DRAFT", r"flue|draft hood", "inspection",
     "Water heater flue lacks a proper draft hood", "high"),
    ("SEPTIC_PONDING", r"ponding|drain field", "septic",
     "Drain field is ponding and the tank history is undocumented", "high"),
    ("HOA_ASSESSMENT", r"special assessment", "hoa",
     "A special assessment is approved and payable inside the closing window", "high"),
    ("HOA_RESERVE", r"reserve fund balance", "hoa",
     "Reserves are far below the reserve study recommendation", "high"),
    ("HOA_LITIGATION", r"lawsuit|litigation", "hoa",
     "Pending litigation against the association", "high"),
    ("CONDO_WARRANTABILITY", r"warrantability", "financing",
     "Condominium project must pass a warrantability review", "high"),
    ("LENDER_REPAIR_AGREEMENT", r"signed repair agreement", "financing",
     "Lender requires a signed repair agreement before clear-to-close", "high"),
    ("APPRAISAL_PENDING", r"appraisal report, which is ordered|appraisal report.*not yet received",
     "appraisal", "Appraisal is ordered but not received", "high"),
    ("TITLE_EASEMENT", r"unrecorded easement", "title",
     "Unrecorded access easement crosses the parcel", "medium"),
    ("HOA_MASTER_POLICY", r"master insurance policy expires", "hoa",
     "Association master policy expires inside the contingency window", "medium"),
    ("LENDER_PAYSTUBS", r"pay stubs", "financing",
     "Updated pay stubs are outstanding", "medium"),
    ("RATE_LOCK", r"rate lock not yet placed|not yet placed", "financing",
     "Rate lock has not been placed", "medium"),
)

OWNER_BY_KIND = {
    "inspection": "buyer_agent",
    "financing": "buyer",
    "appraisal": "buyer",
    "title": "seller",
    "hoa": "buyer_agent",
    "septic": "seller",
}


def load_fixture(fixtures_dir: Path, transaction_id: str) -> dict:
    path = fixtures_dir / f"{transaction_id}_documents.json"
    if not path.is_file():
        raise FileNotFoundError(f"no fixture for {transaction_id!r} at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _parse_date(value: str) -> date | None:
    """ISO (`2026-01-09`) or long form (`February 27, 2026`); None if neither."""
    text = (value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    match = _MONTH_DATE.search(text)
    if not match:
        return None
    return datetime.strptime(match.group(0), "%B %d, %Y").date()


def _clause_date(clause: str) -> date | None:
    """A date written into the clause itself, which beats any computed default."""
    iso = re.search(r"\b\d{4}-\d{2}-\d{2}\b", clause)
    if iso:
        return date.fromisoformat(iso.group(0))
    match = _MONTH_DATE.search(clause)
    if match:
        return datetime.strptime(match.group(0), "%B %d, %Y").date()
    return None


def extract(fixture: dict) -> dict:
    txn_id = fixture["transaction_id"]
    prop = fixture.get("property", {})
    purchase = next((d for d in fixture["documents"] if d["kind"] == "purchase_agreement"), None)
    closing = _parse_date(fixture.get("closing_date", "")) or (_parse_date(purchase["text"]) if purchase else None)

    parties = []
    for role in ("buyer", "seller", "buyer_agent"):
        person = fixture.get(role) or {}
        if not person.get("name"):
            continue
        parties.append({
            "party_id": f"{txn_id}:{role}",
            "role": role,
            "name": person["name"],
            "email": person.get("email", ""),
            "brokerage": person.get("brokerage", ""),
        })

    documents = [{
        "document_id": doc["document_id"],
        "kind": doc["kind"],
        "title": doc["title"],
        "received": doc["received"],
        "digest": _digest(doc["text"]),
    } for doc in fixture["documents"]]

    # -- contingencies: parsed clauses first, document kinds second ----------
    contingencies: dict[str, dict] = {}
    received_default = purchase["received"] if purchase else ""

    def add_contingency(kind: str, description: str, days: int | None, source_doc: str,
                        explicit: date | None = None) -> None:
        cid = f"{txn_id}:cont:{kind}"
        entry = contingencies.setdefault(cid, {
            "contingency_id": cid,
            "kind": kind,
            "description": description.strip()[:240],
            "due_days": days,
            "due_date": "",
            "due_basis": "",
            "status": "open",
            "evidence_document_ids": [source_doc],
        })
        if explicit is not None and entry["due_basis"] != "stated in the purchase agreement":
            entry["due_date"] = explicit.isoformat()
            entry["due_basis"] = "stated in the purchase agreement"
        elif days is not None and not entry["due_basis"]:
            basis = _parse_date(received_default) if received_default else None
            entry["due_days"] = days
            entry["due_date"] = (basis + timedelta(days=days)).isoformat() if basis else ""
            entry["due_basis"] = f"purchase_agreement_received + {days} days" if basis else ""
        if source_doc not in entry["evidence_document_ids"]:
            entry["evidence_document_ids"].append(source_doc)

    def earliest_kind(clause: str) -> str | None:
        """The kind whose keyword comes first — a clause is about its subject.

        `lender`s appraisal` must classify as appraisal, not financing, so the order
        of the rule table is not the tie-breaker: the earliest match wins.
        """
        best: tuple[int, str] | None = None
        for kind, pattern in _CONTINGENCY_KINDS:
            match = re.search(pattern, clause, re.I)
            if match and (best is None or match.start() < best[0]):
                best = (match.start(), kind)
        return best[1] if best else None

    if purchase:
        text = purchase["text"]
        clauses = [m.group(2) for m in _CLAUSE.finditer(text)]
        if not clauses:
            tail = re.split(r"[Cc]ontingent on", text)[-1]
            clauses = [c for c in re.split(r",|\band\b", tail) if len(c.strip()) > 12]
        for clause in clauses:
            kind = earliest_kind(clause)
            if not kind:
                continue
            days_match = re.search(r"within\s+(\d+)\s+days", clause, re.I)
            add_contingency(kind, clause,
                            int(days_match.group(1)) if days_match else None,
                            purchase["document_id"],
                            explicit=_clause_date(clause))

    for doc in fixture["documents"]:
        kind = _DOC_IMPLIES_KIND.get(doc["kind"])
        if kind and f"{txn_id}:cont:{kind}" not in contingencies:
            add_contingency(kind, f"Implied by {doc['title']} ({doc['kind']})", None, doc["document_id"])

    # -- risks ---------------------------------------------------------------
    findings: list[dict] = []
    for doc in fixture["documents"]:
        for code, pattern, family, title, severity in _RISK_RULES:
            match = re.search(pattern, doc["text"], re.IGNORECASE)
            if not match:
                continue
            cid = f"{txn_id}:cont:{family}"
            if cid not in contingencies:
                add_contingency(family, f"Implied by {title}", None, doc["document_id"])
            span_start = max(0, match.start() - 60)
            findings.append({
                "risk_id": f"{txn_id}:{cid.split(':')[-1]}:{code}",
                "contingency_id": cid,
                "code": code,
                "title": title,
                "severity": severity,
                "status": "open",
                "evidence": doc["text"][span_start:match.end() + 60].strip(),
                "source_document_id": doc["document_id"],
            })

    return {
        "transaction": {
            "transaction_id": txn_id,
            "address": prop.get("address", ""),
            "property_type": prop.get("type", ""),
            "agreed_price": int(prop.get("agreed_price") or 0),
            "earnest_money": int(prop.get("earnest_money") or 0),
            "closing_date": closing.isoformat() if closing else "",
        },
        "parties": parties,
        "documents": documents,
        "contingencies": sorted(contingencies.values(), key=lambda c: c["contingency_id"]),
        "findings": sorted(findings, key=lambda f: f["risk_id"]),
    }
