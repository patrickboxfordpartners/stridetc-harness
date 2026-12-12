"""What each step asks its agent for, and what shape the answer must have."""

from __future__ import annotations

TASK_SPECS = {
    "extract_documents": {
        "role": "extractor",
        "description": "Confirm the parties, the closing date and the document set for "
                       "{transaction_id}. Grounding lists what the parser found.",
        "expected_output": "JSON with items (list of facts) and rationale",
    },
    "map_contingencies": {
        "role": "dependency_analyst",
        "description": "For {transaction_id}, confirm each contractual contingency, its "
                       "deadline and the documents that evidence it.",
        "expected_output": "JSON with items (list of contingencies) and rationale",
    },
    "analyze_blockers": {
        "role": "dependency_analyst",
        "description": "List what blocks {transaction_id} from closing on {closing_date}, "
                       "worst first, and name the contingency each blocker stops.",
        "expected_output": "JSON with items (list of blockers) and rationale",
    },
    "plan_tasks": {
        "role": "closing_coordinator",
        "description": "For {transaction_id}, give one owned task per open contingency, "
                       "with a due date before {closing_date}.",
        "expected_output": "JSON with items (list of tasks) and rationale",
    },
}


def describe(step_name: str, **fields) -> dict:
    spec = TASK_SPECS[step_name]
    return {
        "role": spec["role"],
        "description": spec["description"].format(**fields),
        "expected_output": spec["expected_output"],
    }
