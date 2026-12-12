"""Deterministic extraction: the fields other steps depend on.

These are regression tests for a bug the review caught: the parser read only long
dates ("February 27, 2026"), so every ISO received date parsed as None and every
contingency deadline came out empty while the README claimed it was derived.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.tools.extract import _parse_date, extract, load_fixture  # noqa: E402

FIXTURES = Path(ROOT) / "fixtures"


@pytest.mark.parametrize("text,expected", [
    ("2026-01-09", date(2026, 1, 9)),
    ("Closing on or before February 27, 2026. Contingent", date(2026, 2, 27)),
    ("", None),
    ("no date here", None),
])
def test_parse_date_accepts_iso_and_long_form(text, expected):
    assert _parse_date(text) == expected


@pytest.mark.parametrize("txn", ["txn_001", "txn_002", "txn_003"])
def test_every_clause_with_a_deadline_gets_a_due_date(txn):
    facts = extract(load_fixture(FIXTURES, txn))
    dated = [c for c in facts["contingencies"] if c["due_days"] is not None]
    assert dated, f"{txn} parsed no clause with a deadline"
    for cont in dated:
        assert cont["due_date"], f"{txn} {cont['kind']}: due_days set but due_date empty"
        assert cont["due_basis"], f"{txn} {cont['kind']}: no basis recorded"
        assert date.fromisoformat(cont["due_date"]) > date.fromisoformat("2026-01-01")


def test_due_date_is_the_received_date_plus_the_clause_days():
    facts = extract(load_fixture(FIXTURES, "txn_001"))
    financing = next(c for c in facts["contingencies"] if c["kind"] == "financing")
    assert financing["due_days"] == 21
    # purchase agreement received 2026-01-09 + 21 days
    assert financing["due_date"] == "2026-01-30"
    assert financing["due_basis"] == "purchase_agreement_received + 21 days"


def test_closing_date_is_read_from_the_fixture():
    facts = extract(load_fixture(FIXTURES, "txn_001"))
    assert facts["transaction"]["closing_date"] == "2026-02-27"


def test_settings_point_at_the_fixtures_directory():
    assert load_settings().fixtures_dir == FIXTURES
