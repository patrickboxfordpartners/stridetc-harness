"""The Neo4j backend, tested without a server, plus cross-backend parity.

A fake driver applies the same semantics as the two Cypher statements the backend
issues (replace a node's property map, write an edge's properties on creation),
so these tests pin the query text and the merge accounting. The parity tests at
the bottom run only against backends that are actually available.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.graph import client as client_mod
from src.graph.client import Neo4jGraph, SQLiteGraph, open_graph


class FakeCounters:
    def __init__(self, nodes_created: int = 0, relationships_created: int = 0) -> None:
        self.nodes_created = nodes_created
        self.relationships_created = relationships_created


class FakeSummary:
    def __init__(self, counters: FakeCounters) -> None:
        self.counters = counters


class FakeResult:
    def __init__(self, records: list[dict], counters: FakeCounters | None = None) -> None:
        self._records = records
        self._summary = FakeSummary(counters or FakeCounters())

    def __iter__(self):
        return iter(self._records)

    def consume(self) -> FakeSummary:
        return self._summary


class FakeSession:
    def __init__(self, driver: "FakeDriver") -> None:
        self._driver = driver
        self.database = None

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def run(self, query: str, params: dict | None = None) -> FakeResult:
        params = params or {}
        self._driver.queries.append((query, params))
        return self._driver.apply(query, params)


class FakeDriver:
    """Enough of the bolt driver to hold a graph, keyed as the backend merges it."""

    def __init__(self) -> None:
        self.queries: list[tuple[str, dict]] = []
        self.nodes: dict[tuple[str, str], dict] = {}
        self.edges: dict[tuple[str, str, str], dict] = {}
        self.closed = False
        self.verified = 0

    def session(self, database: str | None = None):
        session = FakeSession(self)
        session.database = database
        return session

    def verify_connectivity(self) -> None:
        self.verified += 1

    def close(self) -> None:
        self.closed = True

    def apply(self, query: str, params: dict) -> FakeResult:
        if query.startswith("MERGE (n:"):
            label = query.split("MERGE (n:")[1].split(" ")[0]
            key_name = query.split("{", 1)[1].split(":")[0].strip()
            key = (label, params["__key"])
            created = key not in self.nodes
            self.nodes[key] = dict(params["props"])
            return FakeResult([], FakeCounters(nodes_created=1 if created else 0))
        if "MERGE (a)-[r:" in query:
            rel = query.split("MERGE (a)-[r:")[1].split("]")[0]
            edge = (rel, params["__f"], params["__t"])
            created = edge not in self.edges
            if created:
                self.edges[edge] = dict(params["props"])
            return FakeResult([], FakeCounters(relationships_created=1 if created else 0))
        if "RETURN labels(n) AS labels" in query:
            return FakeResult([
                {"labels": [label], "props": dict(props)}
                for (label, _), props in self.nodes.items()
            ])
        if "type(r) AS type" in query:
            records = []
            for (rel, from_key, to_key) in self.edges:
                records.append({
                    "type": rel,
                    "from_props": dict(self._by_key(from_key)),
                    "to_props": dict(self._by_key(to_key)),
                    "props": dict(self.edges[(rel, from_key, to_key)]),
                })
            return FakeResult(records)
        raise AssertionError(f"unexpected query: {query}")

    def _by_key(self, key_value: str) -> dict:
        for (_, key), props in self.nodes.items():
            if key == key_value:
                return props
        return {}


def make_graph(txn_id: str | None = None) -> tuple[Neo4jGraph, FakeDriver]:
    driver = FakeDriver()
    return Neo4jGraph("bolt://fake:7687", "neo4j", "pw", database="neo4j",
                      driver=driver, txn_id=txn_id), driver


def test_merge_node_uses_merge_on_natural_key_and_replaces_props():
    graph, driver = make_graph()

    assert graph.merge_node("RiskFlag", "risk_1", {"status": "open"}) is True
    query, params = driver.queries[-1]
    assert query.startswith("MERGE (n:RiskFlag {risk_id: $__key})")
    assert "SET n = $props" in query
    assert params["props"] == {"risk_id": "risk_1", "status": "open"}

    assert graph.merge_node("RiskFlag", "risk_1", {"status": "closed"}) is False
    assert driver.nodes[("RiskFlag", "risk_1")] == {"risk_id": "risk_1", "status": "closed"}


def test_merge_edge_writes_props_on_create_only():
    graph, driver = make_graph()
    graph.merge_node("RiskFlag", "risk_1", {})
    graph.merge_node("Contingency", "cont_1", {})

    assert graph.merge_edge("BLOCKS", "RiskFlag", "risk_1", "Contingency", "cont_1",
                            {"note": "first"}) is True
    query, params = driver.queries[-1]
    assert "MERGE (a)-[r:BLOCKS]->(b)" in query
    assert "ON CREATE SET r = $props" in query
    assert params["__f"] == "risk_1" and params["__t"] == "cont_1"

    assert graph.merge_edge("BLOCKS", "RiskFlag", "risk_1", "Contingency", "cont_1",
                            {"note": "second"}) is False
    assert driver.edges[("BLOCKS", "risk_1", "cont_1")] == {"note": "first"}


def test_counters_and_stats_match_the_base_contract():
    graph, _ = make_graph()
    graph.merge_node("RiskFlag", "risk_1", {})
    graph.merge_node("RiskFlag", "risk_1", {})
    graph.merge_node("Contingency", "cont_1", {})
    graph.merge_edge("BLOCKS", "RiskFlag", "risk_1", "Contingency", "cont_1")

    assert (graph.new_nodes, graph.new_edges, graph.merges) == (2, 1, 4)
    assert graph.stats() == {
        "backend": "neo4j",
        "nodes": 2,
        "edges": 1,
        "new_nodes_this_session": 2,
        "new_edges_this_session": 1,
        "merges_this_session": 4,
    }


def test_snapshot_is_the_portable_shape():
    graph, _ = make_graph()
    graph.merge_node("RiskFlag", "risk_1", {"status": "open"})
    graph.merge_node("Contingency", "cont_1", {"due_date": "2026-02-27"})
    graph.merge_edge("BLOCKS", "RiskFlag", "risk_1", "Contingency", "cont_1")

    snap = graph.snapshot()
    assert [n["label"] for n in snap["nodes"]] == ["Contingency", "RiskFlag"]
    assert snap["edges"] == [{
        "type": "BLOCKS",
        "from": {"risk_id": "risk_1", "status": "open"},
        "to": {"contingency_id": "cont_1", "due_date": "2026-02-27"},
        "props": {},
    }]


def test_snapshot_keeps_only_this_transaction():
    graph, driver = make_graph(txn_id="txn_demo")
    graph.merge_node("Transaction", "txn_demo", {"address": "12 Elm St"})
    graph.merge_node("RiskFlag", "txn_demo:risk:1", {"status": "open"})
    graph.merge_node("RiskFlag", "txn_other:risk:1", {"status": "open"})
    graph.merge_node("Contingency", "txn_other:cont:1", {})

    snap = graph.snapshot()
    assert sorted(n["props"].get("risk_id") or n["props"].get("transaction_id")
                  for n in snap["nodes"]) == ["txn_demo", "txn_demo:risk:1"]


def test_close_closes_the_driver():
    graph, driver = make_graph()
    graph.close()
    assert driver.closed is True


def test_identifier_is_checked_before_it_reaches_cypher():
    graph, _ = make_graph()
    with pytest.raises(ValueError, match="unsafe identifier"):
        graph._merge_node("Risk] MATCH (n) DETACH DELETE n //", "risk_id", "risk_1", {})


def test_uri_is_required():
    with pytest.raises(ValueError, match="NEO4J_URI"):
        Neo4jGraph("", "neo4j", "pw", driver=FakeDriver())


# -- selection ---------------------------------------------------------
def _settings(**over) -> Settings:
    return replace(load_settings(), **over)


def test_auto_prefers_neo4j_when_a_uri_is_set(monkeypatch, tmp_path):
    selected: list[str] = []

    class Stub:
        backend = "neo4j"

        def __init__(self, uri, user, password, database=None, driver=None, txn_id=None):
            selected.append(uri)
            self.uri = uri
            self.database = database

        def snapshot(self):
            return {"nodes": [], "edges": []}

        def close(self):
            pass

    monkeypatch.setattr(client_mod, "Neo4jGraph", Stub)
    settings = _settings(state_dir=str(tmp_path), graph_backend="auto",
                         neo4j_uri="bolt://127.0.0.1:7687")
    graph = open_graph(settings, "wf-txn_7")
    assert graph.backend == "neo4j"
    assert selected == ["bolt://127.0.0.1:7687"]


def test_explicit_neo4j_without_a_uri_is_an_error_not_a_fallback(tmp_path):
    settings = _settings(state_dir=str(tmp_path), graph_backend="neo4j", neo4j_uri="")
    with pytest.raises(RuntimeError, match="NEO4J_URI"):
        open_graph(settings, "txn")


def test_sqlite_is_still_reachable_by_name(tmp_path):
    settings = _settings(state_dir=str(tmp_path), graph_backend="sqlite")
    graph = open_graph(settings, "txn")
    try:
        assert graph.backend == "sqlite"
    finally:
        graph.close()


# -- write parity across the backends ---------------------------------
def _write_a_changing_node(graph, txn: str) -> None:
    """Same key written twice with a property dropped the second time."""
    graph.merge_node("RiskFlag", f"{txn}:risk:1", {"status": "open", "severity": "high"})
    graph.merge_node("RiskFlag", f"{txn}:risk:1", {"status": "closed"})
    graph.merge_node("Contingency", f"{txn}:cont:1", {"due_date": "2026-02-27"})
    graph.merge_edge("BLOCKS", "RiskFlag", f"{txn}:risk:1", "Contingency", f"{txn}:cont:1",
                     {"note": "first"})
    graph.merge_edge("BLOCKS", "RiskFlag", f"{txn}:risk:1", "Contingency", f"{txn}:cont:1",
                     {"note": "second"})


def _expected_snapshot(txn: str) -> dict:
    return {
        "nodes": [
            {"label": "Contingency", "props": {"contingency_id": f"{txn}:cont:1",
                                               "due_date": "2026-02-27"}},
            {"label": "RiskFlag", "props": {"risk_id": f"{txn}:risk:1", "status": "closed"}},
        ],
        "edges": [{
            "type": "BLOCKS",
            "from": {"risk_id": f"{txn}:risk:1", "status": "closed"},
            "to": {"contingency_id": f"{txn}:cont:1", "due_date": "2026-02-27"},
            "props": {"note": "first"},
        }],
    }


def test_sqlite_replaces_node_props_and_keeps_edge_props(tmp_path):
    txn = f"txn_sql_{uuid.uuid4().hex[:8]}"
    graph = SQLiteGraph(tmp_path / "graph.db")
    try:
        _write_a_changing_node(graph, txn)
        assert graph.snapshot() == _expected_snapshot(txn)
    finally:
        graph.close()


def test_relate_replaces_node_props_and_keeps_edge_props(tmp_path):
    pytest.importorskip("relate", reason="relate-db is an optional dependency")
    txn = f"txn_rel_{uuid.uuid4().hex[:8]}"
    graph = client_mod.RelateGraph(tmp_path / "graph.rl")
    try:
        _write_a_changing_node(graph, txn)
        assert graph.snapshot() == _expected_snapshot(txn)
    finally:
        graph.close()


NEO4J_URI = os.environ.get("NEO4J_URI", "")

live = pytest.mark.skipif(not NEO4J_URI, reason="set NEO4J_URI to run against a live server")


@live
def test_live_neo4j_matches_the_expected_writes_and_cleans_up():
    """Uses its own transaction id and deletes only the records it created."""
    txn = f"txn_neo_{uuid.uuid4().hex[:8]}"
    graph = Neo4jGraph(NEO4J_URI, os.environ.get("NEO4J_USER", "neo4j"),
                       os.environ.get("NEO4J_PASSWORD", ""),
                       database=os.environ.get("NEO4J_DATABASE") or None,
                       txn_id=txn)
    try:
        _write_a_changing_node(graph, txn)
        assert graph.snapshot() == _expected_snapshot(txn)
    finally:
        graph._run("MATCH (n) WHERE n.risk_id STARTS WITH $t "
                   "OR n.contingency_id STARTS WITH $t DETACH DELETE n", {"t": txn})
        graph.close()


@live
def test_live_neo4j_snapshot_matches_sqlite(tmp_path):
    txn = f"txn_par_{uuid.uuid4().hex[:8]}"
    neo = Neo4jGraph(NEO4J_URI, os.environ.get("NEO4J_USER", "neo4j"),
                     os.environ.get("NEO4J_PASSWORD", ""),
                     database=os.environ.get("NEO4J_DATABASE") or None, txn_id=txn)
    lite = SQLiteGraph(Path(tempfile.mkdtemp()) / "graph.db")
    try:
        _write_a_changing_node(neo, txn)
        _write_a_changing_node(lite, txn)
        assert neo.snapshot() == lite.snapshot()
    finally:
        neo._run("MATCH (n) WHERE n.risk_id STARTS WITH $t "
                 "OR n.contingency_id STARTS WITH $t DETACH DELETE n", {"t": txn})
        neo.close()
        lite.close()
