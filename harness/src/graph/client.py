"""Graph backends behind one interface.

* ``Neo4jGraph``   -- a Neo4j server over Bolt (``pip install neo4j``), shared, Cypher.
* ``RelateGraph``  -- Relate (``pip install relate-db``), Neo4j's embedded engine, a file.
* ``SQLiteGraph``  -- a nodes/edges table pair, used when neither is available.

All three answer the same portable calls, so ``src/graph/queries.py`` never branches
on the backend and the run artifact's graph hash means the same thing either way.
Every write is a MERGE keyed on the node's natural key (see ``schema.py``), and
``merge_node`` reports whether it actually created something, which is how the
run artifact counts real writes separately from no-op re-merges.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

from .schema import KEY_FIELD

log = logging.getLogger(__name__)

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"unsafe identifier: {name!r}")
    return name


class GraphClient(ABC):
    backend = "abstract"

    def __init__(self) -> None:
        self.new_nodes = 0
        self.new_edges = 0
        self.merges = 0

    # -- writes ---------------------------------------------------------
    def merge_node(self, label: str, key_value: str, props: dict) -> bool:
        self.merges += 1
        created = self._merge_node(label, KEY_FIELD[label], key_value, props)
        self.new_nodes += 1 if created else 0
        return created

    def merge_edge(self, rel: str, from_label: str, from_key: str,
                   to_label: str, to_key: str, props: dict | None = None) -> bool:
        self.merges += 1
        created = self._merge_edge(rel, from_label, from_key, to_label, to_key, props or {})
        self.new_edges += 1 if created else 0
        return created

    @abstractmethod
    def _merge_node(self, label: str, key_name: str, key_value: str, props: dict) -> bool: ...

    @abstractmethod
    def _merge_edge(self, rel: str, from_label: str, from_key: str,
                    to_label: str, to_key: str, props: dict) -> bool: ...

    # -- reads ----------------------------------------------------------
    @abstractmethod
    def snapshot(self) -> dict: ...

    @abstractmethod
    def close(self) -> None: ...

    def stats(self) -> dict:
        snap = self.snapshot()
        return {
            "backend": self.backend,
            "nodes": len(snap["nodes"]),
            "edges": len(snap["edges"]),
            "new_nodes_this_session": self.new_nodes,
            "new_edges_this_session": self.new_edges,
            "merges_this_session": self.merges,
        }


class Neo4jGraph(GraphClient):
    """A Neo4j server over Bolt.

    The write queries match ``SQLiteGraph`` node for node: a node merge replaces
    its property map (so a re-run cannot leave a stale property behind) and an
    edge's properties are written on creation only. That is what makes the graph
    hash comparable across all three backends.
    """

    backend = "neo4j"

    def __init__(self, uri: str, user: str, password: str,
                 database: str | None = None, driver=None,
                 txn_id: str | None = None) -> None:
        super().__init__()
        if not uri:
            raise ValueError("NEO4J_URI is required for the neo4j backend")
        self.uri = uri
        self.database = database or None
        # A shared server holds every transaction, so a snapshot is scoped to the
        # transaction it belongs to; the file backends get that for free.
        self.txn_id = txn_id or None
        if driver is None:
            import neo4j  # noqa: PLC0415 -- optional dependency, imported on use

            driver = neo4j.GraphDatabase.driver(uri, auth=(user, password))
            driver.verify_connectivity()
        self._driver = driver

    def _run(self, query: str, params: dict | None = None):
        """Run one statement and drain it before the session closes.

        A ``Result`` is only valid while its session is open, so the records and
        counters are read here and handed back as plain values.
        """
        with self._driver.session(database=self.database) as session:
            result = session.run(query, params or {})
            records = [dict(record) for record in result]
            counters = result.consume().counters
            return records, counters

    def _merge_node(self, label: str, key_name: str, key_value: str, props: dict) -> bool:
        label, key_name = _check(label), _check(key_name)
        _, counters = self._run(
            f"MERGE (n:{label} {{{key_name}: $__key}}) SET n = $props",
            {"__key": key_value, "props": {key_name: key_value, **props}},
        )
        return counters.nodes_created > 0

    def _merge_edge(self, rel: str, from_label: str, from_key: str,
                    to_label: str, to_key: str, props: dict) -> bool:
        fl, fk = _check(from_label), _check(KEY_FIELD[from_label])
        tl, tk = _check(to_label), _check(KEY_FIELD[to_label])
        rel = _check(rel)
        _, counters = self._run(
            f"MATCH (a:{fl} {{{fk}: $__f}}) MATCH (b:{tl} {{{tk}: $__t}}) "
            f"MERGE (a)-[r:{rel}]->(b) ON CREATE SET r = $props",
            {"__f": from_key, "__t": to_key, "props": props},
        )
        return counters.relationships_created > 0

    def cypher(self, query: str, params: dict | None = None):
        """Escape hatch for the demo: ``inspect-graph --cypher '...'``."""
        return self._run(query, params)[0]

    def _in_scope(self, props: dict) -> bool:
        if not self.txn_id:
            return True
        for key in KEY_FIELD.values():
            value = props.get(key)
            if isinstance(value, str) and (
                value == self.txn_id or value.startswith(f"{self.txn_id}:")
            ):
                return True
        return False

    def snapshot(self) -> dict:
        # One server database holds every transaction, so the snapshot keeps the
        # nodes whose natural key belongs to this transaction and the edges whose
        # two ends do. File backends hold one transaction and need no filter.
        nodes = []
        for row in self.cypher("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props"):
            props = dict(row["props"] or {})
            if not self._in_scope(props):
                continue
            labels = row["labels"] or []
            nodes.append({"label": sorted(labels)[0] if labels else "", "props": props})
        edges = []
        for row in self.cypher(
            "MATCH (a)-[r]->(b) RETURN type(r) AS type, properties(a) AS from_props, "
            "properties(b) AS to_props, properties(r) AS props"
        ):
            from_props, to_props = dict(row["from_props"] or {}), dict(row["to_props"] or {})
            if not (self._in_scope(from_props) and self._in_scope(to_props)):
                continue
            edges.append({
                "type": row["type"],
                "from": from_props,
                "to": to_props,
                "props": dict(row["props"] or {}),
            })
        return _canonical(nodes, edges)

    def close(self) -> None:
        self._driver.close()


class RelateGraph(GraphClient):
    backend = "relate"

    def __init__(self, path: Path) -> None:
        super().__init__()
        import relate  # noqa: PLC0415 -- optional dependency, imported on use

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = relate.connect(str(path))

    def _exists(self, label: str, key_name: str, key_value: str) -> bool:
        row = self._conn.execute(
            f"MATCH (n:{_check(label)} {{{_check(key_name)}: $k}}) RETURN count(n) AS n",
            {"k": key_value},
        ).single()
        return bool(row and row["n"])

    def _merge_node(self, label: str, key_name: str, key_value: str, props: dict) -> bool:
        created = not self._exists(label, key_name, key_value)
        wanted = {key_name: key_value, **props}
        rows = self._conn.execute(
            f"MATCH (n:{_check(label)} {{{_check(key_name)}: $k}}) RETURN properties(n) AS p",
            {"k": key_value},
        ).data()
        existing = (rows[0] if rows else {}).get("p") or {}
        stale = [k for k in existing if k not in wanted]
        sets = ", ".join(f"n.{_check(k)} = ${k}" for k in wanted if k != key_name)
        query = f"MERGE (n:{_check(label)} {{{_check(key_name)}: $__key}})"
        if sets:
            query += f" SET {sets}"
        if stale:
            # SQLite and Neo4j replace the whole property map on a merge, so a
            # property the new write omits has to go rather than linger.
            query += " REMOVE " + ", ".join(f"n.{_check(k)}" for k in stale)
        self._conn.execute(query, {**wanted, "__key": key_value})
        return created

    def _merge_edge(self, rel: str, from_label: str, from_key: str,
                    to_label: str, to_key: str, props: dict) -> bool:
        fl, fk = _check(from_label), _check(KEY_FIELD[from_label])
        tl, tk = _check(to_label), _check(KEY_FIELD[to_label])
        rel = _check(rel)
        exists = self._conn.execute(
            f"MATCH (a:{fl} {{{fk}: $f}})-[r:{rel}]->(b:{tl} {{{tk}: $t}}) RETURN count(r) AS n",
            {"f": from_key, "t": to_key},
        ).single()
        created = not (exists and exists["n"])
        query = (
            f"MATCH (a:{fl} {{{fk}: $__f}}) MATCH (b:{tl} {{{tk}: $__t}}) "
            f"MERGE (a)-[r:{rel}]->(b)"
        )
        sets = ", ".join(f"r.{_check(k)} = ${k}" for k in props)
        if created and sets:
            # Edge properties are written on creation only, as in the other two.
            query += f" SET {sets}"
        self._conn.execute(query, {**props, "__f": from_key, "__t": to_key})
        return created

    def cypher(self, query: str, params: dict | None = None):
        """Escape hatch for the demo: ``inspect-graph --cypher '...'``."""
        return self._conn.execute(query, params or {}).data()

    def snapshot(self) -> dict:
        nodes = []
        for row in self._conn.execute(
            "MATCH (n) RETURN labels(n) AS labels, properties(n) AS props"
        ).data():
            labels = row["labels"] or []
            props = dict(row["props"] or {})
            nodes.append({"label": sorted(labels)[0] if labels else "", "props": props})
        edges = []
        for rel_type in _distinct_rel_types(self):
            for row in self._conn.execute(
                "MATCH (a)-[r]->(b) WHERE type(r) = $t "
                "RETURN properties(a) AS from_props, properties(b) AS to_props, properties(r) AS props",
                {"t": rel_type},
            ).data():
                edges.append({
                    "type": rel_type,
                    "from": dict(row["from_props"] or {}),
                    "to": dict(row["to_props"] or {}),
                    "props": dict(row["props"] or {}),
                })
        return _canonical(nodes, edges)

    def close(self) -> None:
        self._conn.close()


def _distinct_rel_types(client: RelateGraph) -> list[str]:
    rows = client._conn.execute("MATCH ()-[r]->() RETURN DISTINCT type(r) AS t").data()
    return sorted(r["t"] for r in rows)


class SQLiteGraph(GraphClient):
    backend = "sqlite"

    def __init__(self, path: Path) -> None:
        super().__init__()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(str(path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS nodes (label TEXT NOT NULL, key TEXT NOT NULL, "
            "props TEXT NOT NULL, PRIMARY KEY (label, key))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS edges (rel TEXT NOT NULL, "
            "from_label TEXT NOT NULL, from_key TEXT NOT NULL, "
            "to_label TEXT NOT NULL, to_key TEXT NOT NULL, props TEXT NOT NULL, "
            "PRIMARY KEY (rel, from_label, from_key, to_label, to_key))"
        )
        self._db.commit()

    def _merge_node(self, label: str, key_name: str, key_value: str, props: dict) -> bool:
        cur = self._db.execute(
            "INSERT OR IGNORE INTO nodes (label, key, props) VALUES (?, ?, ?)",
            (label, key_value, json.dumps({key_name: key_value, **props}, sort_keys=True)),
        )
        created = cur.rowcount > 0
        if not created:
            self._db.execute(
                "UPDATE nodes SET props = ? WHERE label = ? AND key = ?",
                (json.dumps({key_name: key_value, **props}, sort_keys=True), label, key_value),
            )
        self._db.commit()
        return created

    def _merge_edge(self, rel: str, from_label: str, from_key: str,
                    to_label: str, to_key: str, props: dict) -> bool:
        cur = self._db.execute(
            "INSERT OR IGNORE INTO edges (rel, from_label, from_key, to_label, to_key, props) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (rel, from_label, from_key, to_label, to_key, json.dumps(props, sort_keys=True)),
        )
        self._db.commit()
        return cur.rowcount > 0

    def snapshot(self) -> dict:
        nodes = [
            {"label": label, "props": json.loads(props)}
            for label, props in self._db.execute("SELECT label, props FROM nodes")
        ]
        edges = [
            {
                "type": rel,
                "from": json.loads(self._db.execute(
                    "SELECT props FROM nodes WHERE label = ? AND key = ?", (fl, fk)
                ).fetchone()[0]),
                "to": json.loads(self._db.execute(
                    "SELECT props FROM nodes WHERE label = ? AND key = ?", (tl, tk)
                ).fetchone()[0]),
                "props": json.loads(props),
            }
            for rel, fl, fk, tl, tk, props in self._db.execute(
                "SELECT rel, from_label, from_key, to_label, to_key, props FROM edges"
            )
        ]
        return _canonical(nodes, edges)

    def close(self) -> None:
        self._db.close()


def _canonical(nodes: list[dict], edges: list[dict]) -> dict:
    key = lambda item: json.dumps(item, sort_keys=True)  # noqa: E731
    return {"nodes": sorted(nodes, key=key), "edges": sorted(edges, key=key)}


def open_graph(settings, instance_id: str) -> GraphClient:
    """Neo4j when configured, else Relate when available, else SQLite. Logged, never silent.

    Asking for a backend explicitly never falls back: a missing server or package
    is an error naming what is missing, so a run cannot quietly report a graph it
    did not write.
    """
    base = Path(settings.state_dir) / instance_id
    wanted = settings.graph_backend

    if wanted in ("auto", "neo4j"):
        if settings.neo4j_uri:
            graph = Neo4jGraph(
                settings.neo4j_uri,
                settings.neo4j_user,
                settings.neo4j_password,
                database=settings.neo4j_database,
                txn_id=instance_id.removeprefix("wf-"),
            )
            log.info("graph backend: neo4j (%s db=%s)", graph.uri,
                     graph.database or "default")
            return graph
        if wanted == "neo4j":
            raise RuntimeError(
                "GRAPH_BACKEND=neo4j but NEO4J_URI is not set; "
                "set NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD"
            )
        log.info("NEO4J_URI not set; not using the neo4j graph backend")

    if wanted in ("auto", "relate"):
        try:
            graph = RelateGraph(base / "transaction.rl")
            log.info("graph backend: relate (%s)", graph.path)
            return graph
        except ImportError:
            if wanted == "relate":
                raise
            log.info("relate-db not installed; using the SQLite graph backend")
        except Exception as exc:  # noqa: BLE001 -- any engine error falls back, loudly
            if wanted == "relate":
                raise
            log.warning("relate backend unusable (%s); using the SQLite graph backend", type(exc).__name__)
    graph = SQLiteGraph(base / "graph.db")
    log.info("graph backend: sqlite (%s)", graph.path)
    return graph
