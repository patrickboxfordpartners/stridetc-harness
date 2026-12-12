"""Durable state: the run ledger, per-step journal and approval events.

This is what makes ``approve`` work after a crash. The workflow instance id is
derived from the transaction (``wf-txn_001``), so a restarted process finds the
same journal instead of starting a new run, and an approval can be recorded by a
different process than the one that paused.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

TERMINAL = ("completed", "failed")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def instance_for(transaction_id: str) -> str:
    return f"wf-{transaction_id}"


class InstanceLocked(RuntimeError):
    """Another process is already driving this transaction."""


class StateStore:
    def __init__(self, state_dir: Path | str) -> None:
        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        self.path = Path(state_dir) / "state.db"
        self._db = sqlite3.connect(str(self.path), timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS runs (instance_id TEXT PRIMARY KEY, txn_id TEXT NOT NULL, "
            "status TEXT NOT NULL, llm_calls INTEGER NOT NULL DEFAULT 0, "
            "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS steps (instance_id TEXT NOT NULL, idx INTEGER NOT NULL, "
            "name TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, "
            "result TEXT, prompt_tokens INTEGER NOT NULL DEFAULT 0, "
            "completion_tokens INTEGER NOT NULL DEFAULT 0, llm_calls INTEGER NOT NULL DEFAULT 0, "
            "updated_at TEXT NOT NULL, PRIMARY KEY (instance_id, name))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS approvals (instance_id TEXT PRIMARY KEY, decision TEXT NOT NULL, "
            "approver TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', decided_at TEXT NOT NULL)"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "instance_id TEXT NOT NULL, run_id TEXT NOT NULL, kind TEXT NOT NULL, "
            "payload TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        self._db.commit()

    # -- runs -----------------------------------------------------------
    def ensure_run(self, instance_id: str, txn_id: str) -> None:
        cur = self._db.execute("SELECT 1 FROM runs WHERE instance_id = ?", (instance_id,))
        if cur.fetchone():
            return
        stamp = now()
        self._db.execute(
            "INSERT INTO runs (instance_id, txn_id, status, created_at, updated_at) "
            "VALUES (?, ?, 'running', ?, ?)",
            (instance_id, txn_id, stamp, stamp),
        )
        self._db.commit()

    def set_status(self, instance_id: str, status: str) -> None:
        self._db.execute(
            "UPDATE runs SET status = ?, updated_at = ? WHERE instance_id = ?",
            (status, now(), instance_id),
        )
        self._db.commit()

    def run(self, instance_id: str) -> dict | None:
        row = self._db.execute("SELECT * FROM runs WHERE instance_id = ?", (instance_id,)).fetchone()
        return dict(row) if row else None

    def transactions(self) -> list[str]:
        rows = self._db.execute("SELECT txn_id FROM runs ORDER BY txn_id").fetchall()
        return [row["txn_id"] for row in rows]

    def add_llm_calls(self, instance_id: str, calls: int) -> None:
        self._db.execute(
            "UPDATE runs SET llm_calls = llm_calls + ?, updated_at = ? WHERE instance_id = ?",
            (calls, now(), instance_id),
        )
        self._db.commit()

    # -- steps ----------------------------------------------------------
    def steps(self, instance_id: str) -> dict[str, dict]:
        rows = self._db.execute(
            "SELECT * FROM steps WHERE instance_id = ? ORDER BY idx", (instance_id,)
        ).fetchall()
        return {r["name"]: dict(r) for r in rows}

    def start_step(self, instance_id: str, idx: int, name: str) -> int:
        row = self._db.execute(
            "SELECT attempts FROM steps WHERE instance_id = ? AND name = ?", (instance_id, name)
        ).fetchone()
        attempts = (row["attempts"] if row else 0) + 1
        self._db.execute(
            "INSERT INTO steps (instance_id, idx, name, status, attempts, result, updated_at) "
            "VALUES (?, ?, ?, 'running', ?, NULL, ?) "
            "ON CONFLICT(instance_id, name) DO UPDATE SET status = 'running', "
            "attempts = excluded.attempts, result = NULL, updated_at = excluded.updated_at",
            (instance_id, idx, name, attempts, now()),
        )
        self._db.commit()
        return attempts

    def complete_step(self, instance_id: str, name: str, result: dict,
                      prompt_tokens: int = 0, completion_tokens: int = 0, llm_calls: int = 0) -> None:
        self._db.execute(
            "UPDATE steps SET status = 'completed', result = ?, prompt_tokens = ?, "
            "completion_tokens = ?, llm_calls = ?, updated_at = ? "
            "WHERE instance_id = ? AND name = ?",
            (json.dumps(result, sort_keys=True), prompt_tokens, completion_tokens,
             llm_calls, now(), instance_id, name),
        )
        self._db.commit()

    def mark_awaiting(self, instance_id: str, name: str, request: dict) -> None:
        self._db.execute(
            "UPDATE steps SET status = 'awaiting', result = ?, updated_at = ? "
            "WHERE instance_id = ? AND name = ?",
            (json.dumps(request, sort_keys=True), now(), instance_id, name),
        )
        self._db.commit()

    # -- approvals ------------------------------------------------------
    def record_approval(self, instance_id: str, decision: str, approver: str, note: str = "") -> None:
        self._db.execute(
            "INSERT INTO approvals (instance_id, decision, approver, note, decided_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(instance_id) DO UPDATE SET "
            "decision = excluded.decision, approver = excluded.approver, "
            "note = excluded.note, decided_at = excluded.decided_at",
            (instance_id, decision, approver, note, now()),
        )
        self._db.commit()

    def approval(self, instance_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT * FROM approvals WHERE instance_id = ?", (instance_id,)
        ).fetchone()
        return dict(row) if row else None

    # -- audit ----------------------------------------------------------
    def event(self, instance_id: str, run_id: str, kind: str, payload: dict | None = None) -> None:
        self._db.execute(
            "INSERT INTO events (instance_id, run_id, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)",
            (instance_id, run_id, kind, json.dumps(payload or {}, sort_keys=True), now()),
        )
        self._db.commit()

    def events(self, instance_id: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT * FROM events WHERE instance_id = ? ORDER BY id", (instance_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def lock_instance(self, instance_id: str) -> None:
        """Hold an exclusive lock on this transaction for the life of the store.

        The lock is an OS file lock, so it is released if this process dies —
        which is what makes the crash-and-resume path work — and two workers
        cannot execute the same step at once.
        """
        import fcntl  # noqa: PLC0415 - POSIX only, imported where it is used

        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path.with_suffix(".lock"), "w")  # noqa: SIM115 - held until close
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise InstanceLocked(
                f"another process is already running this transaction ({exc.strerror})"
            ) from exc
        handle.write(instance_id)
        handle.flush()
        self._lock = handle

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            try:
                lock.close()
            finally:
                self._lock = None
        self._db.close()
