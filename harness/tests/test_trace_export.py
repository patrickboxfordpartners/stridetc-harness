"""Trace export: it must deliver when it can, and never break a closing when it can't.

The exporter is the Nasiko trace seam. Two properties matter and neither was
tested before: the body that leaves the process is the run's trace block, and a
collector that is down, slow or erroring cannot turn a completed closing into a
failed run.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.trace.export import DELIVERED, LOCAL_ONLY, export_trace  # noqa: E402

TRACE = {
    "trace_id": "20261211T150000Z",
    "instance_id": "wf-txn_001",
    "status": "completed",
    "retried_steps": ["await_approval"],
    "failed_steps": [],
}


class _Collector(BaseHTTPRequestHandler):
    status = 202
    received: list = []

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        type(self).received.append({
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "body": json.loads(self.rfile.read(length) or b"{}"),
        })
        self.send_response(type(self).status)
        self.end_headers()

    def log_message(self, *_args):  # keep the test output clean
        pass


@pytest.fixture
def collector():
    _Collector.received = []
    _Collector.status = 202
    server = HTTPServer(("127.0.0.1", 0), _Collector)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_port}/v1/traces"
    server.shutdown()
    server.server_close()


def test_posts_the_trace_block_and_reports_delivery(collector):
    _server, url = collector
    report = export_trace(TRACE, url=url, token="test-token", timeout=2.0)

    assert report == {"exporter": DELIVERED, "delivered": True, "error": None}
    assert len(_Collector.received) == 1
    sent = _Collector.received[0]
    assert sent["path"] == "/v1/traces"
    assert sent["auth"] == "Bearer test-token"
    assert sent["body"] == TRACE


def test_an_erroring_collector_keeps_the_local_artifact(collector):
    _server, url = collector
    _Collector.status = 503

    report = export_trace(TRACE, url=url, timeout=2.0)

    assert report["exporter"] == LOCAL_ONLY
    assert report["delivered"] is False
    assert "503" in (report["error"] or "")


def test_an_unreachable_collector_does_not_raise():
    # Port 1 on loopback refuses immediately; nothing should escape as an exception.
    report = export_trace(TRACE, url="http://127.0.0.1:1/v1/traces", timeout=1.0)

    assert report["exporter"] == LOCAL_ONLY
    assert report["delivered"] is False
    assert report["error"]


def test_with_no_endpoint_configured_nothing_leaves_the_process(monkeypatch):
    monkeypatch.delenv("NASIKO_TRACE_URL", raising=False)

    report = export_trace(TRACE)

    assert report == {"exporter": LOCAL_ONLY, "delivered": False, "error": None}


def test_endpoint_and_token_come_from_the_environment(collector, monkeypatch):
    _server, url = collector
    monkeypatch.setenv("NASIKO_TRACE_URL", url)
    monkeypatch.setenv("NASIKO_API_KEY", "env-token")

    report = export_trace(TRACE, timeout=2.0)

    assert report["delivered"] is True
    assert _Collector.received[0]["auth"] == "Bearer env-token"
