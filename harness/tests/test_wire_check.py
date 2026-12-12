"""The wiring check must tell the truth in both directions.

Green when a fake gateway and a fake collector are actually reachable, red (exit
5) when nothing is configured. A check that only reads environment variables
would pass here and fail in front of a vendor, so both paths are exercised
against real sockets.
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
sys.path.insert(0, str(ROOT / "scripts"))

import wire_check  # noqa: E402


class _Vendor(BaseHTTPRequestHandler):
    calls: list = []

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).calls.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                 "body": body})
        if self.path.endswith("/chat/completions"):
            answer = {"choices": [{"message": {"content": '{"ok": true}'}}]}
        else:
            answer = {"accepted": True}
        raw = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_args):
        pass


@pytest.fixture
def vendor():
    _Vendor.calls = []
    server = HTTPServer(("127.0.0.1", 0), _Vendor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    yield base
    server.shutdown()
    server.server_close()


def _clear_env(monkeypatch):
    for name in ("NASIKO_BASE_URL", "NASIKO_API_KEY", "NASIKO_MODEL",
                 "NASIKO_TRACE_URL", "DAPR_HOST"):
        monkeypatch.delenv(name, raising=False)


def test_nasiko_check_calls_the_gateway_and_passes(vendor, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NASIKO_BASE_URL", f"{vendor}/v1")
    monkeypatch.setenv("NASIKO_API_KEY", "test-key")
    monkeypatch.setenv("NASIKO_MODEL", "test-model")

    report = wire_check.check_nasiko(5.0)

    assert report.status == wire_check.PASS
    call = _Vendor.calls[0]
    assert call["path"] == "/v1/chat/completions"
    assert call["auth"] == "Bearer test-key"
    assert call["body"]["model"] == "test-model"


def test_a_wrong_gateway_url_is_a_failure_not_a_pass(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NASIKO_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("NASIKO_API_KEY", "k")
    monkeypatch.setenv("NASIKO_MODEL", "m")

    assert wire_check.check_nasiko(1.0).status == wire_check.FAIL


def test_trace_check_delivers_to_a_live_collector(vendor, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NASIKO_TRACE_URL", f"{vendor}/v1/traces")

    report = wire_check.check_trace(5.0)

    assert report.status == wire_check.PASS
    assert _Vendor.calls[0]["body"]["trace_id"] == "wire-check"


def test_trace_check_fails_when_the_collector_rejects(vendor, monkeypatch):
    _clear_env(monkeypatch)
    problematic = HTTPServer(("127.0.0.1", 0), _Rejecting)
    threading.Thread(target=problematic.serve_forever, daemon=True).start()
    monkeypatch.setenv("NASIKO_TRACE_URL", f"http://127.0.0.1:{problematic.server_port}/v1/traces")
    try:
        assert wire_check.check_trace(2.0).status == wire_check.FAIL
    finally:
        problematic.shutdown()
        problematic.server_close()


class _Rejecting(_Vendor):
    def do_POST(self):  # noqa: N802
        self.send_response(500)
        self.end_headers()


def test_unconfigured_checks_are_not_configured_and_exit_is_5(monkeypatch, capsys):
    _clear_env(monkeypatch)

    code = wire_check.main([])

    out = capsys.readouterr().out
    assert code == 5
    assert "needs credentials or a runtime" in out
    assert wire_check.SKIP in out


def test_all_green_exits_0(vendor, monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("NASIKO_BASE_URL", f"{vendor}/v1")
    monkeypatch.setenv("NASIKO_API_KEY", "test-key")
    monkeypatch.setenv("NASIKO_MODEL", "test-model")
    monkeypatch.setenv("NASIKO_TRACE_URL", f"{vendor}/v1/traces")

    assert wire_check.main(["--only", "nasiko", "--timeout", "5"]) == 0
    assert wire_check.main(["--only", "trace", "--timeout", "5"]) == 0
