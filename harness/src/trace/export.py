"""Trace export to the Nasiko trace ingest.

The run's trace block is written into the artifact either way. When
``NASIKO_TRACE_URL`` is set, the same block is also POSTed there, so a hosted
trace store sees the run without the run depending on it.

Fail-open is the contract: a closing must never fail because a trace collector
is down, unreachable or returns 500. Every failure is logged and reported in the
artifact's ``trace.exporter`` field, never raised.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

ENV_TRACE_URL = "NASIKO_TRACE_URL"
ENV_TRACE_TOKEN = "NASIKO_API_KEY"

DELIVERED = "nasiko-trace"
LOCAL_ONLY = "local-artifact-only"

DEFAULT_TIMEOUT = 3.0


def _header(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def export_trace(payload: dict, *, url: str | None = None, token: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT) -> dict:
    """POST ``payload`` to the trace ingest. Returns a report, never raises.

    The report is what the artifact records:
    ``{"exporter": "nasiko-trace"|"local-artifact-only", "delivered": bool, "error": str|None}``
    """
    target = _header(ENV_TRACE_URL) if url is None else url.strip()
    if not target:
        return {"exporter": LOCAL_ONLY, "delivered": False, "error": None}

    secret = _header(ENV_TRACE_TOKEN) if token is None else token.strip()
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["Authorization"] = f"Bearer {secret}"

    try:
        # Request construction is inside the guard too: a bad header or an
        # unserialisable payload must be reported, not raised.
        request = urllib.request.Request(
            target,
            data=json.dumps(payload, default=str).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        log.warning("trace export to %s failed, keeping the local artifact: %s", target, exc)
        return {"exporter": LOCAL_ONLY, "delivered": False, "error": str(exc)}

    if not 200 <= status < 300:
        message = f"trace ingest answered HTTP {status}"
        log.warning("%s, keeping the local artifact", message)
        return {"exporter": LOCAL_ONLY, "delivered": False, "error": message}

    log.info("trace exported to %s", target)
    return {"exporter": DELIVERED, "delivered": True, "error": None}
