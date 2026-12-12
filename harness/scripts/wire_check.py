"""Is the harness wired to its vendors right now? One command, one line each.

    .venv/bin/python scripts/wire_check.py
    .venv/bin/python scripts/wire_check.py --only nasiko
    .venv/bin/python scripts/wire_check.py --timeout 60

Each check is a real call, not a configuration read:

- ``nasiko``  — one live completion through the provider ``LLM_PROVIDER`` names:
  Anthropic's ``/v1/messages``, or ``NASIKO_BASE_URL/chat/completions``
- ``trace``   — the run's trace block POSTed to the ingest and acknowledged
- ``diagrid`` — the workflow runtime starts, a worker becomes ready, it shuts down

Exit codes: 0 every check passed, 5 something is not wired or not reachable.

Nothing here changes a transaction. The model call is a fixed two-word prompt and
the trace block is synthetic, so it is safe to run against a live account.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ANTHROPIC_DEFAULT_MODEL  # noqa: E402
from src.llm.client import (  # noqa: E402
    AnthropicLLM,
    LLMError,
    NasikoLLM,
    OpenAICompatibleLLM,
)
from src.trace.export import LOCAL_ONLY, export_trace  # noqa: E402

PASS, FAIL, SKIP = "PASS", "FAIL", "not configured"

SAMPLE_TRACE = {
    "trace_id": "wire-check",
    "instance_id": "wf-wire-check",
    "status": "completed",
    "events": [],
    "retried_steps": [],
    "failed_steps": [],
}

PROMPT = "Reply with {\"ok\": true} and nothing else."
GROUNDING = {"ok": True}


@dataclass
class Report:
    name: str
    status: str
    detail: str
    ms: int = 0

    def line(self) -> str:
        timing = f"{self.ms:>5} ms  " if self.ms else "        "
        return f"{self.name:<16} {self.status:<14} {timing}{self.detail}"


def _provider() -> str:
    return (os.environ.get("LLM_PROVIDER") or "openai").strip().lower()


def check_gateway(timeout: float) -> Report:
    """One live completion through whichever provider ``LLM_PROVIDER`` names."""
    detail = ""
    if _provider() == "anthropic":
        name = "anthropic gateway"
        missing = [n for n in ("ANTHROPIC_API_KEY",) if not (os.environ.get(n) or "").strip()]
        if missing:
            return Report(name, SKIP, f"set {', '.join(missing)}")
        client = AnthropicLLM(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            model=(os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_DEFAULT_MODEL),
            base_url=os.environ.get("ANTHROPIC_BASE_URL") or "",
            timeout=timeout,
        )
    elif _provider() == "nasiko":
        name = "nasiko router"
        base_url = (os.environ.get("NASIKO_BASE_URL") or "").rstrip("/")
        try:
            from src.nasiko_auth import NasikoAuthError, NasikoTokenSource  # noqa: PLC0415

            tokens = NasikoTokenSource.discover(timeout=timeout)
        except ImportError as exc:
            return Report(name, FAIL, f"nasiko auth module unavailable: {exc}")
        except Exception as exc:  # noqa: BLE001 - a bad credential file is the answer
            return Report(name, SKIP, str(exc))
        client = NasikoLLM(
            tokens,
            model=os.environ.get("NASIKO_MODEL") or "router",
            base_url=base_url,
            timeout=timeout,
        )
        detail = f"cluster={tokens.credentials.describe()} agent={tokens.agent_id}"
    else:
        name = "openai gateway"
        missing = [n for n in ("NASIKO_BASE_URL", "NASIKO_API_KEY", "NASIKO_MODEL")
                   if not (os.environ.get(n) or "").strip()]
        if missing:
            return Report(name, SKIP, f"set {', '.join(missing)}")
        client = OpenAICompatibleLLM(
            base_url=os.environ["NASIKO_BASE_URL"],
            api_key=os.environ["NASIKO_API_KEY"],
            model=os.environ["NASIKO_MODEL"],
            timeout=timeout,
        )
    

    started = time.monotonic()
    try:
        result = client.complete_json("analyze", PROMPT, GROUNDING)
    except LLMError as exc:
        return Report(name, FAIL, str(exc), int((time.monotonic() - started) * 1000))
    ms = int((time.monotonic() - started) * 1000)
    if not isinstance(result.payload, dict):
        return Report(name, FAIL, "answer was not a JSON object", ms)
    retried = f" retries={client.retries}" if getattr(client, "retries", 0) else ""
    return Report(name, PASS,
                  f"model={result.model} tokens={result.prompt_tokens}+{result.completion_tokens}"
                  f"{retried}{detail}",
                  ms)


# The gateway check was Nasiko-only before Anthropic was wired in; the name stays
# so existing callers and docs keep working.
check_nasiko = check_gateway


def check_trace(timeout: float) -> Report:
    if not (os.environ.get("NASIKO_TRACE_URL") or "").strip():
        return Report("trace ingest", SKIP, "set NASIKO_TRACE_URL")

    started = time.monotonic()
    report = export_trace(SAMPLE_TRACE, timeout=timeout)
    ms = int((time.monotonic() - started) * 1000)
    if report["exporter"] == LOCAL_ONLY:
        return Report("trace ingest", FAIL,
                      report["error"] or f"kept local artifact ({LOCAL_ONLY})", ms)
    return Report("trace ingest", PASS, f"delivered as {report['exporter']}", ms)


def check_diagrid(timeout: float) -> Report:
    """Catalyst answers for this app, or a local sidecar is up. Spot the cloud first."""
    if (os.environ.get("DIAGRID_API_KEY") or "").strip():
        started = time.monotonic()
        try:
            from diagrid_catalyst import APP, PROJECT, ensure_app, endpoints  # noqa: PLC0415

            import httpx  # noqa: PLC0415 - only the Catalyst path needs an HTTP client

            app = ensure_app()
            token = app["status"]["apiToken"]
            http, grpc = endpoints()
            r = httpx.get(f"{http}/v1.0/metadata",
                          headers={"dapr-api-token": token}, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - any API failure is the answer
            return Report("diagrid runtime", FAIL, f"{type(exc).__name__}: {exc}",
                          int((time.monotonic() - started) * 1000))
        ms = int((time.monotonic() - started) * 1000)
        if r.status_code != 200:
            return Report("diagrid runtime", FAIL, f"HTTP {r.status_code} {r.text[:120]}", ms)
        meta = r.json()
        return Report("diagrid runtime", PASS,
                      f"Catalyst project={PROJECT} app={meta.get('id')} ({APP}), "
                      f"grpc={grpc.split('://')[-1]}", ms)

    if not (os.environ.get("DAPR_HOST") or "").strip():
        return Report("diagrid runtime", SKIP,
                      "set DIAGRID_API_KEY (Catalyst) or DAPR_HOST (local sidecar)")

    try:
        from src.workflow.diagrid_workflow import DAPR_AVAILABLE, build_runtime
    except ImportError as exc:
        return Report("diagrid runtime", FAIL, f"import failed: {exc}")
    if not DAPR_AVAILABLE:
        return Report("diagrid runtime", FAIL, "dapr-ext-workflow is not installed")

    started = time.monotonic()
    runtime = build_runtime()
    try:
        runtime.start()
        ready = runtime.wait_for_worker_ready(timeout)
    except Exception as exc:  # noqa: BLE001 - any runtime failure is the answer
        return Report("diagrid runtime", FAIL, f"{type(exc).__name__}: {exc}",
                      int((time.monotonic() - started) * 1000))
    finally:
        try:
            runtime.shutdown()
        except Exception:  # noqa: BLE001 - shutdown noise must not hide the result
            pass
    ms = int((time.monotonic() - started) * 1000)
    if not ready:
        return Report("diagrid runtime", FAIL, "worker did not become ready", ms)
    return Report("diagrid runtime", PASS, "worker ready, runtime closed", ms)


def check_graph(timeout: float) -> Report:
    """One MERGE round trip through the Neo4j server, cleaned up afterwards."""
    name = "neo4j graph"
    uri = (os.environ.get("NEO4J_URI") or "").strip()
    if not uri:
        return Report(name, SKIP, "set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD")
    try:
        from neo4j import GraphDatabase  # noqa: PLC0415 - optional dependency
    except ImportError:
        return Report(name, FAIL, "the neo4j driver is not installed (pip install neo4j)")

    started = time.monotonic()
    database = (os.environ.get("NEO4J_DATABASE") or "").strip() or None
    driver = GraphDatabase.driver(
        uri,
        auth=((os.environ.get("NEO4J_USER") or "neo4j").strip(),
              os.environ.get("NEO4J_PASSWORD") or ""),
    )
    key = "wire-check"
    try:
        with driver.session(database=database) as session:
            session.run(
                "MERGE (n:RiskFlag {risk_id: $key}) SET n = $props",
                {"key": key, "props": {"risk_id": key, "kind": "wire-check",
                                       "checked_at": int(time.time())}},
            ).consume()
            record = session.run(
                "MATCH (n:RiskFlag {risk_id: $key}) "
                "RETURN n.kind AS kind, count(n) AS n",
                {"key": key},
            ).single()
            session.run(
                "MATCH (n:RiskFlag {risk_id: $key}) DETACH DELETE n", {"key": key}
            ).consume()
    except Exception as exc:  # noqa: BLE001 - any driver or server failure is the answer
        return Report(name, FAIL, f"{type(exc).__name__}: {exc}",
                      int((time.monotonic() - started) * 1000))
    finally:
        driver.close()
    ms = int((time.monotonic() - started) * 1000)
    if not record or record["kind"] != "wire-check" or record["n"] != 1:
        return Report(name, FAIL, f"round trip read back {dict(record) if record else None}", ms)
    return Report(name, PASS, f"{uri} db={database or 'default'} merge+read+delete", ms)


CHECKS = {
    "graph": check_graph,
    "neo4j": check_graph,
    "gateway": check_gateway,
    "nasiko": check_gateway,
    "trace": check_trace,
    "diagrid": check_diagrid,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the harness's vendor wiring.")
    parser.add_argument("--only", choices=sorted(CHECKS), default=None,
                        help="run a single check")
    parser.add_argument("--timeout", type=float, default=15.0,
                        help="seconds per network call (default 15)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    names = [args.only] if args.only else ["nasiko", "trace", "graph", "diagrid"]
    reports = [CHECKS[name](args.timeout) for name in names]

    if args.json:
        print(json.dumps([r.__dict__ for r in reports], indent=2))
    else:
        print(f"{'check':<16} {'status':<14} {'time':>9}  detail")
        for report in reports:
            print(report.line())
        failed = [r.name for r in reports if r.status == FAIL]
        unwired = [r.name for r in reports if r.status == SKIP]
        if failed:
            print(f"\nnot working: {', '.join(failed)}")
        if unwired:
            print(f"needs credentials or a runtime: {', '.join(unwired)}")

    return 0 if all(r.status == PASS for r in reports) else 5


if __name__ == "__main__":
    raise SystemExit(main())
