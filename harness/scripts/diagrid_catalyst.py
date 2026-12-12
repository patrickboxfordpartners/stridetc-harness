"""Run the six-step workflow on Diagrid Catalyst, their cloud Dapr runtime.

    .venv/bin/python scripts/diagrid_catalyst.py --check
    .venv/bin/python scripts/diagrid_catalyst.py run --txn txn_001
    .venv/bin/python scripts/diagrid_catalyst.py run --txn txn_001 --auto-approve

What lives where: Catalyst owns the workflow state, its history and the timer for
the approval event; this process is the worker that executes the activities, so
the model calls and the graph writes still happen here, against whatever backend
``GRAPH_BACKEND`` selects.

Credentials: only ``DIAGRID_API_KEY`` is needed. The app identity and its API
token are created on first use and fetched again on every run — nothing is
written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

API_URL = os.environ.get("DIAGRID_API_URL", "https://api.r1.diagrid.io")
PROJECT = os.environ.get("DIAGRID_PROJECT", "default")
APP = os.environ.get("DIAGRID_APP", "stridetc-harness")
BASE = f"{API_URL}/apis/cra.diagrid.io/v1beta1"
WORKFLOW = "transaction_workflow"


def _api_headers() -> dict:
    key = os.environ.get("DIAGRID_API_KEY", "")
    if not key:
        raise SystemExit("DIAGRID_API_KEY is not set")
    return {"x-diagrid-api-key": key, "accept": "application/json",
            "content-type": "application/json"}


def ensure_app() -> dict:
    """The app identity, created if this is the first run."""
    r = httpx.get(f"{BASE}/projects/{PROJECT}/appids/{APP}", headers=_api_headers(), timeout=30)
    if r.status_code == 404:
        body = {"apiVersion": "cra.diagrid.io/v1beta1", "kind": "AppIdentity",
                "metadata": {"name": APP}, "spec": {}}
        created = httpx.post(f"{BASE}/projects/{PROJECT}/appids", headers=_api_headers(),
                             json=body, timeout=30)
        if created.status_code >= 300:
            raise SystemExit(f"creating app identity failed: {created.status_code} {created.text}")
        for _ in range(30):
            r = httpx.get(f"{BASE}/projects/{PROJECT}/appids/{APP}", headers=_api_headers(),
                          timeout=30)
            if r.status_code == 200 and r.json()["status"].get("apiToken"):
                break
            time.sleep(2)
    r.raise_for_status()
    return r.json()


def endpoints() -> tuple[str, str]:
    project = httpx.get(f"{BASE}/projects/{PROJECT}", headers=_api_headers(), timeout=30).json()
    status = project.get("status", {})
    eps = status.get("endpoints") or {}
    http = (eps.get("http") or {}).get("url") or ""
    grpc = (eps.get("grpc") or {}).get("url") or ""
    if not http or not grpc:
        raise SystemExit(f"project {PROJECT} reports no endpoints: {json.dumps(status)[:300]}")
    return http.rstrip("/"), grpc.rstrip("/")


def check() -> int:
    app = ensure_app()
    token = app["status"]["apiToken"]
    http, grpc = endpoints()
    r = httpx.get(f"{http}/v1.0/metadata", headers={"dapr-api-token": token}, timeout=30)
    if r.status_code != 200:
        print(f"FAIL {r.status_code} {r.text[:300]}")
        return 5
    meta = r.json()
    stores = [c["name"] for c in meta.get("components", [])
              if "workflow" in c["name"] or "workflow" in c["type"]]
    print(f"PASS app={meta.get('id')} project={PROJECT}")
    print(f"     http={http}")
    print(f"     grpc={grpc}")
    print(f"     features={','.join(meta.get('enabledFeatures', []))}")
    print(f"     workflow stores={','.join(stores) or 'none'}")
    return 0


def run(txn: str, auto_approve: bool, approve_after: float,
        kill_after: float | None = None, purge: bool = False) -> int:
    app = ensure_app()
    token = app["status"]["apiToken"]
    http, grpc = endpoints()
    os.environ["DAPR_GRPC_ENDPOINT"] = grpc if "://" in grpc else f"https://{grpc}"
    os.environ["DAPR_API_TOKEN"] = token
    os.environ["DAPR_HTTP_ENDPOINT"] = http

    from src.workflow.diagrid_workflow import build_runtime  # noqa: PLC0415 - after env

    runtime = build_runtime()
    runtime.start()
    if not runtime.wait_for_worker_ready(60):
        print("worker did not become ready", file=sys.stderr)
        return 5
    print(f"worker ready; orchestrating on Catalyst project={PROJECT} app={APP}")

    instance = f"closing-txn-{txn}"
    headers = {"dapr-api-token": token, "content-type": "application/json"}
    start = httpx.post(
        f"{http}/v1.0/workflows/dapr/{WORKFLOW}/start",
        params={"instanceID": instance},
        headers=headers,
        json={"txn_id": txn, "auto_approve": auto_approve},
        timeout=60,
    )
    print(f"instance: {instance}")
    print("start:", start.status_code, start.text[:200])
    if start.status_code >= 300 and "exists" in start.text.lower():
        print("instance already exists -> attaching (resume)")
    elif start.status_code >= 300:
        runtime.shutdown()
        return 5

    approved = False
    deadline = time.time() + 600
    kill_deadline = time.time() + kill_after if kill_after else None
    status = {}
    last_update = ""
    idle_since = time.time()
    while time.time() < deadline:
        if kill_deadline and not approved and time.time() >= kill_deadline:
            print(f"  SIGKILL self at {time.time() - kill_deadline + kill_after:.1f}s "
                  f"while the instance is {status.get('runtimeStatus', 'starting')}")
            sys.stdout.flush()
            os.kill(os.getpid(), signal.SIGKILL)
        r = httpx.get(f"{http}/v1.0/workflows/dapr/{instance}", headers=headers, timeout=30)
        status = r.json() if r.status_code == 200 else {"error": r.text[:200]}
        state = (status.get("runtimeStatus") or "").upper()
        if state in {"COMPLETED", "FAILED", "TERMINATED", "CANCELED"}:
            print(f"  {state}")
            break
        # A workflow parked on wait_for_external_event stays RUNNING with no new
        # history, which is exactly an idle instance: that is the pause.
        updated = status.get("lastUpdatedAt", "")
        if updated != last_update:
            last_update, idle_since = updated, time.time()
        elif not auto_approve and not approved and time.time() - idle_since >= approve_after:
            print(f"  {state} -> raising the approval event (idle {approve_after:.0f}s)")
            up = httpx.post(
                f"{http}/v1.0/workflows/dapr/{instance}/raiseEvent/{APPROVAL_EVENT}",
                headers=headers,
                json={"decision": "approved", "approver": "catalyst-demo (scripted)",
                      "note": "raised by the demo runner after the pause"},
                timeout=60,
            )
            print("approval event:", up.status_code)
            approved = True
            idle_since = time.time()
        time.sleep(3)

    print(json.dumps(status, indent=1)[:1200])
    if purge:
        httpx.post(f"{http}/v1.0/workflows/dapr/{instance}/purge", headers=headers, timeout=30)
        print(f"purged {instance}")
    else:
        print(f"kept {instance} - status endpoint and console history survive this run")
    runtime.shutdown()
    ok = (status.get("runtimeStatus") or "").upper() == "COMPLETED"
    print("COMPLETED on Catalyst" if ok else "did not complete")
    return 0 if ok else 5


APPROVAL_EVENT = "approval"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="prove the Catalyst runtime answers")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the six steps with Catalyst as the orchestrator")
    r.add_argument("--txn", default="txn_001")
    r.add_argument("--auto-approve", action="store_true")
    r.add_argument("--approve-after", type=float, default=8.0,
                   help="seconds to wait before raising the approval event")
    r.add_argument("--kill-after", type=float, default=None,
                   help="SIGKILL this worker N seconds in, to rehearse activity retry")
    r.add_argument("--purge", action="store_true",
                   help="delete the instance at the end (off by default: keep the history)")
    args = p.parse_args()
    if args.check or args.cmd is None:
        return check()
    return run(args.txn, args.auto_approve, args.approve_after,
               kill_after=args.kill_after, purge=args.purge)


if __name__ == "__main__":
    raise SystemExit(main())
