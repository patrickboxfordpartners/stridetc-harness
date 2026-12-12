# StrideTC Harness — durable transaction coordinator

A multi-agent harness for a residential real estate transaction that survives
being killed mid-run. Every model call and every graph write is journalled, so a
restarted worker replays what finished, re-executes only the step it was
interrupted in, and ends with the graph it would have had if nothing had gone
wrong.

Built against a hackathon brief for a durable, multi-agent transaction
coordinator: Diagrid Catalyst durable execution, CrewAI-shaped agents, a Neo4j
graph and a gateway-metered model. Three synthetic transactions ship in `fixtures/`.

## The claim, and how to check it

> Kill the process at any step, restart it, and the transaction lands in exactly
> the same graph state, with zero repeated model calls for completed steps and
> zero duplicate graph writes.

`tests/test_crash_matrix.py` asserts that for every one of the six steps:

- the crashed process really dies (`SIGKILL`, exit code `-9`);
- the resumed graph hash equals the clean run's hash, byte for byte;
- every step before the crash point is `replayed` with `llm_calls: 0`;
- the interrupted step is `re-executed`, later steps `executed`;
- model calls on resume equal only those owned by steps at or after the crash.

```bash
# Python 3.12 is required: the Diagrid package does not support 3.11.
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pytest relate-db neo4j
uv pip install --python .venv/bin/python "diagrid[crewai]"   # optional: Dapr + CrewAI paths
.venv/bin/python -m pytest tests -q
```

## Run it

```bash
.venv/bin/python -m src.main run --txn txn_001            # pauses for approval
.venv/bin/python -m src.main approve --txn txn_001 --decision approved \
    --note "seller credits roof and panel"
.venv/bin/python -m src.main run --txn txn_001            # resumes, completes
.venv/bin/python -m src.main status --txn txn_001         # journal and approval
.venv/bin/python -m src.main inspect-graph --txn txn_001  # graph summary
```

Crash demo, in two commands:

```bash
.venv/bin/python simulate_crash.py --txn txn_001 --step 3 --mode after --auto-approve
.venv/bin/python -m src.main run --txn txn_001 --auto-approve
```

The second command prints a step table where steps 0–2 say `replayed ... 0 model
calls`, step 3 says `re-executed`, and the graph line matches the clean run.

Three scenarios, one per fixture:

| Transaction | Documents | What it exercises |
|---|---|---|
| `txn_001` | purchase agreement, inspection, lender conditions | critical panel defect, roof and flue findings, appraisal outstanding → approval gate |
| `txn_002` | purchase agreement, HOA disclosure, pre-approval | special assessment, thin reserves, litigation, condo warrantability, no rate lock |
| `txn_003` | purchase agreement, septic evaluation, title commitment | judgment lien and septic failure outside the parsed contingencies → contingencies created from the documents |

## How it works

```
run --txn txn_001
        │
        ├── steps: extract_documents → map_contingencies → analyze_blockers
        │          → await_approval → plan_tasks → issue_clearance
        │
        ├── every step: agent call (one), then MERGE-only graph writes
        ├── every step result: journalled in .state/state.db before the next step
        └── artifacts: runs/wf-txn_001/run-NN-<run id>.json
```

Six steps, deliberately small, because the demo is about the boundary between
them: a step's result is durable, its in-flight execution is not, so the
interrupted step re-runs and its `MERGE`s must be no-ops for everything it
already wrote.

- **Durable execution** — two runners, one step set. `LocalCheckpointRunner`
  journals each step result in SQLite and replays it; `src/workflow/diagrid_workflow.py`
  declares the same steps as a Dapr workflow whose activities call the same
  functions, and `DiagridRunner` (`--runtime diagrid`) drives that workflow on a
  running Dapr-compatible runtime, then reads the ledger back out of the journal.
- **Agents** — `src/crew/`. Three CrewAI role definitions (extractor, dependency
  analyst, closing coordinator) and one task contract per step. With a live
  gateway and `crewai` installed, the role runs as a real CrewAI agent; otherwise
  the same role, prompt and JSON contract go straight to the gateway.
- **Graph** — `src/graph/`. A Neo4j server over Bolt (`NEO4J_URI`, `GRAPH_BACKEND=neo4j`,
  driver in `pip install neo4j`), Relate (`relate-db`, Neo4j's embedded engine) and a
  SQLite nodes/edges fallback, all behind one interface and all producing the same
  graph hash. Seven labels
  (Transaction, Party, Document, Contingency, RiskFlag, Task, Decision) and eight
  relationships (HAS_PARTY, HAS_CONTINGENCY, HAS_DOCUMENT, EVIDENCED_BY, BLOCKS,
  DEPENDS_ON, ASSIGNED_TO, RESOLVED_BY), defined in `src/graph/schema.py`. Every
  write is a `MERGE` on a natural key, and there are no timestamps or random ids
  in node properties, which is why hashes are comparable across runs.
- **Gateway** — `src/llm/client.py`. An Anthropic client
  (`LLM_PROVIDER=anthropic`, class `AnthropicLLM`, `/v1/messages`), an
  OpenAI-compatible client for Nasiko
  (`NASIKO_BASE_URL`, `NASIKO_API_KEY`, `NASIKO_MODEL`) and a deterministic stub.
  Per-step prompt and completion tokens are counted either way and written to the
  run artifact, so replay savings are a number, not a claim.
- **Secrets** — `src/config.py`. A logging filter and the artifact writer both
  redact registered secret values and key-shaped strings. `.env` is ignored.

## Status, honestly

| Piece | State |
|---|---|
| Neo4j server backend (MERGE, traversal, Cypher via `inspect-graph --cypher`) | Live: Neo4j 5.26 community over Bolt, driver 6.4.1. `wire_check --only neo4j` → PASS (20 ms, merge+read+delete); `txn_001` end to end on it, including a SIGKILL at step 5 and a resume that replayed 5 steps and re-executed 1 at 0 model calls. Evidence: `decks/evidence/live-neo4j-run.txt` |
| Relate graph backend (MERGE, traversal, Cypher via `inspect-graph --cypher`) | Used and verified in this repo |
| SQLite fallback, identical interface and hash | Verified: `test_live_neo4j_snapshot_matches_sqlite` proves the Neo4j snapshot equals SQLite's; a stub `txn_001` run produced the byte-identical graph hash `ca7c1fb8…` on both backends |
| Local checkpoint runner, replay, crash matrix | Verified: one crash test per step, plus approval, rejection, trace and redaction |
| Deterministic stub gateway | Verified (the default when no provider key is set) |
| Anthropic gateway (`LLM_PROVIDER=anthropic LLM_MODE=live`) | Live: `wire_check --only gateway` makes a real call (697 ms, `claude-haiku-5-5`, 91+9 tokens), and full `txn_001` runs have completed against it — the Neo4j crash-resume run and the Catalyst run both used it |
| Activity boundary (`src/workflow/isolated.py`) | Verified: running the six steps as isolated activities lands on the local runner's exact graph hash |
| Dapr workflow definition (`src/workflow/diagrid_workflow.py`) | **Run end to end on Diagrid Catalyst** (project `default`, app `stridetc-harness`): the six steps executed with real model calls, the approval was raised as an external event after the workflow parked, and the instance reached `COMPLETED`. Evidence: `decks/evidence/live-diagrid-catalyst-run.txt` |
| CrewAI Flow persistence (`src/crew/flow.py`) | Verified against crewai 1.15.52: a second flow instance with id `wf-<txn>` restores drafts and makes zero stage calls |
| Nasiko router (`LLM_PROVIDER=nasiko`) | Live: the cluster credential was read from `~/.nasiko/config.json`, the agent registered as integration `eval`, a router token minted, and `/v1/chat/completions` answered **HTTP 400 `No API key for provider 'anthropic'`** — the free cluster has no provider key. Same 400 for `openai` and `gemini`. The credential chain itself is exercised in `tests/test_nasiko_auth.py`; **no model call has succeeded through Nasiko yet** |
| Nasiko model routing | Verified live that the router **ignores the request's `model`** and serves the agent's pinned config: the stock pinned `claude-3-5-haiku` returns `404` from the upstream provider, while a pinned `claude-haiku-5-5` resolves |
| Nasiko traces | The `trace` block in every artifact is POSTed to `NASIKO_TRACE_URL` (bearer `NASIKO_API_KEY`), fail-open, and the artifact records `exporter`/`exported`/`export_error`. Tested against a fake collector; **not delivered to a live Nasiko ingest** |
| Diagrid runner (`--runtime diagrid`) | Orchestration, ledger read-back and the no-runtime refusal are tested against a fake runtime and client; **the local sidecar path has still never been driven**, because this machine has no Docker — the Catalyst path above is what ran live |

The local journal stays the default: run without `--runtime diagrid` and the
harness uses `LocalCheckpointRunner`. Naming a runtime you do not have fails
loudly (exit 5, "diagrid runtime unavailable") instead of silently falling back.

## Dapr workflow (the runtime the event judges)

`src/workflow/diagrid_workflow.py` declares the same six steps as one Dapr
workflow: the orchestrator only sequences, every side effect is an activity
(`src/workflow/isolated.py`), and the approval is an external event.

On Diagrid Catalyst there is no cluster to build and no sidecar to install: the
worker here connects to the project's gRPC endpoint with the app identity's token,
and Catalyst owns the workflow state, history and the wait for the approval event.

```bash
# one line each: is the app registered, is the runtime answering
.venv/bin/python scripts/diagrid_catalyst.py --check

# the six steps, orchestrated in the cloud, with the demo runner raising the
# approval event once the instance parks
GRAPH_BACKEND=neo4j LLM_MODE=live LLM_PROVIDER=anthropic \
  .venv/bin/python scripts/diagrid_catalyst.py run --txn txn_001 --approve-after 8
```

Only `DIAGRID_API_KEY` is needed. The app identity (`stridetc-harness`) is created
on first use and its token is fetched per run — nothing is written to disk. The
activity boundary takes `(context, payload)`: the runtime passes an activity's
input as one positional argument, and the start payload reaches the workflow the
same way.

The local sidecar route (`diagridpy init`, `diagridpy deploy`) still needs Docker
and a kind cluster, which this machine does not have; the CLI installed is
`diagridpy` 0.5.5 with `init`, `deploy` and `chaos`. Catalyst is the route that ran.

## Recovery rehearsal (the event's judging flow)

```bash
# 1. visible progress: steps 0-2 land in the graph and the journal, then SIGKILL
.venv/bin/python simulate_crash.py --txn txn_001 --step 3 --mode after --auto-approve
# 2. the same instance finishes, not a new one
.venv/bin/python -m src.main run --txn txn_001 --auto-approve
.venv/bin/python -m src.main status --txn txn_001
```

Step 2 prints steps 0–2 as `replayed` with `model calls: 0` and step 3 as
`re-executed`; the graph hash in `runs/` equals a clean run's. Do not run a
finishing pass first in the same `STATE_DIR` — a completed instance has nothing
left to interrupt, and the crash injector will report "did not crash".

Every artifact carries a `trace` block — trace id, event log, `retried_steps`,
`failed_steps` — which is what a Nasiko session view would consume. With
`NASIKO_TRACE_URL` set, the same block is POSTed there on run end; a collector
that is down, slow or erroring is logged and recorded (`exported: false`,
`export_error`) and never fails the run.

## Diagrid runtime

First, ask the harness what is actually wired right now:

```bash
.venv/bin/python scripts/wire_check.py          # exit 0 = every vendor is live
.venv/bin/python scripts/wire_check.py --only diagrid --json
```

It makes a real call per vendor — one gateway completion parsed as JSON, a
`MERGE`+read+delete against Neo4j, the synthetic trace block POSTed to the ingest,
and the Catalyst metadata endpoint queried with the app's token — so a pass means
the credential works, not that the variable exists. Exit 5 names what is missing.

```bash
.venv/bin/python -m src.main run --txn txn_001 --auto-approve --runtime diagrid
```

`DiagridRunner` starts the workflow runtime from `src/workflow/diagrid_workflow.py`,
waits for the worker, schedules `transaction_workflow` under instance id
`wf-<txn>`, waits for completion and shuts the runtime down in a `finally`. The
ledger is then read from the journal, so the artifact has the same shape as a
local run with `"runner": "diagrid"`. Without a Dapr sidecar the command exits 5
with `diagrid runtime unavailable`.

## Crew drafts (CrewAI Flow)

```bash
.venv/bin/python -m src.crew.flow --txn txn_001   # first pass: three stage calls
.venv/bin/python -m src.crew.flow --txn txn_001   # second pass: all restored, no calls
```

One JSON document per transaction under `<STATE_DIR>/flows/wf-<txn>.json`. The
flow writes drafts only, never the graph, so a resumed draft cannot disagree
with the durable step journal.

## Configuration

Copy `.env.example` to `.env` (ignored by git) and export secrets from your Vault
rather than writing them into the file. With no `.env`: stub gateway, Relate graph
if importable, local runner.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODE` | `stub` | `stub` or `live` |
| `LLM_PROVIDER` | `openai` | `anthropic` (native Messages API), `nasiko` (router, token minted per run) or `openai` (any OpenAI-compatible endpoint) |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` / `ANTHROPIC_BASE_URL` | — / `claude-haiku-5-5` / `https://api.anthropic.com` | Anthropic endpoint for `LLM_PROVIDER=anthropic` |
| `NASIKO_MODEL` | `router` | model asked of Nasiko's router; the router serves the agent's pinned model |
| `NASIKO_CLUSTER_URL` / `NASIKO_CLUSTER_TOKEN` | — | Nasiko cluster credential for `LLM_PROVIDER=nasiko`; unset, `~/.nasiko/config.json` (what `nasiko login` writes) is used |
| `NASIKO_BASE_URL` / `NASIKO_API_KEY` / `NASIKO_MODEL` | — | OpenAI-compatible gateway for `LLM_PROVIDER=openai` |
| `NASIKO_TRACE_URL` | — | trace ingest for the run's `trace` block; `NASIKO_API_KEY` is the bearer |
| `GRAPH_BACKEND` | `auto` | `auto`, `relate` or `sqlite` |
| `STATE_DIR` | `.state` | journal, approvals and one graph file per instance |
| `RUNS_DIR` | `runs` | run artifacts |

The provider is explicit and never guessed from which key happens to be set: a
missing `ANTHROPIC_API_KEY` is an error naming that variable, not a silent
fall-through to another vendor.

### Anthropic (the default live path)

```bash
export ANTHROPIC_API_KEY="..."          # from Vault; never write it into a file
export LLM_PROVIDER=anthropic
LLM_MODE=live .venv/bin/python -m src.main run --txn txn_001
```

- The client posts to `$ANTHROPIC_BASE_URL/v1/messages` with `x-api-key` and
  `anthropic-version: 2023-06-01`. It is the native Messages API, not the OpenAI
  shim: `system` is a top level field, `max_tokens` is required, and the text
  comes back in `content[].text`.
- No `temperature`: the current models reject it (`400 temperature is
  deprecated for this model`), which the live API itself reported.
- `ANTHROPIC_MODEL` defaults to `claude-haiku-5-5`, the fastest model
  `GET /v1/models` lists on this account.
- Retries: 408/409/429/5xx/529 and timeouts retry twice with backoff, honouring
  `retry-after`. Any other 4xx fails immediately with the status and the API's
  own message. A reply cut off at `max_tokens` is an error, never parsed loosely.
- With `crewai` installed a live role runs as a CrewAI agent, built with the
  `anthropic/` model prefix; without it the same prompt goes straight to the
  client. Tokens are the provider's own `usage` numbers, and each live call logs
  `model call role=... tokens=... latency_ms=...`.

### Nasiko's router (token minted per run)

```bash
export LLM_PROVIDER=nasiko
export NASIKO_MODEL=router
LLM_MODE=live .venv/bin/python scripts/wire_check.py --only nasiko
```

- **No key to paste, and none to leak.** Nasiko issues no long-lived API key for a
  coding agent: the bearer comes from
  `POST /api/agents/{id}/llm-token` and expires ten minutes later. A pasted
  `NASIKO_API_KEY` therefore dies mid-run, so `src/nasiko_auth.py` mints one per
  run, caches it until 60 s before expiry and mints a fresh one on a 401.
- The cluster credential those calls need is the one `nasiko login` already
  stored in `~/.nasiko/config.json` (`active` cluster + `url` + `token`); CI sets
  `NASIKO_CLUSTER_URL` and `NASIKO_CLUSTER_TOKEN` instead. Nothing is written back.
- The agent is registered once per process as integration `eval`
  (`POST /api/agents/coding-integrations`, idempotent — the API only accepts its
  own integration ids, and `eval` is the non-interactive one).
- **The router ignores the `model` field and serves the agent's own LLM config.**
  Verified live: every catalog id returned the same pinned model. `NASIKO_MODEL`
  is therefore a request, not a guarantee — the config decides. On the free
  cluster the agent's stock config named `claude-3-5-haiku`, which the upstream
  provider has retired (`404 model: claude-3-5-haiku`); a pinned config naming
  `claude-haiku-5-5` routes correctly.
- **The free cluster has no provider key of its own.** With a correct pinned
  config the call still stops at
  `400 No API key for provider 'anthropic'` (and the same for `openai` and
  `gemini`). This workspace's router therefore cannot complete a model call until
  a provider key is connected on the cluster — Nasiko's **LLM router** UI, which
  stores it encrypted on their side. That is a decision about where your own key
  lives, so the harness never pushes one there on its own.

### Nasiko, or any OpenAI-compatible gateway

Nasiko is not an LLM provider: its own UI says "agents call their LLM with your
own API key". The dashboard's **Model providers** page (`/providers`) is a form
with name, kind, API version, **base URL**, **key** and default model — it
stores your upstream credential so Nasiko can account for spend; it is not where
the harness's endpoint comes from.

With `LLM_PROVIDER=openai`, set `NASIKO_BASE_URL` to that provider's
OpenAI-compatible base (e.g. `https://api.openai.com/v1`), `NASIKO_API_KEY` to
its key and `NASIKO_MODEL` to its model id, or point them at Nasiko's **LLM
router** (`/router`) so every call is accounted in Nasiko. The client posts
`{model, temperature: 0, response_format: json_object, messages}` to
`$NASIKO_BASE_URL/chat/completions` with a bearer token.

Sessions and traces are what Nasiko records for an agent connected under
**Agents**. `NASIKO_TRACE_URL` is that ingest endpoint; unset, the harness keeps
its `trace` block in the local artifact and says so. `scripts/wire_check.py`
proves whichever path you chose.

### What a live run records

- Per-step `prompt_tokens` and `completion_tokens` land in
  `runs/wf-<txn>/run-NN-<run id>.json`, with run totals beside them. Replayed
  steps stay at 0 calls, so replay savings are a real number on a real gateway.
- Failures are explicit: a missing key, an answer with no JSON content, or a
  network error raises `LLMError`, the step is not journalled, and a resume
  retries just that step.
- Both clients are tested over a faked HTTP layer
  (`tests/test_llm_gateway.py`, `tests/test_anthropic_client.py`), and the
  Anthropic path was also run live against the real API from this repo.

## Deliberate deviations from the brief

1. **Graph file per instance.** The brief names `./data/transaction.rl`; this build
   uses `<STATE_DIR>/<instance>/transaction.rl` so the crash matrix can hold a
   clean run and a crashed run side by side without one polluting the other.
   `STATE_DIR=./data` gets you close to the original layout.
2. **Two relationships beyond the brief's five**: `HAS_DOCUMENT` (a document
   belongs to the transaction) and `ASSIGNED_TO` (a task has an owner), because
   otherwise documents and owners hang off the graph unattached.
3. **Deadlines are derived, not contractual.** Fixtures carry "within 21 days of
   acceptance" without an acceptance timestamp, so `due_date` is computed from the
   purchase agreement's received date and each contingency records that basis in
   `due_basis`. A real system would read the acceptance date.
4. **The stub does not think.** In stub mode the parsers in `src/tools/extract.py`
   do the extraction and the model restates it; the durable machinery, not the
   prose, is what these tests prove.

## Layout

```
fixtures/                 three synthetic transactions
src/config.py             settings, .env, redaction
src/llm/client.py         stub + OpenAI-compatible gateway
src/graph/                schema, Relate + SQLite backends, queries
src/crew/                 agent and task definitions, CrewAI/direct runner, persisted Flow
src/tools/extract.py      deterministic document parsing
src/workflow/             context, six steps, checkpoint runner, isolated activity, Dapr workflow
src/state_store.py        journal, approvals, audit events
src/main.py               CLI: run, approve, status, inspect-graph
simulate_crash.py         step-indexed SIGKILL injector
tests/test_crash_matrix.py
```
