# Video script — StrideTC harness

Five minutes, screen recording plus voice. Everything below was run on 2026-12-12
against Neo4j 5.26 over Bolt and Diagrid Catalyst; outputs are real, shortened only
where marked with an ellipsis.

This file supersedes any earlier demo script: the run shown here is a real Neo4j
backend and a real Diagrid Catalyst orchestration, not a local-only run.

## Before you record

Two windows: the deck (`decks/stridetc-harness.deck.json`, exported PDF is fine)
and a terminal in `harness/`. Paste this once:

```bash
cd harness
export NEO4J_URI=bolt://127.0.0.1:7687 NEO4J_USER=neo4j NEO4J_PASSWORD=<your pw>
export GRAPH_BACKEND=neo4j LLM_MODE=live LLM_PROVIDER=anthropic
export STATE_DIR=/tmp/vid/state RUNS_DIR=/tmp/vid/runs
rm -rf /tmp/vid && mkdir -p /tmp/vid/state /tmp/vid/runs
```

If the model or the network is shaky, swap `LLM_MODE=live` for `LLM_MODE=stub`: the
run takes about two seconds instead of forty and the replay accounting is identical.
Say which mode you are in; never imply stub calls are model calls.

## 0:00–0:25 — What this is

Slide 1.

> "A closing coordinator you can kill mid-sentence. Six steps, one human gate, and a
> restart that finishes the job without repeating a model call or writing the graph
> twice. I will kill it on camera."

## 0:25–1:00 — The six steps

Slide 3, point at the list; do not read every label.

> "Extract the documents, map the contingencies, analyse the blockers — that is where
> the model reads the contract. Then the human gate. Then plan the tasks and issue
> clearance. Each step is an activity with side effects; the orchestrator only
> sequences."

## 1:00–1:40 — Run it, and it stops for a person

```bash
python -m src.main run --txn txn_003
```

On screen:

```
step 3 await_approval       paused for human approval
  [0] extract_documents    executed     model calls: 1
  [1] map_contingencies    executed     model calls: 1
  [2] analyze_blockers     executed     model calls: 1
  [3] await_approval       awaiting     model calls: 0
  totals: {'steps_executed': 3, 'llm_calls': 3, 'prompt_tokens': 1289, 'completion_tokens': 4929}
  graph: 13 nodes, 14 edges, 4 open risk(s), backend=neo4j
Needs a human decision:
  - critical SEPTIC_FAILURE: Septic system is likely to fail underwriting and need replacement
  - critical TITLE_LIEN: Judgment lien against the seller must be satisfied or bonded
```

> "Three model calls, real ones — 1,289 prompt tokens in, 4,929 out — and now it
> refuses to continue until a person decides. Nothing is lost while it waits."

## 1:40–2:10 — Approve, then kill it

```bash
python -m src.main approve --txn txn_003 --decision approved --note "septic escrow"
python -m src.main run --txn txn_003 --crash-at-step 5
```

```
  approved over: critical SEPTIC_FAILURE
  approved over: critical TITLE_LIEN
CRASH injected: step 5 issue_clearance (after) -- SIGKILL
```

> "Approved. Now I kill it in the middle of the last step."

## 2:10–2:50 — Restart. This is the point of the video

```bash
python -m src.main run --txn txn_003
```

```
run … on wf-txn_003: completed
  [0] extract_documents    replayed     model calls: 0
  [1] map_contingencies    replayed     model calls: 0
  [2] analyze_blockers     replayed     model calls: 0
  [3] await_approval       replayed     model calls: 0
  [4] plan_tasks           replayed     model calls: 0
  [5] issue_clearance      re-executed  model calls: 0
  totals: {'steps_replayed': 5, 'steps_re_executed': 1, 'llm_calls': 0}
  graph: 19 nodes, 26 edges, 4 open risk(s), backend=neo4j
```

> "Five steps replayed from the journal at zero model calls, and the interrupted one
> re-run at zero model calls. The approval survived the kill. The graph went from 13
> nodes to 19 by merging, not by duplicating."

## 2:50–3:20 — Show the graph, do not describe it

```bash
python -m src.main inspect-graph --txn txn_003 --cypher \
  "MATCH (r:RiskFlag)-[:BLOCKS]->(c:Contingency) RETURN r.risk_id AS risk, c.due_date AS due LIMIT 4"
```

```
{"risk": "txn_003:septic:SEPTIC_FAILURE", "due": ""}
{"risk": "txn_003:septic:SEPTIC_PONDING", "due": ""}
{"risk": "txn_003:title:TITLE_EASEMENT",  "due": ""}
```

> "That is Cypher, running in Neo4j, on the data the run just wrote: each risk and
> the contingency it blocks. The ids are natural keys, which is why a replay merges
> instead of duplicating."

## 3:20–4:10 — The same six steps, orchestrated by Diagrid

```bash
python scripts/diagrid_catalyst.py run --txn txn_003 --approve-after 8
```

```
worker ready; orchestrating on Catalyst project=default app=stridetc-harness
start: 202 {"instanceID":"txn-txn_003-…"}
RUNNING -> raising the approval event (idle 8s)
approval event: 202
 "runtimeStatus": "COMPLETED",
 "dapr.workflow.input":  {"txn_id":"txn_003","auto_approve":false}
 "dapr.workflow.output": {"txn": "txn_003", "status": "completed"}
```

> "Same steps, but Diagrid owns the workflow: the state, the history, and the wait for
> the approval. The approval is an external event, raised after it parks — 202, then
> the instance reaches COMPLETED. No Docker, no sidecar: an API key, and the
> activities run here."

## 4:10–4:40 — What is honest

Slide 13.

> "What ran is in this repository: the Neo4j backend with the same graph hash as
> SQLite, the crash-and-resume, the Catalyst run. What has not: CrewAI's own
> orchestration — it logs a credential error and falls back to a direct call — and
> Nasiko trace ingest, which needs a URL we do not have. I am not going to show you
> either as if it worked."

## 4:40–5:00 — Close

> "A kill costs one step, not three model calls, and the person's decision outlives
> the process. Repository is public; the run logs are in `decks/evidence/`."

## If something fails on camera

- Model error: carry on with `LLM_MODE=stub` and say so out loud.
- Neo4j down: `GRAPH_BACKEND=sqlite` still shows the replay accounting; the graph
  read-back becomes `inspect-graph --txn txn_003`.
- Catalyst unreachable: skip 3:20–4:10 and paste `decks/evidence/live-diagrid-catalyst-run.txt`.
- Never narrate a step you did not just see succeed.
