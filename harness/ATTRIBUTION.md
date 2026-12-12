# Attribution

This harness was written for a hackathon brief inspired by StrideTC. No source
code, schema or assets were copied from StrideTC or any other product; the domain
model is a conventional transaction coordinator written from scratch for the
brief.

Third-party software the project uses or targets:

- **Neo4j** — the graph database the harness targets. `src/graph/client.py` speaks
  Bolt through the official `neo4j` Python driver (6.4.1) against a Neo4j server,
  and this repo ran the full flow against Neo4j 5.26 community. Server licence:
  GPLv3 (community edition); the driver is Apache-2.0.
- **Relate** (`relate-db`) — Neo4j's embedded graph engine, kept as an alternative
  backend when a separate server is not wanted (MERGE writes, Cypher,
  file-backed store). Installed from PyPI; its licence is the one published with
  that package.
- **CrewAI** — agent framework (1.15.52 in this venv). Three agent roles, one
  task contract per step, and a persisted Flow in `src/crew/`; MIT licence per
  its upstream repository. It could not be installed in a clean environment
  during the hackathon, so the shipped default is the direct call in
  `src/llm/client.py` and the CrewAI path is the optional one.
- **Diagrid Catalyst / Dapr** — the durable workflow runtime the event targets.
  `src/workflow/diagrid_workflow.py` declares the workflow on `WorkflowRuntime`
  and `scripts/diagrid_catalyst.py` runs it on Diagrid Catalyst with
  `DIAGRID_API_KEY` alone: Catalyst holds the workflow state and history, this
  process is the worker. The local sidecar route (`diagridpy init`, Docker) is
  documented but was not used.
- **Nasiko** — the model gateway the brief targets. The client in
  `src/llm/client.py` speaks the OpenAI-compatible chat completions contract that
  such gateways expose.
- **OpenAI-compatible API** — the request/response shape used by the live gateway
  client.

Test data in `fixtures/` is entirely synthetic. Names, addresses, emails, loan
figures and defects were invented for demonstration; any resemblance to a real
property or person is coincidental. Emails use the reserved `example.com` and
`example` domains.
