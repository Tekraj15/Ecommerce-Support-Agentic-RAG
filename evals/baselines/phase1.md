# Phase 1 record

Date: 2026-12-29 · Branch: `feat/conversation-layer`

## Exit criteria (plan §10)

| Criterion | Status |
|---|---|
| Router gate met | **Pending API keys.** The gate is ready (`router_eval --split heldout --gate`), but no LLM router could run without keys. |
| Order and stock behaviour matches the Rasa stories | **Met.** `tests/test_agent_graph.py::TestRasaParity` covers every story and rule in `rasa/data/`. |
| Resuming after a restart demonstrated | **Met.** Live smoke test with Postgres: the agent process was killed while waiting for an order number, and a new process resumed the thread from the checkpoint. |

## Router test sets

| Split | Cases | Origin | Keyword router accuracy | Critical misroutes |
|---|---|---|---|---|
| dev | 157 | 66 from Rasa NLU + 91 authored in Phase 0 | 0.987 | 0 |
| **held-out** | **160** | written by a separate agent from the route definitions only, without access to the rules or the dev cases | **0.575** | **4** |

The gap confirms the Phase 0 finding: the keyword rules are overfit to the dev split. The gate
(held-out accuracy ≥ 0.95 and 0 critical misroutes) is judged on the held-out split only. A
"critical misroute" is a transactional request (order, stock, return) sent to
knowledge/smalltalk/out_of_scope. One exact duplicate ("help") was removed from the dev split.

To run the gate once keys exist:

```bash
python -m evals.run_d2 --tier fast          # all fast-tier candidates; the table leads with the gate
```

## Smoke tests run before commit

- **Postgres:** a throwaway Postgres 14 instance. `PostgresSaver.setup()` created `checkpoints`,
  `checkpoint_blobs`, `checkpoint_writes` and `checkpoint_migrations`.
- **Restart:** a thread waiting for an order number survived an agent restart and completed.
- **Ownership:** Bob gets 404 on Alice's thread, and Alice's order reads as "not found" for Bob (API and UI).
- **Multi-intent:** one SSE turn returned an order and a stock answer in a single message.
- **No keys:** without RAG keys the knowledge route degrades to a canned reply, and validation errors return 422.
- **UI:** Streamlit `AppTest` drove chat, order tracking and stock lookup against the live agent,
  and a headless server's health check passed.

## Not verified

- **Docker images were not built:** the Docker daemon wasn't running. `docker compose config`
  validates the file. `docker compose up --build` is the first check to run.
- **No LLM router yet:** no live routing quality, latency or cost numbers.
