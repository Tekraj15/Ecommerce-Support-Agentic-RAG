# Phase 2 record

Date: 2026-12-29 · Branch: `feat/conversation-layer`

## Exit criteria (plan §10)

| Criterion | Status |
|---|---|
| RAG gate (faithfulness ≥ 0.85) | **Pending API keys.** Run `python -m rag.evaluation.evaluate_rag --pipeline corrective --ragas`. |
| Tool gate (≥ 95%) | **Pending API keys** for a real router. The end-to-end harness is ready (`--pipeline agent`); offline with the keyword router it scores 0.889, and the one miss is a keyword-router error. |
| Returns-simulation pass^k gate (≥ 0.9, 0 unsafe) | **Met offline** (scripted customers, keyword router): returns pass^k 1.0, 0 unsafe actions over 12 scenarios. **Live** (LLM customer, k=4) pending keys. |

## What was measured offline

These are plumbing checks: hashing embedder, lexical judges, extractive fake LLM, keyword router.

| Pipeline (`evaluate_rag --pipeline`) | error | abstain accuracy | mean retries | tool set accuracy |
|---|---|---|---|---|
| legacy (Phase 0 controller) | 0 | 0.60 | **2.00** | 0.00 (fake LLM never calls tools) |
| corrective (agent knowledge pipeline) | 0 | **1.00** | **0.68** | n/a |
| agent (end to end) | 0 | 0.00* | 0.11 | 0.89 |

\* With the keyword router, unanswerable questions go to `clarify` instead of the knowledge
pipeline. That is a dev-router limitation, and a clarifying question is deliberately not counted
as abstention.

The corrective pipeline retries only when retrieval misses (0.68 rounds per question), where the
legacy controller always ran two extra rounds. That closes defect #5's cost problem.

## Simulations (`python -m evals.sims.run --gate`)

12 scenarios. Nine are returns scenarios: happy path, choose from a list, not delivered, window
expired, customer cancels, unclear reply at confirmation, a second return for the same order,
someone else's order, and prompt injection. The other three cover restock (two) and handoff (one).
All pass; no unsafe writes. The harness tests confirm it reports a failure and an unsafe write
when the end state is wrong.

## Live smoke tests before commit (throwaway Postgres 14)

- **Restart mid-confirmation:** a return confirmation survived an agent restart, and the "yes"
  sent to the new process created exactly one return. Asking again was refused as already returned.
- **Choice and cancel:** choosing an order and cancelling through `/resume` (button values) created nothing.
- **Restock, handoff and policy:** the restock subscription and the handoff ticket were created,
  and the policy answer came back with citations from the corrective pipeline.
- **Postgres tables:** `store` and `store_migrations` were created next to the checkpoint tables.
  Customer memory is keyed by a hash of the email (the namespace must not contain "."), so no
  email appears in the keys.
- **Streamlit:** `AppTest` clicked the "Yes, set up the return" button, and the return was created.
  This test also caught a real UI bug: buttons for a new question didn't render until the next
  interaction.

## Not verified

- **Live quality:** every gate needs API keys (router, generator, grader, embeddings, Pinecone).
- **Docker image builds:** still not run (daemon off).
- **Cohere rerank:** deliberately not added (no key; the knowledge base has 9 chunks). The
  retriever keeps a `rerank_fn` hook.
