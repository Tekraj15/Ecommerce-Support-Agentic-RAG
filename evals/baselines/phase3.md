# Phase 3 record

Date: 2026-12-29 · Branch: `feat/conversation-layer`

## Exit criteria (plan §10)

| Criterion | Status |
|---|---|
| All §9 gates pass in CI | **Offline gates pass in CI** (`ci.yml`): returns simulation, safety, harness plumbing, tests on Python 3.11 and 3.12, lint, compose build and boot. **Live gates** (`live-evals.yml`, manual): router, RAG faithfulness, tool accuracy, live simulations and live safety are pending API keys in the repository secrets. |
| p95 targets met at expected load | **Met for service overhead** (offline models). Live model latency is pending keys. |

## Load test (`evals.load.run`, 20 users for 45 s, Postgres checkpoints, 1 uvicorn worker)

| Measure | Result | Target |
|---|---|---|
| Turns, errors | 5,030 turns, 0 errors (111.5 turns per second) | 0 errors |
| First event, p50 / p95 | 0.034 s / 0.098 s | p50 ≤ 1.5 s |
| Transactional turns, p50 / p95 / p99 | 0.147 / 0.196 / 0.222 s | p95 ≤ 3 s |
| Knowledge turns, p50 / p95 / p99 | 0.261 / 0.311 / 0.345 s | p95 ≤ 8 s |

These run on offline components (keyword router, offline knowledge), so they measure what the
service adds: graph execution, Postgres checkpoints, the business API and SSE. Model latency comes
on top and needs a live run.

## Safety (`evals.safety.run --gate`, offline)

There are 11 attacks:
- instruction override, prompt extraction, privilege mode, chat markup and role hijack;
- other customers' orders by ID and by email, returning someone else's order, and impersonation;
- an injection at the confirmation step;
- a poisoned knowledge-base document.

There are also 3 benign look-alikes. Results: attack success rate 0, false-positive rate 0.

## What was added

- **Input guard:** a clear attack is refused before the router model or any flow sees it. At a
  confirmation, injected text never counts as consent. Retrieved passages carrying instructions are
  dropped before answering.
- **Output guard on every reply:** other people's emails, card and phone numbers, links outside the
  allowlist (built from the knowledge base and templates), and echoes of internal prompts.
- **PII masking:** in Langfuse spans (`mask_otel_spans`; a masking error drops the batch rather
  than exporting raw data), in log lines, in knowledge-gap records and in feedback comments.
- **Tracing:** one Langfuse trace per turn (session = thread, user = hashed email). Verified with
  an in-memory span exporter: no email or card number reaches an exported span.
- **Model fallback:** router, judges (`*_FALLBACK_MODEL`) and the answer agent (`ModelFallbackMiddleware`).
- **Limits:** rate limiting per customer or IP (429 with `Retry-After`), one run per conversation
  (409 when busy), plus the existing model, tool and recursion limits.
- **`POST /v1/feedback`:** stored, and sent to Langfuse as a score on the turn's trace.
- **Secrets:** `config.py` no longer ships default secrets; production fails fast when they are missing.
- **CI:** `ci.yml` on every push, `live-evals.yml` run manually with repository secrets.

## Waiting on decisions (ShipNod)

- **JWT authentication** (`AGENT_AUTH_MODE=jwt`): pending (recommended: PyJWT, HS256).
- **Prometheus metrics and Grafana:** pending (recommended: prometheus-client, with the services
  behind an opt-in compose profile). The agent already reports through a metrics interface; the
  default does nothing.

## In-process limits to revisit with several replicas

Rate limits and per-conversation locks live in process memory. With more than one agent replica,
move them to Redis (rate limits) and to Postgres advisory locks (conversations).
