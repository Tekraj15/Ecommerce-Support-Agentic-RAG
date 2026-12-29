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

## Decisions applied (ShipNod)

- **JWT authentication (option A):** PyJWT with an HS256 shared secret. `AGENT_AUTH_MODE=jwt` verifies
  bearer tokens: HS256 only, `exp` and `sub` required, issuer and audience checked when configured,
  and a secret of at least 32 bytes (checked at startup). No token means anonymous; a bad token gets
  401. The dev header is ignored. `python -m agent.auth mint` issues dev tokens, and Streamlit signs
  short-lived tokens server-side.
- **Prometheus and Grafana (option A):** `prometheus-client` with `GET /metrics`. HTTP requests are
  labelled by route template. Prometheus (v3.17.0) runs with alert rules for the error rate, the
  p95 targets, guardrail spikes and the agent being down. Grafana (13.0.16) has a provisioned
  dashboard. Both sit behind the `observability` compose profile.

Live checks: a signed token was answered, no token was treated as anonymous, a tampered token got
401, and the Streamlit UI worked in JWT mode. Load with JWT and metrics on (20 users, 20 s,
in-memory checkpoints): 3,971 turns, 0 errors, transactional p95 0.109 s. In CI, the compose job
boots the stack in JWT mode with the observability profile; it checks the token paths, that the
Prometheus target is up and the rules are loaded, and that the Grafana dashboard is provisioned.

## Caught by CI

The compose smoke test found a bug that only appears under docker compose. Compose passes unset
variables as empty strings (`AGENT_JWT_ISSUER=${AGENT_JWT_ISSUER:-}`), and the agent then required
`iss` and `aud` claims equal to "", rejecting every token. Fixed in `b23dd15`: settings ignore empty
environment values, and regression tests cover compose-style environments. CI run `52622390347`
then passed all six jobs: tests on 3.11 and 3.12, offline gates, lint, and the compose stack in JWT
mode with Prometheus and Grafana.

## In-process limits to revisit with several replicas

Rate limits and per-conversation locks live in process memory. With more than one agent replica,
move them to Redis (rate limits) and to Postgres advisory locks (conversations).
