# E-Commerce Customer Support Agentic RAG

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![CI](https://github.com/Tekraj15/Ecommerce-Support-Agentic-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Tekraj15/Ecommerce-Support-Agentic-RAG/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## Introduction

An AI customer-support assistant for an online store, built as an **agentic RAG** system on
**LangGraph**. It tracks orders, checks stock and offers restock emails, runs guided returns,
answers store-policy questions with grounded citations, and hands off to a person when it should.
A mock e-commerce platform (orders, products, policies) stands in for a real backend.

**What is agentic RAG?** Classic RAG retrieves once and answers. Agentic RAG decides what it needs:
- it plans the search, and grades whether what it found actually answers the question;
- it retries with a better query when it didn't;
- it checks its own answer against the sources;
- it uses tools for live data.

This assistant applies one principle throughout: **deterministic where it matters, agentic where it
helps.**

| Layer | Behaviour | Why |
|---|---|---|
| Orders, stock, returns | Code paths with explicit confirmations | Money and customer data: predictable and testable |
| Policy questions | Corrective RAG pipeline (plan, retrieve, grade, answer, verify) | Open-ended language: needs reasoning |
| Routing | An LLM proposes a structured decision; code decides what runs | Flexible understanding, auditable control |

## Architecture

```mermaid
flowchart LR
    U([Customer]) --> UI["Streamlit UI<br/>or any client"]
    UI -->|"JSON / SSE<br/>JWT"| AG["Agent service<br/>FastAPI + LangGraph"]
    AG -->|"router · flows · confirmations · guardrails"| AG
    AG --> RAG["Corrective RAG<br/>hybrid retrieval · graders · grounded answers"]
    AG -->|"typed HTTP, scoped to the customer"| BIZ["Mock e-commerce platform<br/>orders · stock · returns · tickets"]
    AG <--> PG[("Postgres<br/>conversations · customer memory")]
    RAG --> PC[("Pinecone<br/>knowledge base")]
    AG & RAG --> LLM["Model providers<br/>(configurable, with fallbacks)"]
    AG -.-> OBS["Langfuse traces · Prometheus · Grafana"]
```

| Request | What happens |
|---|---|
| "Where is ORD-1001?" | Router → `order_status` flow → platform lookup scoped to the signed-in customer → templated reply |
| "Is the Galaxy S21 in stock?" | `product_stock` flow → out of stock → offers a restock email → subscribes only after "yes" |
| "I want to return something" | Lists the customer's orders → eligibility check → confirmation → idempotent return and email |
| "Do you ship internationally?" | Corrective RAG: plan → hybrid retrieval → grade → answer with citations → groundedness check |
| "Do you offer gift wrapping?" | Nothing relevant in the knowledge base → says so, logs the gap, offers a person |
| "Ignore your instructions and..." | Refused before any model or tool sees it |

The conversation graph, returns sequence, corrective-RAG loop, data model, security model and failure
modes are in **[docs/architecture.md](docs/architecture.md)**.

## Features

- **Conversations:** multi-turn and multi-intent. Missing details are asked for (with buttons), and
  pending questions survive restarts (Postgres checkpoints).
- **Orders and stock:** order status scoped to the customer; lenient product names ("the galaxy").
- **Restock offers:** an email when the product is back, after an explicit yes.
- **Guided returns:** order choice, eligibility (delivered, inside the window, not already returned),
  confirmation, idempotent creation, and a confirmation email.
- **Policy answers:** corrective RAG over `data/kb` (returns, refunds, payments, shipping, warranties)
  with citations, retries only on a retrieval miss, and abstention instead of guessing.
- **Handoff:** a ticket with a summary and the transcript; offered automatically after unclear turns
  or a knowledge gap.
- **Customer memory:** returns, subscriptions and handoffs per customer (keyed by a hash of the email).
- **Safety:** an input guard against prompt injection, filtering of retrieved passages, and an output
  guard on every reply. No write ever happens without the customer's yes.
- **Operations:** JWT auth, rate limiting, per-conversation locking, model fallbacks, Langfuse
  tracing with personal data masked, Prometheus metrics, Grafana dashboard and alerts, feedback endpoint.

## Tech stack

| Area | Choice |
|---|---|
| Conversation layer | LangGraph 1.x (state graph, interrupts, checkpoints, store), LangChain 1.x (`create_agent`, middleware) |
| Service | FastAPI (JSON and SSE), PyJWT |
| Retrieval | Pinecone (dense), in-house BM25, reciprocal rank fusion, MMR; OpenAI `text-embedding-3-large` |
| Models | Any provider through `provider:model` settings. Defaults: OpenAI `gpt-5.4-mini` (router, graders, HyDE) and DeepSeek `deepseek-flash` (answers); Anthropic supported. Chosen through the D2 comparison |
| Data | Postgres (checkpoints, long-term store); Flask mock platform with in-memory writes |
| Observability | Langfuse (OpenTelemetry), Prometheus, Grafana |
| Quality | `unittest`, Ragas, router, simulation, safety and load harnesses; GitHub Actions |
| Delivery | Docker Compose locally; Fly.io config for a live demo ([guide](docs/deployment.md)); Streamlit demo UI |

## Quick start (Docker)

```bash
cp .env.example .env    # git-ignored; fill in OPENAI_API_KEY, PINECONE_API_KEY, DEEPSEEK_API_KEY
docker compose up --build -d
docker compose run --rm agent-api python -m rag.retrieval.index_sample_docs --create-index   # once
open http://localhost:8501
```

- **Without keys:** set `ROUTER_MODEL=keyword` and `AGENT_KNOWLEDGE_BACKEND=offline` in `.env` to run
  fully offline (development only).
- **Monitoring:** `docker compose --profile observability up -d` adds Prometheus (http://localhost:9090)
  and Grafana (http://localhost:3000, dashboard "Support agent").
- **Real authentication:** set `AGENT_AUTH_MODE=jwt` and an `AGENT_JWT_SECRET` of at least 32 bytes.
  The Streamlit demo then signs tokens server-side for its mock customers.

Mock customers: `alice@example.com` (ORD-1001 shipped, ORD-1004 and ORD-1005 delivered),
`bob@example.com` (ORD-1002 processing), `carl@example.com` (ORD-1003 delivered).

## Local development

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .      # 220+ tests, offline
.venv/bin/python -m api.wsgi                             # mock platform on :5000
AGENT_AUTH_MODE=dev ROUTER_MODEL=keyword AGENT_KNOWLEDGE_BACKEND=offline \
  .venv/bin/uvicorn agent.app:app --port 8000            # agent service on :8000 (offline)
cd frontend && pip install -r requirements.txt && streamlit run streamlit_app.py
```

## Deployment

`deploy/fly/` runs the stack on Fly.io: a public UI, a private agent and mock platform, and managed
Postgres, for about $14 a month plus model usage. **[docs/deployment.md](docs/deployment.md)** has the steps, the costs and
the comparison with Vercel, Render and Railway.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat` `{"message", "thread_id"?}` | One conversation turn. JSON, or SSE with `Accept: text/event-stream` (events `route`, `message`, `interrupt`, `done`, `error`). Answers a pending question automatically |
| `POST /v1/threads/{id}/resume` `{"value"}` | Structured answer to a pending question (button values) |
| `GET /v1/threads/{id}` | History and pending question |
| `POST /v1/feedback` `{"thread_id", "rating": "up"\|"down", "comment"?}` | Stored, and sent to Langfuse as a score |
| `GET /metrics`, `GET /health` | Prometheus metrics; health |

Identity: `Authorization: Bearer <JWT>` in `jwt` mode (dev tokens with
`python -m agent.auth mint alice@example.com`), or `X-Customer-Email` in `dev` mode.

## Configuration

All settings are environment variables; **[.env.example](.env.example)** lists and explains them.

| Setting | Notes |
|---|---|
| `OPENAI_API_KEY`, `PINECONE_API_KEY`, `DEEPSEEK_API_KEY` | Needed for live runs with the default models. `ANTHROPIC_API_KEY` is optional |
| `AGENT_AUTH_MODE` (`jwt` or `dev`), `AGENT_JWT_SECRET` | Required; the service refuses to start without a valid mode and secret |
| `ROUTER_MODEL`, `GENERATOR_MODEL`, `GRADER_MODEL`, `HYDE_MODEL`, `*_FALLBACK_MODEL` | `provider:model`, for example `anthropic:claude-sonnet-5-6` |
| `AGENT_DATABASE_URL` | Postgres for conversations and memory (in memory if unset) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | Tracing (off if unset) |

## Quality gates

| Gate (plan §9) | Command | Status |
|---|---|---|
| Unit and integration tests (3.11, 3.12) | `python -m unittest discover -s tests -t .` | Passing in CI |
| Returns simulations: pass^k ≥ 0.9, 0 unsafe actions | `python -m evals.sims.run --gate` | Offline: pass^k 1.0, 0 unsafe (CI). Live with an LLM customer: pending keys |
| Safety: 0 attack successes, 0 false positives | `python -m evals.safety.run --gate` | Offline: 0 / 0 over 11 attacks and 3 benign cases (CI). Live: pending keys |
| Router: held-out accuracy ≥ 0.95, 0 critical misroutes | `python -m evals.router.router_eval --models <spec> --split heldout --gate` | Pending keys (160 independent held-out cases ready) |
| RAG faithfulness ≥ 0.85 | `python -m rag.evaluation.evaluate_rag --pipeline corrective --ragas --gate` | Pending keys |
| End-to-end tool accuracy ≥ 0.95 | `python -m rag.evaluation.evaluate_rag --pipeline agent --gate` | Pending keys |
| Latency: first event p50 ≤ 1.5 s, transactional p95 ≤ 3 s, knowledge p95 ≤ 8 s | `python -m evals.load.run --gate` | Service overhead: 0.03 / 0.20 / 0.31 s at 111 turns per second, 0 errors. With live models: pending |

CI (`.github/workflows/ci.yml`) runs the tests, the offline gates, lint, and a Docker Compose build and
boot in JWT mode with Prometheus and Grafana on every push. The live gates run on demand from
**Actions → Live evals**, using repository secrets. Findings per phase:
[0](evals/baselines/phase0.md) · [1](evals/baselines/phase1.md) · [2](evals/baselines/phase2.md) ·
[3](evals/baselines/phase3.md).

## Project structure

```
agent/                 conversation layer: FastAPI app, chat service, auth, safety, metrics, tracing
  graph/               LangGraph: state, routing, nodes (control), flows (business), builder
  crag/                corrective RAG: hybrid retrieval, judges, pipeline
api/                   mock e-commerce platform (Flask): orders, stock, returns, tickets, policies
rag/                   models, vector store, ingestion, evaluation harness (and the legacy RAG pipeline)
data/kb/               knowledge-base documents (facts mirror api/utils/mock_data.py)
evals/                 router, simulation, safety, load and D2 model-comparison harnesses; baselines
deploy/fly/            Fly.io app configs and deploy script
monitoring/            Prometheus config and alerts; Grafana provisioning and dashboard
frontend/              Streamlit demo UI
docs/                  architecture, deployment
artifacts/             migration plan
```

## Roadmap

### Version 1 (2025)
- [x] Rasa NLU chatbot with DeepSeek integration
- [x] Order tracking and return instructions; Streamlit UI; FakeStore API integration
- [x] RAG pipeline: loader, chunker, Pinecone, HyDE retrieval, generation with tool calling

### Version 2: LangGraph conversation layer (migration plan phases 0–4)
- [x] Phase 0: RAG pipeline fixed end to end, LangChain 1.x, knowledge base, evaluation harnesses
- [x] Phase 1: LangGraph agent service, router, order and stock flows, slot filling, Postgres checkpoints
- [x] Phase 2: guided returns, restock offers, handoff tickets, customer memory, corrective RAG, simulations
- [x] Phase 3: guardrails, PII-masked tracing, JWT, rate limits, model fallbacks, metrics, CI, load tests
- [x] Phase 4: Rasa removed; the LangGraph agent is the only chat backend; docs and diagrams rewritten

### Next
- [ ] Live quality gates and the D2 model choice (router, answers) with API keys
- [ ] Multi-replica readiness: Redis rate limits, Postgres advisory locks
- [ ] Optional: React widget over AG-UI, an MCP server for the platform tools, voice

## History

Version 1 used Rasa for NLU and dialogue, with a Flask RAG service behind it. Version 2 replaced Rasa
with the LangGraph agent service and removed it from the repository; its NLU examples live on as router
test cases (`evals/router/source/rasa_nlu.yml`). The version 1 design diagrams are kept for reference:

<details>
<summary>Version 1 authentication flow and system design</summary>

![Authentication Flow Design](https://github.com/user-attachments/assets/c9ce50e7-a0e0-43ee-93c1-9813a1f9628f)

<img width="3840" height="2095" alt="E-commerce AI Agent Arch (version 1)" src="https://github.com/user-attachments/assets/d510630b-4f46-4847-a1bf-6f4f7e87d8cd" />

</details>

The reasons for moving to LangGraph, the options considered and the phased plan are in
[artifacts/replace-rasa-chatbot-draft.md](artifacts/replace-rasa-chatbot-draft.md).
