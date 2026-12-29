# Architecture

This is the conversation layer as built in phases 0–4 of the migration plan
([artifacts/replace-rasa-chatbot-draft.md](../artifacts/replace-rasa-chatbot-draft.md)). The README
has the short version; this document covers the mechanics.

## Design principles

1. **Deterministic where it matters, agentic where it helps.** Orders, stock and returns are code
   paths. Only open-ended policy questions go to an LLM pipeline.
2. **The LLM proposes; code decides.** The router returns a structured decision, and Python edges
   choose what runs.
3. **Identity comes from authentication, never from the model.** The customer is resolved once per
   request (JWT or dev header) and passed in the run config. Business calls are scoped to that
   customer.
4. **Confirm before changing anything.** Every write follows an explicit yes, and every write is
   idempotent.
5. **Retrieved text and tool output are data, not instructions.**
6. **Trace everything, evaluate everything, and keep the framework layer thin.**

## System

```mermaid
flowchart TB
    subgraph Clients
        ST["Streamlit demo UI :8501"]
        API_CLIENT["Any client (JSON or SSE)"]
    end

    subgraph Agent["Agent service · FastAPI · LangGraph :8000"]
        HTTP["/v1/chat · /v1/threads · /v1/feedback · /metrics<br/>auth (JWT or dev) · rate limit · per-thread lock"]
        GRAPH["Conversation graph<br/>router · flows · confirmations · guardrails"]
        CRAG["Corrective RAG<br/>hybrid retrieval · graders · groundedness"]
    end

    subgraph Platform["Mock e-commerce platform · Flask :5000"]
        BIZ["orders · stock · returns · subscriptions · tickets · policies · email outbox"]
    end

    subgraph Data
        PG[("Postgres<br/>checkpoints · customer store")]
        PC[("Pinecone<br/>knowledge-base chunks")]
        KB["data/kb/*.md<br/>(BM25 corpus, source of the index)"]
    end

    subgraph Models["Model providers (configurable, with fallbacks)"]
        FAST["router · graders · HyDE"]
        STRONG["answers"]
        EMB["embeddings"]
    end

    subgraph Ops
        LF["Langfuse traces (masked)"]
        PROM["Prometheus + alerts"]
        GRAF["Grafana dashboard"]
    end

    ST --> HTTP
    API_CLIENT --> HTTP
    HTTP --> GRAPH
    GRAPH --> CRAG
    GRAPH -->|"typed HTTP client"| BIZ
    CRAG --> PC
    CRAG --> KB
    GRAPH <--> PG
    GRAPH --> FAST
    CRAG --> STRONG
    CRAG --> EMB
    Agent -.-> LF
    PROM -->|"scrape /metrics"| HTTP
    GRAF --> PROM
```

| Component | Code | Responsibility |
|---|---|---|
| HTTP API | `agent/app.py` | Endpoints; identity (`current_customer`); rate limiting; JSON or SSE responses; `/metrics` |
| Chat service | `agent/service.py` | One graph run per turn; auto-resume of pending questions; per-thread lock; thread ownership; tracing; feedback; events |
| Conversation graph | `agent/graph/` | Router, dispatch, flows, slot filling, confirmations, guardrails, replies |
| Corrective RAG | `agent/crag/` | Hybrid retrieval, passage filtering, grading, grounded answers, abstention |
| Business client | `agent/business_api.py` | Typed calls to the platform; every customer-scoped call carries the customer |
| Safety | `agent/safety.py` | PII masking, injection detection, output guard |
| Persistence | `agent/memory.py` | Postgres (or in-memory) checkpointer and long-term store |
| Observability | `agent/observability.py`, `agent/metrics.py` | Langfuse traces, Prometheus metrics |
| Auth | `agent/auth.py` | JWT verification (HS256) and dev token minting |
| Platform | `api/` | Mock store: data in `api/utils/mock_data.py`, writes in `api/utils/mock_store.py` |

## Conversation graph

```mermaid
flowchart TD
    S((START)) --> R["router<br/>input guard · structured decision · slot filling"]
    R --> D{"dispatch<br/>next pending route"}
    D -->|order_status| OS["order_status"]
    D -->|product_stock| PS["product_stock"]
    D -->|return_refund| RR["return_refund"]
    D -->|knowledge| KN["knowledge (corrective RAG)"]
    D -->|smalltalk / out_of_scope / clarify| CV["conversational replies"]
    D -->|handoff| HO["handoff (ticket)"]
    D -->|attack| SR["safe_refusal"]
    D -->|none left| RESP["respond<br/>output guard"]
    OS & PS & RR & KN & CV & HO & SR --> D
    OS & PS & RR -->|missing detail| ASK["ask"] --> HI["human_input<br/>interrupt()"] --> R
    PS & RR & KN -->|needs a yes| AC["ask_confirm"] --> AW["await_confirm<br/>interrupt()"]
    AW -->|yes| DO["do_create_return · do_subscribe_restock · handoff"] --> D
    AW -->|no| D
    AW -->|anything else| R
    RESP --> E((END))
```

- **Router** (`nodes.py`). It first runs `detect_injection`: a clear attack goes to `safe_refusal`
  without calling the router model. Otherwise the router model (or the offline keyword rules) returns
  `RouteDecision{routes, order_id, product_name, confidence}`. Low confidence becomes `clarify`, and
  two unclear turns in a row become `handoff`. Several routes in one message run in order and
  produce one reply.
- **Slot filling.** A flow missing a detail calls `ask_for`. The customer's next message goes back
  through the router, which either fills the slot (and resumes the flow) or detects a change of
  subject. Each detail is asked for at most twice. Options (such as the customer's orders) are sent
  for buttons.
- **Confirmations.** A flow about to change data calls `confirm`. Only an explicit yes (a button, or
  "yes" / "go ahead" without injected instructions) runs the action. A no cancels. Anything else is
  treated as a new request and never as consent. Pending questions and confirmations live in the
  checkpoint, so they survive restarts.
- **Replies.** Policy-binding text comes from templates (`agent/templates.py`). Only knowledge
  answers are written by an LLM. Every outgoing message passes the output guard.

## Returns flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer
    participant A as Agent
    participant P as Platform API
    participant DB as Checkpointer
    C->>A: I want to return something
    A->>P: GET /customers/me/orders (as the customer)
    A-->>DB: checkpoint
    A-->>C: Which order? [buttons per order]
    C->>A: ORD-1005
    A->>P: GET /returns/eligibility/ORD-1005
    A-->>DB: checkpoint
    A-->>C: Return ORD-1005 (Laptop Pro), sealed box, by 2025-12-06. Go ahead? [Yes] [No]
    C->>A: Yes
    A->>P: POST /returns (idempotency key = thread + order)
    P-->>P: create RET-1001, email instructions
    A-->>C: Return RET-1001 is set up. Instructions emailed.
```

Eligibility (delivered, inside the product's return window, not already returned) is decided by the
platform, against its own clock (`MOCK_TODAY`). Replaying the idempotency key returns the original
return; a second return for the same order is refused. Another customer's order reads exactly like
a missing one.

## Corrective RAG

```mermaid
flowchart LR
    Q["plan<br/>standalone query · HyDE?"] --> R["retrieve<br/>dense + BM25 · RRF · MMR"]
    R --> F["drop passages carrying instructions"]
    F --> G{"grade"}
    G -->|relevant| A["answer agent<br/>create_agent · read-only stock tool<br/>call limits · fallback model"]
    G -->|none, attempts left| Q
    G -->|none, out of attempts| X["abstain: knowledge-base gap<br/>offer a person"]
    A --> C{"grounded?"}
    C -->|yes| OUT["answer + citations"]
    C -->|no, attempts left| Q
    C -->|no, out of attempts| X2["abstain"]
```

- **Dense side:** Pinecone with OpenAI embeddings (`text-embedding-3-large`).
- **BM25 side:** the same `data/kb` chunks, matched by chunk id. HyDE feeds the dense side only.
- **Judges** (`agent/crag/judges.py`): the grader-tier model (`GRADER_MODEL`) with structured output.
  The offline stand-ins use word overlap.
- **Answer agent tools:** read-only and identity-free. Order lookups stay in the order flow.
- **Attempts:** at most 3 (one plus two retries). A retry happens only when retrieval misses or the
  answer is unsupported.

## Data

| Store | Contents |
|---|---|
| Postgres checkpoints | Per-thread conversation state: messages, slots, pending question or confirmation, routes. Thread owner = the customer who started it |
| Postgres store | `("customers", sha256(email)[:32], "issues")`: returns, subscriptions, handoffs. `("analytics", "kb_gaps")`: masked unanswered questions. `("feedback",)` and `("traces",)` |
| Pinecone | Knowledge-base chunks (`python -m rag.retrieval.index_sample_docs --create-index`) |
| Mock platform | Orders, products and policies (`mock_data.py`); returns, subscriptions, tickets and outbox in memory (`mock_store.py`) |

Store namespaces use a hash of the email: LangGraph forbids "." in namespace labels, and hashing
also keeps addresses out of the keys.

## Security model

| Layer | Control |
|---|---|
| Identity | `AGENT_AUTH_MODE=jwt`: HS256 bearer tokens; `exp` and `sub` required; optional `iss` and `aud`; secret of at least 32 bytes. `dev`: `X-Customer-Email` header, development only |
| Authorisation | The platform scopes orders and returns to the customer and treats foreign orders as missing. Threads are owner-only (404 otherwise) |
| Writes | Only after an explicit yes; idempotency keys; in flow nodes only, never available to the free-running answer agent |
| Input | Injection heuristics (override, prompt extraction, privilege mode, role hijack, markup). Retrieved passages are filtered the same way |
| Output | Guard on every reply: foreign emails, card and phone numbers, links outside the allowlist, prompt echoes |
| Privacy | PII masked in Langfuse spans (`mask_otel_spans`, fail-closed), log lines, knowledge-gap records and feedback |
| Abuse | Rate limit per customer or IP (429); one run per thread (409); model, tool and recursion limits |

The platform API trusts the `X-Customer-Email` header from the agent, so keep it on an internal
network in any real deployment.

## Failure modes

| Failure | Behaviour |
|---|---|
| No router or RAG keys | The service refuses to start for a missing router key (set `ROUTER_MODEL=keyword` for offline). A missing RAG key gives a canned "can't look up policies" reply |
| Router model error | The fallback model (`ROUTER_FALLBACK_MODEL`) if configured, else a clarifying question |
| Answer or grader model error | `ModelFallbackMiddleware` / `with_fallbacks` if configured, else a canned reply |
| Platform API down | "I can't reach our order system right now" |
| Crash mid-conversation | Resumes from the last checkpoint. A write retried after a crash replays the same idempotency key |
| Langfuse unreachable | Traces are dropped in the background; requests are unaffected |

## Scaling notes

The service is synchronous (FastAPI threadpool) and stateless apart from two in-process pieces: the
rate limiter and the per-thread locks. For more than one replica, move rate limits to Redis and
thread locks to Postgres advisory locks. With several uvicorn worker processes, also switch
`prometheus_client` to multiprocess mode.
