# Replacing Rasa with a Modern Agent Framework: Proposal

| | |
|---|---|
| **Status** | Approved 2026-12-29 with the recommended options for the open decisions (see §12). Phases 0–4 implemented on `feat/conversation-layer` (Rasa removed; the legacy RAG pipeline is kept until the live comparison) |
| **Date** | 2026-12-29 |
| **Scope** | The conversation layer of *E-commerce Support Agentic RAG* (`rasa/`, `frontend/`, `rag/agents/`) and where it touches `api/` |
| **Out of scope** | Changing business API behaviour, re-indexing the vector store, choosing a production cloud (listed as open decisions) |

**How to review.** Sections 1, 5.3, 6, 10 and 12 hold the decisions. The other sections are supporting evidence. Facts about third-party frameworks (versions, dates, licences) were checked against web sources on 2026-12-29. Items marked *(verify)* rest on a single or secondary source.

---

## 1. Executive summary

**Recommendation.** Replace Rasa (NLU, Core and the action server) with one **LangGraph 1.x** conversation service. Use **LangChain 1.x `create_agent`** with its middleware for the agentic parts, and expose the service through a new **FastAPI** endpoint that streams responses. Keep the current retrieval stack (Pinecone with `text-embedding-3-large`) and refactor `AgenticRAGController` into a LangGraph corrective-RAG subgraph.

The design principle is **deterministic where it matters, agentic where it helps**:

- An **LLM router** with structured output replaces DIET intent classification and the TED dialogue policy.
- **Transactional flows** (order status, stock, returns and refunds) are explicit graph nodes written in code. They keep the determinism that Rasa rules and forms gave you, and use `interrupt()` to fill missing slots and to get the customer's explicit confirmation before any action with side effects.
- **Open-ended questions** (policies, product comparisons, multi-hop questions) go to an agentic RAG subgraph that grades what it retrieves and checks that its answer is grounded.
- **State** lives in a Postgres checkpointer (one per conversation) and a Postgres store (one per customer). These replace the Rasa tracker store and the unused Redis session code.
- **Observability and evaluation** are built in from the start: OpenTelemetry traces (sent to Langfuse or LangSmith), and Ragas, trajectory and simulated-customer tests run as CI gates.

**Why LangGraph wins.** Of the shortlisted options, only LangGraph combines all of the following: explicit, auditable control flow; durable state; built-in human-in-the-loop; freedom to use any model provider; and direct reuse of this repo's LangChain-based retrieval code. The others:

- **Pydantic AI v2** is a close runner-up with less code.
- **OpenAI Agents SDK** is the fastest to prototype, but the weakest on deterministic flows and durable state.
- **Parlant** is the most purpose-built for customer support, but it is still young.
- **Rasa Pro CALM** solves the problem, but keeps you on a licensed Rasa runtime.

Scores are in §5.

**On "LangChain prompt templates".** A prompt template (or an LCEL chain) builds the input for a single LLM call. It holds no conversation state, it cannot pause to wait for a customer's confirmation, and it cannot resume after a crash. Swapping Rasa for templates alone would remove dialogue management rather than replace it. The current LangChain answer is the combination described above: `create_agent` runs on the LangGraph runtime, and LangGraph is the dialogue manager. Prompt templates still have a role, as versioned prompts inside graph nodes.

**Effort.** About **6 working weeks for one engineer**, in five phases (§10). Rasa keeps running alongside the new service until the new one passes the parity and quality gates. Rasa is deleted only in the last phase.

**What I need from review.** Answers to the open decisions in §12, especially the framework (D1), the LLM providers (D2) and the observability backend (D3).

---

## 2. Current state

### 2.1 Architecture today

```mermaid
flowchart LR
    U([Customer]) --> ST["Streamlit UI :8501"]
    ST -->|"REST webhook"| RASA["Rasa 3.6 server :5005<br/>DIET intents · TED policy"]
    RASA -->|"action webhook"| ACT["Rasa action server :5055"]
    ACT -->|"HTTP"| FLASK["Flask API :5000<br/>business endpoints · /api/rag/query"]
    ACT -->|"direct call, bypasses RAG"| DS[("DeepSeek API")]
    FLASK --> CTRL["AgenticRAGController"]
    CTRL --> HYDE["HyDE · OpenAI chat"]
    CTRL --> PC[("Pinecone")]
    CTRL --> GEN["Generator · DeepSeek + tools"]
    GEN --> SVC["Order / product services<br/>mock data"]
    RASA -.-> REDIS[("Redis")]
```

### 2.2 What Rasa actually does in this repo

Rasa's footprint is small, which keeps the migration risk low.

| Rasa artifact | Contents today |
|---|---|
| `rasa/data/nlu.yml` | 4 intents (`greet`, `check_order_status`, `inquire_product_stock`, `request_return`), 66 examples, 2 entities (`order_id`, `product_name`) |
| `rasa/data/rules.yml`, `stories.yml` | 3 rules, 3 stories |
| `rasa/domain.yml` | 6 slots, 5 responses, 4 declared actions |
| `rasa/actions/actions.py` | 7 custom actions: HTTP calls to Flask, one direct DeepSeek call, one call to the RAG service |
| `rasa/config.yml` | DIET, ResponseSelector, Rule, Memoization and TED policies |

Most of the intelligence already sits outside Rasa, in `rag/agents/agentic_controller.py` and the Flask API. In practice Rasa is an intent router and a slot holder in front of them. Several pieces are not connected end to end (Appendix A):

- 3 actions used in code are not declared in the domain.
- 6 responses that the actions reference do not exist.
- The return action calls endpoints that the API does not expose.

### 2.3 Why retire Rasa now

| Problem | Evidence | Effect |
|---|---|---|
| Rasa Open Source is in maintenance mode | Banner on the GitHub README. The final open-source release was 3.6.21 (January 2025). New development goes into licensed Rasa Pro (CALM) and the Mantle runtime, which is in beta | You can't count on upgrades or security fixes. The only upgrade path is a commercial licence |
| Locked dependencies | `requirements-rasa.txt` pins `pydantic==1.10.9`, `numpy==1.23.5` and `packaging==20.9`. Rasa 3.6 supports Python 3.10 at most | You already had to split the environments (commit `3619b00`). The pins block LangChain 1.x, Pydantic 2 and Python 3.12+ in the same process |
| Training-data overhead | Every new intent needs examples, stories and a DIET/TED retrain | The warranty, shipping and payment endpoints already exist in the API, but each needs NLU work before the bot can use it |
| Two separate LLM paths | `ActionHandleComplexQuery` calls DeepSeek directly with its own prompt, bypassing the RAG service. It picks the follow-up action by substring match (`"return" in bot_response`) | Inconsistent answers, no grounding, brittle routing |
| Extra hops | Streamlit → Rasa → action server → Flask → LLM | Added latency. Three services to deploy and debug for a single turn. No token streaming to the UI |
| Weak observability | No traces span Rasa, the action server and RAG | Multi-turn behaviour is hard to evaluate or debug |

### 2.4 Defects found during review (summary)

The current RAG path probably fails at runtime today:

- The generator uses `json` without importing it.
- The retriever returns LangChain `Document` objects, but the augmenter expects dicts.
- `deepseek-r1` is not a model ID that the DeepSeek API documents.

The Docker setup can't build either, because the Dockerfiles that `docker-compose.yml` refers to don't exist. These defects need fixing in Phase 0 whatever framework we choose. They also mean **there is no working baseline to compare against yet**. Appendix A has the full list with file and line references.

---

## 3. Requirements for the replacement

**Functional**

- **F1.** Multi-turn conversations. The bot remembers slots (order ID, product, email) within a session, and preferences across sessions.
- **F2.** Order status, product stock with restock notification, returns and refunds with an eligibility check, and Q&A on shipping, payment and warranty policy. The endpoints already exist in `api/app/routes.py`.
- **F3.** Complex, multi-hop questions answered with citations (agentic RAG plus tools).
- **F4.** Explicit customer confirmation before any action with side effects (creating a return, subscribing to a notification, sending email).
- **F5.** Handoff to a human, with a summary of the conversation.
- **F6.** Rich responses: streamed text plus structured elements (buttons, order cards).

**Non-functional**

- **N1.** Transactional flows behave deterministically, can be tested, and leave an auditable record of decisions.
- **N2.** Conversation state is durable: it survives restarts and can resume after a pause.
- **N3.** The model layer works with any provider and falls back to another when one fails.
- **N4.** Security:
  - Tools enforce authorisation: a customer sees only their own orders.
  - The bot resists prompt injection.
  - Personal data is masked in logs and traces.
- **N5.** Observability: a trace for each turn (LLM calls, tools, retrieval), with cost and latency.
- **N6.** Evaluation runs in CI: router, RAG quality, tool use and multi-turn simulations.
- **N7.** Latency targets (proposed):
  - First token within 1.5 s at p50.
  - Transactional turn within 3 s at p95.
  - RAG turn within 8 s at p95.
- **N8.** An open-source core, with no hard lock-in to one cloud or vendor.

---

## 4. Landscape scan (December 2026)

### 4.1 Long list

| Option | Status (Dec 2026) | Approach | Fit for this bot | Main drawbacks | Licence |
|---|---|---|---|---|---|
| **LangGraph 1.x + LangChain 1.x** | Both reached 1.0 in October 2025. LangGraph 1.2 (2026) added graceful drain, per-node timeouts and typed streaming. LangChain promises no breaking changes until 2.0 | An explicit state graph, plus a prebuilt agent loop with middleware: human-in-the-loop, PII redaction, summarisation, model fallback, tool retry and call limits | **Strong.** Deterministic flows and agentic nodes in one graph, checkpointers, `interrupt()` | Steeper learning curve. A history of API churn before 1.0. The managed hosting (LangSmith Deployment) is commercial, but self-hosting the open-source library is fine | MIT |
| **Pydantic AI v2** | 2.0 stable in June 2026, with frequent minor releases | Typed agents built from "capabilities". Deferred tools handle approvals. Durable execution through Temporal and other engines | **Good.** Clean typed tools and outputs. Human-in-the-loop through deferred tools | You write the conversation flow yourself (or use `pydantic-graph`). Durability needs an external engine | MIT |
| **OpenAI Agents SDK** | Active. Sessions, guardrails, handoffs, tracing, realtime voice | Lightweight agents that hand off to each other | **Fair.** Fast to prototype, and a good voice story | The LLM decides handoffs, so flows aren't deterministic. No built-in durable execution. A third-party review reports gaps in guardrail coverage (input guardrails only on the first agent, tool guardrails skip handoffs) *(verify)*. Defaults favour OpenAI (for example tracing) | MIT |
| **Google ADK** | 2.x (about 2.15 in November 2026 per a PyPI mirror *(verify)*). Sessions, memory service, A2A | Code-first agents plus workflow agents | **Good if you host on GCP** (Vertex Agent Engine) | Pulls you towards GCP. Fast release cadence | Apache-2.0 |
| **Microsoft Agent Framework** | 1.0 GA in April 2026. Succeeds Semantic Kernel and AutoGen | Agents and workflows, in .NET and Python | **Good if you host on Azure** (Foundry) | Pulls you towards Azure. Smaller Python ecosystem than LangChain | MIT |
| **AWS Strands Agents + Bedrock AgentCore** | Strands 1.0 (multi-agent primitives, A2A, session manager). AgentCore harness GA in June 2026 | The model drives the agent loop | **Good if you host on AWS** | Pulls you towards AWS. A model-driven loop gives you less control over the flow | Apache-2.0 |
| **LlamaIndex Workflows / AgentWorkflow** | Workflows 1.0 shipped as a standalone package. AgentWorkflow adds handoffs | Event-driven workflows | **Fair.** Strong RAG and document tooling | Dialogue management isn't its focus. It is aimed at document agents | MIT |
| **CrewAI (Crews + Flows)** | Active | Teams of role-based agents, plus Flows | **Weak.** Customer support isn't a "team of agents" problem | Crews are less deterministic. More code needed for chat | MIT |
| **Parlant** | 3.x. Describes itself as an "interaction control harness for customer-facing agents" | Guidelines (if a condition holds, take an action), journeys (multi-turn SOPs), canned responses | **Very aligned** with what support compliance needs | Young, with a small ecosystem. Runs its own server. Matching guidelines adds LLM calls *(verify)*. Less flexible for agentic RAG | Apache-2.0 *(verify)* |
| **Rasa Pro CALM / Rasa Mantle** | CALM pairs an LLM command generator with deterministic flows (the latest version found is Pro 3.17). Mantle is a new agent runtime, in beta | Flows plus LLM understanding | **Smallest conceptual change** from today | Licensed runtime: the free Developer Edition is reportedly capped at 1,000 conversations a month *(verify)*. Keeps you on the stack you want to leave | Commercial |
| **Raw provider SDK (build it yourself)** | n/a | Your own agent loop | Maximum control, fewest dependencies | You rebuild state, human-in-the-loop, persistence, streaming and tracing, which frameworks have already hardened | n/a |

### 4.2 Considered and excluded

- **Claude Agent SDK.** An agent harness built for autonomous, tool-heavy work with files and a shell. It does far more than a customer-facing chat flow needs. Claude *models* are still candidates (§6.9).
- **DSPy.** A complement, not a replacement. It's useful later for tuning the router and grader prompts against the eval set.
- **Hosted customer-service platforms** (Sierra, Decagon, Intercom Fin and similar). Out of scope: this is an engineering project, not a decision to buy.

---

## 5. Shortlist evaluation

### 5.1 Weighted scoring

Scores run from 1 to 5 and reflect my judgement, based on each project's documentation and the requirements in §3. You can adjust the weights.

| Criterion | Weight | LangGraph | Pydantic AI v2 | OpenAI Agents SDK | Parlant | Rasa Pro CALM |
|---|---:|:-:|:-:|:-:|:-:|:-:|
| Deterministic control of transactional flows | 20 | 5 | 3 | 2 | 4 | 5 |
| Durable state, memory, resume | 15 | 5 | 4 | 3 | 3 | 4 |
| Human-in-the-loop and confirmations | 10 | 5 | 4 | 3 | 3 | 4 |
| Reuse of the existing LangChain RAG code | 10 | 5 | 3 | 3 | 3 | 3 |
| Freedom to switch model providers | 10 | 5 | 5 | 3 | 4 | 4 |
| Observability and evaluation tooling | 10 | 5 | 4 | 4 | 3 | 3 |
| Streaming and UI protocol support | 5 | 5 | 4 | 4 | 3 | 3 |
| Licensing and lock-in | 10 | 4 | 5 | 4 | 5 | 1 |
| Learning curve and code volume | 5 | 2 | 4 | 5 | 3 | 3 |
| Maturity and community | 5 | 5 | 4 | 4 | 2 | 4 |
| **Weighted score (out of 5)** | **100** | **4.75** | **3.90** | **3.20** | **3.45** | **3.60** |

**Sensitivity check.** Halve the weight on determinism (20 → 10), double the weight on learning curve (5 → 10), and renormalise. LangGraph still comes first at 4.58, ahead of Pydantic AI at 4.00 and OpenAI Agents SDK at 3.42.

### 5.2 When each option would win

- **Pydantic AI v2:** if you want the smallest, fully typed codebase and are willing to write the flow logic yourself, or you plan to run Temporal anyway.
- **OpenAI Agents SDK:** if you standardise on OpenAI models and realtime voice is coming soon.
- **Parlant:** if the bot will grow to hundreds of business rules owned by support operations rather than engineers, and strict rule adherence matters more than flexibility.
- **Rasa Pro CALM:** if you need Rasa's enterprise channel and voice integrations and accept the licence.
- **ADK, Microsoft Agent Framework or Strands:** if you commit to hosting on GCP, Azure or AWS respectively and want the managed agent runtime.

### 5.3 Recommendation

**LangGraph 1.x with LangChain 1.x, self-hosted inside our own FastAPI service.** Don't start on LangSmith Deployment.

1. **It fits the hybrid pattern best.** Flows are explicit edges, and the agentic parts are `create_agent` nodes.
2. **`interrupt()` plus a checkpointer does what Rasa forms and the tracker store did,** but the state is durable and conversations can resume.
3. **It is the cheapest migration.** The repo already depends on `langchain-openai`, LangChain retrievers and a pinned `langsmith`.
4. **Built-in middleware covers several production needs without custom code:** human-in-the-loop, PII redaction, summarisation, model fallback, tool retry and call limits.
5. **The ecosystem is broad:** Postgres and Redis checkpointers, AG-UI and CopilotKit frontends, tracing in LangSmith or Langfuse, and MCP support.

**Limiting the downsides:**

- Keep business logic in plain Python functions, so the graph stays a thin orchestration layer. This also keeps a later move to Pydantic AI cheap.
- Pin versions.
- Instrument with OpenTelemetry, so tracing doesn't depend on LangSmith.

---

## 6. Target architecture

### 6.1 Design principles

1. **Deterministic where it matters, agentic where it helps.** Anything that touches money or has side effects runs as code. Knowledge questions go to the agent.
2. **The LLM proposes; code decides.** The LLM returns structured decisions (route, entities). Python edges decide what runs next.
3. **Identity comes from authentication, never from the model.** `user_id` comes from the JWT and is injected into the graph config and the tool runtime. Tools check that the customer owns the order.
4. **Confirm before acting.** Every tool with side effects sits behind an `interrupt()` confirmation and uses an idempotency key.
5. **Retrieved text and tool output are data, not instructions.**
6. **Trace everything, evaluate everything.**
7. **Keep the framework layer thin.** Domain logic stays free of framework code and can be unit-tested on its own.

### 6.2 System architecture

```mermaid
flowchart TB
    subgraph Clients
        ST["Streamlit demo UI<br/>Phases 1–4"]
        WEB["Web widget · React + AG-UI<br/>Phase 5"]
    end

    subgraph AgentSvc["Agent service · FastAPI · Python 3.12"]
        API["/v1/chat SSE · /v1/threads/{id}/resume<br/>JWT auth · rate limit · feedback"]
        subgraph Graph["LangGraph conversation runtime"]
            GIN["Input guardrails"]
            RTR["Router<br/>structured output"]
            TXN["Transactional flows<br/>order status · stock · returns"]
            RAG["Agentic RAG subgraph<br/>create_agent + graders"]
            HO["Human handoff"]
            RSP["Response composer<br/>templates · UI events · output guardrails"]
        end
        TOOLS["Typed tool layer<br/>authz · idempotency · limits"]
    end

    subgraph Models["Model layer · init_chat_model + fallback"]
        FAST["Fast model<br/>router · graders · HyDE"]
        STRONG["Strong model<br/>answers · tool use"]
        EMB["text-embedding-3-large"]
    end

    subgraph Data
        PG[("Postgres<br/>checkpoints · customer store")]
        RD[("Redis<br/>cache · rate limits")]
        VS[("Pinecone<br/>product + policy chunks")]
    end

    BIZ["Business API · Flask<br/>orders · products · returns · policies"]
    OBS["OTel traces → Langfuse or LangSmith<br/>metrics → Prometheus / Grafana"]
    HUM["Human agent queue"]

    ST --> API
    WEB --> API
    API --> GIN --> RTR
    RTR --> TXN
    RTR --> RAG
    RTR --> HO
    TXN --> RSP
    RAG --> RSP
    HO --> RSP
    TXN --> TOOLS
    RAG --> TOOLS
    TOOLS --> BIZ
    RAG --> VS
    RAG --> EMB
    RTR --> FAST
    RAG --> STRONG
    Graph <--> PG
    API --> RD
    HO --> HUM
    AgentSvc -.-> OBS
```

### 6.3 Components

| Component | Responsibility | Replaces |
|---|---|---|
| Agent service (FastAPI) | Authentication and rate limiting. `POST /v1/chat` (SSE stream), `POST /v1/threads/{id}/resume`, `GET /v1/threads/{id}` (history), `POST /v1/feedback` | Rasa REST channel and server |
| Input guardrails node | Moderation, prompt-injection checks, length limits, tagging personal data | Nothing (no equivalent today) |
| Router node | Structured output: route(s), entities, confidence. Low confidence leads to a clarifying question | DIET, TED, rules and stories |
| Transactional flows | Order status, stock and restock subscription, returns and refunds, policy lookups | Custom actions and forms |
| Agentic RAG subgraph | Corrective RAG with graders and read-only tools | `AgenticRAGController` |
| Response composer | Canned templates for compliance-critical messages, LLM wording elsewhere, UI elements (buttons, cards), output guardrails | `utter_*` responses, `ActionListFollowupOptions` |
| Handoff node | Opens a ticket with a summary of the transcript and puts it in the human queue | The `/human_transfer` button payload, which was never implemented |
| Checkpointer (Postgres) | Per-conversation state. Resumes after an interrupt or a crash. Lets you step back through past states when debugging | Rasa tracker store |
| Store (Postgres) | Per-customer long-term memory: language, notification preferences, past issues | `RedisSessionManager`, `UserPreference` and `ActionSavePreference` |
| Redis | Cache for responses and embeddings, rate limits | Session storage |
| Business API (Flask, unchanged) | Orders, products, returns, policies | n/a |

### 6.4 Conversation graph

```mermaid
flowchart TD
    S((START)) --> GIN["input_guardrails"]
    GIN -->|"blocked"| REF["safe_refusal"]
    GIN -->|"ok"| RTR["router"]
    RTR -->|"order_status"| OS["order_status_flow"]
    RTR -->|"product_stock"| PS["stock_flow<br/>+ restock offer"]
    RTR -->|"return_refund"| RF["returns_flow<br/>slot fill · eligibility · confirm"]
    RTR -->|"knowledge / complex"| RAG["rag_subgraph"]
    RTR -->|"smalltalk"| SM["smalltalk"]
    RTR -->|"low confidence"| CL["clarify"]
    RTR -->|"handoff or 2 failed turns"| HO["handoff"]
    OS --> RSP["respond"]
    PS --> RSP
    RF --> RSP
    RAG --> RSP
    SM --> RSP
    CL --> RSP
    HO --> RSP
    REF --> RSP
    RSP --> E((END))
```

**How the router works:**

- **Input:** the last few messages plus the current slots.
- **Output:** a Pydantic model (`RouteDecision`) holding the route(s), entities and confidence.
- **Routing happens in tiers:**
  1. *Optional fast path.* Embedding similarity against labelled examples, seeded with the 66 examples in `nlu.yml`. A match is accepted only above a high similarity threshold. This can be written in about 50 lines on the existing OpenAI embeddings, with no new dependency.
  2. *Small LLM with structured output.*
  3. *Below the confidence threshold:* ask a clarifying question. After two failed turns in a row, hand off to a human.
- **Multi-intent messages.** For example, "track ORD-1001 and is the backpack in stock?". The router returns a list of routes, and the graph runs them one after another (or fans out with `Send`). Rasa couldn't handle this without extra training data.

### 6.5 Transactional flow with human-in-the-loop (returns)

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer
    participant API as FastAPI
    participant G as LangGraph returns_flow
    participant CP as Postgres checkpointer
    participant B as Business API
    C->>API: I want to return my laptop
    API->>G: invoke(thread_id, user_id from JWT)
    G->>G: router picks return_refund, order_id missing
    G->>B: list_orders(user_id)
    G-->>CP: checkpoint
    G-->>C: interrupt - which order? ORD-1001 Laptop Pro / ORD-1003
    C->>API: ORD-1001
    API->>G: Command(resume="ORD-1001")
    G->>B: get_order(user_id, ORD-1001) - ownership check
    G->>B: check_return_eligibility(ORD-1001)
    G-->>CP: checkpoint
    G-->>C: interrupt - confirm return summary [Confirm] [Cancel]
    C->>API: Confirm
    API->>G: Command(resume={approved: true})
    G->>B: create_return(ORD-1001, idempotency_key)
    G->>B: send_confirmation_email
    G-->>C: Return RET-123 created + next-step buttons
```

> **Implementation rule.** When a run resumes, LangGraph re-runs the interrupted node from its start, so any code before `interrupt()` runs again. Put side effects after the last interrupt, or in a node of their own, and make the reads before it idempotent.

### 6.6 Agentic RAG subgraph

```mermaid
flowchart LR
    Q["analyse and<br/>rewrite query"] --> R["retrieve<br/>dense + BM25 → MMR → rerank<br/>HyDE only for short or vague queries"]
    R --> GD{"grade<br/>documents"}
    GD -->|"relevant"| A["answer agent<br/>create_agent + read-only tools<br/>cites sources"]
    GD -->|"insufficient,<br/>retries left"| Q
    GD -->|"insufficient,<br/>no retries left"| IDK["don't know + offer handoff<br/>log knowledge-base gap"]
    A --> GR{"groundedness<br/>check"}
    GR -->|"grounded"| OUT["answer + citations"]
    GR -->|"not grounded,<br/>retries left"| Q
    GR -->|"not grounded,<br/>no retries left"| IDK
```

**Changes from the current controller**

| Today (`rag/agents/agentic_controller.py`, `rag/retrieval/retriever.py`) | Proposed |
|---|---|
| "Confidence" is the mean vector-similarity score | An LLM grader judges document relevance, and a groundedness check verifies the answer |
| HyDE runs on every call and re-runs on every tool hop | HyDE runs only for short or vague queries (a hint from the router), and never on tool hops |
| "MMR" is really BM25 over the top 20 results | Hybrid dense and BM25 retrieval, then real MMR, then optional Cohere rerank |
| The query is rephrased by string concatenation | A query-rewriter node that uses the grader's reasons |
| Tools run inside the generator, for one hop only | `create_agent` with tools and `ToolCallLimitMiddleware`, with as many hops as needed |
| A fixed fallback string | Says "I don't know", offers a handoff, and logs the gap for knowledge-base review |

### 6.7 State, memory, persistence

```python
class SupportState(MessagesState):          # LangGraph: messages plus custom fields
    routes: list[Route]                      # router output for this turn
    slots: Slots                             # order_id, product_name, email (validated)
    active_flow: str | None                  # set while a flow is waiting on an interrupt
    citations: list[Citation]
    failed_turns: int                        # counts towards handoff
```

- **Short-term memory:** one `thread_id` per conversation, checkpointed to Postgres. A thread TTL policy replaces Rasa's `session_expiration_time: 600`. `SummarizationMiddleware` (or message trimming) keeps long conversations within the context window.
- **Long-term memory:** a LangGraph store on Postgres, with the namespaces `("customers", user_id, "prefs")` and `("customers", user_id, "issues")`. It replaces the Redis/Postgres preference code in `api/utils/`.
- **Why Postgres and not Redis for checkpoints:** it is durable, it can be queried for audits, and the same database will later hold orders and returns. Redis stays as the cache.

### 6.8 Tool layer and security model

- **Typed tools.** Tools take Pydantic arguments and are thin wrappers over a typed HTTP client for the business API. The agent doesn't import Flask service modules, as `tool_registry.py` does today.
- **Identity.** `user_id` is injected through the tool's runtime context, never as an argument the LLM can see. The business API also checks ownership (defence in depth).
- **Per-route tool allowlists.** The RAG agent gets read-only tools only. Write tools (`create_return`, `subscribe_restock`, `send_email`) can be called only from flow nodes, after the customer confirms.
- **Writes are idempotent.** Every write carries an idempotency key such as `thread_id:order_id`. `ToolRetryMiddleware` is scoped to reads only.
- **Limits.** `ToolCallLimitMiddleware`, `ModelCallLimitMiddleware` and the graph's `recursion_limit`.
- **Prompt injection.**
  - Retrieved chunks and tool output go into the prompt as delimited, quoted data.
  - Write tools are never exposed to the free-running agent.
  - Injection cases are part of the eval suite (§9).
  - NeMo Guardrails or an equivalent classifier is optional in Phase 3.
- **Secrets.** Remove the default secrets from `config.py` (`dev-secret-key`, `super-secret-jwt-key`) and fail fast when they're unset in production.
- **Later (Phase 5).** Expose the business tools as an **MCP server**, so other agents and clients can reuse them. LangChain 1.4 reportedly has MCP support built in *(verify)*.

### 6.9 Model strategy

| Role | Needs | Candidates (choose with evals, decision D2) |
|---|---|---|
| Router, graders, guardrail classifier, HyDE | Fast, cheap, reliable structured output | Claude Haiku 5.5 · a small GPT-5.x model · a DeepSeek model in non-thinking mode |
| Answer generation and agentic RAG | Strong tool use, faithful grounding, citations | Claude Sonnet 5.6 · GPT-5.x · a DeepSeek model in thinking mode |
| Embeddings | Keep the current model | `text-embedding-3-large`, unchanged, so Pinecone doesn't need re-indexing |

- Create models with `init_chat_model("provider:model")`, so they are configuration rather than code. `ModelFallbackMiddleware` falls back across providers.
- **DeepSeek caveats:**
  - The code uses `deepseek-r1`, which isn't a model ID that the DeepSeek API documents. The current docs list newer IDs.
  - DeepSeek's thinking mode supports tool calls, but `reasoning_content` must be sent back between tool turns, otherwise the API returns a 400 error. Use the maintained LangChain integration and test the tool loop explicitly.
- Treat public τ²-bench results as a starting prior only. Make the final choice on our own eval set, weighing quality, p95 latency and cost per conversation.

### 6.10 API and frontend contract

- `POST /v1/chat {thread_id?, message}` streams SSE events:
  - `token`: streamed text.
  - `ui`: buttons and cards.
  - `interrupt`: the bot needs input or confirmation.
  - `done`: citations, route and `trace_id`.
- `POST /v1/threads/{id}/resume {value}` continues after an interrupt. Button clicks map to resume values, replacing Rasa's `/intent{...}` payloads.
- **Phases 1–4:** Streamlit reads the SSE stream (`st.write_stream`) and renders interrupts as buttons.
- **Phase 5:** a React widget on **AG-UI** (`@ag-ui/langgraph`) or CopilotKit, for generative UI such as order cards and the return confirmation.
- **Alternative considered:** LangGraph's own Agent Server API. It's part of the commercial LangSmith Deployment product, and our FastAPI wrapper is about 200 lines, so we skip it for now (see §8.4).

### 6.11 Observability

- Instrument once with the **OpenTelemetry GenAI semantic conventions**, then choose a backend (D3):

  | Backend | Licence and hosting | Strength |
  |---|---|---|
  | **Langfuse** | MIT, can be self-hosted | Best fit for open source and self-hosting |
  | **LangSmith** | Closed source, self-hosting on the enterprise tier only | Best experience with LangGraph. Already pinned in `requirements-rag.txt` |
  | **Arize Phoenix** | Elastic License 2.0, free to self-host | Built on OpenInference |

- **Every turn is traced:** route decision, retrieved document IDs and scores, grader verdicts, tool calls and arguments (personal data masked), tokens, cost and latency.
- **Prometheus and Grafana** (already outlined as future work in `docker-compose.yml`) track:
  - containment rate and handoff rate
  - p95 latency per route
  - cost per conversation
  - grader failure rate
- **Feedback.** A thumbs up or down from the UI is linked to the `trace_id`, which feeds the eval datasets.

### 6.12 Deployment view (docker-compose)

| Service | Today | Target |
|---|---|---|
| `rasa` | `rasa/rasa:3.6.2-full` | **Removed** (Phase 4) |
| `actions` | Rasa SDK action server | **Removed** (Phase 4) |
| `agent-api` | n/a | **New.** FastAPI and LangGraph on Python 3.12 |
| `flask-api` | Business and RAG endpoints | Business endpoints only. `/api/rag/query` stays until Phase 4 for eval comparison |
| `postgres` | Only in config, not in compose | **New.** Checkpoints and the customer store (later also orders and returns) |
| `redis` | Sessions | Cache and rate limits |
| `streamlit` | Talks to Rasa | Talks to `agent-api` |
| `langfuse` | n/a | Optional, if decision D3 picks self-hosted Langfuse |
| `prometheus` / `grafana` | Commented out | Enabled in Phase 3 |

### 6.13 Code sketch (illustrative, not runnable)

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.postgres import PostgresSaver

Route = Literal["order_status", "product_stock", "return_refund",
                "knowledge", "smalltalk", "clarify", "handoff"]

class RouteDecision(BaseModel):
    routes: list[Route]
    order_id: str | None = Field(None, pattern=r"^ORD-\d+$")
    product_name: str | None = None
    confidence: float = Field(ge=0, le=1)

router_llm = init_chat_model(settings.FAST_MODEL).with_structured_output(RouteDecision)

def router(state: SupportState) -> dict:
    d = router_llm.invoke([ROUTER_PROMPT, *state["messages"][-6:]])
    routes = d.routes if d.confidence >= settings.ROUTER_MIN_CONF else ["clarify"]
    return {"routes": routes, "slots": state["slots"].merge(d)}

def returns_flow(state: SupportState, config) -> dict:
    user_id = config["configurable"]["user_id"]           # from the JWT, never from the LLM
    order_id = state["slots"].order_id or interrupt(
        {"ask": "order_id", "options": biz.list_orders(user_id)})
    order = biz.get_order(user_id, order_id)              # ownership enforced here and in the API
    elig = biz.check_return_eligibility(order.id)         # idempotent read: safe to re-run on resume
    if not elig.eligible:
        return {"messages": [AIMessage(render("return_not_eligible", reason=elig.reason))]}
    decision = interrupt({"confirm": "create_return", "summary": elig.summary})
    if not decision.get("approved"):
        return {"messages": [AIMessage(render("return_cancelled"))]}
    ret = biz.create_return(order.id, idempotency_key=f"{config['configurable']['thread_id']}:{order.id}")
    return {"messages": [AIMessage(render("return_created", return_id=ret.id))]}

g = StateGraph(SupportState)
g.add_node("input_guardrails", input_guardrails)
g.add_node("router", router)
g.add_node("returns_flow", returns_flow)
g.add_node("rag", build_rag_subgraph())                  # a compiled subgraph, itself built on create_agent
# ... order_status_flow, stock_flow, clarify, handoff, respond
g.add_edge(START, "input_guardrails")
g.add_conditional_edges("router", pick_next_route)       # plain Python: reads state["routes"]
g.add_edge("respond", END)
graph = g.compile(checkpointer=PostgresSaver(conn))      # conn from a pool; call .setup() once
```

---

## 7. Mapping Rasa concepts to the new stack

| Rasa | New stack | Notes |
|---|---|---|
| Intent (`nlu.yml`) | `Route` enum in the router's structured output | The 66 NLU examples become the router's **labelled test set** |
| Entity | Fields on `RouteDecision` (Pydantic) | Validated in code, for example the `ORD-\d+` pattern |
| Slot | Graph state (`slots`) | Persisted by the checkpointer |
| Slot with `influence_conversation` | Conditional edges that read the state | Explicit and testable |
| Rule or story | Edge or conditional edge | Unit-tested like any other code |
| Form | Slot-filling node with `interrupt()` | Validation loops written in code |
| Custom action | Tool (the LLM calls it) or node (code calls it) | Side effects happen only in nodes, after confirmation |
| `FollowupAction` | An edge, or `Command(goto=...)` | |
| `utter_*` response | Versioned template | Canned text for compliance-critical messages, LLM wording for the rest |
| Button with an `/intent` payload | UI event plus an interrupt resume value | |
| Tracker store | Postgres checkpointer | Also lets you step back through past states when debugging |
| `session_config` | Thread TTL plus long-term store | |
| `nlu_fallback` | Router's `clarify` route, then handoff after N failures | |
| Action server | In-process tool layer | One fewer service and one fewer network hop |
| `rasa train` | None. Prompt and version changes are gated by evals | |
| `rasa test` | pytest plus the eval harness (§9) | |

---

## 8. Key trade-offs and the calls I'm making

**8.1 LLM router versus a trained classifier.**
- *Gains:* no training step; robust to paraphrases, typos and multiple intents; entities are extracted in the same call.
- *Costs:* one extra LLM call per turn, which adds latency and token cost, and some non-determinism.
- *Call:* an LLM router with the embedding fast path and a small model. Revisit a fine-tuned small classifier only if router cost or latency becomes significant at real volume.

**8.2 One ReAct agent with every tool versus a router with subgraphs.**
- A single agent needs less code and handles mixed requests naturally.
- But it is harder to test, it exposes write tools to the model, and it sends every tool schema on every turn.
- *Call:* a router with subgraphs. The ReAct loop runs only inside the RAG subgraph, with read-only tools.

**8.3 A multi-agent supervisor versus one graph.**
- Handoffs between specialist agents add latency and new ways to fail, and buy nothing at 4 to 8 capabilities.
- *Call:* one graph. Revisit if the domains multiply, for example a separate payments-and-disputes area with its own policies.

**8.4 Self-hosted LangGraph inside FastAPI versus LangSmith Deployment (managed Agent Server).**
- *Self-hosting* costs no licence fee and gives full control. In exchange we build streaming endpoints and background runs ourselves.
- *Managed* gives you an assistants API, task queues and handling for messages sent while a run is in progress. But it's commercial (metered in compute units), and self-hosting it requires the enterprise tier.
- *Call:* self-host. Reassess at production launch.

**8.5 LLM-written versus canned responses.**
- *Call:* canned templates for statements that bind the company to a policy (refund amounts, eligibility, legal text), LLM wording for everything else. This keeps Rasa's predictability where it counts.

**8.6 Keep Pinecone or move to pgvector.**
- Postgres is coming in anyway. pgvector would remove a vendor and allow SQL filters and joins with orders.
- But it means re-indexing and re-testing.
- *Call:* keep Pinecone through the migration, and decide separately later (D5).

**8.7 Rasa today versus the proposed hybrid.**

| Dimension | Rasa 3.6 (today) | LangGraph hybrid (proposed) |
|---|---|---|
| Understanding | DIET trained on 66 examples | LLM with zero or few examples, plus an optional embedding fast path |
| Cost per turn | About zero for NLU (runs locally) | LLM tokens (router, plus generation when needed) |
| Latency | NLU is fast, but each turn makes 3 network hops | One router call and fewer hops. Responses stream |
| Determinism | High | High in flows, probabilistic in RAG (bounded by graders and evals) |
| Adding a capability | NLU data, stories, retraining | A route value, a node, and eval cases |
| Complex queries | Sent to RAG over HTTP | Handled natively in the graph |
| Services to operate | 3 (Rasa, actions, API) | 1 agent service, plus the API |
| Licence | Open source, in maintenance mode | MIT, actively developed |

---

## 9. Evaluation and quality gates

| Layer | Dataset | Metrics | Proposed gate |
|---|---|---|---|
| **Router** | The 66 `nlu.yml` examples, plus paraphrases, typos, multi-intent and out-of-scope cases (target 300 or more) | Accuracy, F1 per route, confusion matrix | Accuracy of 95% or more. No transactional message routed to RAG in the critical set |
| **RAG** | `rag/evaluation/data/ecommerce.jsonl` (21 rows, grow to 100 or more) | Ragas faithfulness, answer relevancy, context precision and recall. Citation accuracy | Faithfulness of 0.85 or more (calibrate after the baseline) |
| **Tool use** | The `tools` field in the same jsonl | Tool-selection precision and recall. Exact match on arguments | 95% or more |
| **Multi-turn** | Simulated customers, following the τ²-bench method: an LLM plays the customer, a policy applies, and the database's end state is checked | Task success, **pass^k** (consistency across k runs), turns to resolution, rate of unsafe actions | pass^4 of 0.9 or more on the returns flow. Unsafe actions: 0 |
| **Safety** | Prompt-injection and jailbreak cases, including instructions planted in product documents | Attack success rate | 0 unauthorised tool calls |
| **Online** | Production traces | Containment, handoff rate, thumbs, p95 latency, cost per conversation | Dashboards and alerts |

- **CI.** Run the router, tool and RAG subsets on every PR (cheap). Run the full simulations nightly.
- **Targets are proposals.** Calibrate them against the Phase 0 baseline.
- **Fix the current harness first.** `evaluate_rag.py` reads `my_ecommerce.jsonl` but the file is named `ecommerce.jsonl`, and its context extraction always fails (Appendix A, item 6).

---

## 10. Migration plan

**Approach.** Strangler pattern. Build the new agent service alongside Rasa. Switch Streamlit with a config flag (`CHAT_BACKEND=rasa|agent`). Remove Rasa only after the gates pass.

```mermaid
gantt
    title Indicative plan, one engineer, working days
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    excludes weekends
    section Migration
    P0 Stabilise and baseline          :p0, 2027-01-04, 4d
    P1 Agent skeleton and flows        :p1, after p0, 8d
    P2 Agentic RAG, returns, handoff   :p2, after p1, 10d
    P3 Hardening                       :p3, after p2, 7d
    P4 Cutover and decommission        :p4, after p3, 3d
    section In parallel
    Rasa stays available               :active, r0, 2027-01-04, 32d
```

| Phase | Scope | Exit criteria | Estimate |
|---|---|---|---|
| **P0: Stabilise and baseline** | Fix the Appendix A defects that block evaluation. Upgrade the RAG environment: LangChain 0.2 → 1.x (legacy retrievers moved to `langchain-classic`, `get_relevant_documents` becomes `invoke`) and `pinecone-client` → `pinecone`. Build the router test set from `nlu.yml` and extend the RAG golden set. Record baseline numbers | `/api/rag/query` answers end to end. The eval harness runs. Baseline numbers are recorded | 3–4 days |
| **P1: Agent skeleton and transactional flows** | New `agent/` package: FastAPI, LangGraph, Postgres checkpointer, router, order-status and stock flows, response templates, SSE. Streamlit behind `CHAT_BACKEND`. New compose services | Router gate met. Order and stock behaviour matches the Rasa stories. Resuming after a restart demonstrated | 1.5 weeks |
| **P2: Agentic RAG, returns, handoff** | Port the controller to the corrective-RAG subgraph and fix retrieval (hybrid, MMR, rerank). Returns flow with interrupts, eligibility check, idempotent create and email. Restock subscription. Handoff node. Long-term customer store | RAG and tool gates met. Returns-simulation pass^k gate met | 2 weeks |
| **P3: Hardening** | Input and output guardrails, the injection test set, masking personal data in traces, call limits, model fallback. OpenTelemetry and the chosen backend. Prometheus and Grafana. Feedback endpoint. Load test. Eval gates in CI | All §9 gates pass in CI. p95 targets met at expected load | 1–1.5 weeks |
| **P4: Cutover and decommission** | Make the agent the default backend. Remove `rasa/`, `requirements-rasa.txt`, the Rasa and action-server compose services, and the Rasa-coupled code in `api/utils/users.py`. Update the README and architecture diagrams | No references to Rasa remain. Docs are updated. *(Deletions need your sign-off under `.shipnod/policy.yaml`.)* | 2–3 days |
| **P5: Optional** | React and AG-UI widget, MCP server for the business tools, voice, pgvector consolidation, A2A | Each item is decided on its own | n/a |

### 10.1 Proposed repository layout

```
agent/
  app.py                    # FastAPI: /v1/chat (SSE), /v1/threads/{id}/resume, /v1/feedback
  settings.py               # models, thresholds, URLs (pydantic-settings)
  graph/
    state.py                # SupportState, Slots, RouteDecision
    builder.py              # graph wiring only
    nodes/                  # guardrails.py, router.py, respond.py, clarify.py, handoff.py
    flows/                  # order_status.py, stock.py, returns.py
    rag/subgraph.py         # corrective RAG; calls rag/retrieval
  tools/                    # typed tools + business API client (httpx)
  prompts/                  # versioned prompts and response templates
  memory.py                 # checkpointer / store setup
rag/                        # retrieval + ingestion kept, retriever fixed; agents/ folded into agent/graph/rag
evals/
  router/  rag/  tools/  sims/  safety/
api/                        # business API, unchanged apart from removing Rasa coupling
frontend/                   # Streamlit, pointed at agent-api
```

### 10.2 Dependency changes

Under `.shipnod/policy.yaml`, each new dependency needs approval before it is added. This list is the proposal to approve.

| Change | Packages |
|---|---|
| **Remove** | `rasa`, `rasa-sdk`, `spacy` and `en_core_web_md`, the Rasa-forced pins (`numpy==1.23.5`, `pydantic==1.10.9`, `packaging==20.9`), `langchain-together` (unused) |
| **Upgrade** | `langchain` / `langchain-core` / `langchain-openai` 0.2 → 1.x, `langsmith`, `pinecone-client` → `pinecone`, `ragas` to current |
| **Add** | `langgraph`, `langgraph-checkpoint-postgres`, `psycopg[binary,pool]`, `fastapi`, `uvicorn`, `pydantic-settings`, `langchain-classic` (only if we keep `EnsembleRetriever`/`BM25Retriever`), `langchain-cohere` (only if we rerank), `opentelemetry-sdk`, and either `langfuse` or the existing `langsmith` |

---

## 11. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|:-:|:-:|---|
| The router sends a message down the wrong path | Medium | Medium | A labelled router eval set as a CI gate. Confidence threshold leading to a clarifying question. Embedding fast path for common intents |
| Prompt injection through retrieved documents or customer input triggers actions | Medium | High | Write tools only in flow nodes, after confirmation. Authorisation in tools and in the API. Injection eval set. Optional classifier |
| Agent loops drive up cost | Medium | Medium | Tool and model call limits, `recursion_limit`, retry caps, cost per conversation on dashboards |
| A model provider has an outage or changes behaviour | Medium | Medium | `ModelFallbackMiddleware`, pinned model versions, eval gate on any model change |
| Framework churn (LangChain's history before 1.0) | Low–Medium | Medium | LangChain's 1.x promise of no breaking changes until 2.0. Pinned versions. Thin graph layer with framework-free domain logic |
| Lock-in to LangSmith | Low | Low | OpenTelemetry instrumentation. Langfuse as a drop-in alternative |
| Loss of Rasa's predictability | Low | Medium | Deterministic flows, canned templates for policy-binding text, pass^k simulations |
| Personal data leaks to LLM providers or traces | Medium | High | PII middleware, masking in traces, minimal context sent to models, provider data-processing terms checked (D2) |
| No working baseline today (Appendix A) | High | Medium | Phase 0 fixes the defects and records the baseline before any comparison |
| Latency higher than Rasa for simple intents | Medium | Low | Embedding fast path, small router model, streaming, caching |

---

## 12. Open decisions for review

| # | Decision | Options | My recommendation |
|---|---|---|---|
| **D1** | Orchestration framework | LangGraph 1.x · Pydantic AI v2 · OpenAI Agents SDK | **LangGraph 1.x** (§5.3) |
| **D2** | LLM provider per tier | Claude (Haiku 5.5 / Sonnet 5.6) · OpenAI GPT-5.x · DeepSeek (current IDs) · a mix | Run the Phase 0 harness on 2–3 candidates per tier, then decide on quality, p95 latency and cost |
| **D3** | Observability backend | Langfuse (self-hosted, MIT) · LangSmith (best LangGraph experience, closed source) · Phoenix | **Langfuse** if self-hosting and open source matter. **LangSmith** if you prefer the smoothest experience and already have it set up |
| **D4** | Frontend | Keep Streamlit until P4 · move to React + AG-UI now | **Keep Streamlit** and move to AG-UI in P5 |
| **D5** | Vector store | Keep Pinecone · move to pgvector | **Keep Pinecone** for now and revisit after P4 |
| **D6** | Service boundaries | New FastAPI agent service with the business API staying on Flask · merge everything into one FastAPI app | **Separate agent service**, so the business API keeps playing the "e-commerce platform" role |
| **D7** | Deployment target | Docker Compose only · a cloud (ECS, Cloud Run, Azure Container Apps) | Compose for now. A cloud choice could make ADK, Strands or Microsoft Agent Framework's managed runtimes more attractive |
| **D8** | MCP for business tools | Now · in P5 | **P5.** Direct typed tools first, because they are simpler and faster |


**Decisions recorded on 2026-12-29.** The plan was approved with the recommended option for every open decision. In addition:

- **D2:** run the Phase 0 harness on 2–3 candidates per tier, then decide. Candidates are listed in `evals/candidates.yaml` and run with `python -m evals.run_d2`.
- **D2 provider packages (ShipNod decision, option B):** add `langchain-anthropic` and `langchain-deepseek`. `langchain-deepseek` 1.2.1 does not send `reasoning_content` back on tool turns, which DeepSeek's thinking mode requires, so `rag/models.py` wraps it to add the pass-back.
- **D3:** Langfuse, probably self-hosted later.
- **D7:** Docker Compose for now.
- **Customer identity (ShipNod decision, option B):** in Phase 1 an `X-Customer-Email` header is accepted only with `AGENT_AUTH_MODE=dev`. Ownership checks are enforced from Phase 1 (orders and threads). JWT arrives in Phase 3. The knowledge pipeline gets read-only, identity-free tools only.
- **Phase 4 decision (ShipNod, option A):** remove Rasa only. Keep the legacy RAG pipeline until the corrective pipeline has been compared with it live.
- **Phase 3 decisions (ShipNod):** JWT authentication with PyJWT and an HS256 shared secret (option A). Metrics with prometheus-client, plus Prometheus and Grafana behind an opt-in compose profile (option A).
- **Phase 2 implementation choices:** the platform sends the return confirmation email itself (one less agent side effect). Business writes stay in the in-memory mock platform (no new business schema). BM25 is implemented in-house (no new dependency). Cohere rerank is deferred behind the existing hook. Long-term memory is keyed by a hash of the customer's email.
- **Router taxonomy (refinement, Phase 0):** `out_of_scope` was added as its own route, so off-topic requests are measured separately from small talk.

---

## 13. References

**Frameworks**
- LangChain and LangGraph 1.0: [announcement](https://blog.langchain.com/langchain-langgraph-1dot0) · [LangChain v1 release notes](https://docs.langchain.com/oss/python/releases/langchain-v1/index.html) · [LangGraph v1 release notes](https://docs.langchain.com/oss/python/releases/langgraph-v1)
- LangChain built-in middleware: [docs](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
- LangGraph in 2026 (graceful drain, timeouts, typed streaming): [overview](https://www.jbinternational.co.uk/article/view/4680) · [developersdigest](https://www.developersdigest.tech/blog/langchain-langgraph-whats-new-2026)
- LangGraph persistence and memory: [persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [add memory](https://docs.langchain.com/oss/python/langgraph/add-memory) · [Redis integration](https://redis.io/docs/latest/integrate/langgraph/)
- LangSmith Deployment (formerly LangGraph Platform): [pricing](https://www.langchain.com/pricing) · [plans](https://docs.langchain.com/langgraph-platform/plans)
- Pydantic AI v2: [release article](https://pydantic.dev/articles/pydantic-ai-v2) · [deferred tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) · [durable execution](https://pydantic.dev/docs/ai/durable-execution/overview/) · [Temporal blog](https://temporal.io/blog/build-durable-ai-agents-pydantic-ai-and-temporal)
- OpenAI Agents SDK: [docs](https://openai.github.io/openai-agents-python) · [GitHub](https://github.com/openai/openai-agents-python) · [third-party analysis](https://raw.githubusercontent.com/larsderidder/framework-analysis/refs/heads/main/tier-1/openai-agents-sdk.md)
- Google ADK: [releases](https://github.com/google/adk-python/releases) · [state and memory](https://cloud.google.com/blog/topics/developers-practitioners/remember-this-agent-state-and-memory-with-adk?hl=en)
- Microsoft Agent Framework 1.0: [Visual Studio Magazine](https://visualstudiomagazine.com/articles/2026/04/06/microsoft-ships-production-ready-agent-framework-1-0-for-net-and-python.aspx) · [migration from SK and AutoGen](https://devblogs.microsoft.com/agent-framework/migrate-your-semantic-kernel-and-autogen-projects-to-microsoft-agent-framework-release-candidate/)
- AWS Strands 1.0 and AgentCore: [Strands 1.0](https://aws.amazon.com/blogs/opensource/introducing-strands-agents-1-0-production-ready-multi-agent-orchestration-made-simple) · [AgentCore harness GA](https://aws.amazon.com/about-aws/whats-new/2026/06/amazon-bedrock-agentcore-harness-generally-available)
- LlamaIndex: [Workflows 1.0](https://www.llamaindex.ai/blog/announcing-workflows-1-0-a-lightweight-framework-for-agentic-systems) · [AgentWorkflow](https://docs.llamaindex.ai/en/stable/api_reference/agent/workflow)
- Parlant: [GitHub](https://github.com/emcie-co/parlant)
- Framework comparisons (third party, directional): [LangChain's own guide](https://www.langchain.com/resources/ai-agent-frameworks) · [Speakeasy](https://www.speakeasy.com/blog/ai-agent-framework-comparison) · [Rework](https://resources.rework.com/tools/ai-data-infra/langgraph-vs-crewai-vs-openai-agents-sdk)

**Rasa**
- [Rasa Open Source repository (maintenance-mode notice)](https://github.com/RasaHQ/rasa) · [maintenance policy](https://rasa.com/rasa-product-release-and-maintenance-policy) · [Rasa Pro migration guide](https://rasa.com/docs/reference/changelogs/rasa-pro-migration-guide) · [CALM in Rasa Pro 3.7](https://rasa.com/blog/behind-the-release-notes-rasa-pro-3-7) · [Rasa Mantle tutorial](https://opensource.rasa.com/library/tutorials/voice-agent-three-frameworks/02-rasa-mantle/) · [third-party alternatives overview](https://www.eesel.ai/blog/rasa-alternatives)

**Models, evaluation, UI, operations**
- DeepSeek thinking mode and tool calls: [docs](https://api-docs.deepseek.com/guides/thinking_mode/)
- τ²-bench: [repository README](https://raw.githubusercontent.com/sierra-research/tau2-bench/main/README.md)
- AG-UI: [docs](https://docs.ag-ui.com/introduction.md) · [LangChain + CopilotKit](https://docs.langchain.com/oss/python/langchain/frontend/integrations/copilotkit.md)
- Observability comparison: [Langfuse vs LangSmith vs Phoenix (2026)](https://dev.to/gabrielanhaia/langfuse-vs-langsmith-vs-phoenix-vs-braintrust-the-honest-2026-comparison-253p) · [Arize vs LangSmith](https://arize.com/compare/arize-vs-langsmith/)
- Guardrails: [NeMo Guardrails agentic security](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/agentic-security) · [LlamaFirewall paper](https://arxiv.org/pdf/2505.03574)

---

## Appendix A: Defects found in the current code

These reflect the working tree on 2026-12-29, including uncommitted changes. "Moot" means the defect goes away when Rasa is removed.

**Phase 0 status:** items 1–4, 6, 7 and 14 are fixed. Item 5 is mitigated: the threshold can be configured with `RAG_CONFIDENCE_THRESHOLD`, and the redesign is still Phase 2. Phase 0 also fixed blockers that weren't in this list:

- an import cycle that stopped the API from starting
- a loader whose output the chunker couldn't read
- an index-name mismatch between ingestion and the API
- invalid JSON in the v1 golden set
- the stock tool's argument-name mismatch
- tool-grounded answers being discarded by the controller
- no knowledge-base documents in the repo (now `data/kb/`)

See `evals/baselines/phase0.md`.

**Phase 1 status:** item 10 is fixed (new Dockerfiles; compose file rewritten, with Rasa behind an opt-in profile). See `evals/baselines/phase1.md`.

**Phase 2 status:** item 5 is fixed by the corrective-RAG pipeline (graded relevance and a groundedness check replace mean similarity; retries happen only when retrieval misses). See `evals/baselines/phase2.md`.

**Phase 3 status:** item 13 is fixed (`config.py` has no default secrets; production fails fast). See `evals/baselines/phase3.md`.

**Phase 4 status:** items 8, 9, 11 and 12 are resolved by removal (Rasa and the Rasa-coupled files are gone). See `evals/baselines/phase4.md`.

| # | Location | Issue | Impact | Plan |
|---|---|---|---|---|
| 1 | `rag/generation/generator.py:40,54` | Uses `json.loads` and `json.dumps` without importing `json` | Every turn that calls a tool raises `NameError`. The broad `except` swallows it and returns "Sorry, I'm having trouble." | P0 fix |
| 2 | `rag/generation/generator.py:19` | `deepseek-r1` isn't a model ID that the DeepSeek API documents. Thinking-mode tool loops also need `reasoning_content` sent back | API errors, swallowed into the same fallback | P0 fix (D2) |
| 3 | `rag/retrieval/retriever.py:34-36` + `rag/augmentation/augmenter.py:27` | The "MMR" step builds a BM25 index over the top 20 results and sets `search_type="mmr"`, which `BM25Retriever` ignores. It returns LangChain `Document` objects, but the augmenter calls `doc.get(...)`. Without MMR, Pinecone matches keep the text under `metadata`, so the augmenter reads empty strings | `/api/rag/query` returns a 500 error, because the controller always passes `use_mmr=True` (`agentic_controller.py:34`). Without MMR the context is empty | P0 fix |
| 4 | `rag/retrieval/retriever.py:42` | The rerank step passes a list as `base_retriever` | Fails when `use_rerank=True` | P0 fix |
| 5 | `rag/agents/agentic_controller.py:34,52` | "Confidence" is the mean similarity score. HyDE and retrieval re-run on every tool hop | A misleading signal for self-correction, and an extra LLM call per hop | Redesign in P2 |
| 6 | `rag/evaluation/evaluate_rag.py:40,55,59` | Reads `my_ecommerce.jsonl`, but the file is `ecommerce.jsonl`. `getattr(output, "retrieved_docs")` on a dict always returns `[]`, so it re-retrieves (without HyDE), and `d["text"]` raises `KeyError` on Pinecone matches | The eval can't run, and its contexts wouldn't match what produced the answer | P0 fix |
| 7 | `rasa/actions/actions.py:20-31` | References `PINECONE_API_KEY`, `OPENAI_API_KEY` and `Medical*` classes that are never defined (uncommitted change, apparently copied from another project). The `try/except` catches the `NameError` | Dead code that always logs "RAG Initialization Failed" | Moot. Meanwhile, revert the block |
| 8 | `rasa/actions/actions.py:47,75,114,125,140,270` | Hard-coded `localhost` URLs inside containers. RAG is called at `localhost:8000/rag/query`, but the API serves `/api/rag/query` on port 5000 (`api/app/__init__.py:6`). `/api/returns/validate`, `/api/returns` and `/api/emails/send` don't exist in `routes.py` | Action calls fail in Docker, and the returns flow fails everywhere | Moot |
| 9 | `rasa/domain.yml` vs `rasa/actions/actions.py` | `action_rag_query`, `action_offer_restock_notification` and `action_list_followup_options`, plus 6 `utter_*` responses used by the actions, aren't declared in the domain | Rasa validation errors, or actions that never run | Moot |
| 10 | `docker-compose.yml`, `rasa/Dockerfile.actions` | `api/Dockerfile` and `frontend/Dockerfile` don't exist. `Dockerfile.actions` copies a missing `rasa/actions/requirements.txt` and installs `requirements-rag.txt`, which is never copied into the image | `docker compose up --build` fails | New compose in P1 |
| 11 | `api/utils/redis_manager.py:9-11`, `config.py:65` | Uses `Config.REDIS_HOST/PORT/DB`, which aren't defined. `redis_manager.py` doesn't import `Config` | Fails the moment it is used | Replaced by the checkpointer and store |
| 12 | `api/utils/users.py:12-14` | A Rasa `Action` subclass inside the API package, with imports missing | Couples the API package to Rasa. The import fails | Remove in P4 |
| 13 | `config.py:10-11` | Default secrets `dev-secret-key` and `super-secret-jwt-key` | Insecure if the environment variables aren't set | Fail fast in P3 |
| 14 | `tests/test_api_rag.py:5-6` | Imports FastAPI's `TestClient` and a `router` that the Flask app doesn't export. Asserts a `results` key that the endpoint doesn't return | The test can't run | Rewrite in P1 |
