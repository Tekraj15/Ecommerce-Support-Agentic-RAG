"""
Corrective RAG pipeline (plan §6.6), replacing AgenticRAGController for the agent's knowledge route.

    plan -> retrieve -> grade --relevant--> generate -> check --grounded--> answered
              ^           |                               |
              +--- none relevant, attempts left           +--- unsupported claims, attempts left
    out of attempts: abstain (no relevant passages = knowledge-base gap)

Compared with the Phase 0 controller: relevance is judged by a grader instead of mean vector
similarity, HyDE runs only when the planner asks for it, retries rewrite the query using the
grader's reason, and the answer must pass a groundedness check.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelFallbackMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from agent.crag.judges import Judges
from agent.crag.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

ANSWER_PROMPT = """\
You are a customer-support assistant for an online store. Answer the customer's question using ONLY \
the context passages. Cite each fact as [Source: <file name>]. Keep the answer to 1-3 sentences. If \
the passages do not answer the question, say you don't have that information. For live stock levels, \
call check_product_stock."""


class CragState(TypedDict, total=False):
    question: str
    history: list[str]
    search_query: str
    use_hyde: bool
    feedback: str | None
    attempts: int
    docs: list[dict]
    relevant: list[dict]
    answer: str
    grounded: bool
    outcome: str        # answered | no_relevant_docs | ungrounded


class CorrectiveRAG:
    def __init__(self, retriever: HybridRetriever, judges: Judges, answer_model: Any,
                 tools: Sequence[Any] = (), max_attempts: int = 3, top_k: int = 5, fallback_model: Any = None):
        self.retriever = retriever
        self.judges = judges
        self.max_attempts = max_attempts
        self.top_k = top_k
        self.answer_agent = create_agent(
            answer_model, tools=list(tools), system_prompt=ANSWER_PROMPT,
            middleware=[ToolCallLimitMiddleware(run_limit=2), ModelCallLimitMiddleware(run_limit=3),
                        *([ModelFallbackMiddleware(fallback_model)] if fallback_model is not None else [])],
        )
        self.graph = self._build()

    def _build(self):
        g = StateGraph(CragState)
        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("generate", self._generate)
        g.add_node("check", self._check)
        g.add_edge(START, "plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade, ["generate", "plan", END])
        g.add_edge("generate", "check")
        g.add_conditional_edges("check", self._after_check, ["plan", END])
        return g.compile()

    # ---- nodes -----------------------------------------------------------------------------

    def _plan(self, state: CragState) -> dict:
        plan = self.judges.plan(state["question"], state.get("history", []), state.get("feedback"))
        return {"search_query": plan.search_query.strip() or state["question"], "use_hyde": plan.use_hyde,
                "attempts": state.get("attempts", 0) + 1}

    def _retrieve(self, state: CragState) -> dict:
        from agent.safety import detect_injection

        docs = self.retriever.retrieve(state["search_query"], top_k=self.top_k, use_hyde=state.get("use_hyde", False))
        clean = []
        for doc in docs:  # retrieved text is data: drop passages that try to instruct the model
            attack = detect_injection(doc["text"])
            if attack:
                logger.warning("Dropped a retrieved passage (%s) from %s", attack,
                               (doc.get("metadata") or {}).get("source", "unknown"))
            else:
                clean.append(doc)
        return {"docs": clean}

    def _grade(self, state: CragState) -> dict:
        docs = state.get("docs", [])
        if not docs:
            relevant, reason = [], "nothing was retrieved"
        else:
            grades = self.judges.grade(state["question"], docs)
            relevant = [docs[i - 1] for i in dict.fromkeys(grades.relevant) if 1 <= i <= len(docs)]
            reason = grades.reason
        update: dict[str, Any] = {"relevant": relevant}
        if not relevant:
            update["feedback"] = f"no relevant passages for '{state['search_query']}' ({reason})"
            if state["attempts"] >= self.max_attempts:
                update["outcome"] = "no_relevant_docs"
        return update

    def _after_grade(self, state: CragState) -> str:
        if state.get("relevant"):
            return "generate"
        return END if state.get("outcome") else "plan"

    def _generate(self, state: CragState) -> dict:
        context = "\n\n".join(f"[Source {i}: {(d.get('metadata') or {}).get('source', 'unknown')}]\n{d['text']}"
                              for i, d in enumerate(state["relevant"], 1))
        result = self.answer_agent.invoke({"messages": [HumanMessage(f"Context:\n{context}\n\nUser: {state['question']}")]})
        return {"answer": result["messages"][-1].text.strip()}

    def _check(self, state: CragState) -> dict:
        verdict = self.judges.check(state["answer"], state["relevant"])
        if verdict.grounded:
            return {"grounded": True, "outcome": "answered"}
        update: dict[str, Any] = {"grounded": False,
                                  "feedback": "the answer made unsupported claims: " + "; ".join(verdict.unsupported[:3])}
        if state["attempts"] >= self.max_attempts:
            update["outcome"] = "ungrounded"
        return update

    def _after_check(self, state: CragState) -> str:
        return END if state.get("outcome") else "plan"

    # ---- public API --------------------------------------------------------------------------

    def answer(self, question: str, history: Sequence[str] | None = None) -> dict[str, Any]:
        final = self.graph.invoke({"question": question, "history": list(history or []), "attempts": 0})
        answered = final.get("outcome") == "answered"
        sources: dict[str, float] = {}
        for d in final.get("relevant", []) if answered else []:
            src = (d.get("metadata") or {}).get("source", "unknown")
            sources.setdefault(src, d.get("score", 0.0))
        if not answered:
            logger.info("Knowledge abstained after %d attempt(s): %s", final.get("attempts", 0), final.get("outcome"))
        return {
            "answer": final.get("answer", "") if answered else "",
            "sources": [{"source": s, "score": score} for s, score in sources.items()],
            "abstained": not answered,
            "kb_gap": final.get("outcome") == "no_relevant_docs",
            "grounded": bool(final.get("grounded")),
            "attempts": final.get("attempts", 0),
            "search_query": final.get("search_query"),
            "contexts": [d["text"] for d in final.get("relevant", [])],
            "documents": [{"text": d["text"], "metadata": dict(d.get("metadata") or {})}
                          for d in final.get("relevant", [])],
        }


# ---- builders -------------------------------------------------------------------------------

def stock_tool(business):
    """Read-only, identity-free tool for the answer agent (order lookups stay in the order flow)."""

    @tool
    def check_product_stock(product_name: str) -> dict:
        """Live stock level and restock date for a product in the store's catalogue."""
        info = business.get_stock(product_name)
        return {"found": info.found, "product_name": info.product_name, "stock": info.stock,
                "restock_date": info.restock_date}

    return check_product_stock


def missing_crag_config() -> list[str]:
    import os

    from rag.models import get_settings, missing_env_for

    s = get_settings()
    missing = {k for k in ("PINECONE_API_KEY", "OPENAI_API_KEY") if not os.getenv(k)}
    specs = [s.generator, s.grader, s.hyde, *filter(None, (s.generator_fallback, s.grader_fallback))]
    missing |= {env for env in (missing_env_for(spec) for spec in specs) if env}
    return sorted(missing)


def build_corrective_rag(business, kb_dir: str = "data/kb", index_name: str | None = None) -> CorrectiveRAG:
    """Production wiring: Pinecone + OpenAI embeddings, BM25 over the KB chunks, LLM judges and answers."""
    from agent.crag.judges import LLMJudges
    from rag.models import build_chat_model, generation_kwargs, get_settings
    from rag.retrieval.index_sample_docs import build_chunks
    from rag.retrieval.retriever import HYDE_PROMPT
    from rag.retrieval.vector_store import PineconeVectorStore, openai_embeddings

    s = get_settings()
    embedder = openai_embeddings()
    hyde_model = build_chat_model(s.hyde)
    retriever = HybridRetriever(
        PineconeVectorStore(index_name=index_name, embedder=embedder), embedder, build_chunks(kb_dir),
        hyde_fn=lambda q: hyde_model.invoke(HYDE_PROMPT.format(query=q)).text,
    )
    fallback = build_chat_model(s.generator_fallback, **generation_kwargs()) if s.generator_fallback else None
    return CorrectiveRAG(retriever, LLMJudges(s.grader, fallback_spec=s.grader_fallback),
                         build_chat_model(s.generator, **generation_kwargs()), tools=[stock_tool(business)],
                         fallback_model=fallback)


def build_offline_corrective_rag(business, kb_dir: str = "data/kb") -> CorrectiveRAG:
    """Keyless wiring for tests, simulations and offline development (plumbing, not quality)."""
    from agent.crag.judges import LexicalJudges
    from rag.evaluation.offline import ExtractiveFakeChatModel, HashingEmbedder
    from rag.retrieval.index_sample_docs import build_chunks
    from rag.retrieval.vector_store import InMemoryVectorStore

    chunks = build_chunks(kb_dir)
    embedder = HashingEmbedder()
    store = InMemoryVectorStore(embedder=embedder)
    store.add_documents([dict(c) for c in chunks])
    return CorrectiveRAG(HybridRetriever(store, embedder, chunks), LexicalJudges(), ExtractiveFakeChatModel(),
                         tools=[stock_tool(business)])
