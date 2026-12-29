"""
Pipelines the RAG harness can evaluate. Each exposes query(question) -> dict with the keys
run_inference reads: answer, sources, retrieved_docs, tool_calls, confidence, retrieval_retries,
hops, error.

    legacy      Phase 0 AgenticRAGController (what /api/rag/query serves)
    corrective  the agent's corrective-RAG knowledge pipeline on its own
    agent       the whole agent: router, flows and knowledge, with the business API in-process;
                tool_calls are the business lookups the flows actually made
"""
from __future__ import annotations

import itertools
from typing import Any

ABSTAIN_TEXT = "I don't have enough information to answer that."
_LOOKUP_NAMES = {"get_order": "get_order_status", "get_stock": "check_product_stock"}


def in_process_business_api():
    import httpx

    from agent.business_api import BusinessAPI
    from api.app import create_app

    return BusinessAPI("http://business/api", transport=httpx.WSGITransport(app=create_app()))


def _crag(offline: bool, business):
    from agent.crag import pipeline as crag
    from rag.factory import RAGNotConfiguredError

    if offline:
        return crag.build_offline_corrective_rag(business)
    missing = crag.missing_crag_config()
    if missing:
        raise RAGNotConfiguredError("missing environment variables: " + ", ".join(missing))
    return crag.build_corrective_rag(business)


class CorrectivePipeline:
    def __init__(self, offline: bool):
        self.crag = _crag(offline, in_process_business_api())

    def query(self, question: str) -> dict[str, Any]:
        r = self.crag.answer(question)
        return {"answer": r["answer"] or ABSTAIN_TEXT, "sources": r["sources"], "retrieved_docs": r["documents"],
                "tool_calls": [], "confidence": 1.0 if r["grounded"] else 0.0,
                "retrieval_retries": max(r["attempts"] - 1, 0), "hops": r["attempts"]}


class _RecordingBusiness:
    """Wraps the business client and records which lookups the flows made."""

    def __init__(self, inner):
        self._inner, self.calls = inner, []

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name not in _LOOKUP_NAMES:
            return attr

        def recorded(*args, **kwargs):
            self.calls.append(_LOOKUP_NAMES[name])
            return attr(*args, **kwargs)
        return recorded


class _RecordingKnowledge:
    def __init__(self, inner):
        self._inner, self.last = inner, None

    def answer(self, question, history=None):
        self.last = self._inner.answer(question, history)
        return self.last


class AgentPipeline:
    """One fresh thread per question; the customer is the owner of any order the question names."""

    def __init__(self, offline: bool, router_spec: str | None = None):
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.store.memory import InMemoryStore

        from agent.graph.builder import build_graph
        from agent.graph.nodes import AgentDeps
        from agent.graph.routing import build_router
        from agent.service import ChatService
        from agent.settings import AgentSettings

        settings = AgentSettings(auth_mode="dev", _env_file=None)
        business = in_process_business_api()
        self.business = _RecordingBusiness(business)
        self.knowledge = _RecordingKnowledge(_KnowledgeAdapter(_crag(offline, business)))
        router = build_router(router_spec or ("keyword" if offline else settings.router_model))
        deps = AgentDeps(router=router, business=self.business, knowledge=self.knowledge, settings=settings)
        self.service = ChatService(build_graph(deps, InMemorySaver(), InMemoryStore()))
        self._ids = itertools.count(1)

    @staticmethod
    def _customer_for(question: str) -> str:
        from agent.graph.entities import extract_order_id
        from api.utils.mock_data import ORDERS

        order = ORDERS.get(extract_order_id(question) or "")
        return order["user_email"] if order else "alice@example.com"

    def query(self, question: str) -> dict[str, Any]:
        from api.utils import mock_store

        self.business.calls, self.knowledge.last = [], None
        events = list(self.service.send(f"eval-{next(self._ids)}", question, self._customer_for(question)))
        mock_store.reset()  # no writes should happen without confirmation; keep rows independent anyway
        reply = "\n\n".join(e["data"]["content"] for e in events if e["event"] == "message")
        error = next((e["data"]["message"] for e in events if e["event"] == "error"), None)
        k = self.knowledge.last or {}
        return {"answer": reply, "sources": k.get("sources", []), "retrieved_docs": k.get("documents", []),
                "tool_calls": [{"tool": name} for name in dict.fromkeys(self.business.calls)],
                "confidence": 1.0, "retrieval_retries": max(k.get("attempts", 1) - 1, 0), "hops": 1, "error": error}


class _KnowledgeAdapter:
    def __init__(self, crag):
        self.crag = crag

    def answer(self, question, history=None):
        return self.crag.answer(question, history)
