"""
Knowledge answers for the "knowledge" route. The graph depends only on KnowledgeSource.

    CorrectiveKnowledge  default: the corrective-RAG pipeline (agent/crag), built on first use
    RAGKnowledge         legacy: the Phase 0 AgenticRAGController, kept for comparison until Phase 4
    offline              agent/crag offline wiring (AGENT_KNOWLEDGE_BACKEND=offline), development only
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Protocol, Sequence

logger = logging.getLogger(__name__)


class KnowledgeUnavailable(RuntimeError):
    """The knowledge pipeline is not configured or failed to start."""


class KnowledgeSource(Protocol):
    def answer(self, question: str, history: Sequence[str] | None = None) -> dict[str, Any]:
        """Return {"answer": str, "sources": [{"source", "score"}], and optionally "abstained": bool
        (no grounded answer) and "kb_gap": bool (nothing relevant in the knowledge base)}."""
        ...


# Tools the knowledge pipeline may call. Order lookups need the customer's identity, so they
# belong to the order_status flow only; public, read-only lookups are fine here.
KNOWLEDGE_TOOLS = ("check_product_stock",)


class RAGKnowledge:
    """Builds the production RAG controller on first use and reuses it."""

    def __init__(self) -> None:
        self._controller = None
        self._lock = threading.Lock()

    def _get_controller(self):
        with self._lock:
            if self._controller is None:
                from rag.agents.tools.tool_registry import TOOL_REGISTRY
                from rag.factory import RAGNotConfiguredError, build_rag_controller

                tools = {name: TOOL_REGISTRY[name] for name in KNOWLEDGE_TOOLS}
                try:
                    self._controller = build_rag_controller(tools=tools)
                except RAGNotConfiguredError as exc:
                    raise KnowledgeUnavailable(str(exc)) from exc
        return self._controller

    def answer(self, question: str, history: Sequence[str] | None = None) -> dict[str, Any]:
        result = self._get_controller().query(question)
        if result.get("error"):
            logger.warning("RAG answered with a fallback: %s", result["error"])
        return {"answer": result.get("answer", ""), "sources": result.get("sources", [])}


class CorrectiveKnowledge:
    """The corrective-RAG pipeline, built on first use (so the service starts without RAG keys)."""

    def __init__(self, business, kb_dir: str = "data/kb", offline: bool = False) -> None:
        self.business, self.kb_dir, self.offline = business, kb_dir, offline
        self._pipeline = None
        self._lock = threading.Lock()

    def _get_pipeline(self):
        with self._lock:
            if self._pipeline is None:
                from agent.crag import pipeline as crag

                if self.offline:
                    logger.warning("AGENT_KNOWLEDGE_BACKEND=offline: lexical judges and an extractive fake "
                                   "model answer knowledge questions (development only)")
                    self._pipeline = crag.build_offline_corrective_rag(self.business, self.kb_dir)
                else:
                    missing = crag.missing_crag_config()
                    if missing:
                        raise KnowledgeUnavailable("missing environment variables: " + ", ".join(missing))
                    self._pipeline = crag.build_corrective_rag(self.business, self.kb_dir)
        return self._pipeline

    def answer(self, question: str, history: Sequence[str] | None = None) -> dict[str, Any]:
        return self._get_pipeline().answer(question, history)

